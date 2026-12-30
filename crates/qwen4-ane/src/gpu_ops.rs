//! Metal GPU compute stage encoders driven purely through upstream [`Qwen4PrefillContext`],
//! paired with Direct ANE zero-copy surfaces and a dedicated disjoint `S = 1,024` [`Scratch`].

use std::sync::Mutex;

use tensa_ane::DirectZeroCopySurface;
use tensa_metal::{CommandBatch, MetalBuffer, MetalContext};
use tensa_qwen4::engine::{ModelCache, PrefetchedPleWindow, Qwen4PrefillContext, Result, Scratch};
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, DeviceView};

use super::{D, GDN_IN_OC, HC, HD, QSA_IN_OC, S, SUPER_MOE_S, V, kernels::HeteroPipelines};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_ple_window(
    ctx: &Qwen4PrefillContext<'_, MetalContext>,
    hp: &HeteroPipelines,
    ple_layer_idx: usize,
    cache: &mut ModelCache<MetalContext>,
    scratch: &Scratch<MetalContext>,
    id_bufs: &[MetalBuffer],
    h_window: &mut [MetalBuffer],
    ane_s: usize,
    prefetched: Option<&PrefetchedPleWindow>,
    ple_staging_gate: &Mutex<()>,
) -> Result<()> {
    let metal = ctx.backend();
    let h_view = scratch.arena.view(scratch.h_stream)?;
    let sub_per_unit = ane_s / S;
    let is_disk_ple = ctx.has_disk_ple_at(ple_layer_idx);

    for (c, id_buf) in id_bufs.iter().enumerate() {
        let u = c / sub_per_unit;
        let sub = c % sub_per_unit;
        let pre_slice = prefetched.map(|pw| {
            let chunk_elems = S * pw.elems_per_token;
            (
                &pw.embeddings_bf16[c * chunk_elems..(c + 1) * chunk_elems],
                pw.new_tail.as_slice(),
            )
        });
        // Hold `ple_staging_gate` only across Disk PLE staging upload + GPU copy completion
        // (~4 ms/chunk) so concurrent GPU regular lanes never overwrite `DiskPleTable::staging_emb`.
        let _gate = is_disk_ple.then(|| {
            ple_staging_gate
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let mut b = metal.begin_concurrent_batch(true)?;
        hp.encode_unpack_slice(&mut b, h_window[u].view(), h_view, S, HD, ane_s, sub * S)?;
        b.barrier()?;
        ctx.encode_ple_chunk(
            &mut b,
            ple_layer_idx,
            id_buf.view(),
            h_view,
            S as u32,
            cache,
            scratch,
            pre_slice,
        )?;
        hp.encode_pack_slice(&mut b, h_view, h_window[u].view(), S, HD, ane_s, sub * S)?;
        b.commit_and_wait()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_mixer_core_unit(
    ctx: &Qwen4PrefillContext<'_, MetalContext>,
    hp: &HeteroPipelines,
    layer_idx: usize,
    is_qsa: bool,
    cache: &mut ModelCache<MetalContext>,
    scratch: &Scratch<MetalContext>,
    h_src: &MetalBuffer,
    attn_out_zc: &DirectZeroCopySurface,
    mlp_in_zc: &DirectZeroCopySurface,
    ane_s: usize,
    batch: &mut CommandBatch,
) -> Result<()> {
    let in_proj_v = scratch.arena.view(scratch.in_proj_all)?;
    let attn_gated_v = scratch.arena.view(scratch.attn_gated)?;
    let h1_bytes = HD * ane_s * 2;
    let inj_bytes = HC * ane_s * 2;
    let h1_inj_bytes = h1_bytes + inj_bytes;
    let in_oc = if is_qsa { QSA_IN_OC } else { GDN_IN_OC };
    let sub_count = ane_s / S;

    for sub in 0..sub_count {
        if sub > 0 {
            batch.barrier()?;
        }
        let s_off = sub * S;
        let in_proj_zc = attn_out_zc
            .metal_buffer()
            .slice(inj_bytes, in_oc * ane_s * 2)?;
        hp.encode_unpack_slice(batch, in_proj_zc, in_proj_v, S, in_oc, ane_s, s_off)?;
        if sub == 0 {
            hp.encode_copy_bytes(
                batch,
                h_src.view(),
                mlp_in_zc.metal_buffer().slice(0, h1_bytes)?,
                h1_bytes,
            )?;
            hp.encode_copy_bytes(
                batch,
                attn_out_zc.metal_buffer().slice(0, inj_bytes)?,
                mlp_in_zc.metal_buffer().slice(h1_bytes, inj_bytes)?,
                inj_bytes,
            )?;
        }
        batch.barrier()?;
        ctx.encode_mixer_core(batch, layer_idx, S as u32, cache, scratch)?;
        if is_qsa {
            // `Qwen4PrefillContext::encode_mixer_core` terminates GDN with a barrier, whereas
            // `encode_qsa_core_from_in_proj` ends on SDPA without a trailing barrier.
            batch.barrier()?;
        }
        let gated_dst = mlp_in_zc
            .metal_buffer()
            .slice(h1_inj_bytes, V * ane_s * 2)?;
        hp.encode_pack_slice(batch, attn_gated_v, gated_dst, S, V, ane_s, s_off)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_mixer_core_pair(
    ctx: &Qwen4PrefillContext<'_, MetalContext>,
    hp: &HeteroPipelines,
    layer_idx: usize,
    is_qsa: bool,
    cache: &mut ModelCache<MetalContext>,
    scratch: &Scratch<MetalContext>,
    h_src_pair: [&MetalBuffer; 2],
    attn_out_pair: [&DirectZeroCopySurface; 2],
    mlp_in_pair: [&DirectZeroCopySurface; 2],
    batch: &mut CommandBatch,
) -> Result<()> {
    encode_mixer_core_unit(
        ctx,
        hp,
        layer_idx,
        is_qsa,
        cache,
        scratch,
        h_src_pair[0],
        attn_out_pair[0],
        mlp_in_pair[0],
        S,
        batch,
    )?;
    batch.barrier()?;
    encode_mixer_core_unit(
        ctx,
        hp,
        layer_idx,
        is_qsa,
        cache,
        scratch,
        h_src_pair[1],
        attn_out_pair[1],
        mlp_in_pair[1],
        S,
        batch,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_routed_moe_super1024_join_inject(
    ctx: &Qwen4PrefillContext<'_, MetalContext>,
    hp: &HeteroPipelines,
    layer_idx: usize,
    scratch1024: &Scratch<MetalContext>,
    mlp_out_pair: [&DirectZeroCopySurface; 2],
    h_dst_pair: [&MetalBuffer; 2],
    batch: &mut CommandBatch,
) -> Result<()> {
    let tc = &ctx.config().text_config;
    let h2_bytes = HD * S * 2;
    let inj_bytes = HC * S * 2;
    let d_bytes = D * S * 2;
    let slot_chunk_bytes = S * (tc.num_experts_per_tok as usize) * D * 2;

    let mixed_full = scratch1024.arena.view(scratch1024.mixed_in)?;
    let slots_full = scratch1024.arena.view(scratch1024.moe_expert_out)?;

    for (j, mlp_out) in mlp_out_pair.iter().enumerate() {
        let mixed_zc = mlp_out
            .metal_buffer()
            .slice(h2_bytes + inj_bytes, d_bytes)?;
        let mixed_dst = mixed_full.subslice(j * d_bytes, d_bytes)?;
        hp.encode_unpack_slice(batch, mixed_zc, mixed_dst, S, D, S, 0)?;
    }
    batch.barrier()?;

    ctx.encode_routed_moe(batch, layer_idx, SUPER_MOE_S as u32, scratch1024, slots_full)?;
    batch.barrier()?;

    for j in 0..2 {
        let h2_zc = mlp_out_pair[j].metal_buffer().slice(0, h2_bytes)?;
        let inj_zc = mlp_out_pair[j].metal_buffer().slice(h2_bytes, inj_bytes)?;
        let shared_zc = mlp_out_pair[j]
            .metal_buffer()
            .slice(h2_bytes + inj_bytes + d_bytes, d_bytes)?;
        let chunk_slots = slots_full.subslice(j * slot_chunk_bytes, slot_chunk_bytes)?;
        hp.encode_join_hc_inject(
            batch,
            h2_zc,
            inj_zc,
            shared_zc,
            chunk_slots,
            h_dst_pair[j].view(),
            S,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_routed_moe_join_inject(
    ctx: &Qwen4PrefillContext<'_, MetalContext>,
    hp: &HeteroPipelines,
    layer_idx: usize,
    scratch1024: &Scratch<MetalContext>,
    mlp_out_zc: &DirectZeroCopySurface,
    h_dst: &MetalBuffer,
    ane_s: usize,
    batch: &mut CommandBatch,
) -> Result<()> {
    let tc = &ctx.config().text_config;
    let mixed_v = scratch1024.arena.view(scratch1024.mixed_in)?;
    let slots_full = scratch1024.arena.view(scratch1024.moe_expert_out)?;
    let slots_v = slots_full.subslice(0, ane_s * (tc.num_experts_per_tok as usize) * D * 2)?;

    let h2_bytes = HD * ane_s * 2;
    let inj_bytes = HC * ane_s * 2;
    let d_bytes = D * ane_s * 2;
    let h2_zc = mlp_out_zc.metal_buffer().slice(0, h2_bytes)?;
    let inj_zc = mlp_out_zc.metal_buffer().slice(h2_bytes, inj_bytes)?;
    let mixed_zc = mlp_out_zc
        .metal_buffer()
        .slice(h2_bytes + inj_bytes, d_bytes)?;
    let shared_zc = mlp_out_zc
        .metal_buffer()
        .slice(h2_bytes + inj_bytes + d_bytes, d_bytes)?;

    hp.encode_unpack_slice(
        batch,
        mixed_zc,
        mixed_v.subslice(0, d_bytes)?,
        ane_s,
        D,
        ane_s,
        0,
    )?;
    batch.barrier()?;

    ctx.encode_routed_moe(batch, layer_idx, ane_s as u32, scratch1024, slots_v)?;
    batch.barrier()?;

    hp.encode_join_hc_inject(
        batch,
        h2_zc,
        inj_zc,
        shared_zc,
        slots_v,
        h_dst.view(),
        ane_s,
    )
}
