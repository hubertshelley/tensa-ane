//! Cross-layer zero-bubble ping-pong prefill execution pipeline (`S=1024` 3-slot, `S=1024`
//! 2-unit cooperative budget mode, `S=512` super-1024, and `w_units == 3` 2-slot) driven purely
//! through upstream [`Qwen4PrefillContext`].

use std::{
    sync::{
        TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use tensa_metal::{MetalBuffer, MetalContext};
use tensa_qwen4::engine::{
    EngineError, ModelCache, PrefetchedPleWindow, Qwen4PrefillContext, Result, Scratch,
};
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, PendingWork, Placement};

use super::{
    AneLaneTelemetry, BoundState, HD, HETERO_WINDOW_UNITS, HeteroAneAccelerator, S,
    gpu_ops::{
        encode_mixer_core_pair, encode_mixer_core_unit, encode_routed_moe_join_inject,
        encode_routed_moe_super1024_join_inject, run_ple_window,
    },
};

struct AneBusyGuard<'a>(&'a AneLaneTelemetry);

impl Drop for AneBusyGuard<'_> {
    fn drop(&mut self) {
        self.0.set_ane_busy(false);
    }
}

impl HeteroAneAccelerator {
    /// Runs one or more contiguous ANE+Metal super-windows over `token_ids` (multiple of `512`),
    /// stopping cleanly at window boundaries if `cancel` is asserted, and returns total consumed
    /// tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_windows(
        &self,
        ctx: &Qwen4PrefillContext<'_, MetalContext>,
        token_ids: &[i32],
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        prefill_h: Option<&MetalBuffer>,
        prev_h: Option<&MetalBuffer>,
        had_prev: &mut bool,
        cancel: &AtomicBool,
    ) -> Result<usize> {
        let sub_per_unit = self.ane_s / S;
        let min_units = self.min_units();
        let total_chunks = token_ids.len() / S;
        let mut consumed_chunks = 0usize;

        while consumed_chunks < total_chunks {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let rem_chunks = total_chunks - consumed_chunks;
            let w_units = (rem_chunks / sub_per_unit).min(HETERO_WINDOW_UNITS);
            if w_units < min_units {
                break;
            }
            let w_chunks = w_units * sub_per_unit;
            let tok_start = consumed_chunks * S;
            let tok_end = tok_start + w_chunks * S;
            let ran = self.prefill_single_window(
                ctx,
                &token_ids[tok_start..tok_end],
                w_chunks,
                w_units,
                cache,
                scratch,
                prefill_h,
                prev_h,
                had_prev,
            )?;
            if !ran {
                break;
            }
            consumed_chunks += w_chunks;
        }

        Ok(consumed_chunks * S)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn prefill_single_window(
        &self,
        ctx: &Qwen4PrefillContext<'_, MetalContext>,
        window_ids: &[i32],
        w_chunks: usize,
        w_units: usize,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        prefill_h: Option<&MetalBuffer>,
        prev_h: Option<&MetalBuffer>,
        had_prev: &mut bool,
    ) -> Result<bool> {
        let ane_s = self.ane_s;
        let sub_per_unit = ane_s / S;
        let metal = ctx.backend();
        // Non-blocking fast-lane acquisition: if the ANE lane is already busy serving another
        // request, immediately decline (`Ok(false)` -> `prefill_window` returns `Ok(0)`) so the
        // caller seamlessly falls back to the GPU regular lane without blocking!
        let mut bound_guard = match self.bound.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => {
                self.telemetry.record_gpu_fallback();
                tracing::debug!(
                    w_chunks,
                    "ANE high-speed lane busy; declining window for immediate GPU fallback"
                );
                return Ok(false);
            }
            Err(TryLockError::Poisoned(_)) => {
                return Err(EngineError::InvalidInput(
                    "HeteroAneAccelerator state mutex poisoned".to_owned(),
                ));
            }
        };
        self.telemetry.set_ane_busy(true);
        let _busy_guard = AneBusyGuard(&self.telemetry);
        let st = bound_guard.as_mut().ok_or_else(|| {
            EngineError::InvalidInput(
                "HeteroAneAccelerator was not initialized via validate_model".to_owned(),
            )
        })?;

        let profile = std::env::var("TENSA_ANE_PROFILE").as_deref() == Ok("1");
        let t_win = Instant::now();
        let (
            mut t_embed_ms,
            mut t_ple_ms,
            mut t_prologue_ms,
            mut t_core_ms,
            mut t_ane_ms,
            mut t_gpu_wait_ms,
            mut t_mtp_ms,
        ) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

        // Upload all `w_chunks` token ID buffers once (used for Layer-0 embed, Layer-1 PLE, MTP).
        let t0 = Instant::now();
        let mut id_bufs = Vec::with_capacity(w_chunks);
        for chunk in window_ids.as_chunks::<S>().0 {
            let mut buf = metal.alloc_buffer(S * 4, Placement::Host)?;
            buf.write_slice(chunk)?;
            id_bufs.push(buf);
        }

        let ple_layers = ctx.ple_layer_indices();
        let disk_ple_layer = ple_layers
            .iter()
            .copied()
            .find(|&li| ctx.has_disk_ple_at(li));

        // 0. Embedding for all `w_chunks` -> FP16 [HD, ane_s] `h_window[0..w_units]`.
        // When a Disk PLE layer is present, overlap its host `pread` prefetch concurrently with
        // GPU embedding (neither requires `&mut cache`).
        let mut prefetched_ple: Option<PrefetchedPleWindow> = None;
        let run_embed = |st_ref: &mut BoundState| -> Result<()> {
            let mut b = metal.begin_concurrent_batch(true)?;
            let h_stream = scratch.arena.view(scratch.h_stream)?;
            for (c, id_buf) in id_bufs.iter().enumerate() {
                let u = c / sub_per_unit;
                let sub = c % sub_per_unit;
                ctx.encode_embed_chunk(&mut b, id_buf.view(), h_stream, S as u32)?;
                b.barrier()?;
                st_ref.pipes.encode_pack_slice(
                    &mut b,
                    h_stream,
                    st_ref.h_window[u].view(),
                    S,
                    HD,
                    ane_s,
                    sub * S,
                )?;
                b.barrier()?;
            }
            b.commit_and_wait()?;
            Ok(())
        };

        if let Some(pli) = disk_ple_layer {
            let cache_ref: &ModelCache<MetalContext> = &*cache;
            let (embed_res, ple_res) = std::thread::scope(|scope| {
                let handle =
                    scope.spawn(|| ctx.prefetch_disk_ple_window(pli, cache_ref, window_ids));
                let er = run_embed(st);
                let tpj = Instant::now();
                let pr = handle.join().map_err(|_| {
                    EngineError::InvalidInput("background PLE prefetch thread panicked".to_owned())
                })?;
                if profile {
                    t_ple_ms += tpj.elapsed().as_secs_f64() * 1e3;
                }
                Ok::<_, EngineError>((er, pr))
            })?;
            embed_res?;
            prefetched_ple = ple_res?;
        } else {
            run_embed(st)?;
        }
        if profile {
            t_embed_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        // Partition `[0..n_layers]` into contiguous non-PLE segments (e.g. `[0..1]`, `[1..40]`).
        let n_layers = ctx.layer_count();
        let mut segs: Vec<(usize, usize)> = Vec::new();
        let mut seg_start = 0usize;
        for &pli in &ple_layers {
            if seg_start < pli {
                segs.push((seg_start, pli));
            }
            seg_start = pli;
        }
        if seg_start < n_layers {
            segs.push((seg_start, n_layers));
        }

        for &(s0, e0) in &segs {
            if ple_layers.contains(&s0) {
                let tp = Instant::now();
                let pre = prefetched_ple.as_ref().filter(|pw| pw.layer_idx == s0);
                run_ple_window(
                    ctx,
                    &st.pipes,
                    s0,
                    cache,
                    scratch,
                    &id_bufs,
                    &mut st.h_window[..w_units],
                    ane_s,
                    pre,
                    self.telemetry.ple_staging_gate(),
                )?;
                if profile {
                    t_ple_ms += tp.elapsed().as_secs_f64() * 1e3;
                }
            }
            self.run_segment(
                ctx,
                cache,
                scratch,
                st,
                s0,
                e0,
                w_units,
                profile,
                &mut t_prologue_ms,
                &mut t_core_ms,
                &mut t_ane_ms,
                &mut t_gpu_wait_ms,
            )?;
        }

        cache.processed_tokens = cache.processed_tokens.saturating_add((w_chunks * S) as u32);
        self.chunks_completed.fetch_add(w_chunks, Ordering::Relaxed);
        self.telemetry.record_ane_window(w_chunks);

        // Optional MTP priming across all `w_chunks` chunks in exact order `0..w_chunks`.
        let tm_mtp = Instant::now();
        if let (Some(ph), Some(ph_prev)) = (prefill_h, prev_h)
            && ctx.has_mtp()
        {
            for (c, id_buf) in id_bufs.iter().enumerate() {
                let u = c / sub_per_unit;
                let sub = c % sub_per_unit;
                let mut b = metal.begin_concurrent_batch(true)?;
                st.pipes.encode_unpack_slice(
                    &mut b,
                    st.h_window[u].view(),
                    ph.view(),
                    S,
                    HD,
                    ane_s,
                    sub * S,
                )?;
                b.barrier()?;
                ctx.encode_mtp_prime_chunk(
                    &mut b,
                    id_buf,
                    ph.view(),
                    S as u32,
                    cache,
                    scratch,
                    ph_prev,
                    had_prev,
                )?;
                b.commit_and_wait()?;
            }
        }
        if profile {
            t_mtp_ms += tm_mtp.elapsed().as_secs_f64() * 1e3;
            let tot = t_win.elapsed().as_secs_f64() * 1e3;
            tracing::info!(
                ane_s,
                w_units,
                w_chunks,
                total_ms = format_args!("{tot:.1}"),
                embed_ms = format_args!("{t_embed_ms:.1}"),
                ple_wait_ms = format_args!("{t_ple_ms:.1}"),
                prologue_ms = format_args!("{t_prologue_ms:.1}"),
                core_sync_ms = format_args!("{t_core_ms:.1}"),
                ane_eval_ms = format_args!("{t_ane_ms:.1}"),
                gpu_tail_wait_ms = format_args!("{t_gpu_wait_ms:.1}"),
                mtp_ms = format_args!("{t_mtp_ms:.1}"),
                "tensa-ane prefill window profile"
            );
        }

        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_segment(
        &self,
        ctx: &Qwen4PrefillContext<'_, MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut BoundState,
        seg_start: usize,
        seg_end: usize,
        w_units: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_core_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        if self.ane_s == S && w_units == HETERO_WINDOW_UNITS {
            self.run_segment_super1024(
                ctx,
                cache,
                scratch,
                st,
                seg_start,
                seg_end,
                profile,
                t_prologue_ms,
                t_ane_ms,
                t_gpu_wait_ms,
            )
        } else if w_units >= 4 {
            self.run_segment_3slot(
                ctx,
                cache,
                scratch,
                st,
                seg_start,
                seg_end,
                w_units,
                profile,
                t_prologue_ms,
                t_ane_ms,
                t_gpu_wait_ms,
            )
        } else if w_units == 3 {
            self.run_segment_2slot(
                ctx,
                cache,
                scratch,
                st,
                seg_start,
                seg_end,
                w_units,
                profile,
                t_prologue_ms,
                t_core_ms,
                t_ane_ms,
                t_gpu_wait_ms,
            )
        } else {
            self.run_segment_2unit(
                ctx,
                cache,
                scratch,
                st,
                seg_start,
                seg_end,
                profile,
                t_prologue_ms,
                t_core_ms,
                t_ane_ms,
                t_gpu_wait_ms,
            )
        }
    }

    /// 3-pair-slot `S_moe = 1,024` 2-chunk Super-Batch zero-bubble pipeline (`w == 8`, `ane_s == 512`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_segment_super1024(
        &self,
        ctx: &Qwen4PrefillContext<'_, MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut BoundState,
        seg_start: usize,
        seg_end: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        let metal = ctx.backend();
        let n_pairs = (seg_end - seg_start) * 4;
        let li_of = |k: usize| seg_start + k / 4;
        let c0_of = |k: usize| (k % 4) * 2;

        let tp = Instant::now();
        {
            let mut b0 = metal.begin_concurrent_batch(false)?;
            for s in 0..6 {
                st.pipes.encode_copy_bytes(
                    &mut b0,
                    st.h_window[s].view(),
                    st.attn_in[s].metal_view(),
                    HD * S * 2,
                )?;
            }
            b0.commit_and_wait()?;
        }
        let l0 = seg_start;
        for s in 0..2 {
            let _ = st.attn_reqs[l0][s]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
        }
        {
            let mut b1 = metal.begin_concurrent_batch(true)?;
            encode_mixer_core_pair(
                ctx,
                &st.pipes,
                l0,
                self.is_qsa[l0],
                cache,
                scratch,
                [&st.h_window[0], &st.h_window[1]],
                if self.is_qsa[l0] {
                    [&st.attn_out_qsa[0], &st.attn_out_qsa[1]]
                } else {
                    [&st.attn_out_gdn[0], &st.attn_out_gdn[1]]
                },
                [&st.mlp_in[0], &st.mlp_in[1]],
                &mut b1,
            )?;
            let p1 = b1.commit_async();
            for s in 2..6 {
                let _ = st.attn_reqs[l0][s]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            p1.wait()?;
        }
        {
            let mut b2 = metal.begin_concurrent_batch(true)?;
            encode_mixer_core_pair(
                ctx,
                &st.pipes,
                l0,
                self.is_qsa[l0],
                cache,
                scratch,
                [&st.h_window[2], &st.h_window[3]],
                if self.is_qsa[l0] {
                    [&st.attn_out_qsa[2], &st.attn_out_qsa[3]]
                } else {
                    [&st.attn_out_gdn[2], &st.attn_out_gdn[3]]
                },
                [&st.mlp_in[2], &st.mlp_in[3]],
                &mut b2,
            )?;
            for j in 0..2 {
                st.pipes.encode_copy_bytes(
                    &mut b2,
                    st.h_window[6 + j].view(),
                    st.attn_in[j].metal_view(),
                    HD * S * 2,
                )?;
            }
            let p2 = b2.commit_async();
            for s in 0..2 {
                let _ = st.mlp_reqs[l0][s]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            p2.wait()?;
        }
        if profile {
            *t_prologue_ms += tp.elapsed().as_secs_f64() * 1e3;
        }

        for t in 0..n_pairs {
            let pa = (t % 3) * 2;
            let pb = ((t + 1) % 3) * 2;
            let pc = ((t + 2) % 3) * 2;
            let li_t = li_of(t);
            let c0_t = c0_of(t);

            let mut bm = metal.begin_concurrent_batch(true)?;
            encode_routed_moe_super1024_join_inject(
                ctx,
                &st.pipes,
                li_t,
                &st.scratch1024,
                [&st.mlp_out[pa], &st.mlp_out[pa + 1]],
                [&st.h_window[c0_t], &st.h_window[c0_t + 1]],
                &mut bm,
            )?;
            if t + 2 < n_pairs || t + 4 < n_pairs {
                bm.barrier()?;
            }
            if t + 2 < n_pairs {
                let li_c = li_of(t + 2);
                let c0_c = c0_of(t + 2);
                encode_mixer_core_pair(
                    ctx,
                    &st.pipes,
                    li_c,
                    self.is_qsa[li_c],
                    cache,
                    scratch,
                    [&st.h_window[c0_c], &st.h_window[c0_c + 1]],
                    if self.is_qsa[li_c] {
                        [&st.attn_out_qsa[pc], &st.attn_out_qsa[pc + 1]]
                    } else {
                        [&st.attn_out_gdn[pc], &st.attn_out_gdn[pc + 1]]
                    },
                    [&st.mlp_in[pc], &st.mlp_in[pc + 1]],
                    &mut bm,
                )?;
            }
            if t + 4 < n_pairs {
                let c0_cp = c0_of(t + 4);
                for j in 0..2 {
                    st.pipes.encode_copy_bytes(
                        &mut bm,
                        st.h_window[c0_cp + j].view(),
                        st.attn_in[pb + j].metal_view(),
                        HD * S * 2,
                    )?;
                }
            }
            let pending = bm.commit_async();

            let ta0 = Instant::now();
            if t + 1 < n_pairs {
                let li_m = li_of(t + 1);
                for j in 0..2 {
                    let _ = st.mlp_reqs[li_m][pb + j]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
            }
            if t + 3 < n_pairs {
                let li_a = li_of(t + 3);
                for j in 0..2 {
                    let _ = st.attn_reqs[li_a][pa + j]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
            }
            let ane_dt = ta0.elapsed().as_secs_f64() * 1e3;

            let tw0 = Instant::now();
            pending.wait()?;
            if profile {
                *t_ane_ms += ane_dt;
                *t_gpu_wait_ms += tw0.elapsed().as_secs_f64() * 1e3;
            }
        }
        Ok(())
    }

    /// 3-slot zero-bubble flat-segment pipeline (`w_units >= 4`): merges `MOE(t) + CORE(t+2) +
    /// COPY_IN(t+4)` into ONE async Metal `CommandBatch` overlapped 100% with ANE
    /// `MLP_PRE(t+1) + ATTN_PRE(t+3)` (`S = 1,024` or `512` per unit).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_segment_3slot(
        &self,
        ctx: &Qwen4PrefillContext<'_, MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut BoundState,
        seg_start: usize,
        seg_end: usize,
        w: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        let metal = ctx.backend();
        let ane_s = self.ane_s;
        let unit_h_bytes = HD * ane_s * 2;
        let n_items = (seg_end - seg_start) * w;
        let li_of = |k: usize| seg_start + k / w;
        let ch_of = |k: usize| k % w;

        let tp = Instant::now();
        {
            let mut b0 = metal.begin_concurrent_batch(false)?;
            for s in 0..3 {
                st.pipes.encode_copy_bytes(
                    &mut b0,
                    st.h_window[s].view(),
                    st.attn_in[s].metal_view(),
                    unit_h_bytes,
                )?;
            }
            b0.commit_and_wait()?;
        }
        let l0 = seg_start;
        let _ = st.attn_reqs[l0][0]
            .eval_direct(&mut st.client)
            .map_err(EngineError::InvalidInput)?;
        {
            let mut b1 = metal.begin_concurrent_batch(true)?;
            encode_mixer_core_unit(
                ctx,
                &st.pipes,
                l0,
                self.is_qsa[l0],
                cache,
                scratch,
                &st.h_window[0],
                if self.is_qsa[l0] {
                    &st.attn_out_qsa[0]
                } else {
                    &st.attn_out_gdn[0]
                },
                &st.mlp_in[0],
                ane_s,
                &mut b1,
            )?;
            let p1 = b1.commit_async();
            let _ = st.attn_reqs[l0][1]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
            let _ = st.attn_reqs[l0][2]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
            p1.wait()?;
        }
        {
            let mut b2 = metal.begin_concurrent_batch(true)?;
            encode_mixer_core_unit(
                ctx,
                &st.pipes,
                l0,
                self.is_qsa[l0],
                cache,
                scratch,
                &st.h_window[1],
                if self.is_qsa[l0] {
                    &st.attn_out_qsa[1]
                } else {
                    &st.attn_out_gdn[1]
                },
                &st.mlp_in[1],
                ane_s,
                &mut b2,
            )?;
            st.pipes.encode_copy_bytes(
                &mut b2,
                st.h_window[3].view(),
                st.attn_in[0].metal_view(),
                unit_h_bytes,
            )?;
            let p2 = b2.commit_async();
            let _ = st.mlp_reqs[l0][0]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
            p2.wait()?;
        }
        if profile {
            *t_prologue_ms += tp.elapsed().as_secs_f64() * 1e3;
        }

        for t in 0..n_items {
            let a = t % 3;
            let b = (t + 1) % 3;
            let c = (t + 2) % 3;
            let li_t = li_of(t);
            let ch_t = ch_of(t);

            let mut bm = metal.begin_concurrent_batch(true)?;
            encode_routed_moe_join_inject(
                ctx,
                &st.pipes,
                li_t,
                &st.scratch1024,
                &st.mlp_out[a],
                &st.h_window[ch_t],
                ane_s,
                &mut bm,
            )?;
            if t + 2 < n_items || t + 4 < n_items {
                bm.barrier()?;
            }
            if t + 2 < n_items {
                let li_c = li_of(t + 2);
                let ch_c = ch_of(t + 2);
                encode_mixer_core_unit(
                    ctx,
                    &st.pipes,
                    li_c,
                    self.is_qsa[li_c],
                    cache,
                    scratch,
                    &st.h_window[ch_c],
                    if self.is_qsa[li_c] {
                        &st.attn_out_qsa[c]
                    } else {
                        &st.attn_out_gdn[c]
                    },
                    &st.mlp_in[c],
                    ane_s,
                    &mut bm,
                )?;
            }
            if t + 4 < n_items {
                let ch_cp = ch_of(t + 4);
                st.pipes.encode_copy_bytes(
                    &mut bm,
                    st.h_window[ch_cp].view(),
                    st.attn_in[b].metal_view(),
                    unit_h_bytes,
                )?;
            }
            let pending = bm.commit_async();

            let ta0 = Instant::now();
            if t + 1 < n_items {
                let li_m = li_of(t + 1);
                let _ = st.mlp_reqs[li_m][b]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            if t + 3 < n_items {
                let li_a = li_of(t + 3);
                let _ = st.attn_reqs[li_a][a]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            let ane_dt = ta0.elapsed().as_secs_f64() * 1e3;

            let tw0 = Instant::now();
            pending.wait()?;
            if profile {
                *t_ane_ms += ane_dt;
                *t_gpu_wait_ms += tw0.elapsed().as_secs_f64() * 1e3;
            }
        }
        Ok(())
    }

    /// 2-slot cross-layer pipeline used when `w_units == 3` (`1,536` tok at `S=512` or `3,072`
    /// tok at `S=1024`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_segment_2slot(
        &self,
        ctx: &Qwen4PrefillContext<'_, MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut BoundState,
        seg_start: usize,
        seg_end: usize,
        w: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_core_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        let metal = ctx.backend();
        let ane_s = self.ane_s;
        let unit_h_bytes = HD * ane_s * 2;
        let mut base_slot = 0usize;
        let mut primed = false;

        for li in seg_start..seg_end {
            if !primed {
                let tp = Instant::now();
                let s0 = base_slot;
                let s1 = base_slot ^ 1;
                let mut bp = metal.begin_concurrent_batch(false)?;
                st.pipes.encode_copy_bytes(
                    &mut bp,
                    st.h_window[0].view(),
                    st.attn_in[s0].metal_view(),
                    unit_h_bytes,
                )?;
                bp.commit_and_wait()?;
                let _ = st.attn_reqs[li][s0]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;

                let mut bc = metal.begin_concurrent_batch(true)?;
                encode_mixer_core_unit(
                    ctx,
                    &st.pipes,
                    li,
                    self.is_qsa[li],
                    cache,
                    scratch,
                    &st.h_window[0],
                    if self.is_qsa[li] {
                        &st.attn_out_qsa[s0]
                    } else {
                        &st.attn_out_gdn[s0]
                    },
                    &st.mlp_in[s0],
                    ane_s,
                    &mut bc,
                )?;
                st.pipes.encode_copy_bytes(
                    &mut bc,
                    st.h_window[1].view(),
                    st.attn_in[s1].metal_view(),
                    unit_h_bytes,
                )?;
                bc.commit_and_wait()?;

                let _ = st.mlp_reqs[li][s0]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
                let _ = st.attn_reqs[li][s1]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
                if profile {
                    *t_prologue_ms += tp.elapsed().as_secs_f64() * 1e3;
                }
            }

            let can_cross_layer = li + 1 < seg_end;
            let mut next_primed = false;
            let mut next_base_slot = base_slot;

            for c in 0..w {
                let tc0 = Instant::now();
                let s0 = (base_slot + c) & 1;
                let s1 = s0 ^ 1;
                let mut run_ane_mlp: Option<(usize, usize)> = None;
                let mut run_ane_attn: Option<(usize, usize)> = None;

                if c + 1 < w {
                    let mut bc = metal.begin_concurrent_batch(true)?;
                    encode_mixer_core_unit(
                        ctx,
                        &st.pipes,
                        li,
                        self.is_qsa[li],
                        cache,
                        scratch,
                        &st.h_window[c + 1],
                        if self.is_qsa[li] {
                            &st.attn_out_qsa[s1]
                        } else {
                            &st.attn_out_gdn[s1]
                        },
                        &st.mlp_in[s1],
                        ane_s,
                        &mut bc,
                    )?;
                    if c + 2 < w {
                        st.pipes.encode_copy_bytes(
                            &mut bc,
                            st.h_window[c + 2].view(),
                            st.attn_in[s0].metal_view(),
                            unit_h_bytes,
                        )?;
                        run_ane_attn = Some((li, s0));
                    } else if can_cross_layer {
                        st.pipes.encode_copy_bytes(
                            &mut bc,
                            st.h_window[0].view(),
                            st.attn_in[s0].metal_view(),
                            unit_h_bytes,
                        )?;
                        run_ane_attn = Some((li + 1, s0));
                        next_base_slot = s0;
                    }
                    bc.commit_and_wait()?;
                    run_ane_mlp = Some((li, s1));
                } else if can_cross_layer {
                    let mut bc = metal.begin_concurrent_batch(true)?;
                    encode_mixer_core_unit(
                        ctx,
                        &st.pipes,
                        li + 1,
                        self.is_qsa[li + 1],
                        cache,
                        scratch,
                        &st.h_window[0],
                        if self.is_qsa[li + 1] {
                            &st.attn_out_qsa[s1]
                        } else {
                            &st.attn_out_gdn[s1]
                        },
                        &st.mlp_in[s1],
                        ane_s,
                        &mut bc,
                    )?;
                    st.pipes.encode_copy_bytes(
                        &mut bc,
                        st.h_window[1].view(),
                        st.attn_in[s0].metal_view(),
                        unit_h_bytes,
                    )?;
                    bc.commit_and_wait()?;
                    run_ane_mlp = Some((li + 1, s1));
                    run_ane_attn = Some((li + 1, s0));
                    next_primed = true;
                    next_base_slot = s1;
                }
                if profile {
                    *t_core_ms += tc0.elapsed().as_secs_f64() * 1e3;
                }

                let mut bm = metal.begin_concurrent_batch(true)?;
                encode_routed_moe_join_inject(
                    ctx,
                    &st.pipes,
                    li,
                    &st.scratch1024,
                    &st.mlp_out[s0],
                    &st.h_window[c],
                    ane_s,
                    &mut bm,
                )?;
                let pending = bm.commit_async();

                let ta0 = Instant::now();
                if let Some((ml, ms)) = run_ane_mlp {
                    let _ = st.mlp_reqs[ml][ms]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
                if let Some((al, aslot)) = run_ane_attn {
                    let _ = st.attn_reqs[al][aslot]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
                let ane_dt = ta0.elapsed().as_secs_f64() * 1e3;

                let tw0 = Instant::now();
                pending.wait()?;
                if profile {
                    *t_ane_ms += ane_dt;
                    *t_gpu_wait_ms += tw0.elapsed().as_secs_f64() * 1e3;
                }
            }

            base_slot = next_base_slot;
            primed = next_primed;
        }
        Ok(())
    }

    /// Hazard-free 2-unit pipeline (`w_units == 2`, e.g., `2 × 1,024 = 2,048` tokens when
    /// `StreamSession` passes cooperative `prefill_window_budget = 4` in solo `tensa serve`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_segment_2unit(
        &self,
        ctx: &Qwen4PrefillContext<'_, MetalContext>,
        cache: &mut ModelCache<MetalContext>,
        scratch: &Scratch<MetalContext>,
        st: &mut BoundState,
        seg_start: usize,
        seg_end: usize,
        profile: bool,
        t_prologue_ms: &mut f64,
        t_core_ms: &mut f64,
        t_ane_ms: &mut f64,
        t_gpu_wait_ms: &mut f64,
    ) -> Result<()> {
        let metal = ctx.backend();
        let ane_s = self.ane_s;
        let unit_h_bytes = HD * ane_s * 2;
        if seg_start >= seg_end {
            return Ok(());
        }

        // Prime first layer: unit 0 ready in `mlp_out[0]`, unit 1 ready in `attn_out[1]`.
        let tp = Instant::now();
        {
            let mut b0 = metal.begin_concurrent_batch(false)?;
            st.pipes.encode_copy_bytes(
                &mut b0,
                st.h_window[0].view(),
                st.attn_in[0].metal_view(),
                unit_h_bytes,
            )?;
            st.pipes.encode_copy_bytes(
                &mut b0,
                st.h_window[1].view(),
                st.attn_in[1].metal_view(),
                unit_h_bytes,
            )?;
            b0.commit_and_wait()?;
        }
        let l0 = seg_start;
        let _ = st.attn_reqs[l0][0]
            .eval_direct(&mut st.client)
            .map_err(EngineError::InvalidInput)?;
        {
            let mut bc = metal.begin_concurrent_batch(true)?;
            encode_mixer_core_unit(
                ctx,
                &st.pipes,
                l0,
                self.is_qsa[l0],
                cache,
                scratch,
                &st.h_window[0],
                if self.is_qsa[l0] {
                    &st.attn_out_qsa[0]
                } else {
                    &st.attn_out_gdn[0]
                },
                &st.mlp_in[0],
                ane_s,
                &mut bc,
            )?;
            let p = bc.commit_async();
            let _ = st.attn_reqs[l0][1]
                .eval_direct(&mut st.client)
                .map_err(EngineError::InvalidInput)?;
            p.wait()?;
        }
        let _ = st.mlp_reqs[l0][0]
            .eval_direct(&mut st.client)
            .map_err(EngineError::InvalidInput)?;
        if profile {
            *t_prologue_ms += tp.elapsed().as_secs_f64() * 1e3;
        }

        for li in seg_start..seg_end {
            let can_next = li + 1 < seg_end;

            // Phase A: CORE(li, 1) -> MOE(li, 0) + copy h[0] || ANE MLP(li, 1)
            let tc0 = Instant::now();
            {
                let mut bc = metal.begin_concurrent_batch(true)?;
                encode_mixer_core_unit(
                    ctx,
                    &st.pipes,
                    li,
                    self.is_qsa[li],
                    cache,
                    scratch,
                    &st.h_window[1],
                    if self.is_qsa[li] {
                        &st.attn_out_qsa[1]
                    } else {
                        &st.attn_out_gdn[1]
                    },
                    &st.mlp_in[1],
                    ane_s,
                    &mut bc,
                )?;
                bc.commit_and_wait()?;
            }
            if profile {
                *t_core_ms += tc0.elapsed().as_secs_f64() * 1e3;
            }
            {
                let mut bm0 = metal.begin_concurrent_batch(true)?;
                encode_routed_moe_join_inject(
                    ctx,
                    &st.pipes,
                    li,
                    &st.scratch1024,
                    &st.mlp_out[0],
                    &st.h_window[0],
                    ane_s,
                    &mut bm0,
                )?;
                if can_next {
                    bm0.barrier()?;
                    st.pipes.encode_copy_bytes(
                        &mut bm0,
                        st.h_window[0].view(),
                        st.attn_in[0].metal_view(),
                        unit_h_bytes,
                    )?;
                }
                let p0 = bm0.commit_async();
                let ta0 = Instant::now();
                let _ = st.mlp_reqs[li][1]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
                let ane_dt = ta0.elapsed().as_secs_f64() * 1e3;
                let tw0 = Instant::now();
                p0.wait()?;
                if profile {
                    *t_ane_ms += ane_dt;
                    *t_gpu_wait_ms += tw0.elapsed().as_secs_f64() * 1e3;
                }
            }

            // Phase B: MOE(li, 1) + copy h[1] || ANE ATTN(li + 1, 0)
            {
                let mut bm1 = metal.begin_concurrent_batch(true)?;
                encode_routed_moe_join_inject(
                    ctx,
                    &st.pipes,
                    li,
                    &st.scratch1024,
                    &st.mlp_out[1],
                    &st.h_window[1],
                    ane_s,
                    &mut bm1,
                )?;
                if can_next {
                    bm1.barrier()?;
                    st.pipes.encode_copy_bytes(
                        &mut bm1,
                        st.h_window[1].view(),
                        st.attn_in[1].metal_view(),
                        unit_h_bytes,
                    )?;
                }
                let p1 = bm1.commit_async();
                let ta1 = Instant::now();
                if can_next {
                    let _ = st.attn_reqs[li + 1][0]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
                let ane_dt = ta1.elapsed().as_secs_f64() * 1e3;
                let tw1 = Instant::now();
                p1.wait()?;
                if profile {
                    *t_ane_ms += ane_dt;
                    *t_gpu_wait_ms += tw1.elapsed().as_secs_f64() * 1e3;
                }
            }

            // Phase C: prime layer `li + 1`: CORE(li + 1, 0) || ATTN(li + 1, 1), then MLP(li + 1, 0)
            if can_next {
                let tc1 = Instant::now();
                {
                    let mut bc = metal.begin_concurrent_batch(true)?;
                    encode_mixer_core_unit(
                        ctx,
                        &st.pipes,
                        li + 1,
                        self.is_qsa[li + 1],
                        cache,
                        scratch,
                        &st.h_window[0],
                        if self.is_qsa[li + 1] {
                            &st.attn_out_qsa[0]
                        } else {
                            &st.attn_out_gdn[0]
                        },
                        &st.mlp_in[0],
                        ane_s,
                        &mut bc,
                    )?;
                    let p = bc.commit_async();
                    let ta2 = Instant::now();
                    let _ = st.attn_reqs[li + 1][1]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                    let ane_dt = ta2.elapsed().as_secs_f64() * 1e3;
                    p.wait()?;
                    if profile {
                        *t_ane_ms += ane_dt;
                    }
                }
                if profile {
                    *t_core_ms += tc1.elapsed().as_secs_f64() * 1e3;
                }
                let ta3 = Instant::now();
                let _ = st.mlp_reqs[li + 1][0]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
                if profile {
                    *t_ane_ms += ta3.elapsed().as_secs_f64() * 1e3;
                }
            }
        }

        Ok(())
    }
}
