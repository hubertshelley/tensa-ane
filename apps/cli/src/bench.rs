//! End-to-end 40-layer Qwen4-35B-A3B Direct `IOSurface` zero-copy ANE+Metal prefill,
//! cooperative `StreamSession` budget (`4` vs `8`), and parity benchmark.

use std::{
    fs,
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use half::bf16;
use tensa_core::format_gib;
use tensa_qwen4::{
    core::SamplingParams,
    engine::{
        DefaultBackend, GrammarDriver, ModelLoadOptions, PrefillAcceleratorFactory, Qwen4Model,
        SamplingConfig, StreamStepOutcome,
    },
};
use tensa_qwen4_ane::{AnePrefillFactory, AnePrefillPolicy};
use tensa_qwen4_backend::Backend as _;

struct NoGrammar;
impl GrammarDriver for NoGrammar {
    fn next_mask(&mut self) -> std::result::Result<tensa_qwen4::engine::MaskAction, String> {
        Ok(tensa_qwen4::engine::MaskAction::Unconstrained)
    }
    fn commit_token(&mut self, _tok: u32) -> std::result::Result<(), String> {
        Ok(())
    }
}

fn rel_l2_bf16(ref_bytes: &[u8], test_bytes: &[u8]) -> Result<(f64, f64, f64)> {
    ensure!(
        ref_bytes.len() == test_bytes.len() && ref_bytes.len().is_multiple_of(2),
        "BF16 length mismatch: {} vs {}",
        ref_bytes.len(),
        test_bytes.len()
    );
    let (mut err2, mut ref2, mut max_abs, mut dot, mut nt) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&rb, &tb) in ref_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .zip(test_bytes.as_chunks::<2>().0)
    {
        let r = bf16::from_le_bytes(rb).to_f64();
        let t = bf16::from_le_bytes(tb).to_f64();
        let d = (t - r).abs();
        err2 += d * d;
        ref2 += r * r;
        dot += r * t;
        nt += t * t;
        if d > max_abs {
            max_abs = d;
        }
    }
    let rel = (err2 / ref2.max(1e-30)).sqrt();
    let cos = dot / (ref2 * nt).sqrt().max(1e-30);
    Ok((rel, max_abs, cos))
}

/// Configuration for `tensa-ane bench`.
#[derive(Debug, Clone)]
pub struct BenchArgs {
    pub model_dir: PathBuf,
    pub policy: AnePrefillPolicy,
    pub lengths: Vec<usize>,
    pub runs: usize,
    pub session_budgets: Vec<usize>,
    pub dump_dir: Option<PathBuf>,
    pub compare_dir: Option<PathBuf>,
}

pub fn run_bench(args: &BenchArgs) -> Result<()> {
    if let Some(d) = &args.dump_dir {
        fs::create_dir_all(d)?;
    }

    let t_load = Instant::now();
    let opts = ModelLoadOptions::default();
    let ctx = Arc::new(DefaultBackend::open().context("failed to open GPU backend")?);
    let factory: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>> =
        if args.policy == AnePrefillPolicy::Off {
            None
        } else {
            Some(Arc::new(AnePrefillFactory::new(args.policy)))
        };
    let model = Qwen4Model::<DefaultBackend>::from_dir_on_with_accelerator(
        ctx,
        &args.model_dir,
        &opts,
        factory,
    )?;
    let load_s = t_load.elapsed().as_secs_f64();
    let active = model.prefill_accelerator_name().unwrap_or("native-gpu");
    let solo_budget = model.prefill_accelerator_solo_window_chunks();
    let mem_summary = model.ctx().memory_telemetry().map_or_else(
        || "telemetry=n/a".to_owned(),
        |t| {
            format!(
                "avail={}, wired={}, pressure={}",
                format_gib(t.available_bytes),
                format_gib(t.wired_bytes),
                t.pressure
            )
        },
    );
    println!(
        "=== 40-Layer Qwen4 Standalone tensa-ane Benchmark (policy={}, active={active}, \
         solo_budget={solo_budget}, device={}, load={load_s:.2}s, ple_disk={}, has_mtp={}, \
         {mem_summary}) ===",
        args.policy,
        model.ctx().device_name(),
        model.has_disk_ple(),
        model.has_mtp()
    );

    let max_len = args.lengths.iter().copied().max().unwrap_or(4096).max(8296);
    let all_ids: Vec<u32> = (0..=max_len)
        .map(|k| {
            200u32
                + ((k as u32)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223)
                    % 48_000)
        })
        .collect();
    let cancel = AtomicBool::new(false);
    let hc_d = (model.config().text_config.hc_count as usize)
        * (model.config().text_config.hidden_size as usize);

    for &len in &args.lengths {
        let prompt = &all_ids[..len];
        let next_seed_tok = all_ids[len];
        let mut best_tps = 0.0f64;
        let mut best_s = f64::MAX;
        let mut final_h_bytes = vec![0u8; hc_d * 2];
        let mut gen_tokens: Vec<u32> = Vec::new();
        let mut accel_chunks_used = 0usize;

        for r in 0..args.runs {
            let mut cache = model.new_cache((len + 64) as u32)?;
            let before = model.prefill_accelerated_chunks();
            let t0 = Instant::now();
            ensure!(
                model.prefill_only(prompt, &mut cache, &cancel)?,
                "prefill cancelled"
            );
            let elapsed = t0.elapsed().as_secs_f64();
            let used = model.prefill_accelerated_chunks() - before;
            let tps = (len as f64) / elapsed;
            ensure!(
                cache.processed_tokens == len as u32,
                "processed_tokens mismatch: {} vs {len}",
                cache.processed_tokens
            );

            if let Some(lh) = cache.last_h.as_ref() {
                model
                    .ctx()
                    .read_device_bytes_at(lh, 0, &mut final_h_bytes)?;
                let non_fin = final_h_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .filter(|&&b| !bf16::from_le_bytes(b).is_finite())
                    .count();
                ensure!(non_fin == 0, "non-finite last_h ({non_fin} elements)");
            }
            let mut toks = Vec::new();
            let _ = model.generate_streaming_with_cache(
                &mut cache,
                &[next_seed_tok],
                8,
                &[],
                0,
                SamplingConfig::default(),
                None,
                |tok| {
                    toks.push(tok);
                    ControlFlow::Continue(())
                },
            )?;
            println!(
                "  [prefill_only len={len} run {}/{}] prefill={elapsed:.3}s ({tps:.1} tok/s) \
                 accel_chunks={used} | next8={toks:?}",
                r + 1,
                args.runs
            );
            if elapsed < best_s {
                best_s = elapsed;
                best_tps = tps;
                gen_tokens = toks;
                accel_chunks_used = used;
            }
        }

        if let Some(d) = &args.dump_dir {
            save_parity(d, len, &final_h_bytes, &gen_tokens)?;
        }
        if let Some(c) = &args.compare_dir {
            let (rel, max_abs, cos, matched, ref_len) =
                compare_parity(c, len, &final_h_bytes, &gen_tokens)?;
            println!(
                "  => SUMMARY len={len}: best={best_s:.3}s ({best_tps:.1} tok/s) \
                 accel_chunks={accel_chunks_used} | parity vs native: cos={cos:.6} \
                 rel_l2={rel:.5} max_abs={max_abs:.4} next8_match={matched}/{ref_len}"
            );
        } else {
            println!(
                "  => SUMMARY len={len}: best={best_s:.3}s ({best_tps:.1} tok/s) \
                 accel_chunks={accel_chunks_used}"
            );
        }
    }

    if !args.session_budgets.is_empty() {
        println!("\n=== Cooperative StreamSession::step Budget Sweep (simulating tensa serve) ===");
        let eos_ids = model.config().all_eos_token_ids();
        let mut params = SamplingParams::default();
        params.temperature = 0.0;
        params.max_tokens = 16;
        for &len in &args.lengths {
            let prompt = &all_ids[..len];
            for &budget in &args.session_budgets {
                let mut best_ttft = f64::MAX;
                let mut best_tps = 0.0f64;
                let mut best_chunks = 0usize;
                for r in 0..args.runs {
                    let mut cache = model.new_cache((len + 64) as u32)?;
                    let before = model.prefill_accelerated_chunks();
                    let mut sess = model.start_stream_session(
                        prompt,
                        0,
                        &mut cache,
                        &params,
                        &eos_ids,
                        true,
                        3,
                        false,
                        &[],
                    )?;
                    sess.set_prefill_window_budget(budget);
                    let mut no_g: Option<&mut NoGrammar> = None;
                    let s = loop {
                        match sess.step(
                            &model,
                            &mut cache,
                            &cancel,
                            4,
                            no_g.as_deref_mut(),
                            |_, _| {},
                            |_| true,
                        )? {
                            StreamStepOutcome::Continue => {}
                            StreamStepOutcome::Finished(s) => break s,
                        }
                    };
                    let used = model.prefill_accelerated_chunks() - before;
                    {
                        let tps = (len as f64) / s.ttft_secs.max(1e-6);
                        let dec_tps = if s.decode_secs > 0.0 && s.generated_tokens > 1 {
                            ((s.generated_tokens - 1) as f64) / s.decode_secs
                        } else {
                            0.0
                        };
                        println!(
                            "  [StreamSession len={len} budget={budget} run {}/{}] \
                             ttft={:.3}s ({tps:.1} tok/s) decode={dec_tps:.1} tok/s \
                             accel_chunks={used}",
                            r + 1,
                            args.runs,
                            s.ttft_secs
                        );
                        if s.ttft_secs < best_ttft {
                            best_ttft = s.ttft_secs;
                            best_tps = tps;
                            best_chunks = used;
                        }
                    }
                }
                println!(
                    "  => SESSION SUMMARY len={len} budget={budget}: best_ttft={best_ttft:.3}s \
                     ({best_tps:.1} tok/s) accel_chunks={best_chunks}"
                );
            }
        }
    }

    Ok(())
}

fn save_parity(dir: &Path, len: usize, final_h: &[u8], toks: &[u32]) -> Result<()> {
    fs::write(dir.join(format!("last_h_{len}.bin")), final_h)?;
    let tok_str = toks
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    fs::write(dir.join(format!("next8_{len}.txt")), tok_str)?;
    Ok(())
}

fn compare_parity(
    dir: &Path,
    len: usize,
    final_h: &[u8],
    toks: &[u32],
) -> Result<(f64, f64, f64, usize, usize)> {
    let ref_h = fs::read(dir.join(format!("last_h_{len}.bin")))?;
    let (rel, max_abs, cos) = rel_l2_bf16(&ref_h, final_h)?;
    let ref_toks = fs::read_to_string(dir.join(format!("next8_{len}.txt")))
        .unwrap_or_default()
        .trim()
        .split(',')
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u32>().ok())
        .collect::<Vec<_>>();
    let matched = ref_toks
        .iter()
        .zip(toks)
        .filter(|(a, b)| a == b)
        .count();
    Ok((rel, max_abs, cos, matched, ref_toks.len()))
}
