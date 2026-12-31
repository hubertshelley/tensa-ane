//! Real hardware dual-lane concurrency benchmark (Plan B: 1 ANE High-Speed Lane + N GPU Regular
//! Lanes sharing one `Arc<Qwen4Model<DefaultBackend>>`).
//!
//! Empirically measures throughput, latency (TTFT / P50 / P99 ITL), and bit-exact token parity
//! across three real-world concurrency workloads:
//! 1. ANE 4K Prefill || Concurrent GPU Decode (64 tokens, MTP K=3)
//! 2. ANE 4K Prefill || Concurrent GPU Short Prompt (512 tok) + Decode (32 tokens)
//! 3. ANE 4K Prefill || Concurrent GPU 4K Prefill Fallback (contending on 400 GB/s memory bus)

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::AtomicBool,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use tensa_core::format_gib;
use tensa_qwen4::{
    core::SamplingParams,
    engine::{
        DefaultBackend, GrammarDriver, ModelCache, ModelLoadOptions, PrefillAcceleratorFactory,
        Qwen4Model, StreamStepOutcome,
    },
};
use tensa_qwen4_ane::{AneLaneTelemetry, AnePrefillFactory, AnePrefillPolicy};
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

/// Configuration for `tensa-ane bench-concurrent`.
#[derive(Debug, Clone)]
pub struct DualBenchArgs {
    pub model_dir: PathBuf,
    pub policy: AnePrefillPolicy,
    pub ane_prefill_len: usize,
    pub decode_tokens: usize,
    pub short_prefill_len: usize,
}

fn synthetic_tokens(seed_offset: u32, len: usize) -> Vec<u32> {
    (0..len)
        .map(|k| {
            200u32
                + (((k as u32).wrapping_add(seed_offset))
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223)
                    % 48_000)
        })
        .collect()
}

fn percentile_ms(sorted_ms: &[f64], p: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ms.len() - 1) as f64) * p).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)]
}

#[derive(Debug)]
struct DecodeOutcome {
    tokens: Vec<u32>,
    ttft_ms: f64,
    total_ms: f64,
    decode_tps: f64,
    p50_itl_ms: f64,
    p99_itl_ms: f64,
    max_itl_ms: f64,
}

/// Runs a `StreamSession` strictly on the GPU Regular Lane (`budget = 1`, holding
/// `ple_staging_gate` per step only when `model.has_disk_ple()` is active).
fn run_gpu_lane_session(
    model: &Qwen4Model<DefaultBackend>,
    telemetry: &AneLaneTelemetry,
    prompt: &[u32],
    max_tokens: usize,
    eos_ids: &[u32],
    existing_cache: Option<ModelCache<DefaultBackend>>,
    cached_prefix_tokens: usize,
) -> Result<DecodeOutcome> {
    let mut cache = match existing_cache {
        Some(c) => c,
        None => model.new_cache((prompt.len() + max_tokens + 64) as u32)?,
    };
    let mut params = SamplingParams::default();
    params.temperature = 0.0;
    params.max_tokens = max_tokens;
    let cancel = AtomicBool::new(false);
    let use_gate = model.has_disk_ple();
    let gate = telemetry.ple_staging_gate();

    let t_start = Instant::now();
    let mut sess = model.start_stream_session(
        prompt,
        cached_prefix_tokens,
        &mut cache,
        &params,
        eos_ids,
        true,
        3,
        false,
        &[],
    )?;
    // Explicitly stay on GPU regular lane so this thread never attempts ANE re-entry while
    // holding `ple_staging_gate`.
    sess.set_prefill_window_budget(1);

    let mut tokens = Vec::with_capacity(max_tokens);
    let mut token_times = Vec::with_capacity(max_tokens);
    let mut no_g: Option<&mut NoGrammar> = None;

    loop {
        let step_res = {
            let _guard = use_gate.then(|| {
                gate.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            });
            sess.step(
                model,
                &mut cache,
                &cancel,
                1,
                no_g.as_deref_mut(),
                |_, _| {},
                |tok| {
                    tokens.push(tok);
                    token_times.push(t_start.elapsed().as_secs_f64() * 1e3);
                    true
                },
            )
        }?;
        match step_res {
            StreamStepOutcome::Continue => {}
            StreamStepOutcome::Finished(_) => break,
        }
    }

    let total_ms = t_start.elapsed().as_secs_f64() * 1e3;
    let ttft_ms = token_times.first().copied().unwrap_or(total_ms);
    let mut itls: Vec<f64> = token_times
        .windows(2)
        .map(|w| (w[1] - w[0]).max(0.0))
        .collect();
    itls.sort_by(f64::total_cmp);
    let decode_secs = if token_times.len() >= 2 {
        (token_times[token_times.len() - 1] - token_times[0]) / 1000.0
    } else {
        0.0
    };
    let decode_tps = if decode_secs > 0.0 {
        ((token_times.len() - 1) as f64) / decode_secs
    } else {
        0.0
    };

    Ok(DecodeOutcome {
        tokens,
        ttft_ms,
        total_ms,
        decode_tps,
        p50_itl_ms: percentile_ms(&itls, 0.50),
        p99_itl_ms: percentile_ms(&itls, 0.99),
        max_itl_ms: itls.last().copied().unwrap_or(0.0),
    })
}

fn wait_until_ane_busy(telemetry: &AneLaneTelemetry, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if telemetry.is_ane_busy() {
            return true;
        }
        thread::sleep(Duration::from_millis(2));
    }
    false
}

fn token_match_count(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x == y).count()
}

pub fn run_dual_bench(args: &DualBenchArgs) -> Result<()> {
    let t_load = Instant::now();
    let opts = ModelLoadOptions::default();
    let ctx = Arc::new(DefaultBackend::open().context("failed to open Metal backend")?);
    let factory = Arc::new(AnePrefillFactory::new(args.policy));
    let telemetry = factory.telemetry();
    let accel: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>> =
        if args.policy == AnePrefillPolicy::Off {
            None
        } else {
            Some(factory)
        };
    let model = Arc::new(Qwen4Model::<DefaultBackend>::from_dir_on_with_accelerator(
        ctx,
        &args.model_dir,
        &opts,
        accel,
    )?);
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
    let eos_ids = model.config().all_eos_token_ids();
    println!(
        "=== Plan B Dual-Lane Hardware Benchmark (active={active}, solo_budget={solo_budget}, \
         device={}, load={load_s:.2}s, ple_disk={}, has_mtp={}, {mem_summary}) ===",
        model.ctx().device_name(),
        model.has_disk_ple(),
        model.has_mtp()
    );

    let ane_prompt = synthetic_tokens(0, args.ane_prefill_len);
    let decode_seed_prompt = synthetic_tokens(100_000, 256);
    let short_prompt = synthetic_tokens(200_000, args.short_prefill_len);
    let second_long_prompt = synthetic_tokens(300_000, args.ane_prefill_len);
    let cancel = AtomicBool::new(false);

    // -----------------------------------------------------------------------
    // 0. Warmup + Solo Baselines (reference latency, throughput, exact tokens)
    // -----------------------------------------------------------------------
    println!("\n[0] Solo Baselines (warm cache & exact parity ground truth)");
    // Warm run 1 (fills Disk PLE OS page cache)
    {
        let mut c = model.new_cache((args.ane_prefill_len + 64) as u32)?;
        ensure!(model.prefill_only(&ane_prompt, &mut c, &cancel)?);
    }
    let (solo_ane_s, solo_ane_tps) = {
        let mut c = model.new_cache((args.ane_prefill_len + 64) as u32)?;
        let before = model.prefill_accelerated_chunks();
        let t0 = Instant::now();
        ensure!(model.prefill_only(&ane_prompt, &mut c, &cancel)?);
        let dt = t0.elapsed().as_secs_f64();
        let used = model.prefill_accelerated_chunks() - before;
        let tps = (args.ane_prefill_len as f64) / dt;
        println!(
            "  Solo ANE {} tok prefill: {dt:.3}s ({tps:.1} tok/s, accel_chunks={used})",
            args.ane_prefill_len
        );
        (dt, tps)
    };

    // Pre-prefill a 256-token cache for pure decode baseline (warm Disk PLE first)
    let make_decode_ready_cache = || -> Result<ModelCache<DefaultBackend>> {
        let mut c = model.new_cache((256 + args.decode_tokens + 64) as u32)?;
        ensure!(model.prefill_only(&decode_seed_prompt[..255], &mut c, &cancel)?);
        Ok(c)
    };
    let solo_decode = {
        let _warm = run_gpu_lane_session(
            &model,
            &telemetry,
            &decode_seed_prompt[255..256],
            args.decode_tokens,
            &eos_ids,
            Some(make_decode_ready_cache()?),
            255,
        )?;
        let res = run_gpu_lane_session(
            &model,
            &telemetry,
            &decode_seed_prompt[255..256],
            args.decode_tokens,
            &eos_ids,
            Some(make_decode_ready_cache()?),
            255,
        )?;
        println!(
            "  Solo GPU Decode ({} tok): {:.1} tok/s | ttft={:.1}ms p50_itl={:.1}ms \
             p99_itl={:.1}ms max_itl={:.1}ms",
            res.tokens.len(),
            res.decode_tps,
            res.ttft_ms,
            res.p50_itl_ms,
            res.p99_itl_ms,
            res.max_itl_ms
        );
        res
    };

    let solo_short = {
        let _warm = run_gpu_lane_session(&model, &telemetry, &short_prompt, 32, &eos_ids, None, 0)?;
        let res = run_gpu_lane_session(&model, &telemetry, &short_prompt, 32, &eos_ids, None, 0)?;
        println!(
            "  Solo GPU Short ({} tok + {} dec): ttft={:.1}ms total={:.1}ms decode={:.1} tok/s \
             p50_itl={:.1}ms p99_itl={:.1}ms",
            args.short_prefill_len,
            res.tokens.len(),
            res.ttft_ms,
            res.total_ms,
            res.decode_tps,
            res.p50_itl_ms,
            res.p99_itl_ms
        );
        res
    };

    // -----------------------------------------------------------------------
    // 1. Workload 1: ANE 4K Prefill Lane || Concurrent GPU Decode Lane
    // -----------------------------------------------------------------------
    println!(
        "\n[1] Workload 1: ANE {} tok Prefill Lane || Concurrent GPU Decode Lane ({} tok)",
        args.ane_prefill_len, args.decode_tokens
    );
    {
        let decode_cache = make_decode_ready_cache()?;
        let m1 = Arc::clone(&model);
        let m2 = Arc::clone(&model);
        let tel2 = Arc::clone(&telemetry);
        let p1 = ane_prompt.clone();
        let dec_last = decode_seed_prompt[255..256].to_vec();
        let eos2 = eos_ids.clone();
        let dec_n = args.decode_tokens;

        let wall_t0 = Instant::now();
        let h_ane = thread::spawn(move || -> Result<(f64, usize)> {
            let mut c = m1.new_cache((p1.len() + 64) as u32)?;
            let cancel = AtomicBool::new(false);
            let before = m1.prefill_accelerated_chunks();
            let t0 = Instant::now();
            ensure!(m1.prefill_only(&p1, &mut c, &cancel)?);
            Ok((
                t0.elapsed().as_secs_f64(),
                m1.prefill_accelerated_chunks() - before,
            ))
        });

        let h_gpu = thread::spawn(move || -> Result<(bool, DecodeOutcome)> {
            let saw_busy = wait_until_ane_busy(&tel2, Duration::from_secs(5));
            // Let ANE run ~120ms past Layer-0/1 into steady 3-slot execution before launching GPU.
            thread::sleep(Duration::from_millis(120));
            let out =
                run_gpu_lane_session(&m2, &tel2, &dec_last, dec_n, &eos2, Some(decode_cache), 255)?;
            Ok((saw_busy, out))
        });

        let (ane_dt, ane_chunks) = h_ane
            .join()
            .map_err(|_| anyhow::anyhow!("ANE thread panicked"))??;
        let (saw_busy, gpu_out) = h_gpu
            .join()
            .map_err(|_| anyhow::anyhow!("GPU thread panicked"))??;
        let wall_dt = wall_t0.elapsed().as_secs_f64();
        let ane_tps = (args.ane_prefill_len as f64) / ane_dt;
        let matched = token_match_count(&solo_decode.tokens, &gpu_out.tokens);
        println!(
            "  ANE Lane: {ane_dt:.3}s ({ane_tps:.1} tok/s, {:.1}% of solo, accel_chunks={ane_chunks})",
            (ane_tps / solo_ane_tps) * 100.0
        );
        println!(
            "  GPU Decode Lane (saw_ane_busy={saw_busy}): {:.1} tok/s ({:.1}% of solo) | \
             ttft={:.1}ms p50_itl={:.1}ms p99_itl={:.1}ms max_itl={:.1}ms | parity={matched}/{}",
            gpu_out.decode_tps,
            (gpu_out.decode_tps / solo_decode.decode_tps.max(1e-6)) * 100.0,
            gpu_out.ttft_ms,
            gpu_out.p50_itl_ms,
            gpu_out.p99_itl_ms,
            gpu_out.max_itl_ms,
            solo_decode.tokens.len()
        );
        println!(
            "  Wall time: {wall_dt:.3}s (vs sequential {:.3}s -> saved {:.0}ms)",
            solo_ane_s + solo_decode.total_ms / 1000.0,
            ((solo_ane_s + solo_decode.total_ms / 1000.0) - wall_dt) * 1000.0
        );
    }

    // -----------------------------------------------------------------------
    // 2. Workload 2: ANE 4K Prefill Lane || Concurrent GPU Short Prompt + Decode
    // -----------------------------------------------------------------------
    println!(
        "\n[2] Workload 2: ANE {} tok Prefill Lane || Concurrent GPU Short Prompt ({} tok + 32 dec)",
        args.ane_prefill_len, args.short_prefill_len
    );
    {
        let m1 = Arc::clone(&model);
        let m2 = Arc::clone(&model);
        let tel2 = Arc::clone(&telemetry);
        let p1 = ane_prompt.clone();
        let p2 = short_prompt.clone();
        let eos2 = eos_ids.clone();

        let wall_t0 = Instant::now();
        let h_ane = thread::spawn(move || -> Result<(f64, usize)> {
            let mut c = m1.new_cache((p1.len() + 64) as u32)?;
            let cancel = AtomicBool::new(false);
            let before = m1.prefill_accelerated_chunks();
            let t0 = Instant::now();
            ensure!(m1.prefill_only(&p1, &mut c, &cancel)?);
            Ok((
                t0.elapsed().as_secs_f64(),
                m1.prefill_accelerated_chunks() - before,
            ))
        });

        let h_gpu = thread::spawn(move || -> Result<(bool, DecodeOutcome)> {
            let saw_busy = wait_until_ane_busy(&tel2, Duration::from_secs(5));
            thread::sleep(Duration::from_millis(120));
            let out = run_gpu_lane_session(&m2, &tel2, &p2, 32, &eos2, None, 0)?;
            Ok((saw_busy, out))
        });

        let (ane_dt, ane_chunks) = h_ane
            .join()
            .map_err(|_| anyhow::anyhow!("ANE thread panicked"))??;
        let (saw_busy, gpu_out) = h_gpu
            .join()
            .map_err(|_| anyhow::anyhow!("GPU thread panicked"))??;
        let wall_dt = wall_t0.elapsed().as_secs_f64();
        let ane_tps = (args.ane_prefill_len as f64) / ane_dt;
        let matched = token_match_count(&solo_short.tokens, &gpu_out.tokens);
        println!(
            "  ANE Lane: {ane_dt:.3}s ({ane_tps:.1} tok/s, {:.1}% of solo, accel_chunks={ane_chunks})",
            (ane_tps / solo_ane_tps) * 100.0
        );
        println!(
            "  GPU Short Lane (saw_ane_busy={saw_busy}): ttft={:.1}ms (solo {:.1}ms, vs waiting \
             ~{:.0}ms for ANE!) | decode={:.1} tok/s p50_itl={:.1}ms p99_itl={:.1}ms | \
             parity={matched}/{}",
            gpu_out.ttft_ms,
            solo_short.ttft_ms,
            solo_ane_s * 1000.0,
            gpu_out.decode_tps,
            gpu_out.p50_itl_ms,
            gpu_out.p99_itl_ms,
            solo_short.tokens.len()
        );
        println!(
            "  Wall time: {wall_dt:.3}s (vs sequential {:.3}s)",
            solo_ane_s + solo_short.total_ms / 1000.0
        );
    }

    // -----------------------------------------------------------------------
    // 3. Workload 3: ANE 4K Prefill Lane || Concurrent 2nd 4K Prefill (GPU Fallback)
    // -----------------------------------------------------------------------
    println!(
        "\n[3] Workload 3: ANE {} tok Prefill || Concurrent 2nd {} tok Prefill (try_lock -> GPU fallback)",
        args.ane_prefill_len, args.ane_prefill_len
    );
    {
        let m1 = Arc::clone(&model);
        let m2 = Arc::clone(&model);
        let tel2 = Arc::clone(&telemetry);
        let p1 = ane_prompt.clone();
        let p2 = second_long_prompt.clone();
        let eos2 = eos_ids.clone();
        let declines_before = telemetry.snapshot().gpu_fallback_declines;

        let wall_t0 = Instant::now();
        let h_ane = thread::spawn(move || -> Result<(f64, usize)> {
            let mut c = m1.new_cache((p1.len() + 64) as u32)?;
            let cancel = AtomicBool::new(false);
            let before = m1.prefill_accelerated_chunks();
            let t0 = Instant::now();
            ensure!(m1.prefill_only(&p1, &mut c, &cancel)?);
            Ok((
                t0.elapsed().as_secs_f64(),
                m1.prefill_accelerated_chunks() - before,
            ))
        });

        let h_gpu = thread::spawn(move || -> Result<(bool, f64)> {
            let saw_busy = wait_until_ane_busy(&tel2, Duration::from_secs(5));
            thread::sleep(Duration::from_millis(120));
            // Use `StreamSession` with `budget=4` to verify `try_lock()` declines when ANE is busy
            // and falls back seamlessly to GPU chunked prefill (taking `ple_staging_gate` only on
            // the GPU fallback steps after probing `is_ane_busy`).
            let mut cache = m2.new_cache((p2.len() + 64) as u32)?;
            let mut params = SamplingParams::default();
            params.temperature = 0.0;
            params.max_tokens = 1;
            let cancel = AtomicBool::new(false);
            let use_gate = m2.has_disk_ple();
            let gate = tel2.ple_staging_gate();
            let t0 = Instant::now();
            let mut sess = m2.start_stream_session(
                &p2,
                0,
                &mut cache,
                &params,
                &eos2,
                true,
                3,
                false,
                &[],
            )?;
            // First step probes ANE with `budget=4` (hits `try_lock -> WouldBlock`), then runs
            // remaining chunks on GPU regular lane (`budget=1`).
            sess.set_prefill_window_budget(4);
            let mut no_g: Option<&mut NoGrammar> = None;
            let mut step_idx = 0usize;
            loop {
                let res = if step_idx == 0 {
                    // ANE is busy (past Layer-1 PLE), so this call hits `try_lock() -> Ok(0)` and
                    // immediately executes chunk 0 on GPU without deadlocking.
                    sess.step(
                        &m2,
                        &mut cache,
                        &cancel,
                        1,
                        no_g.as_deref_mut(),
                        |_, _| {},
                        |_| true,
                    )?
                } else {
                    sess.set_prefill_window_budget(1);
                    let _guard = use_gate.then(|| {
                        gate.lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                    });
                    sess.step(
                        &m2,
                        &mut cache,
                        &cancel,
                        1,
                        no_g.as_deref_mut(),
                        |_, _| {},
                        |_| true,
                    )?
                };
                step_idx += 1;
                match res {
                    StreamStepOutcome::Continue => {}
                    StreamStepOutcome::Finished(_) => break,
                }
            }
            Ok((saw_busy, t0.elapsed().as_secs_f64()))
        });

        let (ane_dt, ane_chunks) = h_ane
            .join()
            .map_err(|_| anyhow::anyhow!("ANE thread panicked"))??;
        let (saw_busy, gpu_dt) = h_gpu
            .join()
            .map_err(|_| anyhow::anyhow!("GPU thread panicked"))??;
        let wall_dt = wall_t0.elapsed().as_secs_f64();
        let snap = telemetry.snapshot();
        let new_declines = snap.gpu_fallback_declines - declines_before;
        let combined_tps = ((args.ane_prefill_len * 2) as f64) / wall_dt;
        let seq_ane_wall = solo_ane_s * 2.0;
        let seq_ane_tps = ((args.ane_prefill_len * 2) as f64) / seq_ane_wall;
        println!(
            "  ANE Lane 1: {ane_dt:.3}s ({:.1} tok/s, accel_chunks={ane_chunks})",
            (args.ane_prefill_len as f64) / ane_dt
        );
        println!(
            "  GPU Fallback Lane 2 (saw_ane_busy={saw_busy}, try_lock_declines={new_declines}): \
             {gpu_dt:.3}s ({:.1} tok/s)",
            (args.ane_prefill_len as f64) / gpu_dt
        );
        println!(
            "  Combined Dual-Lane: wall={wall_dt:.3}s ({combined_tps:.1} tok/s) vs Sequential \
             ANE Queue: wall={seq_ane_wall:.3}s ({seq_ane_tps:.1} tok/s) -> {:+.1}%",
            ((combined_tps - seq_ane_tps) / seq_ane_tps) * 100.0
        );
    }

    let snap = telemetry.snapshot();
    println!(
        "\n=== Telemetry Summary: ane_windows={}, ane_chunks={}, gpu_fallback_declines={} ===",
        snap.ane_windows_completed, snap.ane_chunks_completed, snap.gpu_fallback_declines
    );
    Ok(())
}
