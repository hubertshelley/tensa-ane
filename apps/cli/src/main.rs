//! Standalone `tensa-ane` host binary assembling `TensaHost`, the Plan B Dual-Lane Qwen4
//! scheduler (`1 ANE High-Speed Lane + N GPU Regular Lanes`), out-of-tree `AnePrefillFactory`
//! (`tensa-qwen4-ane`), native `inclusionAI/LLaDA3.0-Live` full-duplex speech-to-speech serving,
//! and embedded `tensa-studio` without forking `tensa`.

mod bench;
mod dual_bench;
mod dual_lane;
mod llada3_cli;
mod llada3_ui;
mod llada3_ws;

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use anyhow::{Result, bail};
use axum::{Router, response::Html, routing::get};
use clap::{Parser, Subcommand, ValueEnum};
use tensa_qwen4::core::ReasoningEffort;
use tensa_qwen4_ane::{AnePrefillFactory, AnePrefillPolicy, PREFERRED_SOLO_WINDOW_CHUNKS};
use tensa_runtime::RuntimeConfig;
use tensa_server::{
    host::{
        AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
        StudioPanelDescriptor, TensaHost,
    },
    registry::{EndpointRecord, EndpointRegistryGuard, discover_endpoints_in},
};
use tensa_server_builtins::{Llada3Live, Qwen4};

use crate::{
    dual_lane::{DualLaneConfig, DualLaneQwen4, scheduler::DEFAULT_ANE_MIN_TOKENS},
    llada3_cli::{
        Llada3ModeArg, Llada3PrecisionArg, Llada3RunArgs, SyntheticScale, is_llada3_checkpoint_dir,
        run_llada3,
    },
    llada3_ui::{Llada3StudioPanelAdapter, root_redirect_fallback},
    llada3_ws::{DEFAULT_LLADA3_MAX_THINKER_SEQ, DEFAULT_LLADA3_ROLLOVER_SEQ},
};

const GIB: u64 = 1024 * 1024 * 1024;
const PROBE_TIMEOUT: Duration = Duration::from_millis(300);

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EffortArg {
    Off,
    Low,
    High,
    Xhigh,
}

impl From<EffortArg> for ReasoningEffort {
    fn from(value: EffortArg) -> Self {
        match value {
            EffortArg::Off => Self::Off,
            EffortArg::Low => Self::Low,
            EffortArg::High => Self::High,
            EffortArg::Xhigh => Self::Xhigh,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "tensa-ane",
    about = "Standalone Apple Silicon Direct ANE+Metal server and benchmark for Qwen4 and LLaDA3.0-Live built on tensa"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Launch an OpenAI + Anthropic + Full-Duplex LLaDA3.0-Live + Tensa Studio server.
    ///
    /// Pass either a Qwen4-35B-A3B directory (with ANE prefill offload), an
    /// `inclusionAI/LLaDA3.0-Live` directory (auto-detected via `thinker/config.json` +
    /// `talker/config.json`), or a Qwen4 directory together with `--llada3-dir` to co-host both.
    Serve {
        /// Path to local Qwen4-35B-A3B or `inclusionAI/LLaDA3.0-Live` checkpoint directory.
        model_dir: Option<PathBuf>,
        /// Optional path to local `inclusionAI/LLaDA3.0-Live` checkpoint directory (standalone or
        /// co-hosted alongside Qwen4).
        #[arg(long, env = "LLADA3_MODEL_DIR")]
        llada3_dir: Option<PathBuf>,
        /// Model ID advertised by `/v1/models` for Qwen4.
        #[arg(long, default_value = "qwen4")]
        model_id: String,
        /// Model ID advertised for `LLaDA3.0-Live`.
        #[arg(long, default_value = "llada3-live")]
        llada3_model_id: String,
        /// `LLaDA3.0-Live` weight precision (`mixed` | `q4` | `bf16`).
        #[arg(long, value_enum, default_value_t = Llada3PrecisionArg::Mixed, env = "LLADA3_PRECISION")]
        llada3_precision: Llada3PrecisionArg,
        /// `LLaDA3.0-Live` Thinker decoding mode (`ar` | `self-spec`).
        #[arg(long, value_enum, default_value_t = Llada3ModeArg::Ar, env = "LLADA3_DECODE_MODE")]
        llada3_mode: Llada3ModeArg,
        /// `LLaDA3.0-Live` per-session Thinker context capacity in tokens (`32768` ~= 11+ min).
        #[arg(long, default_value_t = DEFAULT_LLADA3_MAX_THINKER_SEQ, env = "LLADA3_MAX_SEQ")]
        llada3_max_seq: usize,
        /// `LLaDA3.0-Live` soft rolling-compaction watermark in tokens (`6500` keeps latency < 280 ms
        /// for infinite calls; pass `0` to disable soft rollover).
        #[arg(long, default_value_t = DEFAULT_LLADA3_ROLLOVER_SEQ, env = "LLADA3_ROLLOVER_SEQ")]
        llada3_rollover_seq: usize,
        /// Pause `LLaDA3.0-Live` Thinker progression during settled digital silence (`0.0`) after
        /// 8 clean chunks (0 token cost and 0% GPU while silent, 0 ms wake on speech).
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set, env = "LLADA3_IDLE_PAUSE")]
        llada3_idle_pause: bool,
        /// Optional path to a compiled Tensa Studio `dist/` directory.
        #[arg(long, env = "TENSA_STUDIO_DIR")]
        studio_dir: Option<PathBuf>,
        /// HTTP bind address.
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
        /// ANE prefill policy (`auto` | `fp16` | `int8` | `off`).
        #[arg(long, default_value = "auto", env = "TENSA_ANE_PREFILL")]
        ane_prefill: AnePrefillPolicy,
        /// Enable Plan B dual-lane scheduling (1 ANE High-Speed Lane || N GPU Regular Lanes).
        /// Pass `--dual-lane=false` to use upstream single-actor `tensa-server-builtins::Qwen4`.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        dual_lane: bool,
        /// Minimum aligned ANE prefix length (tokens) routed to the ANE High-Speed Lane.
        #[arg(long, default_value_t = DEFAULT_ANE_MIN_TOKENS)]
        ane_threshold: usize,
        /// Maximum concurrent in-flight HTTP inference requests.
        #[arg(long, default_value_t = 16)]
        max_concurrency: usize,
        /// Maximum concurrent active sessions on the GPU Regular Lane (continuous batching).
        #[arg(long, default_value_t = 8)]
        max_gpu_sessions: usize,
        /// Lightning MTP speculative draft depth (`0` disables MTP).
        #[arg(long, default_value_t = 3)]
        mtp_draft_depth: usize,
        /// Default Qwen4 reasoning effort (`off` | `low` | `high` | `xhigh`).
        #[arg(long, value_enum, default_value_t = EffortArg::High)]
        reasoning_effort: EffortArg,
        /// Enable on-disk PLE (`--ple-disk`, saves ~12 GiB wired memory).
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        ple_disk: bool,
        /// Optional YAML server configuration (used in `--dual-lane=false` builtin mode).
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional path to `tokenizer.json` (when not inside `model_dir`).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Optional path to `chat_template.jinja`.
        #[arg(long)]
        chat_template: Option<PathBuf>,
        /// Optional explicit GPU memory budget in GiB (defaults to `tensa-runtime`'s adaptive
        /// unified-memory guard budget).
        #[arg(long)]
        memory_budget_gib: Option<u64>,
        /// Idle TTL in seconds before automatically unloading the resident model.
        #[arg(long, default_value_t = 300)]
        keep_alive_s: u64,
        /// Optional Unix Domain Socket path for zero-port local `tensa` CLI discovery (defaults
        /// to `~/.tensa/daemon.sock` unless `--no-uds` or `--allow-multiple` is set).
        #[arg(long)]
        uds: Option<PathBuf>,
        /// Disable the default local Unix Domain Socket listener.
        #[arg(long)]
        no_uds: bool,
        /// Allow launching a second server alongside an already-running local `tensa` daemon.
        #[arg(long)]
        allow_multiple: bool,
    },
    /// Run 40-layer prefill throughput, cooperative StreamSession budget, and parity benchmarks.
    Bench {
        /// Path to local Qwen4-35B-A3B checkpoint directory.
        model_dir: PathBuf,
        /// ANE prefill policy (`auto` | `fp16` | `int8` | `off`).
        #[arg(long = "ane", default_value = "auto", env = "TENSA_ANE_PREFILL")]
        ane: AnePrefillPolicy,
        /// Comma-separated prompt token lengths (e.g. `4096,8192`).
        #[arg(long, value_delimiter = ',', default_values_t = vec![4096usize])]
        lengths: Vec<usize>,
        /// Number of iterations per length.
        #[arg(long, default_value_t = 2)]
        runs: usize,
        /// Optional comma-separated `StreamSession::set_prefill_window_budget` sweep (e.g. `4,8`).
        #[arg(long, value_delimiter = ',')]
        session_budgets: Vec<usize>,
        /// Dump reference `last_h` + `next8` outputs to this directory.
        #[arg(long)]
        dump_dir: Option<PathBuf>,
        /// Compare `last_h` + `next8` outputs against a previously dumped reference directory.
        #[arg(long)]
        compare_dir: Option<PathBuf>,
    },
    /// Benchmark Plan B dual-lane concurrency (1 ANE High-Speed Lane || N GPU Regular Lanes).
    BenchConcurrent {
        /// Path to local Qwen4-35B-A3B checkpoint directory.
        model_dir: PathBuf,
        /// ANE prefill policy (`auto` | `fp16` | `int8` | `off`).
        #[arg(long = "ane", default_value = "auto", env = "TENSA_ANE_PREFILL")]
        ane: AnePrefillPolicy,
        /// Prompt length for the ANE high-speed lane.
        #[arg(long, default_value_t = 4096)]
        ane_prefill_len: usize,
        /// Number of decode tokens for concurrent GPU decode lane.
        #[arg(long, default_value_t = 64)]
        decode_tokens: usize,
        /// Prompt length for concurrent GPU short-prompt lane.
        #[arg(long, default_value_t = 512)]
        short_prefill_len: usize,
    },
    /// Run or benchmark `inclusionAI/LLaDA3.0-Live` directly on Apple Silicon Metal.
    Llada3 {
        /// Path to local `inclusionAI/LLaDA3.0-Live` checkpoint directory (omit when `--synthetic` is set).
        model_dir: Option<PathBuf>,
        /// Run deterministic synthetic weights on Metal (`tiny` | `canonical`).
        #[arg(long, value_enum)]
        synthetic: Option<SyntheticScale>,
        /// Weight precision (`mixed` | `q4` | `bf16`).
        #[arg(long, value_enum, default_value_t = Llada3PrecisionArg::Mixed, env = "LLADA3_PRECISION")]
        precision: Llada3PrecisionArg,
        /// Thinker decoding mode (`ar` | `self-spec`).
        #[arg(long, value_enum, default_value_t = Llada3ModeArg::Ar, env = "LLADA3_DECODE_MODE")]
        mode: Llada3ModeArg,
        /// Optional input WAV file (16 / 24 / 48 kHz PCM16 or IEEE F32).
        #[arg(long)]
        input_wav: Option<PathBuf>,
        /// Optional output 24 kHz mono PCM16 WAV file path.
        #[arg(long)]
        output_wav: Option<PathBuf>,
        /// Number of 400 ms duplex chunks in synthetic / no-WAV mode.
        #[arg(long, default_value_t = 6)]
        chunks: usize,
        /// Trailing silence 400 ms chunks appended after `--input-wav`.
        #[arg(long, default_value_t = 12)]
        tail_chunks: usize,
        /// Speaker voice name from `talker/config.json`.
        #[arg(long, default_value = "llada_female")]
        speaker: String,
        /// Optional target language (`chinese` | `english`).
        #[arg(long)]
        language: Option<String>,
        /// Optional system prompt override.
        #[arg(long)]
        system_prompt: Option<String>,
    },
}

#[derive(Debug)]
struct LegacyAneStudioPanelAdapter {
    policy: AnePrefillPolicy,
}

impl ModelAdapter for LegacyAneStudioPanelAdapter {
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new("ane-accelerator").ok()
    }

    fn supports_multiple_checkpoints(&self) -> bool {
        false
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        _ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let policy = self.policy;
        let mut reg = AdapterRegistration::default();
        reg.advertised_capabilities.push("ane-accelerator".into());
        reg.root_router = Some(Router::new().route(
            "/studio/ext/ane",
            get(move || async move {
                Html(format!(
                    "<!doctype html><html><body style='font-family:ui-sans-serif,system-ui;\
                     padding:24px;background:#0f1117;color:#e6edf3'>\
                     <h2>tensa-ane Direct IOSurface Accelerator (Single-Actor Mode)</h2>\
                     <p>Policy: <code>{policy}</code> &middot; Solo Budget: \
                     <code>{PREFERRED_SOLO_WINDOW_CHUNKS} chunks (4,096 tok)</code></p>\
                     <p>Re-launch with <code>--dual-lane=true</code> (default) for live dual-lane \
                     telemetry, unified-memory guard dashboard, and concurrent ANE||GPU execution.</p>\
                     </body></html>"
                ))
            }),
        ));
        reg.studio_panels.push(
            StudioPanelDescriptor::new("ane", "ANE Prefill", "cpu", "/studio/ext/ane")
                .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?
                .with_order(180),
        );
        Ok(reg)
    }
}

async fn is_endpoint_reachable(record: &EndpointRecord) -> bool {
    #[cfg(unix)]
    if let Some(ref raw_uds) = record.uds_path {
        let p = Path::new(raw_uds);
        if p.exists()
            && tokio::time::timeout(PROBE_TIMEOUT, tokio::net::UnixStream::connect(p))
                .await
                .is_ok_and(|r| r.is_ok())
        {
            return true;
        }
    }
    let host_port = record
        .url
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .split('/')
        .next()
        .unwrap_or("");
    if host_port.is_empty() {
        return false;
    }
    tokio::time::timeout(PROBE_TIMEOUT, tokio::net::TcpStream::connect(host_port))
        .await
        .is_ok_and(|r| r.is_ok())
}

async fn ensure_no_duplicate_serve_in(endpoints_dir: &Path, allow_multiple: bool) -> Result<()> {
    let candidates = discover_endpoints_in(endpoints_dir, "tensa");
    if candidates.is_empty() {
        return Ok(());
    }
    let mut live: Vec<EndpointRecord> = Vec::new();
    for (path, record) in candidates {
        if is_endpoint_reachable(&record).await {
            live.push(record);
        } else {
            let _ = std::fs::remove_file(&path);
        }
    }
    if live.is_empty() || allow_multiple {
        return Ok(());
    }
    let summary = live
        .iter()
        .map(|r| format!("pid={} url={} model={}", r.pid, r.url, r.model))
        .collect::<Vec<_>>()
        .join("; ");
    bail!(
        "a local tensa server is already running ({summary}); refusing to launch a second \
         20+ GiB server (pass --allow-multiple to override)"
    );
}

fn resolve_serve_targets(
    model_dir: Option<PathBuf>,
    llada3_dir: Option<PathBuf>,
) -> Result<(Option<PathBuf>, Option<PathBuf>)> {
    let (qwen_dir, resolved_llada3) = match (model_dir, llada3_dir) {
        (Some(dir), None) if is_llada3_checkpoint_dir(&dir) => (None, Some(dir)),
        (Some(dir), Some(_)) if is_llada3_checkpoint_dir(&dir) => {
            bail!(
                "positional <model_dir> ({}) is already an LLaDA3.0-Live checkpoint; \
                 do not also pass --llada3-dir",
                dir.display()
            );
        }
        (qwen, llada3) => (qwen, llada3),
    };
    if qwen_dir.is_none() && resolved_llada3.is_none() {
        bail!(
            "missing model directory: pass a Qwen4 or LLaDA3.0-Live checkpoint as <model_dir>, \
             or pass --llada3-dir <PATH>"
        );
    }
    Ok((qwen_dir, resolved_llada3))
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "tensa_ane_cli=info,tensa_qwen4_ane=info,tensa_qwen4::engine::accelerator=info,\
                 tensa_llada3_live=info,tensa_server=info"
                    .into()
            }),
        )
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .try_init();

    let cli = Cli::parse();
    match cli.command {
        Command::Serve {
            model_dir,
            llada3_dir,
            model_id,
            llada3_model_id,
            llada3_precision,
            llada3_mode,
            llada3_max_seq,
            llada3_rollover_seq,
            llada3_idle_pause,
            studio_dir,
            bind,
            ane_prefill,
            dual_lane,
            ane_threshold,
            max_concurrency,
            max_gpu_sessions,
            mtp_draft_depth,
            reasoning_effort,
            ple_disk,
            config,
            tokenizer,
            chat_template,
            memory_budget_gib,
            keep_alive_s,
            uds,
            no_uds,
            allow_multiple,
        } => {
            let (qwen_dir, resolved_llada3_dir) = resolve_serve_targets(model_dir, llada3_dir)?;
            ensure_no_duplicate_serve_in(&EndpointRegistryGuard::default_dir(), allow_multiple)
                .await?;
            let uds_path = if no_uds {
                None
            } else if let Some(explicit) = uds {
                Some(explicit)
            } else if allow_multiple {
                None
            } else {
                Some(EndpointRegistryGuard::default_uds_path())
            };
            let runtime_cfg = RuntimeConfig {
                memory_budget_bytes: memory_budget_gib.map(|g| g.saturating_mul(GIB)),
                default_keep_alive: Duration::from_secs(keep_alive_s),
                ..RuntimeConfig::default()
            };
            let studio = if studio_dir.is_some() {
                tensa_studio::router(studio_dir.as_deref()).await
            } else {
                tensa_studio::embedded_router()
            };
            let has_qwen = qwen_dir.is_some();
            let has_llada3 = resolved_llada3_dir.is_some();

            let mut builder = TensaHost::builder().runtime(runtime_cfg);

            if let Some(qdir) = qwen_dir {
                if dual_lane {
                    tracing::info!(
                        model_id = %model_id,
                        ane_policy = %ane_prefill,
                        ane_threshold,
                        max_concurrency,
                        max_gpu_sessions,
                        ple_disk,
                        keep_alive_s,
                        uds = ?uds_path,
                        "mounting Qwen4 in Plan B dual-lane mode (1 ANE High-Speed Lane || N GPU Regular Lanes)"
                    );
                    let adapter = DualLaneQwen4::new(DualLaneConfig {
                        model_id: model_id.clone(),
                        model_dir: qdir,
                        tokenizer_path: tokenizer,
                        chat_template_path: chat_template,
                        ple_disk,
                        ane_policy: ane_prefill,
                        ane_min_tokens: ane_threshold,
                        max_concurrency,
                        max_active_gpu_sessions: max_gpu_sessions,
                        mtp_draft_depth,
                        default_effort: reasoning_effort.into(),
                    });
                    builder = builder.register(adapter);
                } else {
                    tracing::info!(
                        model_id = %model_id,
                        ane_policy = %ane_prefill,
                        keep_alive_s,
                        uds = ?uds_path,
                        "mounting Qwen4 in single-actor builtin mode"
                    );
                    let mut qwen = Qwen4::new(model_id.clone(), qdir)
                        .bind(bind)
                        .ple_disk(ple_disk)
                        .max_concurrency(max_concurrency);
                    if let Some(cfg) = config {
                        qwen = qwen.config(cfg);
                    }
                    if let Some(tok) = tokenizer {
                        qwen = qwen.tokenizer(tok);
                    }
                    if let Some(tpl) = chat_template {
                        qwen = qwen.chat_template(tpl);
                    }
                    if ane_prefill != AnePrefillPolicy::Off {
                        qwen =
                            qwen.prefill_accelerator(Arc::new(AnePrefillFactory::new(ane_prefill)));
                    }
                    builder = builder
                        .register(qwen)
                        .register(LegacyAneStudioPanelAdapter {
                            policy: ane_prefill,
                        });
                }
            }

            if let Some(ldir) = resolved_llada3_dir {
                let precision = llada3_precision.into();
                let decode_mode = llada3_mode.into();
                tracing::info!(
                    model_id = %llada3_model_id,
                    dir = %ldir.display(),
                    precision = ?precision,
                    decode_mode = ?decode_mode,
                    max_thinker_seq = llada3_max_seq,
                    rollover_seq = llada3_rollover_seq,
                    idle_pause = llada3_idle_pause,
                    "mounting LLaDA3.0-Live full-duplex speech-to-speech adapter (WS /v1/realtime/llada3, UI /studio/ext/llada3)"
                );
                let adapter = Llada3Live::new(llada3_model_id.clone(), ldir)
                    .precision(precision)
                    .decode_mode(decode_mode);
                builder = builder
                    .register(adapter)
                    .register(Llada3StudioPanelAdapter::new(
                        llada3_model_id.clone(),
                        precision,
                        decode_mode,
                        llada3_max_seq,
                        llada3_rollover_seq,
                        llada3_idle_pause,
                    ));
            }

            let fallback = studio.or_else(|| {
                if has_llada3 {
                    Some(root_redirect_fallback("/studio/ext/llada3"))
                } else {
                    Some(root_redirect_fallback("/studio/ext/ane"))
                }
            });
            let host = builder.optional_fallback(fallback).build().await?;

            let model_summary = match (has_qwen, has_llada3) {
                (true, true) => format!("{model_id}+{llada3_model_id}"),
                (false, true) => llada3_model_id,
                _ => model_id,
            };

            let result = tensa_server::serve_with_shutdown(
                host.router(),
                bind,
                uds_path,
                host.capabilities().to_vec(),
                model_summary,
                host.shutdown_signal(),
            )
            .await;
            host.shutdown().await?;
            result?;
            Ok(())
        }
        Command::Bench {
            model_dir,
            ane,
            lengths,
            runs,
            session_budgets,
            dump_dir,
            compare_dir,
        } => bench::run_bench(&bench::BenchArgs {
            model_dir,
            policy: ane,
            lengths,
            runs,
            session_budgets,
            dump_dir,
            compare_dir,
        }),
        Command::BenchConcurrent {
            model_dir,
            ane,
            ane_prefill_len,
            decode_tokens,
            short_prefill_len,
        } => dual_bench::run_dual_bench(&dual_bench::DualBenchArgs {
            model_dir,
            policy: ane,
            ane_prefill_len,
            decode_tokens,
            short_prefill_len,
        }),
        Command::Llada3 {
            model_dir,
            synthetic,
            precision,
            mode,
            input_wav,
            output_wav,
            chunks,
            tail_chunks,
            speaker,
            language,
            system_prompt,
        } => run_llada3(&Llada3RunArgs {
            model_dir,
            synthetic,
            precision,
            mode,
            input_wav,
            output_wav,
            chunks,
            tail_chunks,
            speaker,
            language,
            system_prompt,
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use tensa_server::registry::EndpointRecord;
    use tokio::net::TcpListener;
    use uuid::Uuid;

    use super::{ensure_no_duplicate_serve_in, resolve_serve_targets};

    #[test]
    fn test_resolve_serve_targets_auto_detects_llada3_and_cohost() -> anyhow::Result<()> {
        let qwen = make_temp_dir("qwen")?;
        let llada = make_temp_dir("llada")?;
        fs::create_dir_all(llada.0.join("thinker"))?;
        fs::create_dir_all(llada.0.join("talker"))?;
        fs::write(llada.0.join("thinker/config.json"), b"{}")?;
        fs::write(llada.0.join("talker/config.json"), b"{}")?;

        // Standalone LLaDA3.0-Live passed as positional arg is auto-detected.
        let (q, l) = resolve_serve_targets(Some(llada.0.clone()), None)?;
        assert!(q.is_none());
        assert_eq!(l.as_deref(), Some(llada.0.as_path()));

        // Co-hosted Qwen4 + LLaDA3.0-Live preserves both targets.
        let (q, l) = resolve_serve_targets(Some(qwen.0.clone()), Some(llada.0.clone()))?;
        assert_eq!(q.as_deref(), Some(qwen.0.as_path()));
        assert_eq!(l.as_deref(), Some(llada.0.as_path()));

        // Standalone Qwen4 remains unchanged.
        let (q, l) = resolve_serve_targets(Some(qwen.0.clone()), None)?;
        assert_eq!(q.as_deref(), Some(qwen.0.as_path()));
        assert!(l.is_none());

        // Missing both fails cleanly.
        assert!(resolve_serve_targets(None, None).is_err());

        // Duplicate LLaDA3 passed both positionally and via --llada3-dir fails cleanly.
        assert!(resolve_serve_targets(Some(llada.0.clone()), Some(llada.0.clone())).is_err());
        Ok(())
    }

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(label: &str) -> Result<TempDirGuard, std::io::Error> {
        let dir = std::env::temp_dir().join(format!("tensa-ane-{label}-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir)?;
        Ok(TempDirGuard(dir))
    }

    #[tokio::test]
    async fn test_duplicate_serve_guard_prunes_stale_and_blocks_live_listener() -> anyhow::Result<()>
    {
        let tmp = make_temp_dir("dup-guard")?;
        let stale_path = tmp.0.join("tensa-999991.json");
        let stale = EndpointRecord {
            schema_version: 1,
            service: "tensa".to_owned(),
            pid: 999_991,
            url: "http://127.0.0.1:1".to_owned(),
            model: "qwen4".to_owned(),
            variant: "native".to_owned(),
            capabilities: vec!["chat".to_owned()],
            managed_by: "external".to_owned(),
            started_at_unix_s: 1,
            uds_path: None,
        };
        fs::write(&stale_path, serde_json::to_vec(&stale)?)?;

        // Stale unreachable record is pruned automatically and does not block launch.
        ensure_no_duplicate_serve_in(&tmp.0, false).await?;
        assert!(!stale_path.exists());

        // Live TCP listener blocks duplicate launch unless `--allow-multiple` is set.
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let live_path = tmp.0.join("tensa-999992.json");
        let live = EndpointRecord {
            schema_version: 1,
            service: "tensa".to_owned(),
            pid: 999_992,
            url: format!("http://{addr}"),
            model: "qwen4".to_owned(),
            variant: "native".to_owned(),
            capabilities: vec!["chat".to_owned()],
            managed_by: "external".to_owned(),
            started_at_unix_s: 2,
            uds_path: None,
        };
        fs::write(&live_path, serde_json::to_vec(&live)?)?;

        assert!(ensure_no_duplicate_serve_in(&tmp.0, false).await.is_err());
        ensure_no_duplicate_serve_in(&tmp.0, true).await?;
        assert!(live_path.exists());
        Ok(())
    }
}
