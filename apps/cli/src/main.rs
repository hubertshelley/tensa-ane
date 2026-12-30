//! Standalone `tensa-ane` host binary assembling `TensaHost`, the Plan B Dual-Lane Qwen4
//! scheduler (`1 ANE High-Speed Lane + N GPU Regular Lanes`), out-of-tree `AnePrefillFactory`
//! (`tensa-qwen4-ane`), and embedded `tensa-studio` without forking `tensa`.

mod bench;
mod dual_bench;
mod dual_lane;

use std::{net::SocketAddr, path::PathBuf, sync::Arc};

use anyhow::Result;
use axum::{Router, response::Html, routing::get};
use clap::{Parser, Subcommand, ValueEnum};
use tensa_qwen4::core::ReasoningEffort;
use tensa_qwen4_ane::{AnePrefillFactory, AnePrefillPolicy};
use tensa_server::host::{
    AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
    StudioPanelDescriptor, TensaHost,
};
use tensa_server_builtins::Qwen4;

use crate::dual_lane::{
    DualLaneConfig, DualLaneQwen4, scheduler::DEFAULT_ANE_MIN_TOKENS,
};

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
    about = "Standalone Apple Silicon Direct ANE+Metal Qwen4 server and benchmark built on tensa"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Launch an OpenAI + Anthropic + Tensa Studio server with Qwen4 ANE prefill offload.
    Serve {
        /// Path to local Qwen4-35B-A3B checkpoint directory.
        model_dir: PathBuf,
        /// Model ID advertised by `/v1/models`.
        #[arg(long, default_value = "qwen4")]
        model_id: String,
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
                     <p>Policy: <code>{policy}</code></p>\
                     <p>Re-launch with <code>--dual-lane=true</code> (default) for live dual-lane \
                     telemetry and concurrent ANE||GPU execution.</p>\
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

#[tokio::main]
async fn main() -> Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "tensa_ane_cli=info,tensa_qwen4_ane=info,tensa_qwen4::engine::accelerator=info,\
                 tensa_server=info"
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
            model_id,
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
        } => {
            let studio = tensa_studio::router(None).await;
            let host = if dual_lane {
                tracing::info!(
                    model_id = %model_id,
                    ane_policy = %ane_prefill,
                    ane_threshold,
                    max_concurrency,
                    max_gpu_sessions,
                    ple_disk,
                    "starting tensa-ane in Plan B dual-lane mode (1 ANE High-Speed Lane || N GPU Regular Lanes)"
                );
                let adapter = DualLaneQwen4::new(DualLaneConfig {
                    model_id: model_id.clone(),
                    model_dir,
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
                TensaHost::builder()
                    .register(adapter)
                    .optional_fallback(studio)
                    .build()
                    .await?
            } else {
                tracing::info!(
                    model_id = %model_id,
                    ane_policy = %ane_prefill,
                    "starting tensa-ane in single-actor builtin Qwen4 mode"
                );
                let mut qwen = Qwen4::new(model_id.clone(), model_dir)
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
                    qwen = qwen.prefill_accelerator(Arc::new(AnePrefillFactory::new(ane_prefill)));
                }
                TensaHost::builder()
                    .register(qwen)
                    .register(LegacyAneStudioPanelAdapter {
                        policy: ane_prefill,
                    })
                    .optional_fallback(studio)
                    .build()
                    .await?
            };

            let result = tensa_server::serve_with_shutdown(
                host.router(),
                bind,
                None,
                host.capabilities().to_vec(),
                model_id,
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
    }
}
