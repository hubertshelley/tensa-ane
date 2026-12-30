//! Out-of-tree Plan B dual-lane Qwen4 [`ModelAdapter`] (`1 ANE High-Speed Lane + N GPU Regular
//! Lanes`) assembled strictly on `tensa-server`'s public plugin contracts (`clade:RFC-157`,
//! `clade:DES-566`).

mod chat;
pub mod scheduler;

use std::{
    any::Any,
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use axum::{Json, Router, response::Html, routing::get};
use serde_json::{Value, json};
use tensa_qwen4::{
    core::ReasoningEffort,
    engine::{DefaultBackend, ModelLoadOptions, PrefillAcceleratorFactory, Qwen4Model},
    tokenizer::{GuidanceFactory, Qwen4Tokenizer},
};
use tensa_qwen4_ane::{AnePrefillFactory, AnePrefillPolicy};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    chat_metrics::ChatCounters,
    host::{
        AdapterRegistration, CapabilityGroup, ChatBackendRegistration, HealthContributor,
        HostError, HostRegistrationContext, ModelAdapter, StudioPanelDescriptor,
    },
    kit::{Checkpoint, CountersMetricsSource},
};

use self::{
    chat::DualLaneChatBackend,
    scheduler::{DualLaneHandle, DualLaneMetrics, DualLaneScheduler},
};

/// Configuration for [`DualLaneQwen4`].
#[derive(Debug, Clone)]
pub struct DualLaneConfig {
    /// Canonical model ID advertised by `/v1/models` and `/v1/runtime/models`.
    pub model_id: String,
    /// Local Qwen4 checkpoint directory.
    pub model_dir: PathBuf,
    /// Optional explicit `tokenizer.json` path (defaults to `<model_dir>/tokenizer.json`).
    pub tokenizer_path: Option<PathBuf>,
    /// Optional explicit `chat_template.jinja` path.
    pub chat_template_path: Option<PathBuf>,
    /// Enable on-disk Layer-1 PLE (`TENSA_PLE_DISK=1`, saves ~12 GiB wired GPU memory).
    pub ple_disk: bool,
    /// ANE precision/enable policy (`auto` | `fp16` | `int8` | `off`).
    pub ane_policy: AnePrefillPolicy,
    /// Minimum aligned ANE prefix length (in tokens) routed to the ANE High-Speed Lane.
    pub ane_min_tokens: usize,
    /// Maximum concurrent HTTP requests admitted into the dual-lane scheduler.
    pub max_concurrency: usize,
    /// Maximum concurrent active sessions on the GPU Regular Lane.
    pub max_active_gpu_sessions: usize,
    /// Lightning MTP speculative draft depth (`0` disables MTP).
    pub mtp_draft_depth: usize,
    /// Default Qwen4 reasoning effort when omitted by callers.
    pub default_effort: ReasoningEffort,
}

/// Type-erased [`LoadedModel`] resident inside `tensa-runtime`'s [`ModelManager`].
#[derive(Debug)]
pub struct LoadedDualLaneEngine {
    scheduler: DualLaneScheduler,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedDualLaneEngine {
    /// Clones a submission handle to the running dual-lane scheduler.
    ///
    /// # Errors
    ///
    /// Returns an error if the scheduler is shutting down.
    pub fn handle(&self) -> Result<DualLaneHandle, String> {
        self.scheduler.handle()
    }
}

impl LoadedModel for LoadedDualLaneEngine {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        let mut meta = BTreeMap::new();
        meta.insert("scheduler".to_owned(), "dual-lane".to_owned());
        if let Ok(handle) = self.scheduler.handle() {
            let info = handle.info();
            meta.insert("accelerator".to_owned(), info.accelerator.clone());
            meta.insert("layers".to_owned(), info.num_layers.to_string());
            meta.insert(
                "ane_min_tokens".to_owned(),
                info.ane_min_tokens.to_string(),
            );
            if info.mtp_available {
                meta.insert("mtp".to_owned(), format!("k{}", info.mtp_draft_depth));
            }
            if info.ple_disk {
                meta.insert("ple".to_owned(), "disk".to_owned());
            }
        }
        meta
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct DualLaneEngineLoader {
    backend: Arc<DefaultBackend>,
    cfg: DualLaneConfig,
    factory: Option<Arc<AnePrefillFactory>>,
    metrics: Arc<DualLaneMetrics>,
}

impl ModelLoader for DualLaneEngineLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let opts = ModelLoadOptions {
            ple_disk: self.cfg.ple_disk,
            tokenizer_path: self.cfg.tokenizer_path.clone(),
            ..ModelLoadOptions::default()
        };

        let accel: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>> = self
            .factory
            .as_ref()
            .map(|f| Arc::clone(f) as Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>);

        let model = Arc::new(
            Qwen4Model::<DefaultBackend>::from_dir_on_with_accelerator(
                Arc::clone(&self.backend),
                &self.cfg.model_dir,
                &opts,
                accel,
            )
            .map_err(|err| RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: err.to_string(),
            })?,
        );

        let scheduler = DualLaneScheduler::spawn(
            model,
            Arc::clone(&self.metrics),
            self.cfg.ane_min_tokens,
            self.cfg.max_active_gpu_sessions,
            self.cfg.mtp_draft_depth,
        )
        .map_err(|err| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason: err.to_string(),
        })?;

        Ok(Box::new(LoadedDualLaneEngine {
            scheduler,
            memory_bytes: desc.estimated_bytes,
            capabilities: vec![ModelCapability::Chat],
        }))
    }
}

#[derive(Debug)]
struct DualLaneHealthContributor {
    model_id: String,
    manager: ModelManager,
    metrics: Arc<DualLaneMetrics>,
}

impl HealthContributor for DualLaneHealthContributor {
    fn enrich_health(&self, body: &mut serde_json::Map<String, Value>) {
        let loaded = self.manager.try_acquire_if_ready(&self.model_id).is_some();
        let snap = self.metrics.snapshot();
        body.insert("loaded".into(), Value::Bool(loaded));
        body.insert("scheduler".into(), json!("dual-lane"));
        body.insert("dual_lane".into(), json!(snap));
    }
}

/// First-class [`ModelAdapter`] mounting the Plan B Dual-Lane Qwen4 engine, OpenAI/Anthropic
/// chat endpoints, live `/studio/ext/ane/metrics` JSON API, and embedded Tensa Studio dashboard.
#[derive(Debug, Clone)]
pub struct DualLaneQwen4 {
    source: Checkpoint,
    cfg: DualLaneConfig,
}

impl DualLaneQwen4 {
    /// Creates a new dual-lane Qwen4 adapter from `cfg`.
    #[must_use]
    pub fn new(cfg: DualLaneConfig) -> Self {
        let source = Checkpoint::new(cfg.model_id.clone(), cfg.model_dir.clone());
        Self { source, cfg }
    }

    fn resolved_tokenizer_path(&self) -> PathBuf {
        self.cfg
            .tokenizer_path
            .clone()
            .unwrap_or_else(|| self.cfg.model_dir.join("tokenizer.json"))
    }

    fn resolved_chat_template_path(&self) -> Option<PathBuf> {
        self.cfg.chat_template_path.clone().or_else(|| {
            let p = self.cfg.model_dir.join("chat_template.jinja");
            p.is_file().then_some(p)
        })
    }
}

impl ModelAdapter for DualLaneQwen4 {
    fn id(&self) -> Option<&str> {
        Some(&self.source.id)
    }

    fn family(&self) -> Option<&str> {
        Some("qwen4")
    }

    fn aliases(&self) -> &[String] {
        &self.source.aliases
    }

    fn path(&self) -> Option<&Path> {
        Some(&self.source.dir)
    }

    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(CapabilityGroup::QWEN4).ok()
    }

    fn validate(&self) -> Result<(), HostError> {
        if !(1..=128).contains(&self.cfg.max_concurrency) {
            return Err(HostError::InvalidConfiguration(
                "max_concurrency must be within 1..=128".into(),
            ));
        }
        if !(1..=64).contains(&self.cfg.max_active_gpu_sessions) {
            return Err(HostError::InvalidConfiguration(
                "max_active_gpu_sessions must be within 1..=64".into(),
            ));
        }
        if self.cfg.ane_min_tokens < 1_024 {
            return Err(HostError::InvalidConfiguration(
                "ane_min_tokens must be >= 1024".into(),
            ));
        }
        self.source.validate_weights(&["config.json"])?;
        let tok_path = self.resolved_tokenizer_path();
        if !tok_path.is_file() {
            return Err(self
                .source
                .invalid(format!("missing tokenizer file {}", tok_path.display())));
        }
        Ok(())
    }

    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let tok_path = self.resolved_tokenizer_path();
        let tpl_path = self.resolved_chat_template_path();
        let tokenizer =
            Qwen4Tokenizer::from_files(&tok_path, tpl_path.as_deref()).map_err(|err| {
                self.source.invalid(format!(
                    "failed to load tokenizer {}: {err}",
                    tok_path.display()
                ))
            })?;
        let guidance = GuidanceFactory::from_tokenizer_file(&tok_path, None)
            .inspect_err(|err| {
                tracing::warn!(error = %err, "structured output guidance factory unavailable");
            })
            .ok();

        let factory = (self.cfg.ane_policy != AnePrefillPolicy::Off)
            .then(|| Arc::new(AnePrefillFactory::new(self.cfg.ane_policy)));
        let ane_telemetry = factory
            .as_ref()
            .map_or_else(|| Arc::new(tensa_qwen4_ane::AneLaneTelemetry::new()), |f| f.telemetry());
        let chat_counters = Arc::new(ChatCounters::default());
        let metrics = Arc::new(DualLaneMetrics::new(
            self.cfg.ane_policy,
            self.cfg.ane_min_tokens,
            ane_telemetry,
            Arc::clone(&chat_counters),
        ));

        let loader = DualLaneEngineLoader {
            backend: ctx.backend.device(),
            cfg: self.cfg.clone(),
            factory,
            metrics: Arc::clone(&metrics),
        };
        let estimated_bytes = if self.cfg.ple_disk {
            21u64 << 30
        } else {
            33u64 << 30
        };
        let mut reg = self.source.register(
            ctx,
            "qwen4",
            ModelCapability::Chat,
            estimated_bytes,
            loader,
        )?;
        reg.advertised_capabilities.push("ane-dual-lane".into());

        let backend = Arc::new(DualLaneChatBackend::new(
            self.source.id.clone(),
            ctx.models.clone(),
            tokenizer,
            guidance,
            Arc::clone(&metrics),
            self.cfg.max_concurrency,
            self.cfg.default_effort,
        ));
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend,
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "qwen4",
            chat_counters,
        )));
        reg.health_contributor = Some(Arc::new(DualLaneHealthContributor {
            model_id: self.source.id.clone(),
            manager: ctx.models.clone(),
            metrics: Arc::clone(&metrics),
        }));
        reg.root_router = Some(build_studio_ext_router(metrics));
        reg.studio_panels.push(
            StudioPanelDescriptor::new("ane", "ANE Dual-Lane", "cpu", "/studio/ext/ane")
                .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?
                .with_order(180),
        );

        Ok(reg)
    }
}

fn build_studio_ext_router(metrics: Arc<DualLaneMetrics>) -> Router {
    let metrics_json = Arc::clone(&metrics);
    Router::new()
        .route(
            "/studio/ext/ane/metrics",
            get(move || {
                let m = Arc::clone(&metrics_json);
                async move { Json(m.snapshot()) }
            }),
        )
        .route(
            "/studio/ext/ane",
            get(|| async { Html(STUDIO_PANEL_HTML) }),
        )
}

const STUDIO_PANEL_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>tensa-ane Dual-Lane Monitor</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; padding:24px; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:#0d1117; color:#e6edf3; }
  h1 { margin:0 0 6px; font-size:20px; font-weight:600; }
  .sub { color:#8b949e; font-size:13px; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }
  .card h2 { margin:0 0 12px; font-size:14px; color:#8b949e; text-transform:uppercase; letter-spacing:.05em; display:flex; align-items:center; justify-content:space-between; }
  .badge { font-size:11px; padding:2px 8px; border-radius:999px; font-weight:600; }
  .idle { background:#1f2937; color:#9ca3af; }
  .busy { background:#064e3b; color:#34d399; }
  .row { display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid #21262d; font-size:13px; }
  .row:last-child { border-bottom:none; }
  .k { color:#8b949e; }
  .v { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:#f0f6fc; }
</style>
</head>
<body>
  <h1>tensa-ane Dual-Lane Scheduler</h1>
  <div class="sub">1 ANE High-Speed Prefill Lane &parallel; N GPU Regular Decode / Short-Prompt Lanes</div>
  <div class="grid">
    <div class="card">
      <h2>ANE High-Speed Lane <span id="ane-badge" class="badge idle">IDLE</span></h2>
      <div class="row"><span class="k">Accelerator</span><span class="v" id="accelerator">-</span></div>
      <div class="row"><span class="k">Policy / Threshold</span><span class="v" id="policy">-</span></div>
      <div class="row"><span class="k">FIFO Queue Depth</span><span class="v" id="ane-q">0</span></div>
      <div class="row"><span class="k">ANE-Routed Requests</span><span class="v" id="ane-req">0</span></div>
      <div class="row"><span class="k">Avg ANE Prefill</span><span class="v" id="ane-tps">0 tok/s</span></div>
      <div class="row"><span class="k">ANE Windows / Chunks</span><span class="v" id="ane-win">0 / 0</span></div>
      <div class="row"><span class="k">try_lock GPU Fallbacks</span><span class="v" id="ane-fb">0</span></div>
    </div>
    <div class="card">
      <h2>GPU Regular Lane <span id="gpu-badge" class="badge idle">IDLE</span></h2>
      <div class="row"><span class="k">Active Sessions</span><span class="v" id="gpu-act">0</span></div>
      <div class="row"><span class="k">Queued Jobs</span><span class="v" id="gpu-q">0</span></div>
      <div class="row"><span class="k">Peak Batch Size</span><span class="v" id="gpu-peak">0</span></div>
      <div class="row"><span class="k">GPU-Direct Requests</span><span class="v" id="gpu-req">0</span></div>
      <div class="row"><span class="k">Total Requests</span><span class="v" id="req-tot">0</span></div>
      <div class="row"><span class="k">Generated Tokens</span><span class="v" id="gen-tot">0</span></div>
      <div class="row"><span class="k">Avg Decode Rate</span><span class="v" id="dec-tps">0 tok/s</span></div>
    </div>
  </div>
<script>
async function refresh() {
  try {
    const r = await fetch('/studio/ext/ane/metrics', { cache: 'no-store' });
    if (!r.ok) return;
    const d = await r.json();
    const aneBadge = document.getElementById('ane-badge');
    aneBadge.textContent = d.aneLaneBusy ? 'ACTIVE' : 'IDLE';
    aneBadge.className = 'badge ' + (d.aneLaneBusy ? 'busy' : 'idle');
    const gpuBadge = document.getElementById('gpu-badge');
    gpuBadge.textContent = d.gpuActiveSessions > 0 ? ('ACTIVE (' + d.gpuActiveSessions + ')') : 'IDLE';
    gpuBadge.className = 'badge ' + (d.gpuActiveSessions > 0 ? 'busy' : 'idle');
    document.getElementById('accelerator').textContent = d.accelerator;
    document.getElementById('policy').textContent = d.policy + ' / >= ' + d.aneMinTokens + ' tok';
    document.getElementById('ane-q').textContent = d.aneQueueDepth;
    document.getElementById('ane-req').textContent = d.aneRoutedRequests;
    document.getElementById('ane-tps').textContent = d.aneAvgPrefillTokPerSec.toFixed(1) + ' tok/s';
    document.getElementById('ane-win').textContent = d.aneHardware.ane_windows_completed + ' / ' + d.aneHardware.ane_chunks_completed;
    document.getElementById('ane-fb').textContent = d.aneHardware.gpu_fallback_declines;
    document.getElementById('gpu-act').textContent = d.gpuActiveSessions;
    document.getElementById('gpu-q').textContent = d.gpuQueueDepth;
    document.getElementById('gpu-peak').textContent = d.peakGpuBatch;
    document.getElementById('gpu-req').textContent = d.gpuDirectRequests;
    document.getElementById('req-tot').textContent = d.requestsTotal + ' (' + d.inFlightRequests + ' in-flight)';
    document.getElementById('gen-tot').textContent = d.generatedTokensTotal;
    document.getElementById('dec-tps').textContent = d.decodeTokensPerSecond.toFixed(1) + ' tok/s';
  } catch (_) {}
}
refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"#;
