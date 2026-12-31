//! Out-of-tree Plan B dual-lane Qwen4 [`ModelAdapter`] (`1 ANE High-Speed Lane + N GPU Regular
//! Lanes`) assembled strictly on `tensa-server`'s public plugin contracts (`clade:RFC-157`,
//! `clade:DES-566`).

mod chat;
pub mod scheduler;

use std::{
    any::Any,
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use axum::{Json, Router, response::Html, routing::get};
use serde::Serialize;
use serde_json::{Value, json};
use tensa_qwen4::{
    core::ReasoningEffort,
    engine::{DefaultBackend, ModelLoadOptions, PrefillAcceleratorFactory, Qwen4Model},
    tokenizer::{GuidanceFactory, Qwen4Tokenizer},
};
use tensa_qwen4_ane::{
    AnePrefillFactory, AnePrefillPolicy, estimated_ane_memory_bytes, estimated_policy_memory_bytes,
};
use tensa_qwen4_backend::Backend as _;
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError, RuntimeStatus,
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
    scheduler::{DualLaneHandle, DualLaneMetrics, DualLaneScheduler, DualLaneSnapshot},
};

/// Lock-free-once-initialized lazy holder for [`Qwen4Tokenizer`] mirroring upstream `tensa`
/// (`#270`) so `tensa-ane serve` boots instantly with zero idle tokenizer parsing cost.
#[derive(Clone)]
pub(super) struct LazyTokenizer {
    inner: Arc<LazyTokenizerInner>,
}

struct LazyTokenizerInner {
    tokenizer_path: PathBuf,
    chat_template_path: Option<PathBuf>,
    ready: OnceLock<Qwen4Tokenizer>,
    init_lock: Mutex<()>,
}

impl fmt::Debug for LazyTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyTokenizer")
            .field("loaded", &self.inner.ready.get().is_some())
            .field("tokenizer_path", &self.inner.tokenizer_path)
            .finish_non_exhaustive()
    }
}

impl LazyTokenizer {
    pub(super) fn from_files(tokenizer_path: PathBuf, chat_template_path: Option<PathBuf>) -> Self {
        Self {
            inner: Arc::new(LazyTokenizerInner {
                tokenizer_path,
                chat_template_path,
                ready: OnceLock::new(),
                init_lock: Mutex::new(()),
            }),
        }
    }

    pub(super) fn try_get(&self) -> Option<Qwen4Tokenizer> {
        self.inner.ready.get().cloned()
    }

    pub(super) fn get_or_init(&self) -> Result<Qwen4Tokenizer, String> {
        if let Some(tok) = self.inner.ready.get() {
            return Ok(tok.clone());
        }
        let _guard = self
            .inner
            .init_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tok) = self.inner.ready.get() {
            return Ok(tok.clone());
        }
        let tok = Qwen4Tokenizer::from_files(
            &self.inner.tokenizer_path,
            self.inner.chat_template_path.as_deref(),
        )
        .map_err(|err| {
            format!(
                "failed to load tokenizer {}: {err}",
                self.inner.tokenizer_path.display()
            )
        })?;
        let _ = self.inner.ready.set(tok.clone());
        Ok(tok)
    }

    pub(super) async fn get_or_init_async(&self) -> Result<Qwen4Tokenizer, String> {
        if let Some(tok) = self.try_get() {
            return Ok(tok);
        }
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.get_or_init())
            .await
            .map_err(|err| format!("tokenizer initialization task failed: {err}"))?
    }
}

/// Lock-free-once-initialized lazy holder for [`GuidanceFactory`] so building the 248k-token
/// `llguidance` `TokTrie` is deferred until the first structured-output request arrives (`#270`).
#[derive(Clone)]
pub(super) struct LazyGuidance {
    inner: Arc<LazyGuidanceInner>,
}

struct LazyGuidanceInner {
    tokenizer_path: PathBuf,
    ready: OnceLock<Option<GuidanceFactory>>,
}

impl fmt::Debug for LazyGuidance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyGuidance")
            .field("loaded", &self.inner.ready.get().is_some())
            .field("tokenizer_path", &self.inner.tokenizer_path)
            .finish()
    }
}

impl LazyGuidance {
    pub(super) fn from_tokenizer_path(tokenizer_path: PathBuf) -> Self {
        Self {
            inner: Arc::new(LazyGuidanceInner {
                tokenizer_path,
                ready: OnceLock::new(),
            }),
        }
    }

    pub(super) fn get_or_init(&self) -> Option<GuidanceFactory> {
        self.inner
            .ready
            .get_or_init(|| {
                GuidanceFactory::from_tokenizer_file(&self.inner.tokenizer_path, None)
                    .inspect_err(|err| {
                        tracing::warn!(
                            path = %self.inner.tokenizer_path.display(),
                            error = %err,
                            "structured output guidance factory unavailable"
                        );
                    })
                    .ok()
            })
            .clone()
    }

    pub(super) async fn get_or_init_async(&self) -> Option<GuidanceFactory> {
        if let Some(existing) = self.inner.ready.get() {
            return existing.clone();
        }
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.get_or_init())
            .await
            .ok()
            .flatten()
    }
}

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
            meta.insert(
                "solo_budget_chunks".to_owned(),
                info.solo_window_chunks.to_string(),
            );
            let ane_bytes = estimated_ane_memory_bytes(Some(info.accelerator.as_str()));
            if ane_bytes > 0 {
                meta.insert(
                    "ane_memory_mib".to_owned(),
                    (ane_bytes / (1024 * 1024)).to_string(),
                );
            }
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

        let alloc_before = self.backend.current_allocated_bytes();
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
        let alloc_after = self.backend.current_allocated_bytes();
        let gpu_delta = u64::try_from(alloc_after.saturating_sub(alloc_before)).unwrap_or(u64::MAX);
        let base_gpu_floor = if model.has_disk_ple() {
            20u64 << 30
        } else {
            32u64 << 30
        };
        let ane_bytes = estimated_ane_memory_bytes(model.prefill_accelerator_name());
        let actual_memory_bytes = gpu_delta.max(base_gpu_floor).saturating_add(ane_bytes);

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
            memory_bytes: actual_memory_bytes,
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
        let mem = MemoryTelemetrySnapshot::from_status(&self.manager.status());
        body.insert("loaded".into(), Value::Bool(loaded));
        body.insert("scheduler".into(), json!("dual-lane"));
        body.insert("dual_lane".into(), json!(snap));
        body.insert("memory".into(), json!(mem));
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
        let tokenizer = LazyTokenizer::from_files(tok_path.clone(), tpl_path);
        let guidance = LazyGuidance::from_tokenizer_path(tok_path);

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
        let base_bytes = if self.cfg.ple_disk {
            21u64 << 30
        } else {
            33u64 << 30
        };
        let estimated_bytes =
            base_bytes.saturating_add(estimated_policy_memory_bytes(self.cfg.ane_policy));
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
        reg.root_router = Some(build_studio_ext_router(metrics, ctx.models.clone()));
        reg.studio_panels.push(
            StudioPanelDescriptor::new("ane", "ANE Dual-Lane", "cpu", "/studio/ext/ane")
                .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?
                .with_order(180),
        );

        Ok(reg)
    }
}

/// Live OS and GPU unified-memory telemetry surfaced from `tensa-runtime 0.21` (`#265`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct MemoryTelemetrySnapshot {
    device_name: String,
    device_allocated_bytes: u64,
    tracked_model_bytes: u64,
    recommended_working_set_bytes: u64,
    effective_budget_bytes: Option<u64>,
    system_available_bytes: Option<u64>,
    system_wired_bytes: Option<u64>,
    memory_pressure: Option<String>,
}

impl MemoryTelemetrySnapshot {
    fn from_status(status: &RuntimeStatus) -> Self {
        Self {
            device_name: status.device_name.clone(),
            device_allocated_bytes: status.device_allocated_bytes,
            tracked_model_bytes: status.tracked_model_bytes,
            recommended_working_set_bytes: status.recommended_max_working_set_bytes,
            effective_budget_bytes: status.effective_budget_bytes,
            system_available_bytes: status.system_available_bytes,
            system_wired_bytes: status.system_wired_bytes,
            memory_pressure: status.memory_pressure.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct StudioAneMetricsResponse {
    #[serde(flatten)]
    dual_lane: DualLaneSnapshot,
    memory: MemoryTelemetrySnapshot,
}

fn build_studio_ext_router(metrics: Arc<DualLaneMetrics>, manager: ModelManager) -> Router {
    let metrics_json = Arc::clone(&metrics);
    Router::new()
        .route(
            "/studio/ext/ane/metrics",
            get(move || {
                let m = Arc::clone(&metrics_json);
                let mgr = manager.clone();
                async move {
                    let dual_lane = m.snapshot();
                    let memory = MemoryTelemetrySnapshot::from_status(&mgr.status());
                    Json(StudioAneMetricsResponse { dual_lane, memory })
                }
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
  .warn { background:#78350f; color:#fbbf24; }
  .crit { background:#7f1d1d; color:#f87171; }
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
      <div class="row"><span class="k">Solo Window Budget</span><span class="v" id="solo-budget">-</span></div>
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
    <div class="card">
      <h2>Unified Memory Guard <span id="mem-badge" class="badge idle">N/A</span></h2>
      <div class="row"><span class="k">Device</span><span class="v" id="mem-dev">-</span></div>
      <div class="row"><span class="k">Safe Available</span><span class="v" id="mem-avail">-</span></div>
      <div class="row"><span class="k">Global Wired</span><span class="v" id="mem-wired">-</span></div>
      <div class="row"><span class="k">GPU Allocated</span><span class="v" id="mem-gpu">-</span></div>
      <div class="row"><span class="k">Tracked Resident</span><span class="v" id="mem-tracked">-</span></div>
      <div class="row"><span class="k">Effective Budget</span><span class="v" id="mem-budget">-</span></div>
      <div class="row"><span class="k">Working Set</span><span class="v" id="mem-ws">-</span></div>
    </div>
  </div>
<script>
function fmtGiB(bytes) {
  if (bytes === null || bytes === undefined) return '-';
  return (bytes / (1024 * 1024 * 1024)).toFixed(2) + ' GiB';
}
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
    document.getElementById('solo-budget').textContent = d.soloWindowChunks > 0 ? (d.soloWindowChunks + ' chunks (' + (d.soloWindowChunks * 512) + ' tok)') : '-';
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
    if (d.memory) {
      const m = d.memory;
      const p = (m.memoryPressure || 'n/a').toLowerCase();
      const mb = document.getElementById('mem-badge');
      mb.textContent = p.toUpperCase();
      mb.className = 'badge ' + (p === 'normal' ? 'busy' : (p === 'warning' ? 'warn' : (p === 'critical' ? 'crit' : 'idle')));
      document.getElementById('mem-dev').textContent = m.deviceName || '-';
      document.getElementById('mem-avail').textContent = fmtGiB(m.systemAvailableBytes);
      document.getElementById('mem-wired').textContent = fmtGiB(m.systemWiredBytes);
      document.getElementById('mem-gpu').textContent = fmtGiB(m.deviceAllocatedBytes);
      document.getElementById('mem-tracked').textContent = fmtGiB(m.trackedModelBytes);
      document.getElementById('mem-budget').textContent = fmtGiB(m.effectiveBudgetBytes);
      document.getElementById('mem-ws').textContent = fmtGiB(m.recommendedWorkingSetBytes);
    }
  } catch (_) {}
}
refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{LazyGuidance, LazyTokenizer};

    #[tokio::test]
    async fn test_lazy_tokenizer_and_guidance_defer_disk_io_until_first_use() {
        let missing = PathBuf::from("/nonexistent/tensa-ane-test/tokenizer.json");
        let tok = LazyTokenizer::from_files(missing.clone(), None);
        let guide = LazyGuidance::from_tokenizer_path(missing);

        assert!(tok.try_get().is_none());
        // Calling async init on a missing file fails cleanly without panicking and remains
        // retryable on subsequent calls.
        assert!(tok.get_or_init_async().await.is_err());
        assert!(tok.try_get().is_none());
        assert!(guide.get_or_init_async().await.is_none());
    }
}
