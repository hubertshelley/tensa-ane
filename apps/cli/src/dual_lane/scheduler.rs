//! Plan B dual-lane inference scheduler (`1 ANE High-Speed Lane + N GPU Regular Lanes`) sharing
//! a single `Arc<Qwen4Model<DefaultBackend>>` and `Arc<AneLaneTelemetry>`.
//!
//! Routing policy (empirically verified on Apple M2 Max):
//! - **ANE High-Speed Lane (`ane-fast-lane` OS thread, FIFO queue)**: Handles heavy prefills
//!   whose aligned ANE prefix reaches `ane_min_tokens` (default `2,048` tokens, aligned to
//!   `1,024`-token `S=1024` super-units while keeping `1..=1024` tail tokens for GPU sampling).
//!   Heavy prefills queue FIFO on ANE instead of spilling onto GPU so two 4K prefills never
//!   thrash unified memory bandwidth. Once `model.prefill_only(...)` finishes (leaving
//!   `ModelCache` + `mtp_layer` + `last_h` 100% aligned for Lightning MTP), the primed cache and
//!   remaining tail are handed off immediately to the GPU Regular Lane.
//! - **GPU Regular Lane (`gpu-regular-lane` OS thread)**: Immediately admits short prompts
//!   (`< ane_min_tokens`) and ANE handoffs in parallel with ongoing ANE execution! Always sets
//!   `StreamSession::set_prefill_window_budget(1)` so GPU work never re-enters ANE, guards
//!   `DiskPleTable::staging_emb` via `AneLaneTelemetry::ple_staging_gate()` only when
//!   `model.has_disk_ple()` is enabled, and runs iteration-level continuous batching
//!   (`Qwen4Model::step_batched_decode`) whenever `>= 2` decode-ready sessions are active.

use std::{
    collections::VecDeque,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use serde::Serialize;
use tensa_qwen4::{
    core::{FinishReason, SamplingParams},
    engine::{
        BatchedDecodeWorkspace, BatchedSlotPrep, DefaultBackend, GrammarDriver, ModelCache,
        Qwen4Model, StreamGenerationStats, StreamSession, StreamStepOutcome, slot_sampling_views,
    },
    tokenizer::guidance::OwnedGrammarDriver,
};
use tensa_qwen4_ane::{AneLaneSnapshot, AneLaneTelemetry, AnePrefillPolicy};
use tensa_qwen4_backend::Backend as _;
use tensa_server::chat_metrics::ChatCounters;
use tokio::sync::mpsc;

/// Default minimum aligned ANE prefix length (in tokens) routed to the ANE High-Speed Lane.
pub const DEFAULT_ANE_MIN_TOKENS: usize = 2_048;

/// Solo decode quantum when GPU Regular Lane is idle of peers and ANE is idle.
const SOLO_DECODE_QUANTUM: usize = 4;

/// Determined execution lane for a newly arrived inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneRoute {
    /// Run entire prefill + decode immediately on the GPU Regular Lane.
    GpuDirect,
    /// Run `ane_prefix_len` leading tokens (exact multiple of `ane_unit_tokens`, strictly
    /// `< prompt_len`) on the ANE High-Speed Lane, then hand off the primed `ModelCache` +
    /// remaining `1..=ane_unit_tokens` tail tokens to the GPU Regular Lane.
    AneFastLane {
        /// Leading token count executed on ANE (`< prompt_len`, multiple of `ane_unit_tokens`).
        ane_prefix_len: usize,
    },
}

/// Computes the optimal Plan B lane assignment for a prompt of `prompt_len` tokens.
///
/// Leaving at least `1` tail token ensures `StreamSession::start` always executes `lm_head` +
/// sampling (and optional grammar constraints) on the GPU Regular Lane, while aligning
/// `ane_prefix_len` to `ane_unit_tokens` (`1024` for `s1024`, `512` for `s512`) guarantees the
/// ANE worker thread runs 100% pure ANE super-windows with zero stray GPU remainder chunks.
#[must_use]
pub fn plan_lane_route(
    prompt_len: usize,
    ane_enabled: bool,
    ane_unit_tokens: usize,
    ane_min_tokens: usize,
) -> LaneRoute {
    if !ane_enabled || ane_unit_tokens == 0 || prompt_len <= ane_unit_tokens {
        return LaneRoute::GpuDirect;
    }
    let min_required = ane_min_tokens.max(ane_unit_tokens.saturating_mul(2));
    let ane_prefix_len = ((prompt_len - 1) / ane_unit_tokens) * ane_unit_tokens;
    if ane_prefix_len >= min_required {
        LaneRoute::AneFastLane { ane_prefix_len }
    } else {
        LaneRoute::GpuDirect
    }
}

/// Infers the ANE window unit size (`1024` for `*-s1024`, otherwise `512`) from the active
/// accelerator name reported by `Qwen4Model::prefill_accelerator_name()`.
#[must_use]
pub fn infer_ane_unit_tokens(accelerator_name: Option<&str>) -> usize {
    match accelerator_name {
        Some(name) if name.ends_with("-s1024") => 1_024,
        Some(_) => 512,
        None => 0,
    }
}

/// Lock-free live telemetry shared across the scheduler, `/studio/ext/ane/metrics`, and Studio UI.
#[derive(Debug)]
pub struct DualLaneMetrics {
    /// Configured ANE precision/mode policy.
    pub policy: AnePrefillPolicy,
    /// Configured minimum aligned ANE prefix threshold in tokens.
    pub ane_min_tokens: usize,
    /// Active accelerator identifier once weights have loaded (`"native-gpu"` if off/unloaded).
    accelerator_name: RwLock<String>,
    /// Preferred solo cooperative prefill window budget (in 512-token chunks).
    solo_window_chunks: AtomicUsize,
    /// Live low-level ANE hardware lane telemetry from `tensa-qwen4-ane`.
    pub ane_telemetry: Arc<AneLaneTelemetry>,
    /// Standard `tensa-server` chat counters for `/metrics` and `HostControl::metrics()`.
    pub chat_counters: Arc<ChatCounters>,
    /// Total requests routed to the ANE High-Speed Lane.
    ane_routed_requests: AtomicU64,
    /// Total requests routed directly to the GPU Regular Lane.
    gpu_direct_requests: AtomicU64,
    /// Current requests waiting in the ANE High-Speed Lane FIFO queue (excluding active job).
    ane_queue_depth: AtomicUsize,
    /// Whether the ANE worker thread is currently executing a heavy prefill job.
    ane_worker_active: AtomicBool,
    /// Current active sessions executing on the GPU Regular Lane.
    gpu_active_sessions: AtomicUsize,
    /// Current queued handoffs/direct jobs waiting to enter the GPU Regular Lane.
    gpu_queue_depth: AtomicUsize,
    /// Cumulative tokens prefilled on the ANE High-Speed Lane.
    ane_prefill_tokens_total: AtomicU64,
    /// Cumulative wall microseconds spent in `model.prefill_only` on the ANE High-Speed Lane.
    ane_prefill_micros_total: AtomicU64,
    /// Peak concurrent batch size observed on the GPU Regular Lane.
    peak_gpu_batch: AtomicUsize,
}

impl DualLaneMetrics {
    /// Creates a new telemetry bundle bound to `ane_telemetry` and `chat_counters`.
    #[must_use]
    pub fn new(
        policy: AnePrefillPolicy,
        ane_min_tokens: usize,
        ane_telemetry: Arc<AneLaneTelemetry>,
        chat_counters: Arc<ChatCounters>,
    ) -> Self {
        Self {
            policy,
            ane_min_tokens,
            accelerator_name: RwLock::new("loading".to_owned()),
            solo_window_chunks: AtomicUsize::new(0),
            ane_telemetry,
            chat_counters,
            ane_routed_requests: AtomicU64::new(0),
            gpu_direct_requests: AtomicU64::new(0),
            ane_queue_depth: AtomicUsize::new(0),
            ane_worker_active: AtomicBool::new(false),
            gpu_active_sessions: AtomicUsize::new(0),
            gpu_queue_depth: AtomicUsize::new(0),
            ane_prefill_tokens_total: AtomicU64::new(0),
            ane_prefill_micros_total: AtomicU64::new(0),
            peak_gpu_batch: AtomicUsize::new(0),
        }
    }

    /// Updates the reported active accelerator identifier and preferred solo budget after load.
    pub fn set_accelerator_info(&self, name: impl Into<String>, solo_window_chunks: usize) {
        if let Ok(mut guard) = self.accelerator_name.write() {
            *guard = name.into();
        }
        self.solo_window_chunks
            .store(solo_window_chunks, Ordering::Relaxed);
    }

    /// Returns the currently recorded accelerator identifier.
    #[must_use]
    pub fn accelerator_name(&self) -> String {
        self.accelerator_name
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "unknown".to_owned())
    }

    /// Captures a JSON-serializable live point-in-time snapshot of both lanes.
    #[must_use]
    pub fn snapshot(&self) -> DualLaneSnapshot {
        let ane_hw = self.ane_telemetry.snapshot();
        let chat = self.chat_counters.snapshot();
        let ane_tokens = self.ane_prefill_tokens_total.load(Ordering::Relaxed);
        let ane_us = self.ane_prefill_micros_total.load(Ordering::Relaxed);
        let ane_avg_tps = if ane_us == 0 {
            0.0
        } else {
            (ane_tokens as f64) / (ane_us as f64 / 1e6)
        };
        DualLaneSnapshot {
            scheduler: "dual-lane",
            policy: self.policy.to_string(),
            accelerator: self.accelerator_name(),
            ane_min_tokens: self.ane_min_tokens,
            solo_window_chunks: self.solo_window_chunks.load(Ordering::Relaxed),
            ane_lane_busy: ane_hw.ane_busy || self.ane_worker_active.load(Ordering::Relaxed),
            ane_queue_depth: self.ane_queue_depth.load(Ordering::Relaxed),
            ane_routed_requests: self.ane_routed_requests.load(Ordering::Relaxed),
            ane_prefill_tokens_total: ane_tokens,
            ane_avg_prefill_tok_per_sec: ane_avg_tps,
            ane_hardware: ane_hw,
            gpu_active_sessions: self.gpu_active_sessions.load(Ordering::Relaxed),
            gpu_queue_depth: self.gpu_queue_depth.load(Ordering::Relaxed),
            gpu_direct_requests: self.gpu_direct_requests.load(Ordering::Relaxed),
            peak_gpu_batch: self.peak_gpu_batch.load(Ordering::Relaxed),
            requests_total: chat.requests_total,
            in_flight_requests: chat.in_flight_requests,
            generated_tokens_total: chat.generated_tokens_total,
            decode_tokens_per_second: chat.decode_tokens_per_second,
        }
    }

    fn observe_gpu_batch(&self, batch: usize) {
        let mut prev = self.peak_gpu_batch.load(Ordering::Relaxed);
        while batch > prev {
            match self.peak_gpu_batch.compare_exchange_weak(
                prev,
                batch,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }
}

/// JSON telemetry payload served by `GET /studio/ext/ane/metrics`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DualLaneSnapshot {
    /// Scheduler architecture label (`"dual-lane"`).
    pub scheduler: &'static str,
    /// Configured ANE policy (`auto` / `fp16` / `int8` / `off`).
    pub policy: String,
    /// Active accelerator name (`ane-fp16-s1024`, `ane-int8-s1024`, or `native-gpu`).
    pub accelerator: String,
    /// Minimum aligned ANE prefix threshold in tokens.
    pub ane_min_tokens: usize,
    /// Preferred cooperative solo prefill window budget in 512-token chunks (`0` while unloaded).
    pub solo_window_chunks: usize,
    /// Whether the ANE High-Speed Lane is actively executing a prefill.
    pub ane_lane_busy: bool,
    /// Number of heavy prefill requests waiting in the ANE FIFO queue.
    pub ane_queue_depth: usize,
    /// Cumulative requests routed through the ANE High-Speed Lane.
    pub ane_routed_requests: u64,
    /// Cumulative tokens prefilled on the ANE High-Speed Lane.
    pub ane_prefill_tokens_total: u64,
    /// Average ANE prefill throughput in tokens/second.
    pub ane_avg_prefill_tok_per_sec: f64,
    /// Low-level `tensa-qwen4-ane` hardware telemetry snapshot.
    pub ane_hardware: AneLaneSnapshot,
    /// Current number of active sessions executing on the GPU Regular Lane.
    pub gpu_active_sessions: usize,
    /// Current number of jobs waiting to enter the GPU Regular Lane.
    pub gpu_queue_depth: usize,
    /// Cumulative requests routed directly to the GPU Regular Lane (short prompts / ANE off).
    pub gpu_direct_requests: u64,
    /// Peak continuous-batching GPU decode batch size observed.
    pub peak_gpu_batch: usize,
    /// Cumulative completed/failed/cancelled HTTP inference requests.
    pub requests_total: u64,
    /// Current in-flight HTTP requests.
    pub in_flight_requests: usize,
    /// Cumulative generated tokens across all requests.
    pub generated_tokens_total: u64,
    /// Aggregate decode throughput in tokens/second.
    pub decode_tokens_per_second: f64,
}

/// Static engine metadata reported by `/health` and `LoadedModel::runtime_metadata`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DualLaneEngineInfo {
    /// Device name reported by Metal (`Apple M2 Max`, etc.).
    pub device_name: String,
    /// Active accelerator identifier (`ane-fp16-s1024`, etc., or `native-gpu`).
    pub accelerator: String,
    /// Whether Lightning MTP head is present.
    pub mtp_available: bool,
    /// Configured default MTP draft depth.
    pub mtp_draft_depth: usize,
    /// Total transformer decoder layers (`40` for Qwen4-35B-A3B).
    pub num_layers: usize,
    /// Output vocabulary size.
    pub vocab_size: usize,
    /// Whether Layer-1 Disk PLE is active.
    pub ple_disk: bool,
    /// Aligned ANE unit size (`1024`, `512`, or `0`).
    pub ane_unit_tokens: usize,
    /// Minimum ANE prefix threshold in tokens.
    pub ane_min_tokens: usize,
    /// Preferred cooperative solo prefill window budget (in 512-token chunks).
    pub solo_window_chunks: usize,
}

/// Streaming event emitted from the dual-lane scheduler back to async HTTP/SSE handlers.
#[derive(Debug)]
pub enum DualLaneEvent {
    /// One newly generated token ID.
    Token(u32),
    /// Generation finished cleanly with end-to-end stats and lane attribution.
    Done {
        /// Generation statistics (`ttft_secs` measures wall time from submission).
        stats: StreamGenerationStats,
        /// Which lane executed the prefill (`"ane-fast-lane"` or `"gpu-regular-lane"`).
        prefill_lane: &'static str,
    },
    /// Fatal inference or validation error.
    Error(String),
}

/// Inference request submitted from an HTTP handler into the dual-lane scheduler.
pub struct DualLaneRequest {
    /// Complete encoded prompt token IDs.
    pub prompt_ids: Vec<u32>,
    /// Validated sampling parameters.
    pub params: SamplingParams,
    /// Optional structured-output grammar driver (`llguidance`).
    pub grammar: Option<OwnedGrammarDriver>,
    /// Cooperative cancellation flag (set on client disconnect or stop sequence).
    pub cancel: Arc<AtomicBool>,
    /// Output event stream back to the HTTP/SSE task.
    pub event_tx: mpsc::UnboundedSender<DualLaneEvent>,
    /// Wall-clock timestamp when the request was submitted.
    pub submitted_at: Instant,
}

impl std::fmt::Debug for DualLaneRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualLaneRequest")
            .field("prompt_len", &self.prompt_ids.len())
            .field("max_tokens", &self.params.max_tokens)
            .field("has_grammar", &self.grammar.is_some())
            .finish_non_exhaustive()
    }
}

struct AneJob {
    req: DualLaneRequest,
    ane_prefix_len: usize,
}

enum GpuCommand {
    StartDirect {
        req: DualLaneRequest,
    },
    ResumeAfterAne {
        req: DualLaneRequest,
        cache: Box<ModelCache<DefaultBackend>>,
        cached_prefix_tokens: usize,
    },
}

struct ActiveGpuSession {
    req: DualLaneRequest,
    cache: ModelCache<DefaultBackend>,
    session: StreamSession<DefaultBackend>,
    first_token_at: Option<Instant>,
    prefill_lane: &'static str,
}

/// Cloneable async-friendly submission handle to a running [`DualLaneScheduler`].
#[derive(Debug, Clone)]
pub struct DualLaneHandle {
    ane_tx: flume::Sender<AneJob>,
    gpu_tx: flume::Sender<GpuCommand>,
    info: Arc<DualLaneEngineInfo>,
    metrics: Arc<DualLaneMetrics>,
    alive: Arc<AtomicBool>,
}

impl DualLaneHandle {
    /// Returns static engine metadata.
    #[must_use]
    pub fn info(&self) -> &DualLaneEngineInfo {
        &self.info
    }

    /// Returns `true` while both dual-lane worker threads are running.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
            && !self.ane_tx.is_disconnected()
            && !self.gpu_tx.is_disconnected()
    }

    /// Routes `req` to either the ANE High-Speed Lane or directly to the GPU Regular Lane.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt is empty or the scheduler is shut down.
    pub async fn submit(&self, req: DualLaneRequest) -> Result<LaneRoute, String> {
        if req.prompt_ids.is_empty() {
            return Err("prompt token sequence must not be empty".to_owned());
        }
        let ane_enabled = self.info.ane_unit_tokens > 0;
        let route = plan_lane_route(
            req.prompt_ids.len(),
            ane_enabled,
            self.info.ane_unit_tokens,
            self.info.ane_min_tokens,
        );
        match route {
            LaneRoute::AneFastLane { ane_prefix_len } => {
                self.metrics
                    .ane_routed_requests
                    .fetch_add(1, Ordering::Relaxed);
                self.metrics.ane_queue_depth.fetch_add(1, Ordering::Relaxed);
                if self
                    .ane_tx
                    .send_async(AneJob {
                        req,
                        ane_prefix_len,
                    })
                    .await
                    .is_err()
                {
                    self.metrics.ane_queue_depth.fetch_sub(1, Ordering::Relaxed);
                    return Err("dual-lane ANE worker is shut down".to_owned());
                }
            }
            LaneRoute::GpuDirect => {
                self.metrics
                    .gpu_direct_requests
                    .fetch_add(1, Ordering::Relaxed);
                self.metrics.gpu_queue_depth.fetch_add(1, Ordering::Relaxed);
                if self
                    .gpu_tx
                    .send_async(GpuCommand::StartDirect { req })
                    .await
                    .is_err()
                {
                    self.metrics.gpu_queue_depth.fetch_sub(1, Ordering::Relaxed);
                    return Err("dual-lane GPU worker is shut down".to_owned());
                }
            }
        }
        Ok(route)
    }
}

/// Owning guard for the two dual-lane worker threads (`ane-fast-lane` + `gpu-regular-lane`).
/// Joins both threads deterministically on `Drop` so Metal/ANE allocations release cleanly.
pub struct DualLaneScheduler {
    handle: Option<DualLaneHandle>,
    shutdown: Arc<AtomicBool>,
    ane_join: Option<JoinHandle<()>>,
    gpu_join: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for DualLaneScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualLaneScheduler")
            .field(
                "alive",
                &self.handle.as_ref().is_some_and(DualLaneHandle::is_alive),
            )
            .finish_non_exhaustive()
    }
}

impl DualLaneScheduler {
    /// Spawns the `ane-fast-lane` and `gpu-regular-lane` OS threads sharing `model`.
    ///
    /// # Errors
    ///
    /// Propagates OS thread spawn failures.
    pub fn spawn(
        model: Arc<Qwen4Model<DefaultBackend>>,
        metrics: Arc<DualLaneMetrics>,
        ane_min_tokens: usize,
        max_active_gpu_sessions: usize,
        mtp_draft_depth: usize,
    ) -> anyhow::Result<Self> {
        let accel_name = model
            .prefill_accelerator_name()
            .unwrap_or("native-gpu")
            .to_owned();
        let solo_window_chunks = model.prefill_accelerator_solo_window_chunks();
        metrics.set_accelerator_info(accel_name.clone(), solo_window_chunks);
        let ane_unit_tokens = infer_ane_unit_tokens(model.prefill_accelerator_name());
        let eos_ids = Arc::new(model.config().all_eos_token_ids());
        let info = Arc::new(DualLaneEngineInfo {
            device_name: model.ctx().device_name().to_owned(),
            accelerator: accel_name,
            mtp_available: model.has_mtp(),
            mtp_draft_depth,
            num_layers: model.config().text_config.num_hidden_layers,
            vocab_size: model.config().text_config.vocab_size as usize,
            ple_disk: model.has_disk_ple(),
            ane_unit_tokens,
            ane_min_tokens,
            solo_window_chunks,
        });

        let queue_cap = max_active_gpu_sessions.max(8).saturating_mul(4);
        let (ane_tx, ane_rx) = flume::bounded::<AneJob>(queue_cap);
        let (gpu_tx, gpu_rx) = flume::bounded::<GpuCommand>(queue_cap);
        let shutdown = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));

        let ane_join = {
            let model = Arc::clone(&model);
            let gpu_tx = gpu_tx.clone();
            let metrics = Arc::clone(&metrics);
            let shutdown = Arc::clone(&shutdown);
            let alive = Arc::clone(&alive);
            thread::Builder::new()
                .name("ane-fast-lane".to_owned())
                .spawn(move || {
                    run_ane_fast_lane(model, ane_rx, gpu_tx, metrics, shutdown);
                    alive.store(false, Ordering::Release);
                })?
        };

        let gpu_join = {
            let model = Arc::clone(&model);
            let eos_ids = Arc::clone(&eos_ids);
            let metrics = Arc::clone(&metrics);
            let shutdown = Arc::clone(&shutdown);
            let alive = Arc::clone(&alive);
            let max_active = max_active_gpu_sessions.max(1);
            thread::Builder::new()
                .name("gpu-regular-lane".to_owned())
                .spawn(move || {
                    run_gpu_regular_lane(
                        model,
                        eos_ids,
                        gpu_rx,
                        metrics,
                        shutdown,
                        max_active,
                        mtp_draft_depth,
                    );
                    alive.store(false, Ordering::Release);
                })?
        };

        let handle = DualLaneHandle {
            ane_tx,
            gpu_tx,
            info,
            metrics,
            alive,
        };

        Ok(Self {
            handle: Some(handle),
            shutdown,
            ane_join: Some(ane_join),
            gpu_join: Some(gpu_join),
        })
    }

    /// Clones a submission handle to this scheduler.
    ///
    /// # Errors
    ///
    /// Returns an error if the scheduler has already begun shutting down.
    pub fn handle(&self) -> Result<DualLaneHandle, String> {
        self.handle
            .clone()
            .ok_or_else(|| "dual-lane scheduler already shut down".to_owned())
    }
}

impl Drop for DualLaneScheduler {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        // Drop senders first so blocked `recv()` calls wake immediately.
        self.handle.take();
        if let Some(j) = self.ane_join.take() {
            let _ = j.join();
        }
        if let Some(j) = self.gpu_join.take() {
            let _ = j.join();
        }
    }
}

fn run_ane_fast_lane(
    model: Arc<Qwen4Model<DefaultBackend>>,
    ane_rx: flume::Receiver<AneJob>,
    gpu_tx: flume::Sender<GpuCommand>,
    metrics: Arc<DualLaneMetrics>,
    shutdown: Arc<AtomicBool>,
) {
    while let Ok(job) = ane_rx.recv() {
        metrics.ane_queue_depth.fetch_sub(1, Ordering::Relaxed);
        if shutdown.load(Ordering::Acquire)
            || job.req.cancel.load(Ordering::Relaxed)
            || job.req.event_tx.is_closed()
        {
            let mut stats = StreamGenerationStats::default();
            stats.prompt_tokens = job.req.prompt_ids.len();
            stats.finish_reason = FinishReason::Cancelled;
            let _ = job.req.event_tx.send(DualLaneEvent::Done {
                stats,
                prefill_lane: "ane-fast-lane",
            });
            continue;
        }

        metrics.ane_worker_active.store(true, Ordering::Release);
        let needed_ctx = u32::try_from(
            job.req
                .prompt_ids
                .len()
                .saturating_add(job.req.params.max_tokens.min(4_096))
                .saturating_add(64),
        )
        .unwrap_or(131_072);

        let t0 = Instant::now();
        let prefill_res = model.new_cache(needed_ctx).and_then(|mut cache| {
            let completed = model.prefill_only(
                &job.req.prompt_ids[..job.ane_prefix_len],
                &mut cache,
                &job.req.cancel,
            )?;
            Ok((cache, completed))
        });
        let elapsed_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        metrics.ane_worker_active.store(false, Ordering::Release);

        match prefill_res {
            Ok((cache, true)) => {
                metrics
                    .ane_prefill_tokens_total
                    .fetch_add(job.ane_prefix_len as u64, Ordering::Relaxed);
                metrics
                    .ane_prefill_micros_total
                    .fetch_add(elapsed_us, Ordering::Relaxed);
                metrics.gpu_queue_depth.fetch_add(1, Ordering::Relaxed);
                let handoff = GpuCommand::ResumeAfterAne {
                    req: job.req,
                    cache: Box::new(cache),
                    cached_prefix_tokens: job.ane_prefix_len,
                };
                if let Err(flume::SendError(cmd)) = gpu_tx.send(handoff) {
                    metrics.gpu_queue_depth.fetch_sub(1, Ordering::Relaxed);
                    if let GpuCommand::ResumeAfterAne { req, .. } = cmd {
                        let _ = req.event_tx.send(DualLaneEvent::Error(
                            "GPU regular lane shut down before ANE handoff".to_owned(),
                        ));
                    }
                    break;
                }
            }
            Ok((_cache, false)) => {
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = job.req.prompt_ids.len();
                stats.finish_reason = FinishReason::Cancelled;
                let _ = job.req.event_tx.send(DualLaneEvent::Done {
                    stats,
                    prefill_lane: "ane-fast-lane",
                });
            }
            Err(err) => {
                tracing::error!(error = %err, "ANE fast-lane prefill failed");
                let _ = job
                    .req
                    .event_tx
                    .send(DualLaneEvent::Error(format!("ANE prefill failed: {err}")));
            }
        }
    }
}

fn admit_gpu_command(
    model: &Qwen4Model<DefaultBackend>,
    eos_ids: &[u32],
    mtp_draft_depth: usize,
    cmd: GpuCommand,
) -> Option<ActiveGpuSession> {
    let (req, mut cache, cached_prefix_tokens, prefill_lane) = match cmd {
        GpuCommand::StartDirect { req } => {
            if req.cancel.load(Ordering::Relaxed) || req.event_tx.is_closed() {
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = req.prompt_ids.len();
                stats.finish_reason = FinishReason::Cancelled;
                let _ = req.event_tx.send(DualLaneEvent::Done {
                    stats,
                    prefill_lane: "gpu-regular-lane",
                });
                return None;
            }
            let needed_ctx = u32::try_from(
                req.prompt_ids
                    .len()
                    .saturating_add(req.params.max_tokens.min(4_096))
                    .saturating_add(64),
            )
            .unwrap_or(131_072);
            match model.new_cache(needed_ctx) {
                Ok(c) => (req, c, 0usize, "gpu-regular-lane"),
                Err(err) => {
                    let _ = req.event_tx.send(DualLaneEvent::Error(format!(
                        "cache allocation failed: {err}"
                    )));
                    return None;
                }
            }
        }
        GpuCommand::ResumeAfterAne {
            req,
            cache,
            cached_prefix_tokens,
        } => {
            if req.cancel.load(Ordering::Relaxed) || req.event_tx.is_closed() {
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = req.prompt_ids.len();
                stats.finish_reason = FinishReason::Cancelled;
                let _ = req.event_tx.send(DualLaneEvent::Done {
                    stats,
                    prefill_lane: "ane-fast-lane",
                });
                return None;
            }
            (req, *cache, cached_prefix_tokens, "ane-fast-lane")
        }
    };

    let tail_ids = req
        .prompt_ids
        .get(cached_prefix_tokens..)
        .unwrap_or(&req.prompt_ids);
    let has_grammar = req.grammar.is_some();
    let mtp_enabled = model.has_mtp() && mtp_draft_depth > 0;
    let mut session = match model.start_stream_session(
        tail_ids,
        cached_prefix_tokens,
        &mut cache,
        &req.params,
        eos_ids,
        mtp_enabled,
        mtp_draft_depth,
        has_grammar,
        &[],
    ) {
        Ok(s) => s,
        Err(err) => {
            let _ = req.event_tx.send(DualLaneEvent::Error(format!(
                "stream session start failed: {err}"
            )));
            return None;
        }
    };
    // Keep GPU Regular Lane strictly on GPU so it never attempts ANE re-entry while holding
    // `ple_staging_gate`.
    session.set_prefill_window_budget(1);

    Some(ActiveGpuSession {
        req,
        cache,
        session,
        first_token_at: None,
        prefill_lane,
    })
}

fn finish_session(active: ActiveGpuSession, mut stats: StreamGenerationStats) {
    // Measure accurate wall-clock TTFT from request submission (including ANE prefill wait).
    stats.ttft_secs = match active.first_token_at {
        Some(t1) => t1
            .saturating_duration_since(active.req.submitted_at)
            .as_secs_f64(),
        None => active.req.submitted_at.elapsed().as_secs_f64(),
    };
    stats.prompt_tokens = active.req.prompt_ids.len();
    stats.cached_prefix_tokens = 0;
    let _ = active.req.event_tx.send(DualLaneEvent::Done {
        stats,
        prefill_lane: active.prefill_lane,
    });
}

fn step_solo_gpu_session(
    model: &Qwen4Model<DefaultBackend>,
    gate: &std::sync::Mutex<()>,
    use_gate: bool,
    active: &mut ActiveGpuSession,
    quantum: usize,
) -> Result<StreamStepOutcome, String> {
    if active.req.event_tx.is_closed() {
        active.req.cancel.store(true, Ordering::Relaxed);
    }
    let cancel = Arc::clone(&active.req.cancel);
    let event_tx = active.req.event_tx.clone();
    let first_token_at = &mut active.first_token_at;
    let grammar_opt = active.req.grammar.as_mut();

    let _guard = use_gate.then(|| {
        gate.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    });
    active
        .session
        .step(
            model,
            &mut active.cache,
            &cancel,
            quantum,
            grammar_opt,
            |_, _| {},
            |tok| {
                if first_token_at.is_none() {
                    *first_token_at = Some(Instant::now());
                }
                event_tx.send(DualLaneEvent::Token(tok)).is_ok()
            },
        )
        .map_err(|err| err.to_string())
}

fn enqueue_gpu_cmd(pending: &mut VecDeque<GpuCommand>, cmd: GpuCommand) {
    match cmd {
        // Prioritize already-primed ANE handoffs so their KV cache produces tokens immediately.
        GpuCommand::ResumeAfterAne { .. } => pending.push_front(cmd),
        GpuCommand::StartDirect { .. } => pending.push_back(cmd),
    }
}

fn run_gpu_regular_lane(
    model: Arc<Qwen4Model<DefaultBackend>>,
    eos_ids: Arc<Vec<u32>>,
    gpu_rx: flume::Receiver<GpuCommand>,
    metrics: Arc<DualLaneMetrics>,
    shutdown: Arc<AtomicBool>,
    max_active_sessions: usize,
    mtp_draft_depth: usize,
) {
    let use_gate = model.has_disk_ple();
    let gate = metrics.ane_telemetry.ple_staging_gate();
    let mut pending: VecDeque<GpuCommand> = VecDeque::new();
    let mut active: Vec<ActiveGpuSession> = Vec::new();
    let mut batched_ws: Option<BatchedDecodeWorkspace<DefaultBackend>> = None;
    let mut prefill_cursor = 0usize;

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        // Wait efficiently when idle.
        if active.is_empty() && pending.is_empty() {
            metrics.gpu_active_sessions.store(0, Ordering::Relaxed);
            match gpu_rx.recv_timeout(Duration::from_millis(250)) {
                Ok(cmd) => {
                    metrics.gpu_queue_depth.fetch_sub(1, Ordering::Relaxed);
                    enqueue_gpu_cmd(&mut pending, cmd);
                }
                Err(flume::RecvTimeoutError::Timeout) => continue,
                Err(flume::RecvTimeoutError::Disconnected) => break,
            }
        }

        // Drain all newly arrived commands without blocking.
        while let Ok(cmd) = gpu_rx.try_recv() {
            metrics.gpu_queue_depth.fetch_sub(1, Ordering::Relaxed);
            enqueue_gpu_cmd(&mut pending, cmd);
        }

        // Admit waiting jobs up to `max_active_sessions`.
        while active.len() < max_active_sessions {
            let Some(cmd) = pending.pop_front() else {
                break;
            };
            if let Some(sess) = admit_gpu_command(&model, &eos_ids, mtp_draft_depth, cmd) {
                active.push(sess);
            }
        }
        metrics
            .gpu_active_sessions
            .store(active.len(), Ordering::Relaxed);

        if active.is_empty() {
            continue;
        }

        // 1. Advance at most ONE prefilling session by a single 512-token GPU chunk per turn so
        //    active decoders never suffer head-of-line stalls behind short/tail prefills.
        let prefill_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (!s.session.is_decode_ready()).then_some(i))
            .collect();
        if !prefill_indices.is_empty() {
            let pick = prefill_indices[prefill_cursor % prefill_indices.len()];
            prefill_cursor = prefill_cursor.wrapping_add(1);
            let mut sess = active.remove(pick);
            match step_solo_gpu_session(&model, gate, use_gate, &mut sess, 1) {
                Ok(StreamStepOutcome::Continue) => active.push(sess),
                Ok(StreamStepOutcome::Finished(stats)) => finish_session(sess, stats),
                Err(msg) => {
                    let _ = sess.req.event_tx.send(DualLaneEvent::Error(msg));
                }
            }
        }

        // 2. Step decode-ready sessions:
        //    - Solo decode: full Lightning MTP (`quantum = 4` when completely solo & ANE idle;
        //      `quantum = 1` when concurrent with ANE or siblings so `ple_staging_gate` yields
        //      cleanly every ~10ms).
        //    - Concurrent decode (`>= 2` ready non-paged sessions): iteration-level continuous
        //      batching via `Qwen4Model::step_batched_decode`.
        let decode_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.session.is_decode_ready().then_some(i))
            .collect();
        if decode_indices.is_empty() {
            continue;
        }

        let has_paged = decode_indices
            .iter()
            .any(|&i| active[i].cache.paged_kv_config().is_some());

        if decode_indices.len() == 1 || has_paged {
            let idx = decode_indices[0];
            let mut sess = active.remove(idx);
            let completely_solo =
                active.is_empty() && pending.is_empty() && !metrics.ane_telemetry.is_ane_busy();
            let quantum = if completely_solo {
                SOLO_DECODE_QUANTUM
            } else {
                1
            };
            metrics.observe_gpu_batch(1);
            match step_solo_gpu_session(&model, gate, use_gate, &mut sess, quantum) {
                Ok(StreamStepOutcome::Continue) => active.push(sess),
                Ok(StreamStepOutcome::Finished(stats)) => finish_session(sess, stats),
                Err(msg) => {
                    let _ = sess.req.event_tx.send(DualLaneEvent::Error(msg));
                }
            }
        } else {
            // Pull all decode-ready sessions out while preserving any prefilling siblings.
            let mut decode_sessions = Vec::with_capacity(decode_indices.len());
            let mut remaining =
                Vec::with_capacity(active.len().saturating_sub(decode_indices.len()));
            for s in active.drain(..) {
                if s.session.is_decode_ready() {
                    decode_sessions.push(s);
                } else {
                    remaining.push(s);
                }
            }
            active = remaining;

            let mut ready = Vec::with_capacity(decode_sessions.len());
            let mut preps: Vec<BatchedSlotPrep<DefaultBackend>> =
                Vec::with_capacity(decode_sessions.len());
            let mut input_tokens: Vec<i32> = Vec::with_capacity(decode_sessions.len());

            for mut sess in decode_sessions {
                if sess.req.event_tx.is_closed() {
                    sess.req.cancel.store(true, Ordering::Relaxed);
                }
                let cancel = Arc::clone(&sess.req.cancel);
                let g_opt = sess
                    .req
                    .grammar
                    .as_mut()
                    .map(|g| g as &mut dyn GrammarDriver);
                match sess
                    .session
                    .prepare_batched_slot(&model, &mut sess.cache, &cancel, g_opt)
                {
                    Ok(prep @ BatchedSlotPrep::Ready { input_token, .. }) => {
                        input_tokens.push(input_token);
                        preps.push(prep);
                        ready.push(sess);
                    }
                    Ok(BatchedSlotPrep::Finished(stats)) => finish_session(sess, stats),
                    Err(err) => {
                        let _ = sess
                            .req
                            .event_tx
                            .send(DualLaneEvent::Error(err.to_string()));
                    }
                }
            }

            if ready.len() == 1 {
                if let Some(sess) = ready.pop() {
                    active.push(sess);
                }
                continue;
            }
            if ready.is_empty() {
                continue;
            }

            metrics.observe_gpu_batch(ready.len());
            let needed_batch = u32::try_from(ready.len().max(max_active_sessions)).unwrap_or(16);
            let needed_ctx = ready.iter().map(|s| s.cache.max_ctx).max().unwrap_or(4_096);
            let need_realloc = batched_ws
                .as_ref()
                .is_none_or(|ws| ws.max_batch < needed_batch || ws.max_ctx < needed_ctx);
            if need_realloc {
                match model.new_batched_decode_workspace(needed_batch, needed_ctx) {
                    Ok(ws) => batched_ws = Some(ws),
                    Err(err) => {
                        let msg = format!("batched decode workspace allocation failed: {err}");
                        for sess in ready {
                            let _ = sess.req.event_tx.send(DualLaneEvent::Error(msg.clone()));
                        }
                        continue;
                    }
                }
            }

            let Some(ws) = batched_ws.as_mut() else {
                continue;
            };
            let sampled_res = {
                let slot_views = slot_sampling_views(&preps);
                let mut cache_refs: Vec<&mut ModelCache<DefaultBackend>> =
                    ready.iter_mut().map(|s| &mut s.cache).collect();
                let _guard = use_gate.then(|| {
                    gate.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                });
                model.step_batched_decode(&input_tokens, &mut cache_refs, &slot_views, ws)
            };

            match sampled_res {
                Ok(sampled_tokens) => {
                    for (mut sess, tok) in ready.into_iter().zip(sampled_tokens) {
                        let cancel = Arc::clone(&sess.req.cancel);
                        let event_tx = sess.req.event_tx.clone();
                        let first_token_at = &mut sess.first_token_at;
                        let g_opt = sess
                            .req
                            .grammar
                            .as_mut()
                            .map(|g| g as &mut dyn GrammarDriver);
                        match sess.session.commit_batched_token(tok, &cancel, g_opt, |t| {
                            if first_token_at.is_none() {
                                *first_token_at = Some(Instant::now());
                            }
                            event_tx.send(DualLaneEvent::Token(t)).is_ok()
                        }) {
                            Ok(StreamStepOutcome::Continue) => active.push(sess),
                            Ok(StreamStepOutcome::Finished(stats)) => finish_session(sess, stats),
                            Err(err) => {
                                let _ = sess
                                    .req
                                    .event_tx
                                    .send(DualLaneEvent::Error(err.to_string()));
                            }
                        }
                    }
                }
                Err(err) => {
                    let msg = format!("batched decode failed: {err}");
                    for sess in ready {
                        let _ = sess.req.event_tx.send(DualLaneEvent::Error(msg.clone()));
                    }
                }
            }
        }
    }

    // Drain any remaining active/pending sessions cleanly on shutdown.
    for sess in active {
        let mut stats = StreamGenerationStats::default();
        stats.prompt_tokens = sess.req.prompt_ids.len();
        stats.finish_reason = FinishReason::Cancelled;
        finish_session(sess, stats);
    }
    for cmd in pending {
        let req = match cmd {
            GpuCommand::StartDirect { req } | GpuCommand::ResumeAfterAne { req, .. } => req,
        };
        let mut stats = StreamGenerationStats::default();
        stats.prompt_tokens = req.prompt_ids.len();
        stats.finish_reason = FinishReason::Cancelled;
        let _ = req.event_tx.send(DualLaneEvent::Done {
            stats,
            prefill_lane: "gpu-regular-lane",
        });
    }
    metrics.gpu_active_sessions.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::{LaneRoute, infer_ane_unit_tokens, plan_lane_route};

    #[test]
    fn test_plan_lane_route_thresholds_and_alignment() {
        // ANE disabled -> always GPU direct.
        assert_eq!(
            plan_lane_route(4_096, false, 1_024, 2_048),
            LaneRoute::GpuDirect
        );

        // Short prompts -> GPU direct.
        assert_eq!(
            plan_lane_route(512, true, 1_024, 2_048),
            LaneRoute::GpuDirect
        );
        assert_eq!(
            plan_lane_route(2_048, true, 1_024, 2_048),
            LaneRoute::GpuDirect
        );

        // 2,049..=3,072 -> exact 2,048 tokens on ANE + 1..=1,024 tail on GPU.
        assert_eq!(
            plan_lane_route(2_049, true, 1_024, 2_048),
            LaneRoute::AneFastLane {
                ane_prefix_len: 2_048
            }
        );
        assert_eq!(
            plan_lane_route(3_072, true, 1_024, 2_048),
            LaneRoute::AneFastLane {
                ane_prefix_len: 2_048
            }
        );

        // 4,096 -> 3,072 on ANE + 1,024 tail on GPU (leaves >= 1 tail token, 0 GPU waste on ANE).
        assert_eq!(
            plan_lane_route(4_096, true, 1_024, 2_048),
            LaneRoute::AneFastLane {
                ane_prefix_len: 3_072
            }
        );

        // 4,097..=5,120 -> full 4,096 on ANE (4 super-units = 3-slot zero-bubble!).
        assert_eq!(
            plan_lane_route(4_097, true, 1_024, 2_048),
            LaneRoute::AneFastLane {
                ane_prefix_len: 4_096
            }
        );
        assert_eq!(
            plan_lane_route(4_200, true, 1_024, 2_048),
            LaneRoute::AneFastLane {
                ane_prefix_len: 4_096
            }
        );

        // S=512 fallback unit alignment.
        assert_eq!(
            plan_lane_route(2_561, true, 512, 2_048),
            LaneRoute::AneFastLane {
                ane_prefix_len: 2_560
            }
        );
    }

    #[test]
    fn test_infer_ane_unit_tokens() {
        assert_eq!(infer_ane_unit_tokens(Some("ane-fp16-s1024")), 1_024);
        assert_eq!(infer_ane_unit_tokens(Some("ane-int8-s1024")), 1_024);
        assert_eq!(infer_ane_unit_tokens(Some("ane-fp16-s512")), 512);
        assert_eq!(infer_ane_unit_tokens(None), 0);
    }
}
