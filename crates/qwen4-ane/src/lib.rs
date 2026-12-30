//! Out-of-tree 40-layer Direct `IOSurface` zero-copy ANE+Metal [`PrefillAccelerator`] for
//! `tensa-qwen4` (`Qwen4-35B-A3B`) on Apple Silicon (M1–M4).
//!
//! Built strictly against upstream `tensa-qwen4::engine::accelerator` (`#![forbid(unsafe_code)]`)
//! without forking `tensa`.

#[cfg(target_os = "macos")]
mod gpu_ops;
#[cfg(target_os = "macos")]
mod kernels;
#[cfg(target_os = "macos")]
mod mil_graphs;
#[cfg(target_os = "macos")]
mod pipeline;

use std::{
    fmt,
    str::FromStr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use serde::Serialize;

/// Live thread-safe telemetry and coordination primitives shared between the ANE high-speed lane
/// and any concurrent GPU regular lanes running against the same `Arc<Qwen4Model>`.
#[derive(Debug, Default)]
pub struct AneLaneTelemetry {
    ane_busy: AtomicBool,
    ane_windows_completed: AtomicU64,
    ane_chunks_completed: AtomicU64,
    gpu_fallback_declines: AtomicU64,
    ple_staging_gate: Arc<Mutex<()>>,
}

/// Point-in-time snapshot of [`AneLaneTelemetry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AneLaneSnapshot {
    /// Whether the ANE high-speed lane is currently executing a prefill window.
    pub ane_busy: bool,
    /// Cumulative number of ANE prefill windows completed.
    pub ane_windows_completed: u64,
    /// Cumulative number of 512-token chunks accelerated by ANE.
    pub ane_chunks_completed: u64,
    /// Number of concurrent prefill attempts that observed ANE busy and immediately fell back to
    /// the GPU regular lane (`Ok(0)`).
    pub gpu_fallback_declines: u64,
}

impl AneLaneTelemetry {
    /// Creates a fresh zeroed telemetry & coordination handle.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a lock-free snapshot of live ANE/GPU lane counters.
    #[must_use]
    pub fn snapshot(&self) -> AneLaneSnapshot {
        AneLaneSnapshot {
            ane_busy: self.ane_busy.load(Ordering::Relaxed),
            ane_windows_completed: self.ane_windows_completed.load(Ordering::Relaxed),
            ane_chunks_completed: self.ane_chunks_completed.load(Ordering::Relaxed),
            gpu_fallback_declines: self.gpu_fallback_declines.load(Ordering::Relaxed),
        }
    }

    /// Returns `true` while the ANE high-speed lane is actively executing.
    #[must_use]
    pub fn is_ane_busy(&self) -> bool {
        self.ane_busy.load(Ordering::Relaxed)
    }

    /// Shared gate serializing access to `tensa-qwen4`'s `DiskPleTable::staging_emb` across
    /// concurrent ANE and GPU threads.
    ///
    /// The ANE lane holds this gate only during Layer-1 Disk PLE upload (`~4 ms` per 512-token
    /// chunk, `<1%` of a 4K window), leaving Layers 0 and 1..40 (`>99%`) 100% lock-free parallel
    /// with concurrent GPU decode/prefill threads.
    #[must_use]
    pub fn ple_staging_gate(&self) -> &Arc<Mutex<()>> {
        &self.ple_staging_gate
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn set_ane_busy(&self, busy: bool) {
        self.ane_busy.store(busy, Ordering::Release);
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn record_ane_window(&self, chunks: usize) {
        self.ane_windows_completed.fetch_add(1, Ordering::Relaxed);
        self.ane_chunks_completed
            .fetch_add(chunks as u64, Ordering::Relaxed);
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn record_gpu_fallback(&self) {
        self.gpu_fallback_declines.fetch_add(1, Ordering::Relaxed);
    }
}

/// Policy governing Apple Silicon Direct ANE heterogeneous prefill acceleration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AnePrefillPolicy {
    /// Automatically enable lossless `FP16` on M1–M4 Macs with `>= 36 GiB` recommended GPU working
    /// set (`Int8` at `24..36 GiB`), and gracefully skip on M5+ NAX GPUs, smaller memory Macs,
    /// Intel Macs, or non-40L checkpoints.
    #[default]
    Auto,
    /// Force 100% lossless FP16 weights on ANE (`~3.56 GB`).
    Fp16,
    /// Force per-channel INT8 weights on ANE (`~1.78 GB`; shared_expert remains lossless FP16).
    Int8,
    /// Disable ANE acceleration completely (100% native GPU).
    Off,
}

impl fmt::Display for AnePrefillPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Off => "off",
        })
    }
}

impl FromStr for AnePrefillPolicy {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "true" | "1" | "on" => Ok(Self::Auto),
            "fp16" | "lossless" => Ok(Self::Fp16),
            "int8" | "i8" => Ok(Self::Int8),
            "off" | "false" | "0" | "none" | "disabled" => Ok(Self::Off),
            other => Err(format!(
                "invalid ANE prefill policy `{other}` (expected auto|fp16|int8|off)"
            )),
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::{
        path::{Path, PathBuf},
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::Instant,
    };

    use tensa_ane::{
        DirectClient, DirectModel, DirectRequest, DirectSurface, DirectZeroCopySurface,
        merge_mil_text_program,
    };
    use tensa_metal::{MetalBuffer, MetalContext, MetalResidencySet};
    use tensa_qwen4::engine::{
        DefaultBackend, EngineError, ModelCache, ModelLoadOptions, PendingPrefillAccelerator,
        PrefillAccelerator, PrefillAcceleratorFactory, Qwen4Config, Qwen4PrefillContext, Result,
        Scratch, TextConfig,
    };
    use tensa_qwen4_backend::{
        Backend, CommandList, DeviceBuffer, DeviceView, Placement, SafetensorsRepo,
    };

    use super::{
        AneLaneTelemetry, AnePrefillPolicy,
        kernels::HeteroPipelines,
        mil_graphs::{build_attn_pre_func, build_mlp_pre_func, checkpoint_fingerprint},
    };

    pub(super) const S: usize = 512;
    pub(super) const SUPER_MOE_S: usize = 2 * S;
    pub(super) const D: usize = 2048;
    pub(super) const H: usize = 512;
    pub(super) const HC: usize = 4;
    pub(super) const HD: usize = HC * D;
    pub(super) const LOW: usize = 256;
    pub(super) const V: usize = 4096;
    pub(super) const GDN_IN_OC: usize = 12352;
    pub(super) const QSA_IN_OC: usize = 9856;
    pub(super) const QSA_IDX_OC: usize = 640;
    pub(super) const ATTN_OUT_GDN_CH: usize = HC + GDN_IN_OC;
    pub(super) const ATTN_OUT_QSA_CH: usize = HC + QSA_IN_OC;
    pub(super) const MLP_IN_CH: usize = HD + HC + V;
    pub(super) const MLP_OUT_CH: usize = HD + HC + D + D;
    pub(super) const PROCS_PER_HANDLE: usize = 10;
    pub(super) const HETERO_WINDOW_UNITS: usize = 8;

    const GIB: u64 = 1024 * 1024 * 1024;
    const AUTO_FP16_MIN_WORKING_SET: u64 = 36 * GIB;
    const AUTO_INT8_MIN_WORKING_SET: u64 = 24 * GIB;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum WeightMode {
        Fp16,
        Int8,
    }

    impl WeightMode {
        pub(super) const fn tag(self) -> &'static str {
            match self {
                Self::Fp16 => "fp16",
                Self::Int8 => "int8",
            }
        }
    }

    fn effective_policy(policy: AnePrefillPolicy) -> AnePrefillPolicy {
        if policy != AnePrefillPolicy::Auto {
            return policy;
        }
        if let Ok(raw) = std::env::var("TENSA_ANE_PREFILL") {
            match raw.parse::<AnePrefillPolicy>() {
                Ok(parsed) => return parsed,
                Err(err) => {
                    tracing::warn!(%err, raw, "ignoring invalid TENSA_ANE_PREFILL; using auto");
                }
            }
        }
        AnePrefillPolicy::Auto
    }

    fn ane_s_from_env() -> usize {
        match std::env::var("TENSA_ANE_PREFILL_CHUNK")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("512") => S,
            _ => SUPER_MOE_S,
        }
    }

    fn detect_prefix_and_fold(repo: &SafetensorsRepo) -> Result<(String, bool)> {
        if repo
            .meta("language_model.model.embed_tokens.weight")
            .is_some()
        {
            let has_ple_shards = repo
                .meta(
                    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
                )
                .is_some();
            return Ok(("language_model.model.".to_owned(), has_ple_shards));
        }
        if repo
            .meta("model.language_model.embed_tokens.weight")
            .is_some()
        {
            return Ok(("model.language_model.".to_owned(), true));
        }
        if repo.meta("model.embed_tokens.weight").is_some() {
            return Ok(("model.".to_owned(), false));
        }
        Err(EngineError::InvalidConfig(
            "could not detect Qwen4 tensor prefix in safetensors repo".to_owned(),
        ))
    }

    fn alloc_raw_surfaces(num_slots: usize, elems: usize) -> Result<Vec<DirectSurface>> {
        let mut v = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            v.push(DirectSurface::new_f16(elems).map_err(EngineError::InvalidInput)?);
        }
        Ok(v)
    }

    fn wrap_zero_copy(
        surfaces: Vec<DirectSurface>,
        ctx: &MetalContext,
    ) -> Result<Vec<DirectZeroCopySurface>> {
        let mut v = Vec::with_capacity(surfaces.len());
        for surf in surfaces {
            v.push(
                DirectZeroCopySurface::from_surface(surf, ctx).map_err(EngineError::InvalidInput)?,
            );
        }
        Ok(v)
    }

    fn map_proc_slots(
        model: &DirectModel,
        proc_idx: usize,
        ins: &[DirectSurface],
        outs: &[DirectSurface],
    ) -> Result<Vec<DirectRequest>> {
        let mut v = Vec::with_capacity(ins.len());
        for (inp, out) in ins.iter().zip(outs) {
            v.push(
                model
                    .map_proc(proc_idx, inp, out)
                    .map_err(EngineError::InvalidInput)?,
            );
        }
        Ok(v)
    }

    struct UnboundAneState {
        client: DirectClient,
        attn_in: Vec<DirectSurface>,
        attn_out_gdn: Vec<DirectSurface>,
        attn_out_qsa: Vec<DirectSurface>,
        mlp_in: Vec<DirectSurface>,
        mlp_out: Vec<DirectSurface>,
        attn_reqs: Vec<Vec<DirectRequest>>,
        mlp_reqs: Vec<Vec<DirectRequest>>,
        models: Vec<DirectModel>,
    }

    pub(super) struct BoundState {
        pub(super) client: DirectClient,
        pub(super) pipes: HeteroPipelines,
        pub(super) attn_in: Vec<DirectZeroCopySurface>,
        pub(super) attn_out_gdn: Vec<DirectZeroCopySurface>,
        pub(super) attn_out_qsa: Vec<DirectZeroCopySurface>,
        pub(super) mlp_in: Vec<DirectZeroCopySurface>,
        pub(super) mlp_out: Vec<DirectZeroCopySurface>,
        pub(super) scratch1024: Scratch<MetalContext>,
        pub(super) h_window: Vec<MetalBuffer>,
        pub(super) attn_reqs: Vec<Vec<DirectRequest>>,
        pub(super) mlp_reqs: Vec<Vec<DirectRequest>>,
        pub(super) _models: Vec<DirectModel>,
        pub(super) _residency: Option<MetalResidencySet>,
    }

    impl std::fmt::Debug for BoundState {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("BoundState")
                .field("layers", &self.attn_reqs.len())
                .field("handles", &self._models.len())
                .finish_non_exhaustive()
        }
    }

    /// Out-of-tree [`PrefillAcceleratorFactory`] wiring 40-layer Direct ANE+Metal prefill into
    /// `Qwen4Model::from_dir_on_with_accelerator` or `tensa_server_builtins::Qwen4`.
    #[derive(Debug, Clone)]
    pub struct AnePrefillFactory {
        policy: AnePrefillPolicy,
        cache_root: Option<PathBuf>,
        telemetry: Arc<AneLaneTelemetry>,
    }

    impl AnePrefillFactory {
        /// Creates a factory with the given [`AnePrefillPolicy`] (`Auto` by default).
        #[must_use]
        pub fn new(policy: AnePrefillPolicy) -> Self {
            Self {
                policy,
                cache_root: None,
                telemetry: Arc::new(AneLaneTelemetry::new()),
            }
        }

        /// Attaches an external shared [`AneLaneTelemetry`] handle for dual-lane coordination and
        /// live Studio/HTTP telemetry.
        #[must_use]
        pub fn with_telemetry(mut self, telemetry: Arc<AneLaneTelemetry>) -> Self {
            self.telemetry = telemetry;
            self
        }

        /// Returns the shared [`AneLaneTelemetry`] handle attached to this factory.
        #[must_use]
        pub fn telemetry(&self) -> Arc<AneLaneTelemetry> {
            Arc::clone(&self.telemetry)
        }

        /// Overrides the persistent disk cache directory for compiled ANE handles.
        #[must_use]
        pub fn with_cache_root(mut self, path: impl Into<PathBuf>) -> Self {
            self.cache_root = Some(path.into());
            self
        }

        fn resolve_cache_root(&self) -> Option<PathBuf> {
            self.cache_root
                .clone()
                .or_else(|| std::env::var_os("TENSA_ANE_CACHE").map(PathBuf::from))
                .or_else(|| {
                    std::env::var_os("HOME")
                        .map(PathBuf::from)
                        .map(|h| h.join(".cache/tensa/optimized/ane-hetero-v1"))
                })
        }
    }

    impl Default for AnePrefillFactory {
        fn default() -> Self {
            Self::new(AnePrefillPolicy::Auto)
        }
    }

    fn resolve_weight_mode(
        policy: AnePrefillPolicy,
        tc: &TextConfig,
        opts: &ModelLoadOptions,
    ) -> Result<WeightMode> {
        let eff = effective_policy(policy);
        if eff == AnePrefillPolicy::Off {
            return Err(EngineError::InvalidConfig("ANE prefill disabled by policy".to_owned()));
        }
        let shape_ok = tc.hidden_size == D as u32
            && tc.hc_count == HC as u32
            && tc.hc_lowrank_dim == LOW as u32
            && tc.shared_expert_intermediate_size == H as u32
            && tc.num_experts_per_tok == 8
            && tc.num_hidden_layers == 40;
        if !shape_ok {
            return Err(EngineError::InvalidConfig(format!(
                "checkpoint geometry is not 40-layer Qwen4-35B-A3B (layers={}, hidden_size={})",
                tc.num_hidden_layers, tc.hidden_size
            )));
        }
        if !DirectClient::is_available() {
            return Err(EngineError::InvalidConfig(
                "AppleNeuralEngine private classes/selectors unavailable on this host".to_owned(),
            ));
        }
        match eff {
            AnePrefillPolicy::Off => {
                Err(EngineError::InvalidConfig("ANE prefill disabled".to_owned()))
            }
            AnePrefillPolicy::Fp16 => Ok(WeightMode::Fp16),
            AnePrefillPolicy::Int8 => Ok(WeightMode::Int8),
            AnePrefillPolicy::Auto => {
                if opts.expert_cache_mib.is_some() {
                    return Err(EngineError::InvalidConfig(
                        "ANE prefill auto-skipped when expert slab cache is active".to_owned(),
                    ));
                }
                let probe = MetalContext::open().map_err(|e| {
                    EngineError::InvalidConfig(format!("failed to probe Metal device caps: {e}"))
                })?;
                if probe.caps().has_matrix_units {
                    return Err(EngineError::InvalidConfig(
                        "ANE prefill auto-skipped on Metal 4 NAX GPU".to_owned(),
                    ));
                }
                let ws = probe.recommended_max_working_set_bytes();
                if ws >= AUTO_FP16_MIN_WORKING_SET {
                    Ok(WeightMode::Fp16)
                } else if ws >= AUTO_INT8_MIN_WORKING_SET {
                    Ok(WeightMode::Int8)
                } else {
                    Err(EngineError::InvalidConfig(format!(
                        "ANE prefill auto-skipped: recommended working set {} GiB < 24 GiB",
                        ws / GIB
                    )))
                }
            }
        }
    }

    impl PrefillAcceleratorFactory<DefaultBackend> for AnePrefillFactory {
        fn name(&self) -> &'static str {
            "tensa-ane"
        }

        fn spawn_load(
            &self,
            model_dir: &Path,
            config: &Qwen4Config,
            opts: &ModelLoadOptions,
        ) -> PendingPrefillAccelerator<DefaultBackend> {
            let policy = self.policy;
            let cache_root = self.resolve_cache_root();
            let telemetry = Arc::clone(&self.telemetry);
            let model_dir = model_dir.to_path_buf();
            let tc = config.text_config.clone();
            let opts = opts.clone();

            std::thread::spawn(move || {
                let mode = resolve_weight_mode(policy, &tc, &opts)?;
                let cache_root = cache_root.ok_or_else(|| {
                    EngineError::InvalidConfig(
                        "unable to determine ANE cache directory (set HOME or TENSA_ANE_CACHE)"
                            .to_owned(),
                    )
                })?;
                let repo = SafetensorsRepo::open(&model_dir)?;
                let (root_pfx, fold_one) = detect_prefix_and_fold(&repo)?;
                let accel = HeteroAneAccelerator::load_ane_handles(
                    &repo,
                    &root_pfx,
                    fold_one,
                    &tc,
                    mode,
                    &cache_root,
                    telemetry,
                )?;
                Ok(Box::new(accel) as Box<dyn PrefillAccelerator<DefaultBackend>>)
            })
        }
    }

    /// Loaded 40-layer Direct `IOSurface` zero-copy ANE+Metal prefill accelerator.
    pub struct HeteroAneAccelerator {
        mode: WeightMode,
        name: String,
        pub(super) ane_s: usize,
        pub(super) is_qsa: Vec<bool>,
        unbound: Mutex<Option<UnboundAneState>>,
        pub(super) bound: Mutex<Option<BoundState>>,
        pub(super) telemetry: Arc<AneLaneTelemetry>,
        pub(super) chunks_completed: AtomicUsize,
    }

    impl std::fmt::Debug for HeteroAneAccelerator {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("HeteroAneAccelerator")
                .field("name", &self.name)
                .field("ane_s", &self.ane_s)
                .field("chunks_completed", &self.chunks_completed.load(Ordering::Relaxed))
                .finish_non_exhaustive()
        }
    }

    impl HeteroAneAccelerator {
        pub(super) const fn min_units(&self) -> usize {
            if self.ane_s == SUPER_MOE_S { 2 } else { 3 }
        }

        #[allow(clippy::too_many_lines)]
        fn load_ane_handles(
            repo: &SafetensorsRepo,
            root_pfx: &str,
            fold_one: bool,
            tc: &TextConfig,
            mode: WeightMode,
            cache_root: &Path,
            telemetry: Arc<AneLaneTelemetry>,
        ) -> Result<Self> {
            #[derive(Clone, Copy)]
            enum HandleKind {
                GdnAttn,
                QsaAttn,
                MlpPre,
            }
            struct HandleJob {
                kind: HandleKind,
                key: String,
                layers: Vec<usize>,
            }

            let t0 = Instant::now();
            let n_layers = tc.num_hidden_layers;
            let is_qsa: Vec<bool> = (0..n_layers).map(|i| tc.is_full_attention(i)).collect();
            let gdn_layers: Vec<usize> = (0..n_layers).filter(|&i| !is_qsa[i]).collect();
            let qsa_layers: Vec<usize> = (0..n_layers).filter(|&i| is_qsa[i]).collect();
            if gdn_layers.len() != 30 || qsa_layers.len() != 10 {
                return Err(EngineError::InvalidConfig(format!(
                    "hetero ANE expects 30 GDN + 10 QSA layers, got {} + {}",
                    gdn_layers.len(),
                    qsa_layers.len()
                )));
            }

            let ane_s = ane_s_from_env();
            let num_slots = if ane_s == SUPER_MOE_S { 3 } else { 6 };
            let fp = checkpoint_fingerprint(repo, root_pfx, fold_one, tc);
            let cache_dir = cache_root.join(format!("hetero-3d-v5-{fp}-{}-s{ane_s}", mode.tag()));
            let eps = tc.rms_norm_eps;

            let attn_in = alloc_raw_surfaces(num_slots, HD * ane_s)?;
            let attn_out_gdn = alloc_raw_surfaces(num_slots, ATTN_OUT_GDN_CH * ane_s)?;
            let attn_out_qsa = alloc_raw_surfaces(num_slots, ATTN_OUT_QSA_CH * ane_s)?;
            let mlp_in = alloc_raw_surfaces(num_slots, MLP_IN_CH * ane_s)?;
            let mlp_out = alloc_raw_surfaces(num_slots, MLP_OUT_CH * ane_s)?;

            let mut jobs: Vec<HandleJob> = Vec::with_capacity(8);
            for (gi, chunk) in gdn_layers.chunks(PROCS_PER_HANDLE).enumerate() {
                jobs.push(HandleJob {
                    kind: HandleKind::GdnAttn,
                    key: format!("gdn_attn_c{gi}_n{}", chunk.len()),
                    layers: chunk.to_vec(),
                });
            }
            jobs.push(HandleJob {
                kind: HandleKind::QsaAttn,
                key: format!("qsa_attn_c0_n{}", qsa_layers.len()),
                layers: qsa_layers,
            });
            let all_layers: Vec<usize> = (0..n_layers).collect();
            for (mi, chunk) in all_layers.chunks(PROCS_PER_HANDLE).enumerate() {
                jobs.push(HandleJob {
                    kind: HandleKind::MlpPre,
                    key: format!("mlp_pre_c{mi}_n{}", chunk.len()),
                    layers: chunk.to_vec(),
                });
            }

            const WORKERS: usize = 2;
            let next_job = AtomicUsize::new(0);
            let results: Mutex<Vec<Option<Result<DirectModel>>>> =
                Mutex::new((0..jobs.len()).map(|_| None).collect());
            let jobs_ref = &jobs;
            let is_qsa_ref = &is_qsa;
            let cache_dir_ref = &cache_dir;
            let results_ref = &results;
            let next_job_ref = &next_job;

            let t_open = Instant::now();
            std::thread::scope(|scope| {
                for _ in 0..WORKERS.min(jobs_ref.len()) {
                    scope.spawn(move || {
                        loop {
                            let ji = next_job_ref.fetch_add(1, Ordering::Relaxed);
                            if ji >= jobs_ref.len() {
                                break;
                            }
                            let job = &jobs_ref[ji];
                            let res = DirectModel::open(
                                Some(cache_dir_ref),
                                &job.key,
                                job.layers.len(),
                                || {
                                    let mut funcs = Vec::with_capacity(job.layers.len());
                                    for (pi, &li) in job.layers.iter().enumerate() {
                                        let pfx = format!("p{pi:02}_");
                                        let func = match job.kind {
                                            HandleKind::GdnAttn => build_attn_pre_func(
                                                repo, root_pfx, li, false, fold_one, eps, mode,
                                                ane_s, &pfx,
                                            )?,
                                            HandleKind::QsaAttn => build_attn_pre_func(
                                                repo, root_pfx, li, true, fold_one, eps, mode,
                                                ane_s, &pfx,
                                            )?,
                                            HandleKind::MlpPre => build_mlp_pre_func(
                                                repo,
                                                root_pfx,
                                                li,
                                                is_qsa_ref[li],
                                                fold_one,
                                                eps,
                                                mode,
                                                ane_s,
                                                &pfx,
                                            )?,
                                        };
                                        funcs.push(func);
                                    }
                                    merge_mil_text_program(&funcs)
                                },
                            )
                            .map_err(EngineError::InvalidInput);
                            if let Ok(mut guard) = results_ref.lock() {
                                guard[ji] = Some(res);
                            }
                        }
                    });
                }
            });
            let open_s = t_open.elapsed().as_secs_f64();

            let mut loaded_models: Vec<DirectModel> = Vec::with_capacity(jobs.len());
            let mut results_vec = results.into_inner().map_err(|_| {
                EngineError::InvalidInput("ANE loader results mutex poisoned".to_owned())
            })?;
            let (mut cached_hits, mut compile_ms, mut load_ms) = (0usize, 0.0f64, 0.0f64);
            for (ji, slot) in results_vec.drain(..).enumerate() {
                let model = slot.ok_or_else(|| {
                    EngineError::InvalidInput(format!("ANE worker missing job {ji}"))
                })??;
                let st = model.stats();
                cached_hits += usize::from(st.cached);
                compile_ms += st.compile_ms;
                load_ms += st.load_ms;
                loaded_models.push(model);
            }

            let t_map = Instant::now();
            let mut attn_reqs: Vec<Vec<DirectRequest>> = (0..n_layers).map(|_| Vec::new()).collect();
            let mut mlp_reqs: Vec<Vec<DirectRequest>> = (0..n_layers).map(|_| Vec::new()).collect();
            for (job, model) in jobs.iter().zip(&loaded_models) {
                match job.kind {
                    HandleKind::GdnAttn => {
                        for (pi, &li) in job.layers.iter().enumerate() {
                            attn_reqs[li] = map_proc_slots(model, pi, &attn_in, &attn_out_gdn)?;
                        }
                    }
                    HandleKind::QsaAttn => {
                        for (pi, &li) in job.layers.iter().enumerate() {
                            attn_reqs[li] = map_proc_slots(model, pi, &attn_in, &attn_out_qsa)?;
                        }
                    }
                    HandleKind::MlpPre => {
                        for (pi, &li) in job.layers.iter().enumerate() {
                            mlp_reqs[li] = map_proc_slots(model, pi, &mlp_in, &mlp_out)?;
                        }
                    }
                }
            }
            let client = DirectClient::new().map_err(EngineError::InvalidInput)?;
            let map_s = t_map.elapsed().as_secs_f64();

            tracing::info!(
                mode = mode.tag(),
                ane_s,
                workers = WORKERS,
                handles = loaded_models.len(),
                cached = cached_hits,
                compile_s = format_args!("{:.2}", compile_ms / 1000.0),
                load_ms = format_args!("{:.1}", load_ms),
                open_s = format_args!("{open_s:.2}"),
                map_s = format_args!("{map_s:.2}"),
                total_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
                "loaded 40-layer Direct ANE handles (unbound)"
            );

            Ok(Self {
                mode,
                name: format!("ane-{}-s{ane_s}", mode.tag()),
                ane_s,
                is_qsa,
                unbound: Mutex::new(Some(UnboundAneState {
                    client,
                    attn_in,
                    attn_out_gdn,
                    attn_out_qsa,
                    mlp_in,
                    mlp_out,
                    attn_reqs,
                    mlp_reqs,
                    models: loaded_models,
                })),
                bound: Mutex::new(None),
                telemetry,
                chunks_completed: AtomicUsize::new(0),
            })
        }

        fn bind_to_context(&self, ctx: &Qwen4PrefillContext<'_, MetalContext>) -> Result<()> {
            let mut bound_guard = self.bound.lock().map_err(|_| {
                EngineError::InvalidInput("HeteroAneAccelerator bound mutex poisoned".to_owned())
            })?;
            if bound_guard.is_some() {
                return Ok(());
            }
            let unbound = self
                .unbound
                .lock()
                .map_err(|_| {
                    EngineError::InvalidInput(
                        "HeteroAneAccelerator unbound mutex poisoned".to_owned(),
                    )
                })?
                .take()
                .ok_or_else(|| {
                    EngineError::InvalidInput("ANE handles already consumed".to_owned())
                })?;

            let metal = ctx.backend();
            let tc = &ctx.config().text_config;
            let pipes = HeteroPipelines::compile(metal)?;
            let attn_in = wrap_zero_copy(unbound.attn_in, metal)?;
            let attn_out_gdn = wrap_zero_copy(unbound.attn_out_gdn, metal)?;
            let attn_out_qsa = wrap_zero_copy(unbound.attn_out_qsa, metal)?;
            let mlp_in = wrap_zero_copy(unbound.mlp_in, metal)?;
            let mlp_out = wrap_zero_copy(unbound.mlp_out, metal)?;
            let scratch1024 = Scratch::with_max_ctx_and_vocab(metal, tc, SUPER_MOE_S as u32, 1, 1)?;
            let mut h_window = Vec::with_capacity(HETERO_WINDOW_UNITS);
            for _ in 0..HETERO_WINDOW_UNITS {
                h_window.push(metal.alloc_buffer(HD * self.ane_s * 2, Placement::Device)?);
            }

            let residency = {
                let mut bufs: Vec<&MetalBuffer> = Vec::with_capacity(
                    attn_in.len() * 5 + h_window.len() + 1,
                );
                for zc in attn_in
                    .iter()
                    .chain(&attn_out_gdn)
                    .chain(&attn_out_qsa)
                    .chain(&mlp_in)
                    .chain(&mlp_out)
                {
                    bufs.push(zc.metal_buffer());
                }
                for hw in &h_window {
                    bufs.push(hw);
                }
                bufs.push(scratch1024.arena.buffer());
                metal.wire_buffers(&bufs).ok()
            };

            *bound_guard = Some(BoundState {
                client: unbound.client,
                pipes,
                attn_in,
                attn_out_gdn,
                attn_out_qsa,
                mlp_in,
                mlp_out,
                scratch1024,
                h_window,
                attn_reqs: unbound.attn_reqs,
                mlp_reqs: unbound.mlp_reqs,
                _models: unbound.models,
                _residency: residency,
            });
            tracing::info!(
                mode = self.mode.tag(),
                ane_s = self.ane_s,
                "bound zero-copy IOSurface<->Metal buffers and MTLResidencySet to Qwen4 context"
            );
            Ok(())
        }
    }

    impl PrefillAccelerator<DefaultBackend> for HeteroAneAccelerator {
        fn name(&self) -> &str {
            &self.name
        }

        fn min_window_chunks(&self) -> usize {
            self.min_units() * (self.ane_s / S)
        }

        fn validate_model(&self, ctx: &Qwen4PrefillContext<'_, DefaultBackend>) -> Result<()> {
            if ctx.has_runtime_blocker() {
                return Err(EngineError::InvalidConfig(
                    "ANE prefill incompatible with active runtime blocker (LoRA / expert cache)"
                        .to_owned(),
                ));
            }
            if !ctx.all_raw_routed_moe() {
                return Err(EngineError::InvalidConfig(
                    "ANE prefill requires raw 4-bit routed MoE weights on all layers".to_owned(),
                ));
            }
            if !ctx.kernels().prefer_grouped_moe(S as u32) {
                return Err(EngineError::InvalidConfig(
                    "backend launch tuning disables grouped MoE at S=512".to_owned(),
                ));
            }
            if ctx.layer_count() != self.is_qsa.len() {
                return Err(EngineError::InvalidConfig(format!(
                    "ANE layer count {} != model layer count {}",
                    self.is_qsa.len(),
                    ctx.layer_count()
                )));
            }
            for (li, &expect_qsa) in self.is_qsa.iter().enumerate() {
                if ctx.is_qsa_layer(li) != expect_qsa {
                    return Err(EngineError::InvalidConfig(format!(
                        "ANE mixer mismatch at layer {li}"
                    )));
                }
                let expected_dim = if expect_qsa { QSA_IN_OC } else { GDN_IN_OC } as u32;
                let actual_dim = ctx.layer_in_proj_out_dim(li).unwrap_or(0);
                if actual_dim != expected_dim {
                    return Err(EngineError::InvalidConfig(format!(
                        "layer {li} in_proj out_dim {actual_dim} != {expected_dim}"
                    )));
                }
            }
            self.bind_to_context(ctx)
        }

        fn warmup_page_in(&self, ctx: &Qwen4PrefillContext<'_, DefaultBackend>) -> Result<bool> {
            let t0 = Instant::now();
            let metal = ctx.backend();
            let mut bound_guard = self.bound.lock().map_err(|_| {
                EngineError::InvalidInput("HeteroAneAccelerator bound mutex poisoned".to_owned())
            })?;
            let Some(st) = bound_guard.as_mut() else {
                return Ok(false);
            };

            let mut id_buf = metal.alloc_buffer(4, Placement::Host)?;
            id_buf.write_slice(&[0i32])?;
            let sink = st
                .scratch1024
                .arena
                .view(st.scratch1024.sample_probs_dummy)?;
            let embed_out = st.scratch1024.arena.view(st.scratch1024.h_stream)?;

            let mut b = metal.begin_concurrent_batch(true)?;
            ctx.encode_embed_chunk(&mut b, id_buf.view(), embed_out, 1)?;
            let mut page_in_err: Option<EngineError> = None;
            ctx.for_each_routed_weight_buffer(|buf| {
                if page_in_err.is_none()
                    && let Err(e) = st.pipes.encode_page_in_buf(&mut b, buf, sink)
                {
                    page_in_err = Some(e);
                }
            });
            if let Some(err) = page_in_err {
                return Err(err);
            }
            b.barrier()?;
            for hw in &st.h_window {
                st.pipes.encode_zero_bytes(&mut b, hw.view(), hw.len_bytes())?;
            }
            for zc in st
                .attn_in
                .iter()
                .chain(&st.attn_out_gdn)
                .chain(&st.attn_out_qsa)
                .chain(&st.mlp_in)
                .chain(&st.mlp_out)
            {
                st.pipes
                    .encode_zero_bytes(&mut b, zc.metal_view(), zc.metal_buffer().len_bytes())?;
            }
            for slot in [
                st.scratch1024.mixed_in,
                st.scratch1024.moe_logits,
                st.scratch1024.moe_top_idx,
                st.scratch1024.moe_top_w,
                st.scratch1024.moe_inter,
                st.scratch1024.moe_expert_offsets,
                st.scratch1024.moe_sorted_slots,
                st.scratch1024.moe_expert_out,
            ] {
                let v = st.scratch1024.arena.view(slot)?;
                st.pipes.encode_zero_bytes(&mut b, v, v.len_bytes())?;
            }
            b.commit_and_wait()?;
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t_ane = Instant::now();
            let gdn_layers: Vec<usize> = (0..self.is_qsa.len())
                .filter(|&i| !self.is_qsa[i])
                .collect();
            let qsa_layers: Vec<usize> =
                (0..self.is_qsa.len()).filter(|&i| self.is_qsa[i]).collect();
            for chunk in gdn_layers.chunks(PROCS_PER_HANDLE) {
                if let Some(&li) = chunk.first() {
                    let _ = st.attn_reqs[li][0]
                        .eval_direct(&mut st.client)
                        .map_err(EngineError::InvalidInput)?;
                }
            }
            if let Some(&li) = qsa_layers.first() {
                let _ = st.attn_reqs[li][0]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            for li in (0..self.is_qsa.len()).step_by(PROCS_PER_HANDLE) {
                let _ = st.mlp_reqs[li][0]
                    .eval_direct(&mut st.client)
                    .map_err(EngineError::InvalidInput)?;
            }
            let ane_ms = t_ane.elapsed().as_secs_f64() * 1e3;
            tracing::info!(
                gpu_page_in_ms = format_args!("{gpu_ms:.1}"),
                ane_page_in_ms = format_args!("{ane_ms:.1}"),
                total_ms = format_args!("{:.1}", gpu_ms + ane_ms),
                "completed startup GPU residency + 8-handle ANE page-in"
            );
            Ok(true)
        }

        fn prefill_window(
            &self,
            ctx: &Qwen4PrefillContext<'_, DefaultBackend>,
            token_ids: &[i32],
            cache: &mut ModelCache<DefaultBackend>,
            scratch: &Scratch<DefaultBackend>,
            _ids_buf: &mut <DefaultBackend as Backend>::Buffer,
            prefill_h_buf: Option<&<DefaultBackend as Backend>::Buffer>,
            prev_chunk_last_h: Option<&<DefaultBackend as Backend>::Buffer>,
            had_prev_chunk_h: &mut bool,
            cancel: &AtomicBool,
        ) -> Result<usize> {
            self.prefill_windows(
                ctx,
                token_ids,
                cache,
                scratch,
                prefill_h_buf,
                prev_chunk_last_h,
                had_prev_chunk_h,
                cancel,
            )
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::{AnePrefillFactory, HeteroAneAccelerator};
#[cfg(target_os = "macos")]
use macos_impl::{
    BoundState, D, GDN_IN_OC, H, HC, HD, HETERO_WINDOW_UNITS, LOW, MLP_IN_CH, QSA_IDX_OC,
    QSA_IN_OC, S, SUPER_MOE_S, V, WeightMode,
};
