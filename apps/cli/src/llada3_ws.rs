//! Canonical `/v1/realtime/llada3*` router for `tensa-ane serve` featuring:
//! 1. Extended Thinker context capacity (`--llada3-max-seq`, default `32_768` tokens ~= 11+ min),
//! 2. **Idle Silence Pause** (`--llada3-idle-pause`, default `true`): once the session settles and
//!    all 8 AuT Left-8 history slots are pure digital silence (`0.0`), subsequent silent chunks
//!    consume 0 tokens and 0% GPU while waking up with 0 ms latency on the first non-zero chunk,
//! 3. **Seamless Rolling Session Rollover** (`--llada3-rollover-seq`, default `6_500` tokens): at
//!    natural conversational pauses once active context reaches the low-latency sweet-spot limit
//!    (or automatically as a hard safety net on `ContextExhausted`), transparently rebuilds a fresh
//!    `FullDuplexSession` carrying recent spoken turns in the system prompt so calls run
//!    indefinitely with latency locked in the fast `< 280 ms` zone.
//!
//! `POST /v1/realtime/llada3/chunk` and `POST /v1/realtime/llada3/wav` delegate directly to
//! `tensa_server_builtins::llada3_live::llada3_live_v1_router`.

use std::{
    collections::VecDeque,
    sync::{Arc, atomic::Ordering},
};

use axum::{
    Router,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    response::Response,
    routing::get,
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::StreamExt as _;
use serde::{Deserialize, Serialize};
use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, DecodeMode, DuplexChunkTelemetry, DuplexState, DuplexTurnEvent,
    FullDuplexConfig, INPUT_SAMPLE_RATE, Llada3Error, OUTPUT_SAMPLE_RATE,
};
use tensa_runtime::{AcquireOptions, ModelManager};
use tensa_server_builtins::llada3_live::{
    Llada3LiveRouterState, LoadedLlada3Live, llada3_live_v1_router,
};
use tokio::sync::mpsc;
use tracing::{info, warn};

/// Default Thinker KV/KDA context capacity for live WebSocket calls (`32_768` tokens ~= 11.4 min,
/// matching official `inclusionAI/LLaDA3.0-Live` `LLaDA3LiveDuplexSession(capacity=32768)`).
pub const DEFAULT_LLADA3_MAX_THINKER_SEQ: usize = 32_768;

/// Default soft rolling-compaction watermark (`6_500` tokens) keeping Apple Silicon MLA prefill
/// latency comfortably in the `< 280 ms` real-time sweet spot while enabling infinite calls.
pub const DEFAULT_LLADA3_ROLLOVER_SEQ: usize = 6_500;

/// Minimum allowed Thinker context capacity.
pub const MIN_LLADA3_MAX_THINKER_SEQ: usize = 4_096;

/// Maximum allowed Thinker context capacity (matches `thinker/config.json`).
pub const MAX_LLADA3_MAX_THINKER_SEQ: usize = 262_144;

/// Consecutive exact-zero silence chunks required before Idle Silence Pause engages (`8` chunks =
/// 3.2 s, guaranteeing all 8 `AuT Left-8` sliding history slots hold pure `0.0` silence).
const IDLE_SILENCE_SETTLE_CHUNKS: usize = 8;

/// Consecutive quiet chunks (`rms < QUIET_ROLLOVER_RMS`) required for a seamless soft rollover
/// (`4` chunks = 1.6 s natural conversational pause).
const SOFT_ROLLOVER_QUIET_CHUNKS: usize = 4;

const QUIET_ROLLOVER_RMS: f32 = 0.006;
const DIGITAL_SILENCE_EPS: f32 = 1e-7;
const MAX_MEMORY_TURNS: usize = 8;
const MAX_MEMORY_BYTES: usize = 640;

const MAX_SYSTEM_PROMPT_BYTES: usize = 8 * 1024;
const MAX_IDENT_BYTES: usize = 64;
const MAX_DELEGATION_TEXT_BYTES: usize = 4096;
const MAX_WS_FRAME_BYTES: usize = 128 * 1024;
const MAX_PCM_B64_BYTES: usize = 64 * 1024;
const MAX_DELEGATION_TOKENS: usize = 2048;

/// Shared state for the extended-context `WS /v1/realtime/llada3` endpoint.
#[derive(Debug, Clone)]
pub struct Llada3WsState {
    /// Shared model residency manager.
    pub models: ModelManager,
    /// Registered `LLaDA3.0-Live` model ID.
    pub model_id: String,
    /// Allocated Thinker context capacity in tokens per WS session.
    pub max_thinker_seq: usize,
    /// Soft rolling-compaction watermark (`0` disables soft rollover; hard fallback still active).
    pub rollover_seq: usize,
    /// Pause Thinker progression during settled digital silence (`0.0`) after 8 clean chunks.
    pub idle_pause: bool,
}

/// Builds the canonical `/v1/realtime/llada3*` router:
/// - `GET /v1/realtime/llada3` uses the extended-context infinite-call WS handler,
/// - `POST /v1/realtime/llada3/chunk` and `/v1/realtime/llada3/wav` delegate directly to upstream
///   `tensa_server_builtins::llada3_live::llada3_live_v1_router`.
pub fn llada3_canonical_router(state: Llada3WsState) -> Router {
    let upstream = llada3_live_v1_router(Llada3LiveRouterState {
        models: state.models.clone(),
        model_id: state.model_id.clone(),
    });
    Router::new()
        .route(
            "/v1/realtime/llada3",
            get(ws_llada3_realtime).with_state(state),
        )
        .route_service("/v1/realtime/llada3/chunk", upstream.clone().into_service())
        .route_service("/v1/realtime/llada3/wav", upstream.into_service())
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ClientWsMessage {
    Configure {
        #[serde(default)]
        decode_mode: Option<String>,
        #[serde(default)]
        speaker: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        system_prompt: Option<String>,
        #[serde(default)]
        max_thinker_seq: Option<usize>,
        #[serde(default)]
        rollover_seq: Option<usize>,
        #[serde(default)]
        idle_pause: Option<bool>,
    },
    AudioChunk {
        pcm_f32_b64: String,
    },
    BargeIn,
    DelegationResult {
        token_ids: Vec<u32>,
    },
    DelegationFeedback {
        text: String,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerWsMessage {
    SessionReady {
        model: String,
        precision: String,
        decode_mode: String,
        speakers: Vec<String>,
        default_speaker: String,
        default_system_prompt: String,
        sample_rate_in: usize,
        sample_rate_out: usize,
        chunk_samples: usize,
        max_thinker_seq: usize,
        rollover_seq: usize,
        idle_pause: bool,
    },
    StateChanged {
        from: String,
        to: String,
    },
    TextDelta {
        thinker_token_ids: Vec<u32>,
        talker_token_ids: Vec<u32>,
        spoken_text: String,
    },
    AudioFrame {
        utterance_epoch: u64,
        frame_index: usize,
        sample_rate: usize,
        pcm_f32_b64: String,
    },
    DelegationCall {
        payload: String,
    },
    BargeInCancelled {
        cancelled_epoch: u64,
        new_epoch: u64,
    },
    Telemetry(DuplexChunkTelemetry),
    ContextStatus {
        context_tokens: usize,
        rollover_seq: usize,
        max_thinker_seq: usize,
        idle_paused: bool,
        rollover_count: u64,
    },
    SessionRolledOver {
        rollover_count: u64,
        previous_tokens: usize,
        fresh_tokens: usize,
        memory_turns: usize,
        max_thinker_seq: usize,
        reason: String,
    },
    Error {
        message: String,
    },
}

struct ConfigurePayload {
    cfg: FullDuplexConfig,
    rollover_seq: usize,
    idle_pause: bool,
}

enum WorkerCmd {
    Configure(Box<ConfigurePayload>),
    AudioChunk(Vec<f32>),
    BargeIn,
    DelegationResult(Vec<u32>),
    DelegationFeedback(String),
}

/// Rolling memory + idle-pause state owned exclusively by the session's blocking GPU worker.
#[derive(Debug)]
struct RollingSessionTracker {
    base_cfg: FullDuplexConfig,
    default_system_prompt: String,
    rollover_seq: usize,
    idle_pause: bool,
    estimated_tokens: usize,
    consecutive_zero_chunks: usize,
    consecutive_quiet_chunks: usize,
    last_frames_emitted: usize,
    has_pending_delegation: bool,
    idle_paused: bool,
    total_chunks_seen: u64,
    rollover_count: u64,
    current_turn_buf: String,
    recent_assistant_turns: VecDeque<String>,
}

impl RollingSessionTracker {
    fn new(
        base_cfg: FullDuplexConfig,
        default_system_prompt: String,
        rollover_seq: usize,
        idle_pause: bool,
        initial_tokens: usize,
    ) -> Self {
        let effective_rollover = normalize_rollover_seq(rollover_seq, base_cfg.max_thinker_seq);
        Self {
            base_cfg,
            default_system_prompt,
            rollover_seq: effective_rollover,
            idle_pause,
            estimated_tokens: initial_tokens,
            consecutive_zero_chunks: 0,
            consecutive_quiet_chunks: 0,
            last_frames_emitted: 0,
            has_pending_delegation: false,
            idle_paused: false,
            total_chunks_seen: 0,
            rollover_count: 0,
            current_turn_buf: String::new(),
            recent_assistant_turns: VecDeque::with_capacity(MAX_MEMORY_TURNS + 1),
        }
    }

    fn reset_for_configure(
        &mut self,
        new_cfg: FullDuplexConfig,
        rollover_seq: usize,
        idle_pause: bool,
        initial_tokens: usize,
    ) {
        self.rollover_seq = normalize_rollover_seq(rollover_seq, new_cfg.max_thinker_seq);
        self.base_cfg = new_cfg;
        self.idle_pause = idle_pause;
        self.estimated_tokens = initial_tokens;
        self.consecutive_zero_chunks = 0;
        self.consecutive_quiet_chunks = 0;
        self.last_frames_emitted = 0;
        self.has_pending_delegation = false;
        self.idle_paused = false;
        self.current_turn_buf.clear();
        self.recent_assistant_turns.clear();
    }

    fn push_spoken_fragment(&mut self, fragment: &str) {
        if !fragment.is_empty() {
            self.current_turn_buf.push_str(fragment);
        }
    }

    fn flush_current_turn(&mut self) {
        let trimmed = self.current_turn_buf.trim();
        if trimmed.is_empty() {
            self.current_turn_buf.clear();
            return;
        }
        let clean = trimmed.replace(['\r', '\n'], " ");
        self.recent_assistant_turns.push_back(clean);
        self.current_turn_buf.clear();
        while self.recent_assistant_turns.len() > MAX_MEMORY_TURNS {
            self.recent_assistant_turns.pop_front();
        }
        let mut total_bytes: usize = self.recent_assistant_turns.iter().map(String::len).sum();
        while total_bytes > MAX_MEMORY_BYTES && self.recent_assistant_turns.len() > 1 {
            if let Some(dropped) = self.recent_assistant_turns.pop_front() {
                total_bytes = total_bytes.saturating_sub(dropped.len());
            }
        }
    }

    fn base_prompt(&self) -> &str {
        self.base_cfg
            .system_prompt
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_system_prompt)
    }

    fn build_rollover_config(&mut self) -> (FullDuplexConfig, usize) {
        self.flush_current_turn();
        let mut cfg = self.base_cfg.clone();
        let prompt = build_rolled_system_prompt(self.base_prompt(), &self.recent_assistant_turns);
        cfg.system_prompt = Some(prompt);
        (cfg, self.recent_assistant_turns.len())
    }

    fn can_idle_pause(&self, state: DuplexState, is_zero: bool) -> bool {
        self.idle_pause
            && is_zero
            && self.consecutive_zero_chunks >= IDLE_SILENCE_SETTLE_CHUNKS
            && self.last_frames_emitted == 0
            && !self.has_pending_delegation
            && !matches!(state, DuplexState::Response | DuplexState::Backchannel)
    }

    fn should_soft_rollover(&self, state: DuplexState) -> bool {
        self.rollover_seq > 0
            && self.estimated_tokens >= self.rollover_seq
            && self.consecutive_quiet_chunks >= SOFT_ROLLOVER_QUIET_CHUNKS
            && self.last_frames_emitted == 0
            && !self.has_pending_delegation
            && !matches!(state, DuplexState::Response | DuplexState::Backchannel)
    }

    fn context_status_msg(&self) -> ServerWsMessage {
        ServerWsMessage::ContextStatus {
            context_tokens: self.estimated_tokens,
            rollover_seq: self.rollover_seq,
            max_thinker_seq: self.base_cfg.max_thinker_seq,
            idle_paused: self.idle_paused,
            rollover_count: self.rollover_count,
        }
    }
}

fn clamp_max_thinker_seq(raw: usize) -> usize {
    raw.clamp(MIN_LLADA3_MAX_THINKER_SEQ, MAX_LLADA3_MAX_THINKER_SEQ)
}

fn normalize_rollover_seq(raw: usize, max_thinker_seq: usize) -> usize {
    if raw == 0 {
        0
    } else {
        raw.clamp(512, max_thinker_seq.saturating_sub(256).max(512))
    }
}

fn is_digital_silence(pcm: &[f32]) -> bool {
    pcm.iter().all(|&s| s.abs() < DIGITAL_SILENCE_EPS)
}

fn chunk_rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = pcm.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (pcm.len() as f64)).sqrt() as f32
}

fn estimate_prompt_tokens<B: tensa_core::Backend>(
    bundle: &tensa_llada3_live::Llada3LiveBundle<B>,
    prompt: &str,
) -> usize {
    // ChatML `<|im_start|>system\n ... <|im_end|>\n` + Beijing date line overhead (~32 tokens).
    bundle
        .encode_thinker_text(prompt)
        .map_or(180, |ids| ids.len())
        .saturating_add(36)
}

fn build_rolled_system_prompt(base_prompt: &str, turns: &VecDeque<String>) -> String {
    let trimmed_base = base_prompt.trim_end();
    if turns.is_empty() {
        return trimmed_base.to_owned();
    }
    let header =
        "\n\n[近期对话记忆（自动滚动压缩，请自然衔接当前对话，不要重复寒暄或提及重置）：\n";
    let footer = "]";
    let mut kept: Vec<&str> = Vec::new();
    let mut budget = MAX_SYSTEM_PROMPT_BYTES
        .saturating_sub(trimmed_base.len())
        .saturating_sub(header.len())
        .saturating_sub(footer.len());

    // Keep the most recent turns that fit safely within MAX_SYSTEM_PROMPT_BYTES.
    for turn in turns.iter().rev() {
        let entry_len = "- 助手刚才说：".len() + turn.len() + 1;
        if entry_len <= budget {
            kept.push(turn.as_str());
            budget -= entry_len;
        } else {
            break;
        }
    }
    if kept.is_empty() {
        return trimmed_base.to_owned();
    }
    kept.reverse();

    let mut out = String::with_capacity(MAX_SYSTEM_PROMPT_BYTES.min(trimmed_base.len() + 1024));
    out.push_str(trimmed_base);
    out.push_str(header);
    for turn in kept {
        out.push_str("- 助手刚才说：");
        out.push_str(turn);
        out.push('\n');
    }
    out.push_str(footer);
    out
}

fn decode_pcm_f32_chunk(b64: &str) -> Result<Vec<f32>, String> {
    if b64.len() > MAX_PCM_B64_BYTES {
        return Err(format!(
            "pcm_f32_b64 exceeds max allowed length ({MAX_PCM_B64_BYTES} bytes)"
        ));
    }
    let raw = BASE64
        .decode(b64)
        .map_err(|e| format!("invalid base64 PCM payload: {e}"))?;
    let expected = DUPLEX_CHUNK_SAMPLES * 4;
    if raw.len() != expected {
        return Err(format!(
            "expected {expected} PCM F32 bytes ({DUPLEX_CHUNK_SAMPLES} samples @ 16kHz), got {}",
            raw.len()
        ));
    }
    let mut pcm = Vec::with_capacity(DUPLEX_CHUNK_SAMPLES);
    for chunk in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err("PCM payload contains non-finite sample".to_owned());
        }
        pcm.push(v);
    }
    Ok(pcm)
}

fn encode_pcm_f32_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    BASE64.encode(bytes)
}

fn parse_decode_mode(raw: Option<&str>, fallback: DecodeMode) -> Result<DecodeMode, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(fallback),
        Some("ar") | Some("Ar") => Ok(DecodeMode::Ar),
        Some("self_spec") | Some("self-spec") | Some("SelfSpec") => Ok(DecodeMode::SelfSpec),
        Some(other) => Err(format!(
            "unsupported decode_mode `{other}` (expected `ar` or `self_spec`)"
        )),
    }
}

fn build_session_config(
    default_mode: DecodeMode,
    default_max_seq: usize,
    decode_mode: Option<&str>,
    speaker: Option<&str>,
    language: Option<&str>,
    system_prompt: Option<&str>,
    max_thinker_seq: Option<usize>,
) -> Result<FullDuplexConfig, String> {
    let mut cfg = FullDuplexConfig::default();
    cfg.decode_mode = parse_decode_mode(decode_mode, default_mode)?;
    cfg.max_thinker_seq = clamp_max_thinker_seq(max_thinker_seq.unwrap_or(default_max_seq));
    if let Some(spk) = speaker.map(str::trim).filter(|s| !s.is_empty()) {
        if spk.len() > MAX_IDENT_BYTES {
            return Err(format!("speaker exceeds {MAX_IDENT_BYTES} bytes"));
        }
        cfg.speaker = spk.to_owned();
    }
    if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
        if lang.len() > MAX_IDENT_BYTES {
            return Err(format!("language exceeds {MAX_IDENT_BYTES} bytes"));
        }
        if !lang.eq_ignore_ascii_case("auto") {
            cfg.language = Some(lang.to_lowercase());
        }
    }
    if let Some(prompt) = system_prompt {
        if prompt.len() > MAX_SYSTEM_PROMPT_BYTES {
            return Err(format!(
                "system_prompt exceeds {MAX_SYSTEM_PROMPT_BYTES} bytes"
            ));
        }
        if !prompt.trim().is_empty() {
            cfg.system_prompt = Some(prompt.to_owned());
        }
    }
    Ok(cfg)
}

fn map_event(ev: DuplexTurnEvent) -> ServerWsMessage {
    match ev {
        DuplexTurnEvent::StateChanged { from, to } => ServerWsMessage::StateChanged {
            from: format!("{from:?}"),
            to: format!("{to:?}"),
        },
        DuplexTurnEvent::TextDelta {
            thinker_token_ids,
            talker_token_ids,
            spoken_text,
        } => ServerWsMessage::TextDelta {
            thinker_token_ids,
            talker_token_ids,
            spoken_text,
        },
        DuplexTurnEvent::AudioFrame {
            utterance_epoch,
            frame_index,
            pcm_24k,
        } => ServerWsMessage::AudioFrame {
            utterance_epoch,
            frame_index,
            sample_rate: OUTPUT_SAMPLE_RATE,
            pcm_f32_b64: encode_pcm_f32_b64(&pcm_24k),
        },
        DuplexTurnEvent::DelegationCall { payload } => ServerWsMessage::DelegationCall { payload },
        DuplexTurnEvent::BargeInCancelled {
            cancelled_epoch,
            new_epoch,
        } => ServerWsMessage::BargeInCancelled {
            cancelled_epoch,
            new_epoch,
        },
        DuplexTurnEvent::Telemetry(t) => ServerWsMessage::Telemetry(t),
        _ => ServerWsMessage::Error {
            message: "unsupported duplex event variant".to_owned(),
        },
    }
}

fn perform_rollover<B: tensa_core::Backend>(
    bundle: &tensa_llada3_live::Llada3LiveBundle<B>,
    session: &mut tensa_llada3_live::FullDuplexSession<B>,
    tracker: &mut RollingSessionTracker,
    cancel_slot_worker: &Arc<std::sync::Mutex<Arc<std::sync::atomic::AtomicBool>>>,
    ev_tx: &mpsc::Sender<ServerWsMessage>,
    reason: &str,
) -> Result<(), String> {
    let prev_tokens = tracker.estimated_tokens;
    let (rolled_cfg, memory_turns) = tracker.build_rollover_config();
    let fresh_prompt = rolled_cfg
        .system_prompt
        .as_deref()
        .unwrap_or(&tracker.default_system_prompt)
        .to_owned();
    let fresh_tokens = estimate_prompt_tokens(bundle, &fresh_prompt);
    let max_seq = rolled_cfg.max_thinker_seq;
    let new_sess = bundle
        .create_session(rolled_cfg)
        .map_err(|e| e.to_string())?;
    if let Ok(mut guard) = cancel_slot_worker.lock() {
        *guard = new_sess.cancel_handle();
    }
    *session = new_sess;
    tracker.rollover_count += 1;
    tracker.estimated_tokens = fresh_tokens;
    tracker.consecutive_zero_chunks = 0;
    tracker.consecutive_quiet_chunks = 0;
    tracker.last_frames_emitted = 0;
    tracker.idle_paused = false;
    info!(
        rollover_count = tracker.rollover_count,
        prev_tokens,
        fresh_tokens,
        memory_turns,
        reason,
        "rolled over LLaDA3.0-Live session seamlessly"
    );
    let _ = ev_tx.blocking_send(ServerWsMessage::SessionRolledOver {
        rollover_count: tracker.rollover_count,
        previous_tokens: prev_tokens,
        fresh_tokens,
        memory_turns,
        max_thinker_seq: max_seq,
        reason: reason.to_owned(),
    });
    Ok(())
}

async fn ws_llada3_realtime(ws: WebSocketUpgrade, State(state): State<Llada3WsState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws_session(socket, state))
}

async fn handle_ws_session(mut socket: WebSocket, state: Llada3WsState) {
    let guard = match state
        .models
        .acquire(&state.model_id, AcquireOptions::default())
        .await
    {
        Ok(g) => g,
        Err(e) => {
            let _ = send_ws_json(
                &mut socket,
                &ServerWsMessage::Error {
                    message: e.to_string(),
                },
            )
            .await;
            return;
        }
    };
    let Some(loaded) = guard.downcast_ref::<LoadedLlada3Live>() else {
        let _ = send_ws_json(
            &mut socket,
            &ServerWsMessage::Error {
                message: "loaded model mismatch for llada3-live".to_owned(),
            },
        )
        .await;
        return;
    };

    let bundle = loaded.bundle();
    let decode_mode = loaded.decode_mode();
    let precision = loaded.precision();
    let default_max_seq = clamp_max_thinker_seq(state.max_thinker_seq);
    let default_rollover_seq = normalize_rollover_seq(state.rollover_seq, default_max_seq);
    let default_idle_pause = state.idle_pause;
    let vocab_limit = bundle.thinker_config().vocab_size as u32;
    let speakers: Vec<String> = bundle.talker_config().speakers.keys().cloned().collect();
    let default_speaker = bundle.talker_config().default_speaker.clone();
    let default_system_prompt = bundle.thinker_config().duplex.system_prompt.clone();

    let mut initial_cfg = FullDuplexConfig::default();
    initial_cfg.decode_mode = decode_mode;
    initial_cfg.max_thinker_seq = default_max_seq;
    let initial_cfg_clone = initial_cfg.clone();

    let bundle_init = Arc::clone(&bundle);
    let init_res =
        tokio::task::spawn_blocking(move || bundle_init.create_session(initial_cfg_clone)).await;
    let mut session = match init_res {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            let _ = send_ws_json(
                &mut socket,
                &ServerWsMessage::Error {
                    message: e.to_string(),
                },
            )
            .await;
            return;
        }
        Err(e) => {
            warn!(error = %e, "llada3-live session init task panicked");
            return;
        }
    };

    let ready_msg = ServerWsMessage::SessionReady {
        model: state.model_id.clone(),
        precision: format!("{precision:?}"),
        decode_mode: format!("{decode_mode:?}"),
        speakers: speakers.clone(),
        default_speaker: default_speaker.clone(),
        default_system_prompt: default_system_prompt.clone(),
        sample_rate_in: INPUT_SAMPLE_RATE,
        sample_rate_out: OUTPUT_SAMPLE_RATE,
        chunk_samples: DUPLEX_CHUNK_SAMPLES,
        max_thinker_seq: default_max_seq,
        rollover_seq: default_rollover_seq,
        idle_pause: default_idle_pause,
    };
    if send_ws_json(&mut socket, &ready_msg).await.is_err() {
        return;
    }

    let cancel_slot = Arc::new(std::sync::Mutex::new(session.cancel_handle()));
    let cancel_slot_worker = Arc::clone(&cancel_slot);
    let (cmd_tx, mut cmd_rx) = mpsc::channel::<WorkerCmd>(8);
    let (ev_tx, mut ev_rx) = mpsc::channel::<ServerWsMessage>(32);

    let model_id_worker = state.model_id.clone();
    let precision_str = format!("{precision:?}");
    let initial_tokens = estimate_prompt_tokens(&bundle, &default_system_prompt);

    let worker = tokio::task::spawn_blocking(move || {
        let mut tracker = RollingSessionTracker::new(
            initial_cfg,
            default_system_prompt.clone(),
            default_rollover_seq,
            default_idle_pause,
            initial_tokens,
        );

        while let Some(cmd) = cmd_rx.blocking_recv() {
            match cmd {
                WorkerCmd::Configure(payload) => {
                    let ConfigurePayload {
                        cfg: new_cfg,
                        rollover_seq,
                        idle_pause,
                    } = *payload;
                    let mode_str = format!("{:?}", new_cfg.decode_mode);
                    let seq_cap = new_cfg.max_thinker_seq;
                    let prompt_ref = new_cfg
                        .system_prompt
                        .as_deref()
                        .unwrap_or(&default_system_prompt)
                        .to_owned();
                    let cfg_clone = new_cfg.clone();
                    match bundle.create_session(new_cfg) {
                        Ok(new_sess) => {
                            if let Ok(mut guard) = cancel_slot_worker.lock() {
                                *guard = new_sess.cancel_handle();
                            }
                            session = new_sess;
                            let fresh_tokens = estimate_prompt_tokens(&bundle, &prompt_ref);
                            tracker.reset_for_configure(
                                cfg_clone,
                                rollover_seq,
                                idle_pause,
                                fresh_tokens,
                            );
                            let _ = ev_tx.blocking_send(ServerWsMessage::SessionReady {
                                model: model_id_worker.clone(),
                                precision: precision_str.clone(),
                                decode_mode: mode_str,
                                speakers: speakers.clone(),
                                default_speaker: default_speaker.clone(),
                                default_system_prompt: default_system_prompt.clone(),
                                sample_rate_in: INPUT_SAMPLE_RATE,
                                sample_rate_out: OUTPUT_SAMPLE_RATE,
                                chunk_samples: DUPLEX_CHUNK_SAMPLES,
                                max_thinker_seq: seq_cap,
                                rollover_seq: tracker.rollover_seq,
                                idle_pause: tracker.idle_pause,
                            });
                            let _ = ev_tx.blocking_send(tracker.context_status_msg());
                        }
                        Err(e) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::AudioChunk(pcm) => {
                    let is_zero = is_digital_silence(&pcm);
                    let rms = if is_zero { 0.0 } else { chunk_rms(&pcm) };
                    let is_quiet = is_zero || rms < QUIET_ROLLOVER_RMS;

                    // 1) Idle Silence Pause: skip GPU & Thinker KV growth when already settled in
                    //    pure digital silence (`AuT Left-8` filled with 8 clean zero chunks).
                    if tracker.can_idle_pause(session.state(), is_zero) {
                        tracker.idle_paused = true;
                        tracker.total_chunks_seen += 1;
                        let mut idle_tel = DuplexChunkTelemetry::default();
                        idle_tel.chunk_index = tracker.total_chunks_seen.saturating_sub(1);
                        if ev_tx
                            .blocking_send(ServerWsMessage::Telemetry(idle_tel))
                            .is_err()
                        {
                            return;
                        }
                        if ev_tx.blocking_send(tracker.context_status_msg()).is_err() {
                            return;
                        }
                        continue;
                    }

                    tracker.idle_paused = false;

                    // 2) Step live session (with hard ContextExhausted fallback rollover + retry).
                    let mut closed = false;
                    let mut attempt = 0u8;
                    let mut chunk_frames = 0usize;
                    let mut chunk_text_tokens = 0usize;
                    let mut step_ok = false;

                    while attempt < 2 {
                        attempt += 1;
                        chunk_frames = 0;
                        chunk_text_tokens = 0;
                        let res = session.step_audio_chunk_400ms_stream(&pcm, |ev| {
                            match &ev {
                                DuplexTurnEvent::TextDelta {
                                    thinker_token_ids,
                                    spoken_text,
                                    ..
                                } => {
                                    chunk_text_tokens =
                                        chunk_text_tokens.saturating_add(thinker_token_ids.len());
                                    tracker.push_spoken_fragment(spoken_text);
                                }
                                DuplexTurnEvent::StateChanged {
                                    to: DuplexState::Silence | DuplexState::Listen,
                                    ..
                                } => {
                                    tracker.flush_current_turn();
                                }
                                DuplexTurnEvent::BargeInCancelled { .. } => {
                                    tracker.flush_current_turn();
                                }
                                DuplexTurnEvent::Telemetry(t) => {
                                    chunk_frames = t.frames_emitted;
                                }
                                _ => {}
                            }
                            if !closed && ev_tx.blocking_send(map_event(ev)).is_err() {
                                closed = true;
                            }
                        });
                        if closed {
                            return;
                        }
                        match res {
                            Ok(()) => {
                                step_ok = true;
                                break;
                            }
                            Err(Llada3Error::ContextExhausted { .. }) if attempt == 1 => {
                                if let Err(re) = perform_rollover(
                                    &bundle,
                                    &mut session,
                                    &mut tracker,
                                    &cancel_slot_worker,
                                    &ev_tx,
                                    "context_exhausted_fallback",
                                ) {
                                    let _ =
                                        ev_tx.blocking_send(ServerWsMessage::Error { message: re });
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                                    message: e.to_string(),
                                });
                                break;
                            }
                        }
                    }

                    if !step_ok {
                        continue;
                    }

                    tracker.total_chunks_seen += 1;
                    tracker.has_pending_delegation = false;
                    tracker.last_frames_emitted = chunk_frames;
                    // Per-chunk Thinker token accounting:
                    // prefix(5) + audio(5) + suffix(6) + state(1) + im_end(1) + emitted text tokens
                    let added_tokens = 18usize
                        .saturating_add(chunk_text_tokens)
                        .saturating_add(usize::from(chunk_text_tokens > 0));
                    tracker.estimated_tokens =
                        tracker.estimated_tokens.saturating_add(added_tokens);

                    let quiet_and_drained = chunk_frames == 0
                        && !matches!(
                            session.state(),
                            DuplexState::Response | DuplexState::Backchannel
                        );
                    if is_zero && quiet_and_drained {
                        tracker.consecutive_zero_chunks =
                            tracker.consecutive_zero_chunks.saturating_add(1);
                    } else {
                        tracker.consecutive_zero_chunks = 0;
                    }
                    if is_quiet && quiet_and_drained {
                        tracker.consecutive_quiet_chunks =
                            tracker.consecutive_quiet_chunks.saturating_add(1);
                    } else {
                        tracker.consecutive_quiet_chunks = 0;
                    }

                    // 3) Seamless soft rollover at natural pause once active context reaches the
                    //    sweet-spot watermark (`rollover_seq`), locking latency < 280 ms forever.
                    if tracker.should_soft_rollover(session.state())
                        && let Err(re) = perform_rollover(
                            &bundle,
                            &mut session,
                            &mut tracker,
                            &cancel_slot_worker,
                            &ev_tx,
                            "sweet_spot_pause",
                        )
                    {
                        warn!(error = %re, "soft session rollover failed");
                    }

                    if ev_tx.blocking_send(tracker.context_status_msg()).is_err() {
                        return;
                    }
                }
                WorkerCmd::BargeIn => {
                    tracker.consecutive_zero_chunks = 0;
                    tracker.consecutive_quiet_chunks = 0;
                    tracker.idle_paused = false;
                    tracker.flush_current_turn();
                    let old_ep = session.utterance_epoch();
                    match session.trigger_barge_in() {
                        Ok(new_ep) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::BargeInCancelled {
                                cancelled_epoch: old_ep,
                                new_epoch: new_ep,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::DelegationResult(tokens) => {
                    tracker.consecutive_zero_chunks = 0;
                    tracker.consecutive_quiet_chunks = 0;
                    tracker.idle_paused = false;
                    tracker.has_pending_delegation = true;
                    tracker.estimated_tokens =
                        tracker.estimated_tokens.saturating_add(tokens.len());
                    if let Err(e) = session.inject_delegation_result(&tokens) {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                }
                WorkerCmd::DelegationFeedback(text) => {
                    tracker.consecutive_zero_chunks = 0;
                    tracker.consecutive_quiet_chunks = 0;
                    tracker.idle_paused = false;
                    tracker.has_pending_delegation = true;
                    let approx = bundle
                        .encode_thinker_text(&text)
                        .map_or(text.len() / 2, |ids| ids.len());
                    tracker.estimated_tokens = tracker.estimated_tokens.saturating_add(approx);
                    if let Err(e) = session.inject_delegation_feedback(&text) {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                }
            }
        }
    });

    loop {
        tokio::select! {
            maybe_out = ev_rx.recv() => {
                let Some(out_msg) = maybe_out else {
                    break;
                };
                if send_ws_json(&mut socket, &out_msg).await.is_err() {
                    break;
                }
            }
            maybe_in = socket.next() => {
                let Some(Ok(msg)) = maybe_in else {
                    break;
                };
                let Message::Text(text) = msg else {
                    continue;
                };
                if text.len() > MAX_WS_FRAME_BYTES {
                    let _ = send_ws_json(
                        &mut socket,
                        &ServerWsMessage::Error {
                            message: format!(
                                "WebSocket frame size {} exceeds max {MAX_WS_FRAME_BYTES} bytes",
                                text.len()
                            ),
                        },
                    )
                    .await;
                    continue;
                }
                let parsed: ClientWsMessage = match serde_json::from_str(&text) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = send_ws_json(
                            &mut socket,
                            &ServerWsMessage::Error {
                                message: format!("invalid JSON message: {e}"),
                            },
                        )
                        .await;
                        continue;
                    }
                };
                match parsed {
                    ClientWsMessage::Configure {
                        decode_mode: dm,
                        speaker,
                        language,
                        system_prompt,
                        max_thinker_seq,
                        rollover_seq,
                        idle_pause,
                    } => {
                        match build_session_config(
                            decode_mode,
                            default_max_seq,
                            dm.as_deref(),
                            speaker.as_deref(),
                            language.as_deref(),
                            system_prompt.as_deref(),
                            max_thinker_seq,
                        ) {
                            Ok(new_cfg) => {
                                let payload = ConfigurePayload {
                                    cfg: new_cfg,
                                    rollover_seq: rollover_seq.unwrap_or(default_rollover_seq),
                                    idle_pause: idle_pause.unwrap_or(default_idle_pause),
                                };
                                if cmd_tx
                                    .send(WorkerCmd::Configure(Box::new(payload)))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            Err(message) => {
                                let _ = send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                            }
                        }
                    }
                    ClientWsMessage::AudioChunk { pcm_f32_b64 } => {
                        match decode_pcm_f32_chunk(&pcm_f32_b64) {
                            Ok(pcm) => {
                                if cmd_tx.send(WorkerCmd::AudioChunk(pcm)).await.is_err() {
                                    break;
                                }
                            }
                            Err(message) => {
                                let _ = send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                            }
                        }
                    }
                    ClientWsMessage::BargeIn => {
                        if let Ok(guard) = cancel_slot.lock() {
                            guard.store(true, Ordering::Release);
                        }
                        if cmd_tx.send(WorkerCmd::BargeIn).await.is_err() {
                            break;
                        }
                    }
                    ClientWsMessage::DelegationResult { token_ids } => {
                        if token_ids.len() > MAX_DELEGATION_TOKENS {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation token_ids length {} exceeds max {MAX_DELEGATION_TOKENS}",
                                        token_ids.len()
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if let Some(&bad) = token_ids.iter().find(|&&id| id >= vocab_limit) {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation token_id {bad} exceeds vocab_size {vocab_limit}"
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if cmd_tx.send(WorkerCmd::DelegationResult(token_ids)).await.is_err() {
                            break;
                        }
                    }
                    ClientWsMessage::DelegationFeedback { text } => {
                        if text.len() > MAX_DELEGATION_TEXT_BYTES {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation feedback text exceeds {MAX_DELEGATION_TEXT_BYTES} bytes"
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if cmd_tx.send(WorkerCmd::DelegationFeedback(text)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    }

    if let Ok(guard) = cancel_slot.lock() {
        guard.store(true, Ordering::Release);
    }
    drop(cmd_tx);
    let _ = worker.await;
    drop(guard);
}

async fn send_ws_json(socket: &mut WebSocket, msg: &ServerWsMessage) -> Result<(), ()> {
    let payload = serde_json::to_string(msg).map_err(|_| ())?;
    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_and_config_respect_extended_seq_capacity() {
        assert_eq!(clamp_max_thinker_seq(128), MIN_LLADA3_MAX_THINKER_SEQ);
        assert_eq!(clamp_max_thinker_seq(32_768), 32_768);
        assert_eq!(clamp_max_thinker_seq(999_999), MAX_LLADA3_MAX_THINKER_SEQ);
        assert_eq!(normalize_rollover_seq(0, 32_768), 0);
        assert_eq!(normalize_rollover_seq(6_500, 32_768), 6_500);
        assert_eq!(normalize_rollover_seq(40_000, 32_768), 32_512);

        let cfg = build_session_config(
            DecodeMode::Ar,
            DEFAULT_LLADA3_MAX_THINKER_SEQ,
            None,
            Some("llada_female"),
            Some("chinese"),
            Some("Pure voice chat"),
            None,
        )
        .expect("valid config");
        assert_eq!(cfg.max_thinker_seq, DEFAULT_LLADA3_MAX_THINKER_SEQ);
        assert_eq!(cfg.language.as_deref(), Some("chinese"));
    }

    #[test]
    fn rolling_tracker_idle_pause_and_soft_rollover_gates() {
        let mut cfg = FullDuplexConfig::default();
        cfg.max_thinker_seq = 32_768;
        let mut tracker =
            RollingSessionTracker::new(cfg, "base prompt".to_owned(), 6_500, true, 180);

        // Not settled yet -> cannot idle pause
        tracker.consecutive_zero_chunks = 7;
        assert!(!tracker.can_idle_pause(DuplexState::Silence, true));

        // 8 clean zero chunks + Silence + 0 frames -> idle pause engages
        tracker.consecutive_zero_chunks = 8;
        assert!(tracker.can_idle_pause(DuplexState::Silence, true));
        assert!(tracker.can_idle_pause(DuplexState::Listen, true));
        // Never idle pause while speaking or on non-zero audio
        assert!(!tracker.can_idle_pause(DuplexState::Response, true));
        assert!(!tracker.can_idle_pause(DuplexState::Silence, false));

        // Soft rollover requires threshold + quiet pause + drained talker
        tracker.estimated_tokens = 6_500;
        tracker.consecutive_quiet_chunks = 3;
        assert!(!tracker.should_soft_rollover(DuplexState::Silence));
        tracker.consecutive_quiet_chunks = 4;
        assert!(tracker.should_soft_rollover(DuplexState::Silence));
        tracker.last_frames_emitted = 5;
        assert!(!tracker.should_soft_rollover(DuplexState::Silence));
        tracker.last_frames_emitted = 0;

        // Memory prompt preserves recent spoken turns cleanly without unbounded growth
        tracker.push_spoken_fragment("法国首都是");
        tracker.push_spoken_fragment("巴黎。");
        tracker.flush_current_turn();
        tracker.push_spoken_fragment("25加37等于62。");
        let (rolled, n_turns) = tracker.build_rollover_config();
        assert_eq!(n_turns, 2);
        let prompt = rolled.system_prompt.expect("rolled prompt");
        assert!(prompt.contains("base prompt"));
        assert!(prompt.contains("法国首都是巴黎。"));
        assert!(prompt.contains("25加37等于62。"));
        assert!(prompt.len() <= MAX_SYSTEM_PROMPT_BYTES);
    }

    #[derive(Debug)]
    struct StubDriver;

    impl tensa_runtime::MemoryDriver for StubDriver {
        fn device_name(&self) -> String {
            "stub".to_owned()
        }
        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Cpu
        }
        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }
        fn current_allocated_bytes(&self) -> u64 {
            0
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            4 * 1024 * 1024 * 1024
        }
        fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
            f();
        }
    }

    #[test]
    fn canonical_router_constructs_without_route_conflicts() {
        let models = ModelManager::new(
            Arc::new(StubDriver),
            tensa_runtime::RuntimeConfig::default(),
        );
        let _router = llada3_canonical_router(Llada3WsState {
            models,
            model_id: "llada3-live".to_owned(),
            max_thinker_seq: DEFAULT_LLADA3_MAX_THINKER_SEQ,
            rollover_seq: DEFAULT_LLADA3_ROLLOVER_SEQ,
            idle_pause: true,
        });
    }
}
