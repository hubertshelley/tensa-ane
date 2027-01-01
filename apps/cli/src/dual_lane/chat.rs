//! OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic (`/v1/messages`,
//! `/v1/messages/count_tokens`) protocol backend driving [`DualLaneHandle`] through
//! `tensa-server`'s pure-host [`ChatBackend`] contract.

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use axum::{
    Json,
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::{
    core::{
        ChatMessage, ChatToolCallMessage, ChatToolFunction, FinishReason, MAX_CHAT_MESSAGES,
        MAX_GENERATION_TOKENS, MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES, ReasoningEffort,
        ResponseConstraint, SamplingParams, ToolCall, ToolDefinition,
    },
    tokenizer::{
        IncrementalDecoder, Qwen4Tokenizer, StreamDelta, StreamEventParser, ToolParamSchemas,
        assistant_prefill_has_content, extract_tool_param_types, guidance::OwnedGrammarDriver,
    },
};
use tensa_runtime::{AcquireOptions, ModelLease, ModelManager, ModelSnapshot, RuntimeError};
use tensa_server::{
    chat_metrics::Samples,
    host::{ChatBackend, ChatEndpoints, OpenAiModelCard},
    kit::json_bad_request,
    routes::api_error,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use uuid::Uuid;

use super::{
    LazyGuidance, LazyTokenizer, LoadedDualLaneEngine,
    scheduler::{DualLaneEvent, DualLaneHandle, DualLaneMetrics, DualLaneRequest},
};

const KEEP_ALIVE_HEADER: &str = "x-tensa-keep-alive";
const MAX_CONTENT_PARTS: usize = 64;
const MAX_TOOLS: usize = 128;

/// Shared state for [`DualLaneChatBackend`].
#[derive(Debug)]
pub struct DualLaneChatBackend {
    model_id: String,
    manager: ModelManager,
    tokenizer: LazyTokenizer,
    guidance: LazyGuidance,
    metrics: Arc<DualLaneMetrics>,
    concurrency: Arc<Semaphore>,
    default_effort: ReasoningEffort,
}

impl DualLaneChatBackend {
    /// Creates a new chat backend backed by on-demand `manager` leases and lazy tokenizer/guidance.
    #[must_use]
    pub(super) fn new(
        model_id: String,
        manager: ModelManager,
        tokenizer: LazyTokenizer,
        guidance: LazyGuidance,
        metrics: Arc<DualLaneMetrics>,
        max_concurrency: usize,
        default_effort: ReasoningEffort,
    ) -> Self {
        Self {
            model_id,
            manager,
            tokenizer,
            guidance,
            metrics,
            concurrency: Arc::new(Semaphore::new(max_concurrency.max(1))),
            default_effort,
        }
    }

    async fn get_tokenizer(&self) -> Result<Qwen4Tokenizer, Response> {
        self.tokenizer
            .get_or_init_async()
            .await
            .map_err(|msg| api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg))
    }

    async fn acquire_engine(
        &self,
        headers: &HeaderMap,
    ) -> Result<(DualLaneHandle, ModelLease, OwnedSemaphorePermit), Response> {
        let permit = Arc::clone(&self.concurrency)
            .try_acquire_owned()
            .map_err(|_| {
                api_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "server concurrency limit reached; retry shortly",
                )
            })?;
        let keep_alive = parse_keep_alive_header(headers);
        let lease = self
            .manager
            .acquire(
                &self.model_id,
                AcquireOptions {
                    keep_alive,
                    pin: false,
                },
            )
            .await
            .map_err(map_runtime_err)?;
        let loaded = lease
            .downcast_ref::<LoadedDualLaneEngine>()
            .ok_or_else(|| {
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!(
                        "loaded model `{}` is not a dual-lane Qwen4 engine",
                        self.model_id
                    ),
                )
            })?;
        let handle = loaded
            .handle()
            .map_err(|msg| api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg))?;
        Ok((handle, lease, permit))
    }

    async fn build_grammar(
        &self,
        tokenizer: &Qwen4Tokenizer,
        constraint: Option<&ResponseConstraint>,
        starts_in_thinking: bool,
    ) -> Result<Option<OwnedGrammarDriver>, Response> {
        let Some(constraint) = constraint else {
            return Ok(None);
        };
        let Some(factory) = self.guidance.get_or_init_async().await else {
            return Err(json_bad_request(
                "structured output guidance is unavailable for this tokenizer",
            ));
        };
        let matcher = factory.create_matcher(constraint).map_err(|err| {
            json_bad_request(format!("invalid response_format constraint: {err}"))
        })?;
        let activate_after = if starts_in_thinking {
            tokenizer.token_id("</think>")
        } else {
            None
        };
        Ok(Some(matcher.into_driver(activate_after)))
    }
}

/// RAII request lifecycle guard attached to both JSON and SSE responses.
/// Automatically sets `cancel = true` if a streaming client drops mid-generation and decrements
/// `in_flight_requests` exactly once on drop.
struct RequestGuard {
    cancel: Arc<AtomicBool>,
    metrics: Arc<DualLaneMetrics>,
    _lease: ModelLease,
    _permit: OwnedSemaphorePermit,
}

impl RequestGuard {
    fn new(
        cancel: Arc<AtomicBool>,
        metrics: Arc<DualLaneMetrics>,
        lease: ModelLease,
        permit: OwnedSemaphorePermit,
    ) -> Self {
        metrics.chat_counters.inc_in_flight();
        Self {
            cancel,
            metrics,
            _lease: lease,
            _permit: permit,
        }
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.metrics.chat_counters.dec_in_flight();
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn parse_keep_alive_header(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers.get(KEEP_ALIVE_HEADER)?.to_str().ok()?.trim();
    if raw == "-1" {
        return Some(Duration::MAX);
    }
    raw.parse::<u64>().ok().map(Duration::from_secs)
}

fn map_runtime_err(err: RuntimeError) -> Response {
    match err {
        RuntimeError::ModelNotFound(_) => {
            api_error(StatusCode::NOT_FOUND, "not_found_error", err.to_string())
        }
        RuntimeError::MemoryBudgetExceeded { .. } => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            err.to_string(),
        ),
        RuntimeError::ModelBusy { .. } => api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            err.to_string(),
        ),
        RuntimeError::InvalidArgument(_) => json_bad_request(err.to_string()),
        _ => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            err.to_string(),
        ),
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSpec {
    fn into_vec(self) -> Result<Vec<String>, String> {
        let items = match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        };
        if items.len() > MAX_STOP_SEQUENCES {
            return Err(format!(
                "stop sequences exceed maximum count of {MAX_STOP_SEQUENCES}"
            ));
        }
        let mut out = Vec::with_capacity(items.len());
        for s in items {
            if s.is_empty() {
                continue;
            }
            if s.len() > MAX_STOP_SEQUENCE_BYTES {
                return Err(format!(
                    "stop sequence exceeds {MAX_STOP_SEQUENCE_BYTES} bytes"
                ));
            }
            out.push(s);
        }
        Ok(out)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Deserialize)]
struct OpenAiContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OpenAiToolFunction,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    role: String,
    #[serde(default)]
    content: Option<OpenAiContent>,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    json_schema: Option<OpenAiJsonSchemaSpec>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    grammar: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiJsonSchemaSpec {
    #[serde(default)]
    name: String,
    schema: Value,
}

#[derive(Debug, Deserialize)]
struct OpenAiStreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct OpenAiChatRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    response_format: Option<OpenAiResponseFormat>,
}

#[derive(Debug, Deserialize)]
struct OpenAiCompletionRequest {
    model: String,
    prompt: String,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicTextBlock {
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicContent,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
}

#[derive(Debug, Deserialize)]
struct AnthropicCountTokensRequest {
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
}

fn parse_openai_messages(raw: Vec<OpenAiMessage>) -> Result<Vec<ChatMessage>, String> {
    if raw.is_empty() {
        return Err("messages must contain at least one message".to_owned());
    }
    if raw.len() > MAX_CHAT_MESSAGES {
        return Err(format!(
            "messages count {} exceeds maximum {MAX_CHAT_MESSAGES}",
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(raw.len());
    for msg in raw {
        let role = match msg.role.as_str() {
            "system" | "developer" | "user" | "assistant" | "tool" => msg.role,
            other => return Err(format!("unsupported message role `{other}`")),
        };
        let content = match msg.content {
            None => String::new(),
            Some(OpenAiContent::Text(s)) => s,
            Some(OpenAiContent::Parts(parts)) => {
                if parts.len() > MAX_CONTENT_PARTS {
                    return Err(format!("content parts exceed maximum {MAX_CONTENT_PARTS}"));
                }
                let mut joined = String::new();
                for p in parts {
                    if p.kind == "text"
                        && let Some(t) = p.text
                    {
                        joined.push_str(&t);
                    }
                }
                joined
            }
        };
        let tool_calls = msg
            .tool_calls
            .into_iter()
            .map(|tc| {
                let args = match tc.function.arguments {
                    Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
                    other => other,
                };
                ChatToolCallMessage {
                    id: tc.id,
                    function: ChatToolFunction {
                        name: tc.function.name,
                        arguments: args,
                    },
                }
            })
            .collect();
        out.push(ChatMessage {
            role,
            content,
            reasoning_content: msg.reasoning_content,
            tool_calls,
            tool_call_id: msg.tool_call_id,
        });
    }
    Ok(out)
}

fn parse_response_format(
    fmt: Option<OpenAiResponseFormat>,
) -> Result<Option<ResponseConstraint>, String> {
    let Some(fmt) = fmt else {
        return Ok(None);
    };
    match fmt.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            let spec = fmt
                .json_schema
                .ok_or_else(|| "response_format.json_schema is required".to_owned())?;
            Ok(Some(ResponseConstraint::JsonSchema {
                name: if spec.name.is_empty() {
                    "response".to_owned()
                } else {
                    spec.name
                },
                schema: spec.schema,
            }))
        }
        "regex" => {
            let pattern = fmt
                .pattern
                .ok_or_else(|| "response_format.pattern is required".to_owned())?;
            Ok(Some(ResponseConstraint::Regex { pattern }))
        }
        "grammar" | "lark" => {
            let grammar = fmt
                .grammar
                .ok_or_else(|| "response_format.grammar is required".to_owned())?;
            Ok(Some(ResponseConstraint::Lark { grammar }))
        }
        other => Err(format!("unsupported response_format.type `{other}`")),
    }
}

fn convert_anthropic_messages(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
    tools: Vec<AnthropicTool>,
) -> Result<(Vec<ChatMessage>, Vec<ToolDefinition>), String> {
    if messages.is_empty() {
        return Err("messages must contain at least one message".to_owned());
    }
    if messages.len() > MAX_CHAT_MESSAGES {
        return Err(format!(
            "messages count {} exceeds maximum {MAX_CHAT_MESSAGES}",
            messages.len()
        ));
    }
    if tools.len() > MAX_TOOLS {
        return Err(format!("tools count exceeds maximum {MAX_TOOLS}"));
    }

    let mut out = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        let text = match sys {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(blocks) => blocks
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !text.is_empty() {
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: text,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
        }
    }

    for msg in messages {
        let role = match msg.role.as_str() {
            "user" | "assistant" => msg.role,
            other => return Err(format!("unsupported Anthropic role `{other}`")),
        };
        match msg.content {
            AnthropicContent::Text(s) => out.push(ChatMessage {
                role,
                content: s,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }),
            AnthropicContent::Blocks(blocks) => {
                if blocks.len() > MAX_CONTENT_PARTS {
                    return Err(format!("content blocks exceed maximum {MAX_CONTENT_PARTS}"));
                }
                let mut text_parts = Vec::new();
                let mut thinking_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                for block in blocks {
                    match block {
                        AnthropicContentBlock::Text { text } => text_parts.push(text),
                        AnthropicContentBlock::Thinking { thinking } => {
                            thinking_parts.push(thinking);
                        }
                        AnthropicContentBlock::ToolUse { id, name, input } => {
                            tool_calls.push(ChatToolCallMessage {
                                id: Some(id),
                                function: ChatToolFunction {
                                    name,
                                    arguments: input,
                                },
                            });
                        }
                        AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                        } => {
                            let body = match content {
                                None => String::new(),
                                Some(AnthropicToolResultContent::Text(s)) => s,
                                Some(AnthropicToolResultContent::Blocks(bs)) => bs
                                    .into_iter()
                                    .map(|b| b.text)
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                            };
                            tool_results.push((tool_use_id, body));
                        }
                        AnthropicContentBlock::Other => {}
                    }
                }
                if !text_parts.is_empty() || !thinking_parts.is_empty() || !tool_calls.is_empty() {
                    out.push(ChatMessage {
                        role,
                        content: text_parts.join(""),
                        reasoning_content: (!thinking_parts.is_empty())
                            .then(|| thinking_parts.join("")),
                        tool_calls,
                        tool_call_id: None,
                    });
                }
                for (tool_use_id, body) in tool_results {
                    out.push(ChatMessage {
                        role: "tool".to_owned(),
                        content: body,
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: Some(tool_use_id),
                    });
                }
            }
        }
    }

    let tool_defs = tools
        .into_iter()
        .map(|t| ToolDefinition {
            kind: "function".to_owned(),
            function: json!({
                "name": t.name,
                "description": t.description.unwrap_or_default(),
                "parameters": t.input_schema,
            }),
        })
        .collect();
    Ok((out, tool_defs))
}

#[derive(Debug, Default)]
struct SamplingOverrides {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    max_tokens: Option<usize>,
    seed: Option<u64>,
    stop_sequences: Vec<String>,
}

fn build_sampling_params(ovr: SamplingOverrides) -> Result<SamplingParams, String> {
    let mut params = SamplingParams::default();
    if let Some(v) = ovr.temperature {
        params.temperature = v;
    }
    if let Some(v) = ovr.top_p {
        params.top_p = v;
    }
    if let Some(v) = ovr.top_k {
        params.top_k = v;
    }
    if let Some(v) = ovr.min_p {
        params.min_p = v;
    }
    if let Some(v) = ovr.repetition_penalty {
        params.repetition_penalty = v;
    }
    if let Some(v) = ovr.presence_penalty {
        params.presence_penalty = v;
    }
    if let Some(v) = ovr.frequency_penalty {
        params.frequency_penalty = v;
    }
    if let Some(v) = ovr.max_tokens {
        if v == 0 || v > MAX_GENERATION_TOKENS {
            return Err(format!(
                "max_tokens must be within 1..={MAX_GENERATION_TOKENS}"
            ));
        }
        params.max_tokens = v;
    }
    params.seed = ovr.seed;
    params.stop_sequences = ovr.stop_sequences;
    params.validate().map_err(|e| e.to_string())?;
    Ok(params)
}

fn format_openai_tool_call(index: usize, tc: &ToolCall) -> Value {
    let arguments = match &tc.arguments {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_owned()),
    };
    json!({
        "index": index,
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": arguments,
        }
    })
}

fn resolve_effort(
    requested: Option<ReasoningEffort>,
    enable_thinking: Option<bool>,
    default_effort: ReasoningEffort,
) -> ReasoningEffort {
    if let Some(eff) = requested {
        eff
    } else if enable_thinking == Some(false) {
        ReasoningEffort::Off
    } else if enable_thinking == Some(true) {
        match default_effort {
            ReasoningEffort::Off => ReasoningEffort::High,
            other => other,
        }
    } else {
        default_effort
    }
}

#[async_trait]
impl ChatBackend for DualLaneChatBackend {
    fn family(&self) -> &'static str {
        "qwen4"
    }

    fn supported_endpoints(&self) -> ChatEndpoints {
        let mut ep = ChatEndpoints::chat_completions_only();
        ep.completions = true;
        ep.anthropic_messages = true;
        ep.anthropic_count_tokens = true;
        ep
    }

    fn model_card(
        &self,
        name: &str,
        _canonical_id: &str,
        snapshot: Option<&ModelSnapshot>,
    ) -> Option<OpenAiModelCard> {
        let mut card = OpenAiModelCard::new(name, "qwen4-ane");
        card.description = Some(
            "Qwen4-35B-A3B dual-lane engine (ANE High-Speed Prefill + GPU Regular Decode)"
                .to_owned(),
        );
        card.tensa = snapshot.cloned();
        Some(card)
    }

    fn prometheus_samples(&self) -> Option<Samples> {
        Some(self.metrics.chat_counters.samples())
    }

    async fn chat_completions(&self, headers: HeaderMap, body: Value) -> Response {
        let req: OpenAiChatRequest = match serde_json::from_value(body) {
            Ok(r) => r,
            Err(err) => {
                return json_bad_request(format!("invalid chat completions request: {err}"));
            }
        };
        if req.tools.len() > MAX_TOOLS {
            return json_bad_request(format!("tools count exceeds maximum {MAX_TOOLS}"));
        }
        let messages = match parse_openai_messages(req.messages) {
            Ok(m) => m,
            Err(msg) => return json_bad_request(msg),
        };
        let stop_sequences = match req.stop {
            Some(spec) => match spec.into_vec() {
                Ok(v) => v,
                Err(msg) => return json_bad_request(msg),
            },
            None => Vec::new(),
        };
        let params = match build_sampling_params(SamplingOverrides {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            max_tokens: req.max_completion_tokens.or(req.max_tokens),
            seed: req.seed,
            stop_sequences: stop_sequences.clone(),
        }) {
            Ok(p) => p,
            Err(msg) => return json_bad_request(msg),
        };
        let constraint = match parse_response_format(req.response_format) {
            Ok(c) => c,
            Err(msg) => return json_bad_request(msg),
        };
        let tokenizer = match self.get_tokenizer().await {
            Ok(t) => t,
            Err(resp) => return resp,
        };
        let effort = resolve_effort(
            req.reasoning_effort,
            req.enable_thinking,
            self.default_effort,
        );
        let starts_in_thinking =
            effort.thinking_enabled() && !assistant_prefill_has_content(&messages);
        let grammar = match self
            .build_grammar(&tokenizer, constraint.as_ref(), starts_in_thinking)
            .await
        {
            Ok(g) => g,
            Err(resp) => return resp,
        };
        let encoded =
            match tokenizer.encode_chat_with_checkpoints(&messages, &req.tools, effort, true) {
                Ok(e) => e,
                Err(err) => return json_bad_request(format!("chat template render failed: {err}")),
            };

        let (handle, lease, permit) = match self.acquire_engine(&headers).await {
            Ok(v) => v,
            Err(resp) => return resp,
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let prompt_len = encoded.token_ids.len();
        let job = DualLaneRequest {
            prompt_ids: encoded.token_ids,
            params,
            grammar,
            cancel: Arc::clone(&cancel),
            event_tx,
            submitted_at: std::time::Instant::now(),
        };
        if let Err(msg) = handle.submit(job).await {
            self.metrics.chat_counters.record_failure();
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
        }

        let guard = RequestGuard::new(cancel, Arc::clone(&self.metrics), lease, permit);
        let tool_schemas: ToolParamSchemas = extract_tool_param_types(&req.tools);
        let parser = StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas);
        let decoder = IncrementalDecoder::new(tokenizer);
        let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
        let created = unix_timestamp();
        let model_name = req.model;
        let include_usage = req
            .stream_options
            .and_then(|o| o.include_usage)
            .unwrap_or(false);

        if req.stream {
            return build_openai_chat_sse(
                completion_id,
                created,
                model_name,
                prompt_len,
                include_usage,
                event_rx,
                decoder,
                parser,
                guard,
            );
        }

        // Non-streaming JSON accumulation.
        let mut decoder = decoder;
        let mut parser = parser;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut final_stats = None;
        let mut prefill_lane = "gpu-regular-lane";

        while let Some(ev) = event_rx.recv().await {
            match ev {
                DualLaneEvent::Token(tok) => {
                    if let Ok(chunk) = decoder.push(tok) {
                        let step = parser.push(&chunk);
                        for d in step.deltas {
                            match d {
                                StreamDelta::Thinking(t) => reasoning.push_str(&t),
                                StreamDelta::Text(t) => content.push_str(&t),
                                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                            }
                        }
                        if step.hit_stop_sequence {
                            guard.cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
                DualLaneEvent::Done {
                    stats,
                    prefill_lane: lane,
                } => {
                    prefill_lane = lane;
                    final_stats = Some(stats);
                    break;
                }
                DualLaneEvent::Error(msg) => {
                    guard.metrics.chat_counters.record_failure();
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
                }
            }
        }
        if let Ok(tail) = decoder.finish()
            && !tail.is_empty()
        {
            for d in parser.push(&tail).deltas {
                match d {
                    StreamDelta::Thinking(t) => reasoning.push_str(&t),
                    StreamDelta::Text(t) => content.push_str(&t),
                    StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                }
            }
        }
        for d in parser.finish().deltas {
            match d {
                StreamDelta::Thinking(t) => reasoning.push_str(&t),
                StreamDelta::Text(t) => content.push_str(&t),
                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
            }
        }

        let stats = final_stats.unwrap_or_default();
        let finish = if !tool_calls.is_empty() {
            FinishReason::ToolCalls
        } else if parser.matched_stop_sequence().is_some() {
            FinishReason::StopSequence
        } else {
            stats.finish_reason
        };
        guard.metrics.chat_counters.record_generation(
            stats.prompt_tokens.max(prompt_len),
            stats.cached_prefix_tokens,
            stats.generated_tokens,
            stats.ttft_secs,
            stats.decode_secs,
            finish == FinishReason::Cancelled,
        );

        let mut message = serde_json::Map::new();
        message.insert("role".into(), json!("assistant"));
        if content.is_empty() && !tool_calls.is_empty() {
            message.insert("content".into(), Value::Null);
        } else {
            message.insert("content".into(), json!(content));
        }
        if !reasoning.is_empty() {
            message.insert("reasoning_content".into(), json!(reasoning));
        }
        if !tool_calls.is_empty() {
            let calls: Vec<Value> = tool_calls
                .iter()
                .enumerate()
                .map(|(i, tc)| format_openai_tool_call(i, tc))
                .collect();
            message.insert("tool_calls".into(), Value::Array(calls));
        }

        let p_tok = stats.prompt_tokens.max(prompt_len);
        let c_tok = stats.generated_tokens;
        let body = json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": Value::Object(message),
                "finish_reason": finish.as_openai_str(),
            }],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok.saturating_add(c_tok),
            },
            "tensa": {
                "prefill_lane": prefill_lane,
                "ttft_ms": (stats.ttft_secs * 1e3 * 10.0).round() / 10.0,
                "decode_ms": (stats.decode_secs * 1e3 * 10.0).round() / 10.0,
            }
        });
        Json(body).into_response()
    }

    async fn completions(&self, headers: HeaderMap, body: Value) -> Response {
        let req: OpenAiCompletionRequest = match serde_json::from_value(body) {
            Ok(r) => r,
            Err(err) => return json_bad_request(format!("invalid completions request: {err}")),
        };
        if req.prompt.is_empty() {
            return json_bad_request("prompt must not be empty");
        }
        let stop_sequences = match req.stop {
            Some(spec) => match spec.into_vec() {
                Ok(v) => v,
                Err(msg) => return json_bad_request(msg),
            },
            None => Vec::new(),
        };
        let params = match build_sampling_params(SamplingOverrides {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            max_tokens: req.max_tokens,
            seed: req.seed,
            stop_sequences: stop_sequences.clone(),
        }) {
            Ok(p) => p,
            Err(msg) => return json_bad_request(msg),
        };
        let tokenizer = match self.get_tokenizer().await {
            Ok(t) => t,
            Err(resp) => return resp,
        };
        let prompt_ids = match tokenizer.encode(&req.prompt) {
            Ok(ids) if !ids.is_empty() => ids,
            Ok(_) => return json_bad_request("prompt encoded to zero tokens"),
            Err(err) => return json_bad_request(format!("tokenizer encode failed: {err}")),
        };
        let (handle, lease, permit) = match self.acquire_engine(&headers).await {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let prompt_len = prompt_ids.len();
        let job = DualLaneRequest {
            prompt_ids,
            params,
            grammar: None,
            cancel: Arc::clone(&cancel),
            event_tx,
            submitted_at: std::time::Instant::now(),
        };
        if let Err(msg) = handle.submit(job).await {
            self.metrics.chat_counters.record_failure();
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
        }
        let guard = RequestGuard::new(cancel, Arc::clone(&self.metrics), lease, permit);
        let completion_id = format!("cmpl-{}", Uuid::new_v4().simple());
        let created = unix_timestamp();
        let mut decoder = IncrementalDecoder::new(tokenizer);

        if req.stream {
            let model_name = req.model;
            let state = (
                event_rx,
                decoder,
                guard,
                completion_id,
                created,
                model_name,
                prompt_len,
                false,
            );
            let s = stream::unfold(
                state,
                |(mut rx, mut dec, guard, id, created, model, p_len, done)| async move {
                    if done {
                        return None;
                    }
                    match rx.recv().await {
                        Some(DualLaneEvent::Token(tok)) => {
                            let text = dec.push(tok).unwrap_or_default();
                            let payload = json!({
                                "id": id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "text": text,
                                    "finish_reason": Value::Null,
                                }]
                            });
                            Some((
                                Ok::<Event, Infallible>(Event::default().data(payload.to_string())),
                                (rx, dec, guard, id, created, model, p_len, false),
                            ))
                        }
                        Some(DualLaneEvent::Done { stats, .. }) => {
                            guard.metrics.chat_counters.record_generation(
                                stats.prompt_tokens.max(p_len),
                                0,
                                stats.generated_tokens,
                                stats.ttft_secs,
                                stats.decode_secs,
                                stats.finish_reason == FinishReason::Cancelled,
                            );
                            let tail = dec.finish().unwrap_or_default();
                            let payload = json!({
                                "id": id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "text": tail,
                                    "finish_reason": stats.finish_reason.as_openai_str(),
                                }]
                            });
                            Some((
                                Ok::<Event, Infallible>(Event::default().data(payload.to_string())),
                                (rx, dec, guard, id, created, model, p_len, true),
                            ))
                        }
                        Some(DualLaneEvent::Error(msg)) => {
                            guard.metrics.chat_counters.record_failure();
                            let payload = json!({ "error": { "message": msg } });
                            Some((
                                Ok::<Event, Infallible>(Event::default().data(payload.to_string())),
                                (rx, dec, guard, id, created, model, p_len, true),
                            ))
                        }
                        None => Some((
                            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                            (rx, dec, guard, id, created, model, p_len, true),
                        )),
                    }
                },
            );
            return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
        }

        let mut text = String::new();
        let mut final_stats = None;
        while let Some(ev) = event_rx.recv().await {
            match ev {
                DualLaneEvent::Token(tok) => {
                    if let Ok(chunk) = decoder.push(tok) {
                        text.push_str(&chunk);
                    }
                }
                DualLaneEvent::Done { stats, .. } => {
                    final_stats = Some(stats);
                    break;
                }
                DualLaneEvent::Error(msg) => {
                    guard.metrics.chat_counters.record_failure();
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
                }
            }
        }
        if let Ok(tail) = decoder.finish() {
            text.push_str(&tail);
        }
        let stats = final_stats.unwrap_or_default();
        let p_tok = stats.prompt_tokens.max(prompt_len);
        let c_tok = stats.generated_tokens;
        guard.metrics.chat_counters.record_generation(
            p_tok,
            0,
            c_tok,
            stats.ttft_secs,
            stats.decode_secs,
            stats.finish_reason == FinishReason::Cancelled,
        );
        Json(json!({
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": req.model,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": stats.finish_reason.as_openai_str(),
            }],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok.saturating_add(c_tok),
            }
        }))
        .into_response()
    }

    async fn anthropic_messages(&self, headers: HeaderMap, body: Value) -> Response {
        let req: AnthropicMessagesRequest = match serde_json::from_value(body) {
            Ok(r) => r,
            Err(err) => {
                return json_bad_request(format!("invalid Anthropic messages request: {err}"));
            }
        };
        let (messages, tools) =
            match convert_anthropic_messages(req.system, req.messages, req.tools) {
                Ok(v) => v,
                Err(msg) => return json_bad_request(msg),
            };
        let stop_sequences = match StopSpec::Multiple(req.stop_sequences).into_vec() {
            Ok(v) => v,
            Err(msg) => return json_bad_request(msg),
        };
        let params = match build_sampling_params(SamplingOverrides {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            max_tokens: req.max_tokens,
            stop_sequences: stop_sequences.clone(),
            ..SamplingOverrides::default()
        }) {
            Ok(p) => p,
            Err(msg) => return json_bad_request(msg),
        };
        let effort = match req.thinking.as_ref().map(|t| t.kind.as_str()) {
            Some("enabled") => ReasoningEffort::High,
            Some("disabled") => ReasoningEffort::Off,
            _ => self.default_effort,
        };
        let starts_in_thinking =
            effort.thinking_enabled() && !assistant_prefill_has_content(&messages);
        let tokenizer = match self.get_tokenizer().await {
            Ok(t) => t,
            Err(resp) => return resp,
        };
        let encoded = match tokenizer.encode_chat_with_checkpoints(&messages, &tools, effort, true)
        {
            Ok(e) => e,
            Err(err) => return json_bad_request(format!("chat template render failed: {err}")),
        };
        let (handle, lease, permit) = match self.acquire_engine(&headers).await {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let prompt_len = encoded.token_ids.len();
        let job = DualLaneRequest {
            prompt_ids: encoded.token_ids,
            params,
            grammar: None,
            cancel: Arc::clone(&cancel),
            event_tx,
            submitted_at: std::time::Instant::now(),
        };
        if let Err(msg) = handle.submit(job).await {
            self.metrics.chat_counters.record_failure();
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
        }
        let guard = RequestGuard::new(cancel, Arc::clone(&self.metrics), lease, permit);
        let msg_id = format!("msg_{}", Uuid::new_v4().simple());
        let tool_schemas = extract_tool_param_types(&tools);
        let parser = StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas);
        let decoder = IncrementalDecoder::new(tokenizer);

        if req.stream {
            return build_anthropic_sse(
                msg_id, req.model, prompt_len, event_rx, decoder, parser, guard,
            );
        }

        let mut decoder = decoder;
        let mut parser = parser;
        let mut content_text = String::new();
        let mut thinking_text = String::new();
        let mut tool_calls = Vec::new();
        let mut final_stats = None;
        while let Some(ev) = event_rx.recv().await {
            match ev {
                DualLaneEvent::Token(tok) => {
                    if let Ok(chunk) = decoder.push(tok) {
                        let step = parser.push(&chunk);
                        for d in step.deltas {
                            match d {
                                StreamDelta::Thinking(t) => thinking_text.push_str(&t),
                                StreamDelta::Text(t) => content_text.push_str(&t),
                                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                            }
                        }
                        if step.hit_stop_sequence {
                            guard.cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
                DualLaneEvent::Done { stats, .. } => {
                    final_stats = Some(stats);
                    break;
                }
                DualLaneEvent::Error(msg) => {
                    guard.metrics.chat_counters.record_failure();
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
                }
            }
        }
        if let Ok(tail) = decoder.finish()
            && !tail.is_empty()
        {
            for d in parser.push(&tail).deltas {
                match d {
                    StreamDelta::Thinking(t) => thinking_text.push_str(&t),
                    StreamDelta::Text(t) => content_text.push_str(&t),
                    StreamDelta::ToolCall(tc) => tool_calls.push(tc),
                }
            }
        }
        for d in parser.finish().deltas {
            match d {
                StreamDelta::Thinking(t) => thinking_text.push_str(&t),
                StreamDelta::Text(t) => content_text.push_str(&t),
                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
            }
        }

        let stats = final_stats.unwrap_or_default();
        let finish = if !tool_calls.is_empty() {
            FinishReason::ToolCalls
        } else if parser.matched_stop_sequence().is_some() {
            FinishReason::StopSequence
        } else {
            stats.finish_reason
        };
        let p_tok = stats.prompt_tokens.max(prompt_len);
        guard.metrics.chat_counters.record_generation(
            p_tok,
            0,
            stats.generated_tokens,
            stats.ttft_secs,
            stats.decode_secs,
            finish == FinishReason::Cancelled,
        );

        let mut blocks = Vec::new();
        if !thinking_text.is_empty() {
            blocks.push(json!({ "type": "thinking", "thinking": thinking_text }));
        }
        if !content_text.is_empty() || (thinking_text.is_empty() && tool_calls.is_empty()) {
            blocks.push(json!({ "type": "text", "text": content_text }));
        }
        for tc in tool_calls {
            blocks.push(json!({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.arguments,
            }));
        }
        Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": req.model,
            "content": blocks,
            "stop_reason": finish.as_anthropic_str(),
            "stop_sequence": parser.matched_stop_sequence(),
            "usage": {
                "input_tokens": p_tok,
                "output_tokens": stats.generated_tokens,
            }
        }))
        .into_response()
    }

    async fn anthropic_count_tokens(&self, _headers: HeaderMap, body: Value) -> Response {
        let req: AnthropicCountTokensRequest = match serde_json::from_value(body) {
            Ok(r) => r,
            Err(err) => {
                return json_bad_request(format!("invalid Anthropic count_tokens request: {err}"));
            }
        };
        let (messages, tools) =
            match convert_anthropic_messages(req.system, req.messages, req.tools) {
                Ok(v) => v,
                Err(msg) => return json_bad_request(msg),
            };
        let effort = match req.thinking.as_ref().map(|t| t.kind.as_str()) {
            Some("enabled") => ReasoningEffort::High,
            Some("disabled") => ReasoningEffort::Off,
            _ => self.default_effort,
        };
        let tokenizer = match self.get_tokenizer().await {
            Ok(t) => t,
            Err(resp) => return resp,
        };
        match tokenizer.encode_chat_with_checkpoints(&messages, &tools, effort, true) {
            Ok(encoded) => Json(json!({ "input_tokens": encoded.token_ids.len() })).into_response(),
            Err(err) => json_bad_request(format!("token counting failed: {err}")),
        }
    }
}

struct OpenAiSseState {
    rx: mpsc::UnboundedReceiver<DualLaneEvent>,
    decoder: IncrementalDecoder,
    parser: StreamEventParser,
    guard: RequestGuard,
    id: String,
    created: u64,
    model: String,
    prompt_len: usize,
    include_usage: bool,
    role_sent: bool,
    tool_index: usize,
    pending: VecDeque<Event>,
    done: bool,
}

#[allow(clippy::too_many_arguments)]
fn build_openai_chat_sse(
    id: String,
    created: u64,
    model: String,
    prompt_len: usize,
    include_usage: bool,
    rx: mpsc::UnboundedReceiver<DualLaneEvent>,
    decoder: IncrementalDecoder,
    parser: StreamEventParser,
    guard: RequestGuard,
) -> Response {
    let state = OpenAiSseState {
        rx,
        decoder,
        parser,
        guard,
        id,
        created,
        model,
        prompt_len,
        include_usage,
        role_sent: false,
        tool_index: 0,
        pending: VecDeque::new(),
        done: false,
    };

    let s = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            if !st.role_sent {
                st.role_sent = true;
                let chunk = json!({
                    "id": st.id,
                    "object": "chat.completion.chunk",
                    "created": st.created,
                    "model": st.model,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant" },
                        "finish_reason": Value::Null,
                    }]
                });
                return Some((Ok(Event::default().data(chunk.to_string())), st));
            }

            match st.rx.recv().await {
                Some(DualLaneEvent::Token(tok)) => {
                    if let Ok(text) = st.decoder.push(tok) {
                        let step = st.parser.push(&text);
                        push_openai_deltas(&mut st, step.deltas);
                        if step.hit_stop_sequence {
                            st.guard.cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
                Some(DualLaneEvent::Done { stats, .. }) => {
                    if let Ok(tail) = st.decoder.finish()
                        && !tail.is_empty()
                    {
                        let step = st.parser.push(&tail);
                        push_openai_deltas(&mut st, step.deltas);
                    }
                    let final_step = st.parser.finish();
                    push_openai_deltas(&mut st, final_step.deltas);

                    let finish = if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else if st.parser.matched_stop_sequence().is_some() {
                        FinishReason::StopSequence
                    } else {
                        stats.finish_reason
                    };
                    let p_tok = stats.prompt_tokens.max(st.prompt_len);
                    let c_tok = stats.generated_tokens;
                    st.guard.metrics.chat_counters.record_generation(
                        p_tok,
                        0,
                        c_tok,
                        stats.ttft_secs,
                        stats.decode_secs,
                        finish == FinishReason::Cancelled,
                    );
                    let fin_chunk = json!({
                        "id": st.id,
                        "object": "chat.completion.chunk",
                        "created": st.created,
                        "model": st.model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish.as_openai_str(),
                        }]
                    });
                    st.pending
                        .push_back(Event::default().data(fin_chunk.to_string()));
                    if st.include_usage {
                        let usage_chunk = json!({
                            "id": st.id,
                            "object": "chat.completion.chunk",
                            "created": st.created,
                            "model": st.model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": p_tok.saturating_add(c_tok),
                            }
                        });
                        st.pending
                            .push_back(Event::default().data(usage_chunk.to_string()));
                    }
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
                Some(DualLaneEvent::Error(msg)) => {
                    st.guard.metrics.chat_counters.record_failure();
                    let err_chunk = json!({
                        "error": { "type": "server_error", "message": msg }
                    });
                    st.pending
                        .push_back(Event::default().data(err_chunk.to_string()));
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
                None => {
                    st.pending.push_back(Event::default().data("[DONE]"));
                    st.done = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

fn push_openai_deltas(st: &mut OpenAiSseState, deltas: Vec<StreamDelta>) {
    for d in deltas {
        let delta_obj = match d {
            StreamDelta::Thinking(t) => json!({ "reasoning_content": t }),
            StreamDelta::Text(t) => json!({ "content": t }),
            StreamDelta::ToolCall(tc) => {
                let idx = st.tool_index;
                st.tool_index = st.tool_index.saturating_add(1);
                json!({ "tool_calls": [format_openai_tool_call(idx, &tc)] })
            }
        };
        let chunk = json!({
            "id": st.id,
            "object": "chat.completion.chunk",
            "created": st.created,
            "model": st.model,
            "choices": [{
                "index": 0,
                "delta": delta_obj,
                "finish_reason": Value::Null,
            }]
        });
        st.pending
            .push_back(Event::default().data(chunk.to_string()));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnthropicBlockKind {
    Thinking,
    Text,
}

struct AnthropicSseState {
    rx: mpsc::UnboundedReceiver<DualLaneEvent>,
    decoder: IncrementalDecoder,
    parser: StreamEventParser,
    guard: RequestGuard,
    msg_id: String,
    model: String,
    prompt_len: usize,
    started: bool,
    open_block: Option<(usize, AnthropicBlockKind)>,
    next_block_index: usize,
    pending: VecDeque<Event>,
    done: bool,
}

fn build_anthropic_sse(
    msg_id: String,
    model: String,
    prompt_len: usize,
    rx: mpsc::UnboundedReceiver<DualLaneEvent>,
    decoder: IncrementalDecoder,
    parser: StreamEventParser,
    guard: RequestGuard,
) -> Response {
    let state = AnthropicSseState {
        rx,
        decoder,
        parser,
        guard,
        msg_id,
        model,
        prompt_len,
        started: false,
        open_block: None,
        next_block_index: 0,
        pending: VecDeque::new(),
        done: false,
    };

    let s = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            if !st.started {
                st.started = true;
                let ev = json!({
                    "type": "message_start",
                    "message": {
                        "id": st.msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": st.model,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": { "input_tokens": st.prompt_len, "output_tokens": 0 }
                    }
                });
                return Some((
                    Ok(Event::default().event("message_start").data(ev.to_string())),
                    st,
                ));
            }

            match st.rx.recv().await {
                Some(DualLaneEvent::Token(tok)) => {
                    if let Ok(text) = st.decoder.push(tok) {
                        let step = st.parser.push(&text);
                        push_anthropic_deltas(&mut st, step.deltas);
                        if step.hit_stop_sequence {
                            st.guard.cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
                Some(DualLaneEvent::Done { stats, .. }) => {
                    if let Ok(tail) = st.decoder.finish()
                        && !tail.is_empty()
                    {
                        let step = st.parser.push(&tail);
                        push_anthropic_deltas(&mut st, step.deltas);
                    }
                    let final_step = st.parser.finish();
                    push_anthropic_deltas(&mut st, final_step.deltas);
                    close_anthropic_block(&mut st);

                    let finish = if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else if st.parser.matched_stop_sequence().is_some() {
                        FinishReason::StopSequence
                    } else {
                        stats.finish_reason
                    };
                    let p_tok = stats.prompt_tokens.max(st.prompt_len);
                    st.guard.metrics.chat_counters.record_generation(
                        p_tok,
                        0,
                        stats.generated_tokens,
                        stats.ttft_secs,
                        stats.decode_secs,
                        finish == FinishReason::Cancelled,
                    );
                    let delta = json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": finish.as_anthropic_str(),
                            "stop_sequence": st.parser.matched_stop_sequence(),
                        },
                        "usage": { "output_tokens": stats.generated_tokens }
                    });
                    st.pending.push_back(
                        Event::default()
                            .event("message_delta")
                            .data(delta.to_string()),
                    );
                    st.pending.push_back(
                        Event::default()
                            .event("message_stop")
                            .data(json!({ "type": "message_stop" }).to_string()),
                    );
                    st.done = true;
                }
                Some(DualLaneEvent::Error(msg)) => {
                    st.guard.metrics.chat_counters.record_failure();
                    close_anthropic_block(&mut st);
                    let err = json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": msg }
                    });
                    st.pending
                        .push_back(Event::default().event("error").data(err.to_string()));
                    st.done = true;
                }
                None => {
                    close_anthropic_block(&mut st);
                    st.pending.push_back(
                        Event::default()
                            .event("message_stop")
                            .data(json!({ "type": "message_stop" }).to_string()),
                    );
                    st.done = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

fn close_anthropic_block(st: &mut AnthropicSseState) {
    if let Some((idx, _)) = st.open_block.take() {
        let stop = json!({ "type": "content_block_stop", "index": idx });
        st.pending.push_back(
            Event::default()
                .event("content_block_stop")
                .data(stop.to_string()),
        );
    }
}

fn open_anthropic_block(st: &mut AnthropicSseState, kind: AnthropicBlockKind) -> usize {
    if let Some((idx, current)) = st.open_block {
        if current == kind {
            return idx;
        }
        close_anthropic_block(st);
    }
    let idx = st.next_block_index;
    st.next_block_index = st.next_block_index.saturating_add(1);
    let block = match kind {
        AnthropicBlockKind::Thinking => json!({ "type": "thinking", "thinking": "" }),
        AnthropicBlockKind::Text => json!({ "type": "text", "text": "" }),
    };
    let start = json!({
        "type": "content_block_start",
        "index": idx,
        "content_block": block,
    });
    st.pending.push_back(
        Event::default()
            .event("content_block_start")
            .data(start.to_string()),
    );
    st.open_block = Some((idx, kind));
    idx
}

fn push_anthropic_deltas(st: &mut AnthropicSseState, deltas: Vec<StreamDelta>) {
    for d in deltas {
        match d {
            StreamDelta::Thinking(t) => {
                let idx = open_anthropic_block(st, AnthropicBlockKind::Thinking);
                let ev = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "thinking_delta", "thinking": t }
                });
                st.pending.push_back(
                    Event::default()
                        .event("content_block_delta")
                        .data(ev.to_string()),
                );
            }
            StreamDelta::Text(t) => {
                let idx = open_anthropic_block(st, AnthropicBlockKind::Text);
                let ev = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "text_delta", "text": t }
                });
                st.pending.push_back(
                    Event::default()
                        .event("content_block_delta")
                        .data(ev.to_string()),
                );
            }
            StreamDelta::ToolCall(tc) => {
                close_anthropic_block(st);
                let idx = st.next_block_index;
                st.next_block_index = st.next_block_index.saturating_add(1);
                let start = json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": {},
                    }
                });
                let partial_json =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                let delta = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": partial_json,
                    }
                });
                let stop = json!({ "type": "content_block_stop", "index": idx });
                st.pending.push_back(
                    Event::default()
                        .event("content_block_start")
                        .data(start.to_string()),
                );
                st.pending.push_back(
                    Event::default()
                        .event("content_block_delta")
                        .data(delta.to_string()),
                );
                st.pending.push_back(
                    Event::default()
                        .event("content_block_stop")
                        .data(stop.to_string()),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AnthropicContent, AnthropicContentBlock, AnthropicMessage, AnthropicSystem, OpenAiContent,
        OpenAiMessage, SamplingOverrides, StopSpec, build_sampling_params,
        convert_anthropic_messages, parse_openai_messages, resolve_effort,
    };
    use tensa_qwen4::core::ReasoningEffort;

    #[test]
    fn test_boundary_validation_rejects_invalid_inputs() {
        assert!(parse_openai_messages(Vec::new()).is_err());
        assert!(
            parse_openai_messages(vec![OpenAiMessage {
                role: "invalid_role".to_owned(),
                content: Some(OpenAiContent::Text("hi".to_owned())),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }])
            .is_err()
        );
        assert!(
            build_sampling_params(SamplingOverrides {
                max_tokens: Some(0),
                ..SamplingOverrides::default()
            })
            .is_err()
        );
        assert!(
            StopSpec::Multiple(vec!["x".to_owned(); 9])
                .into_vec()
                .is_err()
        );
    }

    #[test]
    fn test_anthropic_message_conversion_and_effort() {
        let (msgs, tools) = convert_anthropic_messages(
            Some(AnthropicSystem::Text("Be concise.".to_owned())),
            vec![AnthropicMessage {
                role: "user".to_owned(),
                content: AnthropicContent::Blocks(vec![AnthropicContentBlock::Text {
                    text: "Hello".to_owned(),
                }]),
            }],
            Vec::new(),
        )
        .expect("valid anthropic messages");
        assert!(tools.is_empty());
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[1].content, "Hello");
        assert_eq!(
            resolve_effort(None, Some(false), ReasoningEffort::High),
            ReasoningEffort::Off
        );
        assert_eq!(
            resolve_effort(
                Some(ReasoningEffort::Low),
                Some(true),
                ReasoningEffort::High
            ),
            ReasoningEffort::Low
        );
    }
}
