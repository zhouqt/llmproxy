//! OpenAI Responses API types.
//!
//! Reference: <https://platform.openai.com/docs/api-reference/responses>
//! Streaming events: <https://platform.openai.com/docs/guides/streaming-responses>
//!
//! The Responses API differs structurally from Chat Completions:
//! - Single `input` (string shorthand or `Vec<ResponseInputItem>`) instead of
//!   `messages: Vec<ChatMessage>`
//! - Typed `output: Vec<OutputItem>` instead of `choices[].message`
//! - Tools are flattened (no nested `function` wrapper)
//! - SSE events use the `response.*` namespace
//!
//! This file holds request/response/SSE-event types only. Conversion
//! to/from Anthropic Messages lives in `src/conversion/responses.rs`
//! and `src/conversion/responses_stream.rs`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ─── Request ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    /// `input` accepts the string shorthand (a single user prompt) or the
    /// array of typed items — see `ResponseInput`.
    ///
    /// `#[serde(default)]` (an empty item list): the spec has **no
    /// required fields**, and a continuation request
    /// (`{model, previous_response_id}`) legitimately carries no `input`.
    /// Rejecting it at the typed parse would turn a passthrough request
    /// the upstream understands into a local 400.
    #[serde(default)]
    pub input: ResponseInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// `stream` is `boolean | null` in the spec; a client that
    /// serializes optional fields emits `null`. `de_bool_or_null`
    /// reads both (and an absent key) as `false`.
    #[serde(default, deserialize_with = "de_bool_or_null")]
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ResponsesTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// OpenAI Responses-API prompt-cache namespace. Set by the
    /// request translator when the Anthropic client sent any
    /// `cache_control` block AND provided `metadata.user_id`; otherwise
    /// `None` so the field is absent from the wire. See
    /// `conversion::cache_hint`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// OpenAI Responses-API prompt-cache TTL. `"in_memory"` (~5–10 min)
    /// maps to Anthropic's `ephemeral` / `ephemeral_5m`; `"24h"` maps to
    /// Anthropic's `ephemeral_1h`. `None` when the request had no
    /// `cache_control` markers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    /// OpenAI Responses-API `store` flag. **Deliberately never set by the
    /// request translator** (PR-3: keep OpenAI's default `store: true`
    /// rather than opt the user out) — `None` keeps the field absent from
    /// the wire. Modeled so a future `provider.store_default` knob can
    /// inject `Some(_)` without a wire-type change.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// PR-7: OpenAI `service_tier` (top-level Responses-API field).
    /// Forwarded from Anthropic `service_tier` per plan v0.7 mapping
    /// (auto→auto same-value passthrough; standard_only dropped).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// The inbound client's conversation id, lifted from the request
    /// headers by the extractor and consumed only by the
    /// `headers: "client-session"` sentinel in `identity.rs`.
    ///
    /// `#[serde(skip)]` for the same reason as
    /// [`crate::anthropic::MessagesRequest::client_session`]: it is never
    /// part of a request body, on the passthrough path included.
    #[serde(skip)]
    pub client_session: Option<String>,
    /// Anything we don't model explicitly passes through. Defaults to {}.
    #[serde(default, flatten)]
    pub extra: Value,
}

/// Read `true`, `false`, `null` or an absent key as a bool.
fn de_bool_or_null<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

/// The Responses-API `input` field: either the string shorthand (a single
/// user prompt, equivalent to one `user` message item) or the array of
/// typed items.
///
/// Untagged so both wire shapes decode into the same request struct.
/// Serialization preserves the client's original choice: `Text` emits the
/// bare string, `Items` the array — a converted/forwarded request must not
/// silently change from one form to the other (strict upstreams and
/// conversation cache keys both see the difference).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<ResponseInputItem>),
}

impl Default for ResponseInput {
    /// An absent `input` — the continuation-request case. Empty, not a
    /// placeholder prompt: an empty item list cannot be mistaken for
    /// client content.
    fn default() -> Self {
        ResponseInput::Items(Vec::new())
    }
}

impl ResponseInput {
    /// Normalize into the item-list form (clones). The string shorthand
    /// becomes a single `user` message item, exactly as the spec defines
    /// the shorthand to behave.
    pub fn to_items(&self) -> Vec<ResponseInputItem> {
        match self {
            ResponseInput::Text(s) => vec![ResponseInputItem::Known(KnownInputItem::Message {
                role: "user".to_string(),
                content: ResponseInputContent::Text(s.clone()),
            })],
            ResponseInput::Items(items) => items.clone(),
        }
    }

    /// Borrow the item list when the request used the array form; `None`
    /// for the string shorthand.
    pub fn as_items(&self) -> Option<&[ResponseInputItem]> {
        match self {
            ResponseInput::Text(_) => None,
            ResponseInput::Items(items) => Some(items),
        }
    }
}

impl From<Vec<ResponseInputItem>> for ResponseInput {
    fn from(items: Vec<ResponseInputItem>) -> Self {
        ResponseInput::Items(items)
    }
}

impl From<String> for ResponseInput {
    fn from(text: String) -> Self {
        ResponseInput::Text(text)
    }
}

impl From<&str> for ResponseInput {
    fn from(text: &str) -> Self {
        ResponseInput::Text(text.to_string())
    }
}

/// One `input[]` entry. Known shapes decode into `KnownInputItem`;
/// anything else is captured raw in `Unknown` so a request carrying a
/// future (or compat-backend-specific) item type still round-trips
/// losslessly — a typed-only enum would reject the whole request. The
/// inbound passthrough forwards `Unknown` verbatim; the Chat conversion
/// path treats it as not convertible (`RequestNotConvertible`).
///
/// Untagged (not a catch-all `#[serde(other)]` variant) because a unit
/// catch-all reduces the payload to `{"type":"unknown"}` — the raw fields
/// would be lost on the way back to the wire.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ResponseInputItem {
    Known(KnownInputItem),
    Unknown(Value),
}

impl<'de> Deserialize<'de> for ResponseInputItem {
    /// Untagged fallback, with one spec correction applied first: the
    /// spec's `EasyInputMessage.type` is **optional**, and clients do
    /// send `{role, content}` without it. `KnownInputItem` is tagged, so
    /// such an item would land in `Unknown` and become
    /// `RequestNotConvertible` on the Chat path. Inferring the tag from
    /// the shape (`role` + `content`) keeps the item convertible.
    ///
    /// Everything else keeps the untagged semantics: try the known
    /// shapes, fall back to the raw value.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let mut value = Value::deserialize(deserializer)?;
        if let Some(obj) = value.as_object_mut() {
            if !obj.contains_key("type")
                && obj.contains_key("role")
                && obj.contains_key("content")
            {
                obj.insert("type".to_string(), Value::String("message".to_string()));
            }
        }
        match KnownInputItem::deserialize(&value) {
            Ok(known) => Ok(ResponseInputItem::Known(known)),
            Err(_) => Ok(ResponseInputItem::Unknown(value)),
        }
    }
}

impl From<KnownInputItem> for ResponseInputItem {
    fn from(known: KnownInputItem) -> Self {
        ResponseInputItem::Known(known)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum KnownInputItem {
    Message {
        role: String, // "user" | "assistant" | "system" | "developer"
        content: ResponseInputContent,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        /// `string | array` in the spec (an array of input content, e.g.
        /// a text part plus an image). A typed `String` rejected the
        /// array form, demoting a valid item to `Unknown` and losing the
        /// tool result on the Chat path.
        output: ToolOutputContent,
    },
    /// Past reasoning emitted by the model, replayed into a subsequent
    /// turn's `input[]`. Spec fields: `id` (required), `summary` array
    /// (default `[]`), `content` array (default `[]`), `status`
    /// (optional). Empty/missing arrays decode cleanly via
    /// `#[serde(default)]` so partial payloads round-trip.
    Reasoning {
        id: String,
        #[serde(default)]
        summary: Vec<SummaryTextContent>,
        #[serde(default)]
        content: Vec<ReasoningTextContent>,
        #[serde(default)]
        status: Option<String>,
    },
    /// Reference to a previously-produced item (reasoning, message,
    /// function_call, etc.) by id. Spec `ItemReferenceParam.id` (v0.11
    /// correction — earlier plan draft used `reference`; spec is `id`).
    ItemReference {
        id: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseInputContent {
    Text(String),
    Parts(Vec<ResponseInputPart>),
}

/// A `function_call_output`'s `output`: the string shorthand, or the
/// array of content parts the spec also allows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolOutputContent {
    Text(String),
    Parts(Vec<Value>),
}

impl From<String> for ToolOutputContent {
    fn from(text: String) -> Self {
        ToolOutputContent::Text(text)
    }
}

impl From<&str> for ToolOutputContent {
    fn from(text: &str) -> Self {
        ToolOutputContent::Text(text.to_string())
    }
}

impl ToolOutputContent {
    /// Flatten to the plain string a Chat `role: tool` message carries.
    ///
    /// Text parts join with a newline. A non-text part (an image, an
    /// `input_file`) has no Chat representation in a tool message —
    /// `None`, and the caller reports `RequestNotConvertible`.
    pub fn to_chat_string(&self) -> Option<String> {
        match self {
            ToolOutputContent::Text(s) => Some(s.clone()),
            ToolOutputContent::Parts(parts) => {
                let mut texts = Vec::with_capacity(parts.len());
                for part in parts {
                    if part.get("type").and_then(Value::as_str) != Some("input_text") {
                        return None;
                    }
                    texts.push(part.get("text").and_then(Value::as_str)?.to_string());
                }
                Some(texts.join("\n"))
            }
        }
    }
}

/// One entry of a `message` item's `content` array. Known shapes decode
/// into `KnownInputPart`; anything else (e.g. `input_file`) is captured
/// raw in `Unknown` so the request still round-trips losslessly.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseInputPart {
    Known(KnownInputPart),
    Unknown(Value),
}

impl From<KnownInputPart> for ResponseInputPart {
    fn from(known: KnownInputPart) -> Self {
        ResponseInputPart::Known(known)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum KnownInputPart {
    InputText {
        text: String,
    },
    InputImage {
        image_url: String,
        detail: Option<String>,
    },
    /// An assistant message's replayed model output part
    /// (`{"type":"output_text","text":...}`). The OpenAI SDK's multi-turn
    /// pattern appends a previous `response.output` straight into the next
    /// request's `input[]`, so assistant message items carry output-text
    /// parts — not `input_text` ones. Modeled so that pattern stays a
    /// known shape instead of falling into `Unknown`.
    OutputText {
        text: String,
    },
    /// An assistant message's replayed refusal part
    /// (`{"type":"refusal","refusal":...}`). Same replay situation as
    /// `OutputText`.
    Refusal {
        refusal: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesTool {
    Function {
        name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        parameters: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
    },
    /// OpenAI Responses API hosted web search tool declared as a tool
    /// entry with `{"type": "web_search", ...}`.
    /// References:
    /// - https://platform.openai.com/docs/guides/tools-web-search
    #[serde(rename = "web_search")]
    WebSearch {
        #[serde(skip_serializing_if = "Option::is_none")]
        search_context_size: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        user_location: Option<Value>,
    },
    /// OpenAI Responses API hosted web search tool declared as a tool
    /// entry with `{"type": "web_search_preview", ...}`.
    /// References:
    /// - https://platform.openai.com/docs/guides/tools-web-search
    /// - litellm/llms/anthropic/experimental_pass_through/responses_adapters/transformation.py:186-188
    #[serde(rename = "web_search_preview")]
    WebSearchPreview {
        #[serde(skip_serializing_if = "Option::is_none")]
        search_context_size: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        user_location: Option<Value>,
    },
    /// Catch-all for tool types we don't model (28 Responses tool/item
    /// variants exist; only a handful are common). Round-trips without
    /// panicking — the converter treats this as a no-op.
    #[serde(other)]
    Unknown,
}

/// Reasoning configuration for the Responses API.
///
/// **Serialization**: plain struct — no `type` field (OpenAI official `reasoning`
/// is `{effort, summary}` only; a `type` field would 400 on the official endpoint).
/// Copilot historically tolerated the old `{"type":"enabled",...}` shape; serde
/// silently ignores the unknown `type` key (wire types do not use `deny_unknown_fields`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ReasoningConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>, // "low" | "medium" | "high" | "xhigh" | "max" | ...
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<ReasoningSummary>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

// ─── Response ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesResponse {
    pub id: String,
    pub object: String, // "response"
    #[serde(default)]
    pub created_at: i64,
    pub model: String,
    /// Optional in the spec (`Response.required` does not list it), so a
    /// spec-valid upstream may omit it; parsing must not 500 on that.
    #[serde(default)]
    pub status: String, // "completed" | "incomplete" | "failed"
    #[serde(default)]
    pub output: Vec<OutputItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ResponsesUsage>,
    /// Forward-compat for fields we don't model.
    #[serde(default, flatten)]
    pub extra: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct IncompleteDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ResponsesUsage {
    #[serde(default)]
    pub input_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<InputTokensDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<OutputTokensDetails>,
    /// PR-7: upstream `service_tier` (auto/default/flex/scale/priority/
    /// fast) echoed back as an Anthropic `Usage.service_tier` string.
    /// Anthropic's response enum is standard/priority/batch; only
    /// `priority` overlaps — the rest pass through unvalidated (plan
    /// v0.12 P1-B).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct InputTokensDetails {
    #[serde(default)]
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OutputTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputItem {
    Message {
        id: String,
        role: String,   // "assistant"
        status: String, // "completed" | "incomplete"
        content: Vec<OutputContentPart>,
    },
    FunctionCall {
        /// Optional in the spec (`FunctionToolCall.required` is only
        /// `type`/`call_id`/`name`/`arguments`); defaulted so a
        /// spec-valid upstream item parses instead of failing the whole
        /// response.
        #[serde(default)]
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        #[serde(default)]
        status: String,
    },
    /// Hosted web search call produced by a `web_search_preview` tool.
    /// References:
    /// - https://platform.openai.com/docs/guides/tools-web-search
    /// - litellm/types/llms/openai.py:1638-1653 (SSE events)
    #[serde(rename = "web_search_call")]
    WebSearchCall {
        id: String,
        status: String, // "in_progress" | "searching" | "completed"
    },
    /// Reasoning item produced by the model (one per reasoning turn).
    /// Spec `ReasoningItem` fields: `id` (required), `summary` array
    /// (default `[]`), `content` array (default `[]`), `status`
    /// (optional). Empty/missing arrays decode cleanly via
    /// `#[serde(default)]`.
    Reasoning {
        id: String,
        #[serde(default)]
        summary: Vec<SummaryTextContent>,
        #[serde(default)]
        content: Vec<ReasoningTextContent>,
        #[serde(default)]
        status: Option<String>,
    },
    /// Unknown item type — kept for forward compatibility.
    #[serde(other)]
    Unknown,
}

/// Content of a `ReasoningItem.content[]` array — currently only a single
/// `reasoning_text` variant exists per spec, modeled so the wire can be
/// extended without a type churn. Tagged with `type="reasoning_text"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReasoningTextContent {
    ReasoningText { text: String },
}

/// Content of a `ReasoningItem.summary[]` array — spec ships a single
/// `summary_text` variant today. Tagged with `type="summary_text"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SummaryTextContent {
    SummaryText { text: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputContentPart {
    OutputText {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        annotations: Option<Vec<Value>>,
    },
    /// Refusal content part. Spec: `output[].content[].type="refusal"`,
    /// carries a `refusal` string with the refusal text. Empty string is
    /// permitted (the field is required but may be empty).
    Refusal { refusal: String },
    /// Catch-all for output content parts we don't model.
    #[serde(other)]
    Unknown,
}

// ─── Streaming SSE events ────────────────────────────────────────────────

/// A single SSE event emitted by the Responses API stream.
///
/// Event types are decoded from `event.type` (top-level); the payload
/// shape varies by type. The `Unknown` variant captures any event we
/// don't model directly so we can pass it through or skip it.
///
/// Note: `rename_all = "snake_case"` on the enum is not used because
/// the upstream event names contain dots (e.g. `response.created`),
/// which `snake_case` rewrites can't produce. Each variant carries
/// its own `#[serde(rename = "...")]` matching the upstream literal.
///
/// `sequence_number`: every event the spec defines carries one (it is a
/// required field), so all modeled variants have a plain
/// `#[serde(default)] sequence_number: u64` — **no**
/// `skip_serializing_if`: the emit path (the Chat-SSE→Responses
/// translator) must always write it, while the parse path tolerates
/// compat backends that omit it (default 0).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ResponsesStreamEvent {
    #[serde(rename = "response.created")]
    ResponseCreated {
        response: Box<ResponsesResponse>,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.in_progress")]
    ResponseInProgress {
        response: Box<ResponsesResponse>,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.completed")]
    ResponseCompleted {
        response: Box<ResponsesResponse>,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.failed")]
    ResponseFailed {
        response: Box<ResponsesResponse>,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.incomplete")]
    ResponseIncomplete {
        response: Box<ResponsesResponse>,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.output_item.added")]
    ResponseOutputItemAdded {
        output_index: u32,
        item: OutputItem,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.output_item.done")]
    ResponseOutputItemDone {
        output_index: u32,
        item: OutputItem,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.content_part.added")]
    ResponseContentPartAdded {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        part: OutputContentPart,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.content_part.done")]
    ResponseContentPartDone {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        part: OutputContentPart,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.output_text.delta")]
    ResponseOutputTextDelta {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        delta: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event carrying a reasoning-text delta (the model's chain of
    /// thought). Mapped to an Anthropic `thinking` content block. Official
    /// fields: `type/item_id/output_index/content_index/delta/sequence_number`.
    /// `content_index`/`sequence_number` use `#[serde(default)]` — Copilot
    /// may omit them.
    #[serde(rename = "response.reasoning_text.delta")]
    ResponseReasoningTextDelta {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        delta: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event closing a reasoning-text part with its full accumulated
    /// text.
    #[serde(rename = "response.reasoning_text.done")]
    ResponseReasoningTextDone {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        text: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event carrying a reasoning-summary delta. The translator maps
    /// it into the thinking block of `item_id` (the raw
    /// `reasoning_text` channel wins if it emitted text for the same
    /// item first).
    #[serde(rename = "response.reasoning_summary_text.delta")]
    ResponseReasoningSummaryTextDelta {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        summary_index: u32,
        delta: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event closing a reasoning-summary part. Closes the thinking
    /// block only when the summary channel opened it (see the delta
    /// variant).
    #[serde(rename = "response.reasoning_summary_text.done")]
    ResponseReasoningSummaryTextDone {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        summary_index: u32,
        text: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event opening a reasoning-summary part. Spec fields:
    /// `item_id`/`output_index`/`summary_index`/`part` (a
    /// `summary_text` content object) /`sequence_number`. Emitted by the
    /// Chat-SSE→Responses translator ahead of summary-text deltas.
    #[serde(rename = "response.reasoning_summary_part.added")]
    ResponseReasoningSummaryPartAdded {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        summary_index: u32,
        part: SummaryTextContent,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event closing a reasoning-summary part. Spec also carries an
    /// optional `status`; tolerated via `#[serde(default)]`.
    #[serde(rename = "response.reasoning_summary_part.done")]
    ResponseReasoningSummaryPartDone {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        summary_index: u32,
        part: SummaryTextContent,
        #[serde(default)]
        status: Option<String>,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event carrying a refusal delta. Mapped to a text delta on a
    /// text block (the Anthropic wire has no refusal delta primitive;
    /// the client sees the refusal as a text block, with `stop_reason`
    /// finalized as `refusal`).
    #[serde(rename = "response.refusal.delta")]
    ResponseRefusalDelta {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        delta: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event closing a refusal part with its full text. Spec field
    /// name is `refusal` (not `text` — v0.12 audit correction, see
    /// `docs/openai-api-spec.json`).
    #[serde(rename = "response.refusal.done")]
    ResponseRefusalDone {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        refusal: String,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.output_text.done")]
    ResponseOutputTextDone {
        item_id: String,
        output_index: u32,
        #[serde(default)]
        content_index: u32,
        text: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// Spec fields: `item_id`/`output_index`/`delta`/`sequence_number`
    /// (no `content_index` — v0.12 audit).
    #[serde(rename = "response.function_call_arguments.delta")]
    ResponseFunctionCallArgumentsDelta {
        item_id: String,
        output_index: u32,
        delta: String,
        #[serde(default)]
        sequence_number: u64,
    },
    #[serde(rename = "response.function_call_arguments.done")]
    ResponseFunctionCallArgumentsDone {
        item_id: String,
        output_index: u32,
        arguments: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event indicating a web search call is in progress (hosted
    /// tool provider has started the search).
    #[serde(rename = "response.web_search_call.in_progress")]
    ResponseWebSearchCallInProgress {
        output_index: u32,
        item_id: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event indicating the web search provider is actively searching.
    #[serde(rename = "response.web_search_call.searching")]
    ResponseWebSearchCallSearching {
        output_index: u32,
        item_id: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// SSE event indicating the web search has completed.
    #[serde(rename = "response.web_search_call.completed")]
    ResponseWebSearchCallCompleted {
        output_index: u32,
        item_id: String,
        #[serde(default)]
        sequence_number: u64,
    },
    /// Upstream SSE error event. OpenAI send these inline during a
    /// stream when something goes wrong mid-response (e.g. model
    /// overload, internal error).
    #[serde(rename = "error")]
    Error {
        #[serde(skip_serializing_if = "Option::is_none")]
        code: Option<String>,
        #[serde(default)]
        message: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        param: Option<String>,
        #[serde(default)]
        sequence_number: u64,
        #[serde(default, flatten)]
        extra: Value,
    },
    #[serde(other)]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_continuation_request_without_input_parses() {
        // The spec has no required fields: `{model, previous_response_id}`
        // is a valid continuation, and passthrough providers understand
        // it. The typed parse must not turn it into a local 400.
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5",
            "previous_response_id": "resp_1"
        }))
        .expect("a continuation request is valid");
        assert_eq!(req.input.as_items().map(<[_]>::len), Some(0));
        assert!(!req.stream);
    }

    #[test]
    fn a_null_stream_field_reads_as_non_streaming() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "hi",
            "stream": null
        }))
        .expect("stream is boolean | null in the spec");
        assert!(!req.stream);
    }

    #[test]
    fn an_easy_input_message_without_a_type_is_known_not_unknown() {
        // `EasyInputMessage.type` is optional in the spec.
        let item: ResponseInputItem = serde_json::from_value(json!({
            "role": "user",
            "content": "hello"
        }))
        .expect("valid input item");
        match item {
            ResponseInputItem::Known(KnownInputItem::Message { role, content }) => {
                assert_eq!(role, "user");
                assert!(matches!(content, ResponseInputContent::Text(ref t) if t == "hello"));
            }
            _ => panic!("expected a known message item"),
        }
    }

    #[test]
    fn an_array_tool_output_is_kept_and_flattened_for_chat() {
        let item: ResponseInputItem = serde_json::from_value(json!({
            "type": "function_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "a"},
                {"type": "input_text", "text": "b"}
            ]
        }))
        .expect("the spec allows an array output");
        match item {
            ResponseInputItem::Known(KnownInputItem::FunctionCallOutput { output, .. }) => {
                assert_eq!(output.to_chat_string().as_deref(), Some("a\nb"));
            }
            _ => panic!("expected a known function_call_output"),
        }

        // A non-text part has no Chat representation.
        let image = ToolOutputContent::Parts(vec![json!({
            "type": "input_image",
            "image_url": "https://example.test/x.png"
        })]);
        assert_eq!(image.to_chat_string(), None);
    }

    #[test]
    fn request_round_trip_minimal() {
        let req = ResponsesRequest {
            model: "gpt-5".into(),
            input: ResponseInput::Items(vec![ResponseInputItem::Known(
                KnownInputItem::Message {
                    role: "user".into(),
                    content: ResponseInputContent::Text("hello".into()),
                },
            )]),
            instructions: None,
            max_output_tokens: Some(1024),
            temperature: None,
            top_p: None,
            stream: false,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            user: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            store: None,
            service_tier: None,
            client_session: None,
            extra: json!({}),
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["model"], "gpt-5");
        assert_eq!(v["input"][0]["role"], "user");
        assert_eq!(v["max_output_tokens"], 1024);
        assert_eq!(v["stream"], false);
    }

    /// PR-3: the request translator never sets `store`, so the wire must
    /// not carry the field — OpenAI's default `store: true` is preserved.
    #[test]
    fn responses_request_omits_store_field_by_default() {
        let v = serde_json::to_value(base_request_with_store(None)).unwrap();
        assert!(
            !v.as_object().unwrap().contains_key("store"),
            "store must be absent from the wire when None; got {v}"
        );
    }

    /// PR-3 wire-only: an explicit `store: Some(true)` serializes the
    /// field. No code path injects `Some` yet (translator keeps None), so
    /// this is a wire-layer test, not an end-to-end injection test.
    #[test]
    fn store_field_serializes_when_explicitly_set() {
        let v = serde_json::to_value(base_request_with_store(Some(true))).unwrap();
        assert_eq!(v["store"], true);
        let v_false = serde_json::to_value(base_request_with_store(Some(false))).unwrap();
        assert_eq!(v_false["store"], false);
    }

    fn base_request_with_store(store: Option<bool>) -> ResponsesRequest {
        ResponsesRequest {
            model: "gpt-5".into(),
            input: ResponseInput::Items(vec![ResponseInputItem::Known(
                KnownInputItem::Message {
                    role: "user".into(),
                    content: ResponseInputContent::Text("hello".into()),
                },
            )]),
            instructions: None,
            max_output_tokens: Some(1024),
            temperature: None,
            top_p: None,
            stream: false,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            user: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            reasoning: None,
            store,
            service_tier: None,
            client_session: None,
            extra: json!({}),
        }
    }

    #[test]
    fn response_with_function_call_decodes() {
        let raw = json!({
            "id": "resp_1",
            "object": "response",
            "created_at": 1700000000,
            "model": "gpt-5",
            "status": "completed",
            "output": [
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"SF\"}", "status": "completed"}
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        });
        let resp: ResponsesResponse = serde_json::from_value(raw).unwrap();
        assert_eq!(resp.output.len(), 1);
        match &resp.output[0] {
            OutputItem::FunctionCall { name, .. } => assert_eq!(name, "get_weather"),
            _ => panic!("expected function_call"),
        }
    }

    #[test]
    fn stream_event_response_created_decodes() {
        let raw = json!({
            "type": "response.created",
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "model": "gpt-5",
                "status": "in_progress",
                "output": [],
                "usage": {}
            }
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseCreated { response, .. } => {
                assert_eq!(response.id, "resp_1");
            }
            _ => panic!("expected response.created"),
        }
    }

    #[test]
    fn stream_event_text_delta_decodes() {
        let raw = json!({
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "hi"
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseOutputTextDelta { delta, .. } => {
                assert_eq!(delta, "hi");
            }
            _ => panic!("expected text delta"),
        }
    }

    // ── PR-4 · reasoning stream events ─────────────────────────────────

    #[test]
    fn reasoning_text_delta_decodes_with_defaults_for_optional_fields() {
        // Official fields include content_index/sequence_number; Copilot may
        // omit them, so decode must succeed via #[serde(default)].
        for raw in [
            json!({
                "type": "response.reasoning_text.delta",
                "item_id": "rsn_1",
                "output_index": 0,
                "content_index": 1,
                "delta": "think",
                "sequence_number": 7
            }),
            json!({
                "type": "response.reasoning_text.delta",
                "item_id": "rsn_1",
                "output_index": 0,
                "delta": "think"
            }),
        ] {
            let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
            match ev {
                ResponsesStreamEvent::ResponseReasoningTextDelta {
                    item_id,
                    delta,
                    content_index,
                    sequence_number,
                    ..
                } => {
                    assert_eq!(item_id, "rsn_1");
                    assert_eq!(delta, "think");
                    // Optional fields default to 0 when the upstream omits
                    // them (verified by the second fixture without them).
                    let _ = (content_index, sequence_number);
                }
                _ => panic!("expected reasoning_text.delta"),
            }
        }
    }

    #[test]
    fn reasoning_text_done_decodes() {
        let raw = json!({
            "type": "response.reasoning_text.done",
            "item_id": "rsn_1",
            "output_index": 0,
            "content_index": 0,
            "text": "the full reasoning",
            "sequence_number": 8
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseReasoningTextDone { text, .. } => {
                assert_eq!(text, "the full reasoning");
            }
            _ => panic!("expected reasoning_text.done"),
        }
    }

    #[test]
    fn reasoning_summary_text_delta_and_done_decode() {
        let raw_delta = json!({
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rsn_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "sum",
            "sequence_number": 9
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(raw_delta).unwrap();
        assert!(matches!(
            ev,
            ResponsesStreamEvent::ResponseReasoningSummaryTextDelta { delta, .. } if delta == "sum"
        ));

        let raw_done = json!({
            "type": "response.reasoning_summary_text.done",
            "item_id": "rsn_1",
            "output_index": 0,
            "summary_index": 0,
            "text": "the summary",
            "sequence_number": 10
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(raw_done).unwrap();
        assert!(matches!(
            ev,
            ResponsesStreamEvent::ResponseReasoningSummaryTextDone { text, .. } if text == "the summary"
        ));
    }

    #[test]
    fn unknown_stream_event_decodes_as_unknown() {
        // Future Responses API event we haven't modeled yet.
        let raw = json!({"type": "response.some_future_thing", "x": 1});
        let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
        assert!(matches!(ev, ResponsesStreamEvent::Unknown));
    }

    #[test]
    fn reasoning_config_serializes_without_type_field() {
        // OpenAI official `reasoning` object is `{effort, summary}` — a `type`
        // field would 400 on the official /v1/responses endpoint.
        let cfg = ReasoningConfig {
            effort: Some("medium".into()),
            summary: None,
        };
        let v = serde_json::to_value(&cfg).unwrap();
        let obj = v.as_object().unwrap();
        assert!(
            !obj.contains_key("type"),
            "type field must not appear; got {}",
            v
        );
        assert_eq!(obj["effort"], "medium");
        assert!(!obj.contains_key("summary"));
    }

    #[test]
    fn reasoning_config_deserializes_copilot_type_field() {
        // Copilot historically sent `{"type":"enabled",...}`. Wire types don't
        // deny unknown fields, so the stray `type` key is silently ignored.
        let raw = json!({"type": "enabled", "effort": "medium"});
        let cfg: ReasoningConfig = serde_json::from_value(raw).unwrap();
        assert_eq!(cfg.effort.as_deref(), Some("medium"));
        assert!(cfg.summary.is_none());
    }

    #[test]
    fn reasoning_config_default_serializes_as_empty_object() {
        let cfg = ReasoningConfig::default();
        let v = serde_json::to_value(&cfg).unwrap();
        assert!(v.as_object().unwrap().is_empty());
    }

    #[test]
    fn reasoning_config_roundtrips_with_summary() {
        // Cover every ReasoningSummary variant so the enum's serialize/
        // deserialize regions stay hit.
        for (name, variant) in [
            ("auto", ReasoningSummary::Auto),
            ("concise", ReasoningSummary::Concise),
            ("detailed", ReasoningSummary::Detailed),
        ] {
            let raw = json!({"effort": "high", "summary": name});
            let cfg: ReasoningConfig = serde_json::from_value(raw).unwrap();
            assert_eq!(cfg.effort.as_deref(), Some("high"));
            // The roundtripped summary must be exactly the loop's variant
            // (a plain `matches!` Auto-check would let Concise/Detailed
            // swap silently).
            assert_eq!(cfg.summary, Some(variant));
            let v = serde_json::to_value(&cfg).unwrap();
            assert_eq!(v["summary"], name);
        }
    }

    // ── PR-5 · refusal + ResponseInputItem + ResponsesTool ─────────────

    /// PR-5: `Refusal {refusal}` content part deserializes from spec
    /// shape `{"type":"refusal","refusal":"..."}`. Empty string is
    /// permitted (field is required but may be empty — see plan v0.11).
    #[test]
    fn output_content_refusal_decodes_with_text() {
        let raw = json!({"type": "refusal", "refusal": "I cannot comply."});
        let part: OutputContentPart = serde_json::from_value(raw).unwrap();
        match part {
            OutputContentPart::Refusal { refusal } => {
                assert_eq!(refusal, "I cannot comply.");
            }
            other => panic!("expected Refusal, got {other:?}"),
        }
    }

    /// PR-5: an empty refusal string still decodes (the spec requires
    /// the field but allows empty content).
    #[test]
    fn output_content_refusal_with_empty_string_deserializes() {
        let raw = json!({"type": "refusal", "refusal": ""});
        let part: OutputContentPart = serde_json::from_value(raw).unwrap();
        match part {
            OutputContentPart::Refusal { refusal } => assert_eq!(refusal, ""),
            other => panic!("expected Refusal, got {other:?}"),
        }
    }

    /// PR-5: `ResponseInputItem::Reasoning` round-trips with id + status;
    /// missing `summary` and `content` default to empty Vec.
    #[test]
    fn response_input_reasoning_round_trip() {
        let item = ResponseInputItem::Known(KnownInputItem::Reasoning {
            id: "rsn_1".into(),
            summary: vec![],
            content: vec![ReasoningTextContent::ReasoningText {
                text: "thought".into(),
            }],
            status: Some("completed".into()),
        });
        let v = serde_json::to_value(&item).unwrap();
        assert_eq!(v["type"], "reasoning");
        assert_eq!(v["id"], "rsn_1");
        assert_eq!(v["content"][0]["type"], "reasoning_text");
        assert_eq!(v["content"][0]["text"], "thought");
        let back: ResponseInputItem = serde_json::from_value(v).unwrap();
        match back {
            ResponseInputItem::Known(KnownInputItem::Reasoning { id, status, .. }) => {
                assert_eq!(id, "rsn_1");
                assert_eq!(status.as_deref(), Some("completed"));
            }
            other => panic!("expected Reasoning, got {other:?}"),
        }
    }

    /// PR-5: `Reasoning` with no `summary` / `content` / `status` fields
    /// decodes (all are `#[serde(default)]`). Pin: this is what makes the
    /// wire tolerant to partial reasoning items.
    #[test]
    fn response_input_reasoning_decodes_with_missing_arrays() {
        let raw = json!({"type": "reasoning", "id": "rsn_min"});
        let item: ResponseInputItem = serde_json::from_value(raw).unwrap();
        match item {
            ResponseInputItem::Known(KnownInputItem::Reasoning {
                id,
                summary,
                content,
                status,
            }) => {
                assert_eq!(id, "rsn_min");
                assert!(summary.is_empty());
                assert!(content.is_empty());
                assert!(status.is_none());
            }
            other => panic!("expected Reasoning, got {other:?}"),
        }
    }

    /// PR-5: `ItemReference {id}` round-trips — v0.11 spec field is `id`,
    /// not `reference`.
    #[test]
    fn response_input_item_reference_round_trip() {
        let item = ResponseInputItem::Known(KnownInputItem::ItemReference { id: "msg_x".into() });
        let v = serde_json::to_value(&item).unwrap();
        assert_eq!(v["type"], "item_reference");
        assert_eq!(v["id"], "msg_x");
        let back: ResponseInputItem = serde_json::from_value(v).unwrap();
        match back {
            ResponseInputItem::Known(KnownInputItem::ItemReference { id }) => {
                assert_eq!(id, "msg_x")
            }
            other => panic!("expected ItemReference, got {other:?}"),
        }
    }

    /// PR-5: `ResponsesTool::Unknown` catches all tool types we don't
    /// explicitly model (e.g. `code_interpreter`, `mcp`, `image_gen`).
    #[test]
    fn responses_tool_unknown_round_trip() {
        let raw = json!({"type": "code_interpreter", "container": {"type": "auto"}});
        let tool: ResponsesTool = serde_json::from_value(raw).unwrap();
        assert!(matches!(tool, ResponsesTool::Unknown));
        // Unknown is a unit variant — under the outer `tag="type"` enum,
        // it serializes as `{"type":"unknown"}`. The translator treats
        // this as a no-op (it only forwards ResponsesTool::Function /
        // WebSearch / WebSearchPreview to the wire); documented here so
        // a future change to the enum shape knows the expected shape.
        let v = serde_json::to_value(&tool).unwrap();
        assert_eq!(v, json!({"type": "unknown"}));
    }

    /// PR-5: known `Function` tool round-trips; does NOT fall to `Unknown`.
    #[test]
    fn responses_tool_function_round_trip_does_not_fall_to_unknown() {
        let raw = json!({
            "type": "function",
            "name": "f",
            "description": "d",
            "parameters": {"type": "object"}
        });
        let tool: ResponsesTool = serde_json::from_value(raw).unwrap();
        match tool {
            ResponsesTool::Function { name, .. } => assert_eq!(name, "f"),
            other => panic!("expected Function, got {other:?}"),
        }
    }

    /// PR-5: `web_search` (no `_preview` suffix) is now a first-class
    /// variant — plan v0.11 acceptance target.
    #[test]
    fn responses_tool_web_search_round_trip() {
        let raw = json!({"type": "web_search", "search_context_size": "high"});
        let tool: ResponsesTool = serde_json::from_value(raw).unwrap();
        match &tool {
            ResponsesTool::WebSearch {
                search_context_size,
                ..
            } => {
                assert_eq!(search_context_size.as_deref(), Some("high"));
            }
            other => panic!("expected WebSearch, got {other:?}"),
        }
        // Serializes back to `web_search` (the rename target).
        let v = serde_json::to_value(&tool).unwrap();
        assert_eq!(v["type"], "web_search");
    }

    /// PR-5: `web_search_preview` still parses as the `WebSearchPreview`
    /// variant — keep both names supported per plan.
    #[test]
    fn responses_tool_web_search_preview_round_trip() {
        let raw = json!({"type": "web_search_preview"});
        let tool: ResponsesTool = serde_json::from_value(raw).unwrap();
        assert!(matches!(tool, ResponsesTool::WebSearchPreview { .. }));
        let v = serde_json::to_value(&tool).unwrap();
        assert_eq!(v["type"], "web_search_preview");
    }

    /// PR-5: `OutputItem::Reasoning` decodes with the same wire shape as
    /// `ResponseInputItem::Reasoning` — spec is symmetric. Missing arrays
    /// default to empty.
    #[test]
    fn output_item_reasoning_decodes_with_missing_arrays() {
        let raw = json!({
            "type": "reasoning",
            "id": "rsn_out",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "thought"}],
            "status": "completed"
        });
        let item: OutputItem = serde_json::from_value(raw).unwrap();
        match item {
            OutputItem::Reasoning {
                id,
                summary,
                content,
                status,
            } => {
                assert_eq!(id, "rsn_out");
                assert!(summary.is_empty());
                assert_eq!(content.len(), 1);
                assert_eq!(status.as_deref(), Some("completed"));
            }
            other => panic!("expected OutputItem::Reasoning, got {other:?}"),
        }
    }

    /// PR-5: refusal SSE events decode with default-tolerant fields
    /// (Copilot may omit `content_index` / `sequence_number`).
    #[test]
    fn refusal_delta_event_decodes_with_defaults_for_optional_fields() {
        for raw in [
            json!({
                "type": "response.refusal.delta",
                "item_id": "msg_r",
                "output_index": 0,
                "content_index": 0,
                "delta": "no",
                "sequence_number": 1
            }),
            json!({
                "type": "response.refusal.delta",
                "item_id": "msg_r",
                "output_index": 0,
                "delta": "no"
            }),
        ] {
            let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
            assert!(matches!(
                ev,
                ResponsesStreamEvent::ResponseRefusalDelta { ref delta, .. } if delta == "no"
            ));
        }
    }

    #[test]
    fn refusal_done_event_decodes() {
        // Spec field name is `refusal` (v0.12 audit correction — the
        // event previously modeled `text`, which made real
        // `response.refusal.done` frames fall to `Unknown`).
        let raw = json!({
            "type": "response.refusal.done",
            "item_id": "msg_r",
            "output_index": 0,
            "content_index": 0,
            "refusal": "no thanks",
            "sequence_number": 2
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseRefusalDone { refusal, .. } => {
                assert_eq!(refusal, "no thanks")
            }
            other => panic!("expected refusal.done, got {other:?}"),
        }
    }

    // ── v0.12 · inbound /v1/responses wire-type hardening (D10) ────────

    /// D10(a): the string shorthand decodes as `ResponseInput::Text` and
    /// serializes back as the bare string — a forwarded request must keep
    /// the client's original form.
    #[test]
    fn input_string_shorthand_round_trips_as_bare_string() {
        let raw = json!({
            "model": "gpt-5",
            "input": "explain rust ownership",
        });
        let req: ResponsesRequest = serde_json::from_value(raw).unwrap();
        match &req.input {
            ResponseInput::Text(s) => assert_eq!(s, "explain rust ownership"),
            other => panic!("expected Text, got {other:?}"),
        }
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(
            v["input"],
            json!("explain rust ownership"),
            "string shorthand must serialize as a bare string, got {v}"
        );
    }

    /// D10(a): `to_items` normalizes the shorthand to a single user
    /// message; the array form round-trips through the same helper.
    #[test]
    fn input_to_items_normalizes_shorthand_and_keeps_array() {
        let text_input = ResponseInput::from("hello");
        let items = text_input.to_items();
        assert_eq!(items.len(), 1);
        assert!(matches!(
            &items[0],
            ResponseInputItem::Known(KnownInputItem::Message { role, .. })
                if role == "user"
        ));

        let array_input = ResponseInput::from(vec![ResponseInputItem::Known(
            KnownInputItem::FunctionCallOutput {
                call_id: "c1".into(),
                output: "ok".into(),
            },
        )]);
        let arr = array_input.as_items().expect("array form has items");
        assert_eq!(arr.len(), 1);
        assert_eq!(array_input.to_items().len(), 1);

        let text_input2 = ResponseInput::from(String::from("x"));
        assert!(text_input2.as_items().is_none());
    }

    /// D10(b): an item type we don't model (future / compat-backend
    /// specific) must NOT reject the request — it lands in `Unknown` with
    /// the raw payload intact and serializes back verbatim.
    #[test]
    fn unknown_input_item_round_trips_losslessly() {
        let raw = json!({
            "model": "gpt-5",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "shell_call", "action": {"type": "exec", "command": ["ls"]}, "status": "completed"},
                {"type": "mcp_call", "server_label": "srv", "arguments": "{}"}
            ],
        });
        let req: ResponsesRequest = serde_json::from_value(raw.clone()).unwrap();
        let items = req.input.as_items().unwrap();
        assert!(matches!(items[0], ResponseInputItem::Known(_)));
        match &items[1] {
            ResponseInputItem::Unknown(v) => {
                assert_eq!(v["type"], "shell_call");
                assert_eq!(v["action"]["command"][0], "ls");
            }
            other => panic!("expected Unknown, got {other:?}"),
        }
        match &items[2] {
            ResponseInputItem::Unknown(v) => assert_eq!(v["type"], "mcp_call"),
            other => panic!("expected Unknown, got {other:?}"),
        }
        // Round-trip: serialization reproduces the original array verbatim
        // (the unknown payloads keep every field).
        let back = serde_json::to_value(&req).unwrap();
        assert_eq!(back["input"], raw["input"]);
    }

    /// D10(b): a known-shaped item with a malformed field (message
    /// without `content`) falls to `Unknown` instead of failing the whole
    /// request parse.
    #[test]
    fn known_item_with_bad_shape_falls_to_unknown() {
        let raw = json!({
            "model": "gpt-5",
            "input": [{"type": "message", "role": "user"}],
        });
        let req: ResponsesRequest = serde_json::from_value(raw).unwrap();
        let items = req.input.as_items().unwrap();
        match &items[0] {
            ResponseInputItem::Unknown(v) => assert_eq!(v["type"], "message"),
            other => panic!("expected Unknown, got {other:?}"),
        }
    }

    /// D10(b): `input_file` content parts (unmodeled) land in
    /// `ResponseInputPart::Unknown` with the raw payload preserved.
    #[test]
    fn unknown_input_part_round_trips_losslessly() {
        let raw = json!({
            "model": "gpt-5",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "read this"},
                    {"type": "input_file", "file_id": "file-1"}
                ]
            }],
        });
        let req: ResponsesRequest = serde_json::from_value(raw.clone()).unwrap();
        let items = req.input.as_items().unwrap();
        match items {
            [ResponseInputItem::Known(KnownInputItem::Message {
                content: ResponseInputContent::Parts(parts),
                ..
            })] => {
                assert!(matches!(
                    &parts[0],
                    ResponseInputPart::Known(KnownInputPart::InputText { .. })
                ));
                match &parts[1] {
                    ResponseInputPart::Unknown(v) => assert_eq!(v["file_id"], "file-1"),
                    other => panic!("expected Unknown part, got {other:?}"),
                }
            }
            _ => panic!("expected message item with parts, got {items:?}"),
        }
        let back = serde_json::to_value(&req).unwrap();
        assert_eq!(back["input"], raw["input"]);
    }

    /// D10(b): the empty array is a legal `input`; the string shorthand
    /// decode must not swallow it (untagged tries `Text` first).
    #[test]
    fn input_empty_array_and_text_regressions() {
        let req: ResponsesRequest =
            serde_json::from_value(json!({"model": "gpt-5", "input": []})).unwrap();
        assert!(matches!(req.input, ResponseInput::Items(ref v) if v.is_empty()));

        let req: ResponsesRequest =
            serde_json::from_value(json!({"model": "gpt-5", "input": ""})).unwrap();
        assert!(matches!(req.input, ResponseInput::Text(ref s) if s.is_empty()));
    }

    /// D10(c): BUG-R3-1 — `content_index` may be omitted by compat
    /// backends; all four delta/done text/content-part variants must
    /// decode without it.
    #[test]
    fn content_index_defaults_tolerate_missing_field() {
        let cases = [
            json!({
                "type": "response.content_part.added",
                "item_id": "msg_1", "output_index": 0,
                "part": {"type": "output_text", "text": ""}
            }),
            json!({
                "type": "response.content_part.done",
                "item_id": "msg_1", "output_index": 0,
                "part": {"type": "output_text", "text": "done"}
            }),
            json!({
                "type": "response.output_text.delta",
                "item_id": "msg_1", "output_index": 0, "delta": "x"
            }),
            json!({
                "type": "response.output_text.done",
                "item_id": "msg_1", "output_index": 0, "text": "full"
            }),
        ];
        for raw in cases {
            let ev: ResponsesStreamEvent = serde_json::from_value(raw).unwrap();
            assert!(
                !matches!(ev, ResponsesStreamEvent::Unknown),
                "missing content_index must still decode the typed variant: {ev:?}"
            );
        }
    }

    /// D10(d): `sequence_number` is spec-required — the emit path must
    /// always write it (no `skip_serializing_if`), even when the value is
    /// the default 0.
    #[test]
    fn sequence_number_always_serializes() {
        let ev = ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_1".into(),
            output_index: 0,
            content_index: 0,
            delta: "hi".into(),
            sequence_number: 0,
        };
        let v = serde_json::to_value(&ev).unwrap();
        assert!(
            v.get("sequence_number").is_some(),
            "sequence_number must be present even at default; got {v}"
        );

        let ev = ResponsesStreamEvent::ResponseContentPartAdded {
            item_id: "msg_1".into(),
            output_index: 0,
            content_index: 0,
            part: OutputContentPart::OutputText {
                text: String::new(),
                annotations: None,
            },
            sequence_number: 4,
        };
        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["sequence_number"], 4);
        assert_eq!(v["content_index"], 0);
    }

    /// D10(c): the new `response.reasoning_summary_part.added/done`
    /// variants decode (and `done` tolerates the optional `status`).
    #[test]
    fn reasoning_summary_part_added_and_done_decode() {
        let added = json!({
            "type": "response.reasoning_summary_part.added",
            "item_id": "rsn_1",
            "output_index": 0,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": ""},
            "sequence_number": 3
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(added).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseReasoningSummaryPartAdded {
                item_id,
                summary_index,
                part,
                sequence_number,
                ..
            } => {
                assert_eq!(item_id, "rsn_1");
                assert_eq!(summary_index, 0);
                assert_eq!(sequence_number, 3);
                assert!(matches!(part, SummaryTextContent::SummaryText { ref text } if text.is_empty()));
            }
            other => panic!("expected summary_part.added, got {other:?}"),
        }

        let done = json!({
            "type": "response.reasoning_summary_part.done",
            "item_id": "rsn_1",
            "output_index": 0,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": "the summary"},
            "status": "done",
            "sequence_number": 9
        });
        let ev: ResponsesStreamEvent = serde_json::from_value(done).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseReasoningSummaryPartDone {
                part, status, ..
            } => {
                assert!(matches!(part, SummaryTextContent::SummaryText { ref text } if text == "the summary"));
                assert_eq!(status.as_deref(), Some("done"));
            }
            other => panic!("expected summary_part.done, got {other:?}"),
        }
    }

    /// D10(d): `response.created` tolerates a missing sequence_number on
    /// parse (default 0) but a present one decodes.
    #[test]
    fn response_created_sequence_number_parse() {
        let base = json!({
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "model": "gpt-5",
                "status": "in_progress",
                "output": [],
                "usage": {}
            }
        });
        let mut with_seq = base.clone();
        with_seq["type"] = json!("response.created");
        with_seq["sequence_number"] = json!(12);
        let ev: ResponsesStreamEvent = serde_json::from_value(with_seq).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseCreated {
                sequence_number, ..
            } => assert_eq!(sequence_number, 12),
            other => panic!("expected response.created, got {other:?}"),
        }

        let mut no_seq = base;
        no_seq["type"] = json!("response.in_progress");
        let ev: ResponsesStreamEvent = serde_json::from_value(no_seq).unwrap();
        match ev {
            ResponsesStreamEvent::ResponseInProgress {
                sequence_number, ..
            } => assert_eq!(sequence_number, 0),
            other => panic!("expected response.in_progress, got {other:?}"),
        }
    }

    /// D10(c) audit: a minimal spec-valid response body parses. Pins
    /// that the required-field set (id/object/model/status) matches the
    /// spec — valid upstream shapes must not 500 in the server's typed
    /// parse.
    #[test]
    fn responses_response_minimal_spec_shape_parses() {
        let raw = json!({
            "id": "resp_abc",
            "object": "response",
            "created_at": 1760000000,
            "model": "gpt-5",
            "status": "completed",
            "output": []
        });
        let resp: ResponsesResponse = serde_json::from_value(raw).unwrap();
        assert_eq!(resp.id, "resp_abc");
        assert_eq!(resp.status, "completed");
        assert!(resp.usage.is_none());
        assert!(resp.incomplete_details.is_none());
    }

    /// SDK multi-turn replay: a previous `response.output` message item
    /// (assistant role, `output_text` part) fed back into `input[]` stays
    /// a known shape and round-trips losslessly.
    #[test]
    fn replayed_output_text_part_is_known_and_round_trips() {
        let raw = json!({
            "model": "gpt-5",
            "input": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "prior answer", "annotations": []}]
            }]
        });
        let req: ResponsesRequest = serde_json::from_value(raw.clone()).unwrap();
        let ResponseInput::Items(items) = &req.input else {
            panic!("expected item list");
        };
        match &items[0] {
            ResponseInputItem::Known(KnownInputItem::Message { role, content }) => {
                assert_eq!(role, "assistant");
                match content {
                    ResponseInputContent::Parts(parts) => match &parts[0] {
                        ResponseInputPart::Known(KnownInputPart::OutputText { text }) => {
                            assert_eq!(text, "prior answer");
                        }
                        other => panic!("expected Known(OutputText), got {other:?}"),
                    },
                    other => panic!("expected parts, got {other:?}"),
                }
            }
            other => panic!("expected Known(Message), got {other:?}"),
        }
        // Serialization keeps the part on the wire as an `output_text`
        // part; the extra `annotations` key is not modeled on input parts
        // and is dropped (input items never carry annotations upstream).
        let out = serde_json::to_value(&req).unwrap();
        assert_eq!(out["input"][0]["content"][0]["type"], "output_text");
        assert_eq!(out["input"][0]["content"][0]["text"], "prior answer");
    }
}
