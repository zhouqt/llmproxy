//! Anthropic Messages API types.
//!
//! Reference: <https://docs.anthropic.com/en/api/messages>
//! Streaming events: <https://docs.anthropic.com/en/api/messages-streaming>

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

// ─── Request ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MessagesRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<SystemPrompt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Metadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    /// Top-level cache control breakpoint applied to the last cacheable block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControlEphemeral>,
    /// Container identifier for code execution reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    /// Geographic region for inference processing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
    /// Request service tier (`"auto"` or `"standard_only"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Output configuration (effort, json schema format).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_config: Option<OutputConfig>,
    /// User profile id (sent as `anthropic-user-profile-id` header).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_profile_id: Option<String>,
    /// Proxy-side marker: `max_tokens` was filled with the default because
    /// the inbound request named no output limit. Never serialized.
    #[serde(skip)]
    pub max_tokens_defaulted: bool,
    /// Proxy-side marker: the inbound request explicitly disabled reasoning
    /// (`reasoning_effort: "none"`). Never serialized.
    #[serde(skip)]
    pub reasoning_disabled: bool,
    /// The client's own conversation id, captured by the extractor from
    /// the inbound request headers (see `extractor::AppMessages`).
    ///
    /// Proxy-side context, **not** part of the Anthropic wire format:
    /// `skip` keeps it out of every outbound body — including the
    /// `anthropic` passthrough, which serializes this struct verbatim.
    /// It exists so a provider can echo the id upstream under another
    /// name (the `client-session` header sentinel in `identity.rs`).
    #[serde(skip)]
    pub client_session: Option<String>,
    /// Any additional fields not modelled above must still round-trip.
    #[serde(default, flatten, skip_serializing_if = "HashMap::is_empty")]
    pub extra: std::collections::HashMap<String, Value>,
}

/// The Messages `max_tokens` default, also used when a non-Anthropic
/// inbound request names no output limit. 4096 gives converted Chat and
/// Responses requests enough room for normal replies while staying below
/// every current model's output ceiling.
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

pub fn default_max_tokens() -> u32 {
    DEFAULT_MAX_TOKENS
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<SystemBlock>),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SystemBlock {
    #[serde(rename = "type")]
    pub kind: String, // "text"
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControlEphemeral>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Message {
    pub role: String, // "user" | "assistant"
    pub content: MessageContent,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

#[derive(Debug, Clone)]
pub enum ContentBlock {
    Text {
        text: String,
        cache_control: Option<CacheControlEphemeral>,
        citations: Option<Vec<Value>>,
    },
    Image {
        source: ImageSource,
        cache_control: Option<CacheControlEphemeral>,
    },
    Document {
        source: Value,
        cache_control: Option<CacheControlEphemeral>,
        citations: Option<Value>,
        context: Option<String>,
        title: Option<String>,
    },
    SearchResult {
        source: Value,
        cache_control: Option<CacheControlEphemeral>,
        title: Option<String>,
        content: Option<Vec<Value>>,
    },
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        cache_control: Option<CacheControlEphemeral>,
        caller: Option<Value>,
    },
    ToolResult {
        tool_use_id: String,
        content: ToolResultContent,
        cache_control: Option<CacheControlEphemeral>,
        is_error: Option<bool>,
    },
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
        cache_control: Option<CacheControlEphemeral>,
        caller: Option<Value>,
    },
    WebSearchToolResult {
        tool_use_id: String,
        content: Value,
        cache_control: Option<CacheControlEphemeral>,
    },
    WebFetchToolResult {
        tool_use_id: String,
        content: Value,
        cache_control: Option<CacheControlEphemeral>,
    },
    CodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        cache_control: Option<CacheControlEphemeral>,
    },
    BashCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        cache_control: Option<CacheControlEphemeral>,
    },
    TextEditorCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        cache_control: Option<CacheControlEphemeral>,
    },
    ToolSearchToolResult {
        tool_use_id: String,
        content: Value,
        cache_control: Option<CacheControlEphemeral>,
    },
    ContainerUpload {
        file_id: String,
        cache_control: Option<CacheControlEphemeral>,
    },
    MidConversationSystem {
        content: String,
        cache_control: Option<CacheControlEphemeral>,
    },
    /// Catch-all for unknown future block types — preserves all unknown
    /// fields so the proxy never silently drops a block the upstream may
    /// understand.
    Unknown(Value),
}

/// The serde mirror of [`ContentBlock`]: one variant per modelled block type.
///
/// Deserialisation goes through this type and then [`From<ContentBlockWire>`];
/// a tag this enum does not know lands on its `#[serde(other)]`
/// catch-all, and the caller keeps the raw block instead. Serialisation
/// converts back through the same mirror, so the field attributes
/// (`skip_serializing_if` in particular) stay in one place.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentBlockWire {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        citations: Option<Vec<Value>>,
    },
    Image {
        source: ImageSource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    Document {
        source: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        citations: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    SearchResult {
        source: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<Vec<Value>>,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<Value>,
    },
    ToolResult {
        tool_use_id: String,
        content: ToolResultContent,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<Value>,
    },
    WebSearchToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    WebFetchToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    CodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    BashCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    TextEditorCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    ToolSearchToolResult {
        tool_use_id: String,
        content: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    ContainerUpload {
        file_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    MidConversationSystem {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControlEphemeral>,
    },
    /// Catch-all for unknown future block types — preserves all unknown
    /// fields so the proxy never silently drops a block the upstream may
    /// understand.
    #[serde(other)]
    Unknown,
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Parse the raw JSON first: an unmodelled `type` must keep the
        // block's own bytes, not become a placeholder.
        let value = Value::deserialize(deserializer)?;
        match serde_json::from_value::<ContentBlockWire>(value.clone()) {
            Ok(ContentBlockWire::Unknown) => Ok(ContentBlock::Unknown(value)),
            Ok(known) => Ok(known.into()),
            Err(e) => Err(serde::de::Error::custom(e)),
        }
    }
}

impl Serialize for ContentBlock {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            ContentBlock::Unknown(value) => value.serialize(serializer),
            known => ContentBlockWire::from(known.clone()).serialize(serializer),
        }
    }
}

impl From<ContentBlockWire> for ContentBlock {
    fn from(wire: ContentBlockWire) -> Self {
        match wire {
            ContentBlockWire::Text { text, cache_control, citations } => ContentBlock::Text { text, cache_control, citations },
            ContentBlockWire::Image { source, cache_control } => ContentBlock::Image { source, cache_control },
            ContentBlockWire::Document { source, cache_control, citations, context, title } => ContentBlock::Document { source, cache_control, citations, context, title },
            ContentBlockWire::SearchResult { source, cache_control, title, content } => ContentBlock::SearchResult { source, cache_control, title, content },
            ContentBlockWire::Thinking { thinking, signature } => ContentBlock::Thinking { thinking, signature },
            ContentBlockWire::RedactedThinking { data } => ContentBlock::RedactedThinking { data },
            ContentBlockWire::ToolUse { id, name, input, cache_control, caller } => ContentBlock::ToolUse { id, name, input, cache_control, caller },
            ContentBlockWire::ToolResult { tool_use_id, content, cache_control, is_error } => ContentBlock::ToolResult { tool_use_id, content, cache_control, is_error },
            ContentBlockWire::ServerToolUse { id, name, input, cache_control, caller } => ContentBlock::ServerToolUse { id, name, input, cache_control, caller },
            ContentBlockWire::WebSearchToolResult { tool_use_id, content, cache_control } => ContentBlock::WebSearchToolResult { tool_use_id, content, cache_control },
            ContentBlockWire::WebFetchToolResult { tool_use_id, content, cache_control } => ContentBlock::WebFetchToolResult { tool_use_id, content, cache_control },
            ContentBlockWire::CodeExecutionToolResult { tool_use_id, content, cache_control } => ContentBlock::CodeExecutionToolResult { tool_use_id, content, cache_control },
            ContentBlockWire::BashCodeExecutionToolResult { tool_use_id, content, cache_control } => ContentBlock::BashCodeExecutionToolResult { tool_use_id, content, cache_control },
            ContentBlockWire::TextEditorCodeExecutionToolResult { tool_use_id, content, cache_control } => ContentBlock::TextEditorCodeExecutionToolResult { tool_use_id, content, cache_control },
            ContentBlockWire::ToolSearchToolResult { tool_use_id, content, cache_control } => ContentBlock::ToolSearchToolResult { tool_use_id, content, cache_control },
            ContentBlockWire::ContainerUpload { file_id, cache_control } => ContentBlock::ContainerUpload { file_id, cache_control },
            ContentBlockWire::MidConversationSystem { content, cache_control } => ContentBlock::MidConversationSystem { content, cache_control },
            // Classified by `Deserialize` before this conversion runs.
            ContentBlockWire::Unknown => unreachable!("ContentBlockWire::Unknown is classified in Deserialize"),
        }
    }
}

impl From<ContentBlock> for ContentBlockWire {
    fn from(block: ContentBlock) -> Self {
        match block {
            ContentBlock::Text { text, cache_control, citations } => ContentBlockWire::Text { text, cache_control, citations },
            ContentBlock::Image { source, cache_control } => ContentBlockWire::Image { source, cache_control },
            ContentBlock::Document { source, cache_control, citations, context, title } => ContentBlockWire::Document { source, cache_control, citations, context, title },
            ContentBlock::SearchResult { source, cache_control, title, content } => ContentBlockWire::SearchResult { source, cache_control, title, content },
            ContentBlock::Thinking { thinking, signature } => ContentBlockWire::Thinking { thinking, signature },
            ContentBlock::RedactedThinking { data } => ContentBlockWire::RedactedThinking { data },
            ContentBlock::ToolUse { id, name, input, cache_control, caller } => ContentBlockWire::ToolUse { id, name, input, cache_control, caller },
            ContentBlock::ToolResult { tool_use_id, content, cache_control, is_error } => ContentBlockWire::ToolResult { tool_use_id, content, cache_control, is_error },
            ContentBlock::ServerToolUse { id, name, input, cache_control, caller } => ContentBlockWire::ServerToolUse { id, name, input, cache_control, caller },
            ContentBlock::WebSearchToolResult { tool_use_id, content, cache_control } => ContentBlockWire::WebSearchToolResult { tool_use_id, content, cache_control },
            ContentBlock::WebFetchToolResult { tool_use_id, content, cache_control } => ContentBlockWire::WebFetchToolResult { tool_use_id, content, cache_control },
            ContentBlock::CodeExecutionToolResult { tool_use_id, content, cache_control } => ContentBlockWire::CodeExecutionToolResult { tool_use_id, content, cache_control },
            ContentBlock::BashCodeExecutionToolResult { tool_use_id, content, cache_control } => ContentBlockWire::BashCodeExecutionToolResult { tool_use_id, content, cache_control },
            ContentBlock::TextEditorCodeExecutionToolResult { tool_use_id, content, cache_control } => ContentBlockWire::TextEditorCodeExecutionToolResult { tool_use_id, content, cache_control },
            ContentBlock::ToolSearchToolResult { tool_use_id, content, cache_control } => ContentBlockWire::ToolSearchToolResult { tool_use_id, content, cache_control },
            ContentBlock::ContainerUpload { file_id, cache_control } => ContentBlockWire::ContainerUpload { file_id, cache_control },
            ContentBlock::MidConversationSystem { content, cache_control } => ContentBlockWire::MidConversationSystem { content, cache_control },
            // Serialized verbatim by the `Serialize` impl above.
            ContentBlock::Unknown(_) => unreachable!("ContentBlock::Unknown is serialized verbatim"),
        }
    }
}


#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageSource {
    #[serde(rename = "type")]
    pub kind: String, // "base64" | "url"
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub media_type: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ToolResultContent {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Tool {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Server-tool type discriminator (e.g. "web_search_20250305"). Anthropic
    /// server tools are not client-side functions — they must be forwarded
    /// upstream with their original type field. `None` for client function
    /// tools.
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "type")]
    pub kind: Option<String>,
    /// Tool schema. Required for function tools but absent on server tools
    /// (web_search, web_fetch, code_execution). Defaulted to `Value::Null`
    /// so Anthropic's hosted tool shapes (no `input_schema`) parse without
    /// 400. `Value::is_null` skip keeps absent-and-null off the wire.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub input_schema: Value,
    /// Server-tool parameters (max_uses, allowed_domains, user_location, …).
    /// Flattened so new hosted-tool fields can be added without further
    /// struct changes.
    #[serde(default, flatten, skip_serializing_if = "HashMap::is_empty")]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoice {
    Auto {
        /// When set, the model is disallowed from calling tools in
        /// parallel. Maps to OpenAI `parallel_tool_calls: false`;
        /// absent/unset → None (OpenAI's wire default is true, so leaving
        /// it absent is correct).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    Any {
        /// See [`ToolChoice::Auto`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    Tool {
        name: String,
        /// When set, the model is disallowed from calling the
        /// named tool in parallel. Maps to OpenAI
        /// `parallel_tool_calls: false`; absent/unset → None (OpenAI's
        /// wire default is true, so leaving it absent is correct).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    #[serde(other)]
    None,
}

impl ToolChoice {
    /// `disable_parallel_tool_use` when the variant carries it (`Auto`,
    /// `Any` and `Tool`); `None` for the unit fallback variant.
    pub fn disable_parallel_tool_use(&self) -> Option<bool> {
        match self {
            ToolChoice::Auto {
                disable_parallel_tool_use,
            }
            | ToolChoice::Any {
                disable_parallel_tool_use,
            }
            | ToolChoice::Tool {
                disable_parallel_tool_use,
                ..
            } => *disable_parallel_tool_use,
            ToolChoice::None => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Metadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String, // "enabled" | "disabled" | "adaptive"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
    /// `"summarized"` (default) or `"omitted"`. Controls whether the
    /// response carries a full thinking block or a redacted thinking block
    /// with only a signature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<String>,
}

/// `cache_control` block-annotation marker.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CacheControlEphemeral {
    #[serde(rename = "type")]
    pub kind: String, // "ephemeral"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>, // "5m" | "1h"
}

/// Output configuration: effort hint + JSON schema format.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OutputConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<Value>,
    /// Spec `Verbosity` (low/medium/high, default medium).
    /// Forwarded to OpenAI Chat `verbosity` and Responses
    /// `text.verbosity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<String>,
}

// ─── Response ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub role: String,
    pub content: Vec<ResponseBlock>,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_details: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<Value>,
    pub usage: Usage,
    /// Forward-compat hatch: any field the upstream adds that we don't
    /// model yet stays in the JSON.
    #[serde(default, flatten, skip_serializing_if = "HashMap::is_empty")]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone)]
pub enum ResponseBlock {
    Text {
        text: String,
        citations: Option<Vec<Value>>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        caller: Option<Value>,
    },
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
        caller: Option<Value>,
    },
    WebSearchToolResult {
        tool_use_id: String,
        content: Value,
    },
    WebFetchToolResult {
        tool_use_id: String,
        content: Value,
    },
    CodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
    },
    BashCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
    },
    TextEditorCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
    },
    ToolSearchToolResult {
        tool_use_id: String,
        content: Value,
    },
    ContainerUpload {
        file_id: String,
    },
    /// Forward-compat hatch for response block types we don't yet model.
    Unknown(Value),
}

/// The serde mirror of [`ResponseBlock`]: one variant per modelled block type.
///
/// Deserialisation goes through this type and then [`From<ResponseBlockWire>`];
/// a tag this enum does not know lands on its `#[serde(other)]`
/// catch-all, and the caller keeps the raw block instead. Serialisation
/// converts back through the same mirror, so the field attributes
/// (`skip_serializing_if` in particular) stay in one place.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseBlockWire {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        citations: Option<Vec<Value>>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<Value>,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ServerToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caller: Option<Value>,
    },
    WebSearchToolResult {
        tool_use_id: String,
        content: Value,
    },
    WebFetchToolResult {
        tool_use_id: String,
        content: Value,
    },
    CodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
    },
    BashCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
    },
    TextEditorCodeExecutionToolResult {
        tool_use_id: String,
        content: Value,
    },
    ToolSearchToolResult {
        tool_use_id: String,
        content: Value,
    },
    ContainerUpload {
        file_id: String,
    },
    /// Forward-compat hatch for response block types we don't yet model.
    #[serde(other)]
    Unknown,
}

impl<'de> Deserialize<'de> for ResponseBlock {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Parse the raw JSON first: an unmodelled `type` must keep the
        // block's own bytes, not become a placeholder.
        let value = Value::deserialize(deserializer)?;
        match serde_json::from_value::<ResponseBlockWire>(value.clone()) {
            Ok(ResponseBlockWire::Unknown) => Ok(ResponseBlock::Unknown(value)),
            Ok(known) => Ok(known.into()),
            Err(e) => Err(serde::de::Error::custom(e)),
        }
    }
}

impl Serialize for ResponseBlock {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            ResponseBlock::Unknown(value) => value.serialize(serializer),
            known => ResponseBlockWire::from(known.clone()).serialize(serializer),
        }
    }
}

impl From<ResponseBlockWire> for ResponseBlock {
    fn from(wire: ResponseBlockWire) -> Self {
        match wire {
            ResponseBlockWire::Text { text, citations } => ResponseBlock::Text { text, citations },
            ResponseBlockWire::ToolUse { id, name, input, caller } => ResponseBlock::ToolUse { id, name, input, caller },
            ResponseBlockWire::Thinking { thinking, signature } => ResponseBlock::Thinking { thinking, signature },
            ResponseBlockWire::RedactedThinking { data } => ResponseBlock::RedactedThinking { data },
            ResponseBlockWire::ServerToolUse { id, name, input, caller } => ResponseBlock::ServerToolUse { id, name, input, caller },
            ResponseBlockWire::WebSearchToolResult { tool_use_id, content } => ResponseBlock::WebSearchToolResult { tool_use_id, content },
            ResponseBlockWire::WebFetchToolResult { tool_use_id, content } => ResponseBlock::WebFetchToolResult { tool_use_id, content },
            ResponseBlockWire::CodeExecutionToolResult { tool_use_id, content } => ResponseBlock::CodeExecutionToolResult { tool_use_id, content },
            ResponseBlockWire::BashCodeExecutionToolResult { tool_use_id, content } => ResponseBlock::BashCodeExecutionToolResult { tool_use_id, content },
            ResponseBlockWire::TextEditorCodeExecutionToolResult { tool_use_id, content } => ResponseBlock::TextEditorCodeExecutionToolResult { tool_use_id, content },
            ResponseBlockWire::ToolSearchToolResult { tool_use_id, content } => ResponseBlock::ToolSearchToolResult { tool_use_id, content },
            ResponseBlockWire::ContainerUpload { file_id } => ResponseBlock::ContainerUpload { file_id },
            // Classified by `Deserialize` before this conversion runs.
            ResponseBlockWire::Unknown => unreachable!("ResponseBlockWire::Unknown is classified in Deserialize"),
        }
    }
}

impl From<ResponseBlock> for ResponseBlockWire {
    fn from(block: ResponseBlock) -> Self {
        match block {
            ResponseBlock::Text { text, citations } => ResponseBlockWire::Text { text, citations },
            ResponseBlock::ToolUse { id, name, input, caller } => ResponseBlockWire::ToolUse { id, name, input, caller },
            ResponseBlock::Thinking { thinking, signature } => ResponseBlockWire::Thinking { thinking, signature },
            ResponseBlock::RedactedThinking { data } => ResponseBlockWire::RedactedThinking { data },
            ResponseBlock::ServerToolUse { id, name, input, caller } => ResponseBlockWire::ServerToolUse { id, name, input, caller },
            ResponseBlock::WebSearchToolResult { tool_use_id, content } => ResponseBlockWire::WebSearchToolResult { tool_use_id, content },
            ResponseBlock::WebFetchToolResult { tool_use_id, content } => ResponseBlockWire::WebFetchToolResult { tool_use_id, content },
            ResponseBlock::CodeExecutionToolResult { tool_use_id, content } => ResponseBlockWire::CodeExecutionToolResult { tool_use_id, content },
            ResponseBlock::BashCodeExecutionToolResult { tool_use_id, content } => ResponseBlockWire::BashCodeExecutionToolResult { tool_use_id, content },
            ResponseBlock::TextEditorCodeExecutionToolResult { tool_use_id, content } => ResponseBlockWire::TextEditorCodeExecutionToolResult { tool_use_id, content },
            ResponseBlock::ToolSearchToolResult { tool_use_id, content } => ResponseBlockWire::ToolSearchToolResult { tool_use_id, content },
            ResponseBlock::ContainerUpload { file_id } => ResponseBlockWire::ContainerUpload { file_id },
            // Serialized verbatim by the `Serialize` impl above.
            ResponseBlock::Unknown(_) => unreachable!("ResponseBlock::Unknown is serialized verbatim"),
        }
    }
}


#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Absent in Anthropic `message_delta` usage (only `output_tokens` is
    /// sent there), so a missing count parses as 0 instead of failing the
    /// whole SSE event.
    #[serde(default)]
    pub input_tokens: u32,
    /// Absent in some `message_start` usage snapshots; likewise defaults to 0.
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation: Option<CacheCreation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_tool_use: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
}

/// Anthropic's `cache_creation` TTL breakdown fields are both optional:
/// an upstream that only writes 5-minute cache entries omits
/// `ephemeral_1h_input_tokens` entirely. Requiring them made the whole
/// non-streaming response fail to parse into `MessagesResponse` (500)
/// for any 5m-only upstream (OpenRouter and most Anthropic-compat
/// layers). `skip_serializing_if` keeps the roundtrip faithful — never
/// invent a 1h field the upstream didn't send, or clients would bill a
/// 5m cache write at the 1h tier.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheCreation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ephemeral_1h_input_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ephemeral_5m_input_tokens: Option<u32>,
}

// ─── Streaming SSE events ────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    MessageStart {
        message: MessagesResponse,
    },
    ContentBlockStart {
        index: u32,
        content_block: ResponseBlock,
    },
    Ping,
    ContentBlockDelta {
        index: u32,
        delta: BlockDelta,
    },
    ContentBlockStop {
        index: u32,
    },
    MessageDelta {
        delta: MessageDeltaPayload,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<Usage>,
    },
    MessageStop,
    Error {
        error: Value,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BlockDelta {
    TextDelta { text: String },
    InputJsonDelta { partial_json: String },
    ThinkingDelta { thinking: String },
    SignatureDelta { signature: String },
    CitationsDelta { citation: Value },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageDeltaPayload {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_details: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<Value>,
}

#[cfg(test)]
mod schema_tests {
    //! Field-by-field roundtrip coverage for the Anthropic Messages API.
    //!
    //! Every public type the proxy may serialize or deserialize carries
    //! a roundtrip test: parse a representative JSON snippet from the
    //! official SDK / docs, serialize back, and assert structural
    //! equality. If a future field is added to the wire format but the
    //! proxy's struct forgets to model it, the roundtrip will silently
    //! drop the unknown key — these tests pin down each known field so
    //! we catch regressions at compile time.
    use super::*;
    use serde_json::{json, Value};

    fn roundtrip<T>(label: &str, json_in: Value) -> Value
    where
        T: serde::de::DeserializeOwned + serde::Serialize,
    {
        let parsed: T = serde_json::from_value(json_in.clone())
            .unwrap_or_else(|e| panic!("{label}: parse failed: {e}"));
        let serialized = serde_json::to_value(&parsed)
            .unwrap_or_else(|e| panic!("{label}: serialize failed: {e}"));
        serialized
    }

    fn assert_subset(actual: &Value, expected: &Value) {
        match (actual, expected) {
            (Value::Object(actual_map), Value::Object(expected_map)) => {
                for (k, v) in expected_map {
                    let av = actual_map
                        .get(k)
                        .unwrap_or_else(|| panic!("missing key {k}: actual={actual:?}"));
                    assert_subset(av, v);
                }
            }
            (Value::Array(a), Value::Array(e)) => {
                assert_eq!(a.len(), e.len(), "array length mismatch");
                for (av, ev) in a.iter().zip(e.iter()) {
                    assert_subset(av, ev);
                }
            }
            _ => assert_eq!(actual, expected),
        }
    }

    #[test]
    fn messages_request_roundtrips_every_documented_field() {
        let raw = json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 1024,
            "system": [
                {"type": "text", "text": "you are claude", "cache_control": {"type": "ephemeral", "ttl": "5m"}}
            ],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "thinking…", "signature": "sig-1"},
                    {"type": "redacted_thinking", "data": "encrypted-blob"},
                    {"type": "text", "text": "hello"},
                    {"type": "text", "text": "world", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                    {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}, "cache_control": {"type": "ephemeral"}},
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok", "is_error": false},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}, "cache_control": {"type": "ephemeral"}},
                    {"type": "document", "source": {"type": "url", "url": "https://example.com/doc.pdf"}, "title": "Doc", "context": "ctx", "citations": {"enabled": true}},
                    {"type": "search_result", "source": {"type": "text"}, "title": "hit", "content": [{"type": "text", "text": "snippet"}]},
                    {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"q": "rust"}, "caller": {"type": "direct", "tool_id": "x"}},
                    {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [{"type": "web_search_result", "title": "t", "url": "https://x", "encrypted_content": "blob"}]},
                    {"type": "web_fetch_tool_result", "tool_use_id": "s2", "content": "fetched body"},
                    {"type": "code_execution_tool_result", "tool_use_id": "s3", "content": {"type": "code_execution_result", "stdout": "hi"}},
                    {"type": "bash_code_execution_tool_result", "tool_use_id": "s4", "content": {"type": "bash_code_execution_result", "stdout": "hi"}},
                    {"type": "text_editor_code_execution_tool_result", "tool_use_id": "s5", "content": {"type": "text_editor_code_execution_view_result", "file_type": "ts"}},
                    {"type": "tool_search_tool_result", "tool_use_id": "s6", "content": {"type": "tool_search_tool_search_result", "tool_references": []}},
                    {"type": "container_upload", "file_id": "file_1"},
                    {"type": "mid_conversation_system", "content": "system mid"}
                ]}
            ],
            "temperature": 0.5,
            "top_p": 1.0,
            "top_k": 40,
            "stop_sequences": ["STOP"],
            "stream": true,
            "tools": [
                {"name": "f", "description": "d", "input_schema": {"type": "object"}},
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 8}
            ],
            "tool_choice": {"type": "tool", "name": "f"},
            "metadata": {"user_id": "u-1"},
            "thinking": {"type": "enabled", "budget_tokens": 4000, "display": "summarized"},
            "cache_control": {"type": "ephemeral", "ttl": "5m"},
            "container": "container_abc",
            "inference_geo": "us",
            "service_tier": "auto",
            "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}},
            "user_profile_id": "profile-1"
        });
        let value = roundtrip::<MessagesRequest>("messages_request", raw.clone());
        assert_subset(&value, &raw);
    }

    #[test]
    fn thinking_block_signature_roundtrip() {
        let raw = json!({
            "thinking": "the model reasoned",
            "signature": "sig-abcdef",
            "type": "thinking"
        });
        let v = roundtrip::<ContentBlock>("thinking_signature", raw.clone());
        assert_subset(&v, &raw);
    }

    #[test]
    fn thinking_block_missing_signature_serialization_omits_field() {
        // Per SDK schema, signature is Required in thinking_block_param —
        // but a permissive client might omit it on inbound. After
        // serialization we omit the field as well to keep the wire shape
        // identical to the input.
        let raw = json!({"thinking": "t", "type": "thinking"});
        let parsed: ContentBlock = serde_json::from_value(raw).unwrap();
        let v = serde_json::to_value(&parsed).unwrap();
        assert_eq!(v.get("signature"), None);
    }

    #[test]
    fn redacted_thinking_block_roundtrip() {
        let raw = json!({"data": "encrypted-blob", "type": "redacted_thinking"});
        let v = roundtrip::<ContentBlock>("redacted_thinking", raw.clone());
        assert_subset(&v, &raw);
    }

    #[test]
    fn cache_control_ephemeral_roundtrip_with_ttl() {
        let raw = json!({"type": "ephemeral", "ttl": "1h"});
        let cc: CacheControlEphemeral = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(cc.ttl.as_deref(), Some("1h"));
        let v = serde_json::to_value(&cc).unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn cache_control_legacy_ephemeral_1h_type_roundtrip() {
        // Legacy clients use type="ephemeral_1h" (string in `type`).
        let raw = json!({"type": "ephemeral_1h"});
        let cc: CacheControlEphemeral = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(cc.kind, "ephemeral_1h");
        let v = serde_json::to_value(&cc).unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn tool_choice_variants_roundtrip() {
        for raw in [
            json!({"type": "auto"}),
            json!({"type": "any"}),
            json!({"type": "tool", "name": "f"}),
            json!({"type": "none"}),
            json!({"type": "auto", "disable_parallel_tool_use": true}),
            json!({"type": "any", "disable_parallel_tool_use": true}),
            json!({"type": "tool", "name": "f", "disable_parallel_tool_use": true}),
        ] {
            let v = roundtrip::<ToolChoice>("tool_choice", raw.clone());
            assert_subset(&v, &raw);
        }

        // Absent `disable_parallel_tool_use` stays off the wire.
        let auto: ToolChoice = serde_json::from_value(json!({"type": "auto"})).unwrap();
        assert_eq!(auto.disable_parallel_tool_use(), None);
        let v = serde_json::to_value(&auto).unwrap();
        assert_eq!(v, json!({"type": "auto"}));
    }

    #[test]
    fn proxy_only_request_flags_are_never_serialized() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(req.max_tokens, 4096);
        assert!(!req.max_tokens_defaulted);
        assert!(!req.reasoning_disabled);
        let mut req = req;
        req.max_tokens_defaulted = true;
        req.reasoning_disabled = true;
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["max_tokens"], 4096);
        assert!(v.get("max_tokens_defaulted").is_none(), "{v}");
        assert!(v.get("reasoning_disabled").is_none(), "{v}");
    }

    #[test]
    fn unknown_content_block_is_preserved_not_dropped() {
        // Forward-compat: a block type we don't model must deserialize
        // (as `Unknown`) *and* re-serialize verbatim. The passthrough
        // path re-serialises the typed request, so a placeholder would
        // corrupt the block (`{"type":"unknown"}`) on the way out.
        let raw = json!({"type": "future_block_2027", "payload": {"x": 1}});
        let parsed: ContentBlock = serde_json::from_value(raw.clone()).unwrap();
        match &parsed {
            ContentBlock::Unknown(v) => assert_eq!(*v, raw),
            other => panic!("expected Unknown, got {other:?}"),
        }
        assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);

        // Same for response blocks (upstream → client).
        let raw = json!({"type": "future_response_block", "x": [1, 2]});
        let parsed: ResponseBlock = serde_json::from_value(raw.clone()).unwrap();
        match &parsed {
            ResponseBlock::Unknown(v) => assert_eq!(*v, raw),
            other => panic!("expected Unknown, got {other:?}"),
        }
        assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);
    }

    #[test]
    fn known_blocks_still_round_trip_through_the_mirror() {
        // The raw-capture rework must not change how modelled blocks
        // serialise: absent optional fields stay absent.
        for raw in [
            json!({"type": "text", "text": "hi"}),
            json!({"type": "tool_use", "id": "t1", "name": "f", "input": {}}),
            json!({"type": "tool_result", "tool_use_id": "t1", "content": "ok"}),
            json!({"type": "thinking", "thinking": "t", "signature": "sig"}),
        ] {
            let parsed: ContentBlock = serde_json::from_value(raw.clone()).unwrap();
            assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);
        }
        let raw = json!({"type": "text", "text": "hi"});
        let parsed: ResponseBlock = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);
    }

    #[test]
    fn messages_response_roundtrips_usage_with_cache_creation_breakdown() {
        let raw = json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "hi"}],
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "stop_details": {"type": "refusal", "category": null, "explanation": null},
            "container": {"id": "container_x"},
            "usage": {
                "input_tokens": 10,
                "output_tokens": 20,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 3,
                "cache_creation": {"ephemeral_1h_input_tokens": 2, "ephemeral_5m_input_tokens": 3},
                "server_tool_use": {"web_search_requests": 1},
                "output_tokens_details": {"thinking_tokens": 8},
                "service_tier": "priority",
                "inference_geo": "us-west"
            }
        });
        let v = roundtrip::<MessagesResponse>("messages_response", raw.clone());
        assert_subset(&v, &raw);
    }

    #[test]
    fn cache_creation_5m_only_breakdown_parses_and_stays_5m_only() {
        // Regression: `ephemeral_1h_input_tokens` used to be required, so
        // an upstream reporting only 5-minute cache writes (OpenRouter and
        // most Anthropic-compat layers) failed the whole non-streaming
        // response parse — the client saw a 500 instead of the message.
        let raw = json!({"ephemeral_5m_input_tokens": 3});
        let parsed: CacheCreation = serde_json::from_value(raw).unwrap();
        assert_eq!(parsed.ephemeral_5m_input_tokens, Some(3));
        assert_eq!(parsed.ephemeral_1h_input_tokens, None);
        // Roundtrip must stay faithful: no 1h field invented on the way
        // out, or clients would bill a 5m cache write at the 1h tier.
        let v = serde_json::to_value(&parsed).unwrap();
        assert_eq!(v.get("ephemeral_5m_input_tokens"), Some(&json!(3)));
        assert!(v.get("ephemeral_1h_input_tokens").is_none());
    }

    #[test]
    fn cache_creation_1h_only_breakdown_parses_and_stays_1h_only() {
        let raw = json!({"ephemeral_1h_input_tokens": 7});
        let parsed: CacheCreation = serde_json::from_value(raw).unwrap();
        assert_eq!(parsed.ephemeral_1h_input_tokens, Some(7));
        assert_eq!(parsed.ephemeral_5m_input_tokens, None);
        let v = serde_json::to_value(&parsed).unwrap();
        assert_eq!(v.get("ephemeral_1h_input_tokens"), Some(&json!(7)));
        assert!(v.get("ephemeral_5m_input_tokens").is_none());
    }

    #[test]
    fn usage_without_cache_creation_breakdown_omits_it_on_roundtrip() {
        let raw = json!({
            "input_tokens": 10,
            "output_tokens": 20,
            "cache_creation_input_tokens": 5
        });
        let parsed: Usage = serde_json::from_value(raw).unwrap();
        assert!(parsed.cache_creation.is_none());
        let v = serde_json::to_value(&parsed).unwrap();
        assert!(v.get("cache_creation").is_none());
        assert!(v.get("cache_creation_input_tokens").is_some());
    }

    #[test]
    fn thinking_block_signature_survives_anthropic_passthrough() {
        // Specifically guard against the regression that motivated this
        // work: ContentBlock::Thinking had no `signature` field, so the
        // proxy stripped it from client → upstream requests and from
        // upstream → client responses, triggering "the content[].thinking
        // in the thinking mode must be passed back to the API" on the
        // second turn.
        let raw = json!({
            "type": "thinking",
            "thinking": "I need to think about this",
            "signature": "sig-xyz"
        });
        let v: Value = roundtrip::<ContentBlock>("thinking_sig_roundtrip", raw.clone());
        assert_eq!(
            v.get("signature").and_then(|s| s.as_str()),
            Some("sig-xyz"),
            "signature must survive roundtrip"
        );
    }

    #[test]
    fn stream_event_block_delta_signature_carries_signature() {
        let raw = json!({"type": "signature_delta", "signature": "sig-stream-1"});
        let v = serde_json::to_value(&BlockDelta::SignatureDelta {
            signature: "sig-stream-1".into(),
        })
        .unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn stream_event_block_delta_citations_carries_citation() {
        let raw = json!({
            "type": "citations_delta",
            "citation": {"type": "char_location", "cited_text": "x", "document_index": 0,
                         "document_title": "t", "end_char_index": 10, "start_char_index": 0}
        });
        let citation = json!({"type": "char_location", "cited_text": "x", "document_index": 0,
                              "document_title": "t", "end_char_index": 10, "start_char_index": 0});
        let v = serde_json::to_value(&BlockDelta::CitationsDelta {
            citation: citation.clone(),
        })
        .unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn message_delta_event_surfaces_usage_at_top_level() {
        // The Anthropic Messages SSE spec places `usage` as a sibling of
        // `delta` on the `message_delta` event, not nested inside `delta`.
        // Putting it inside `delta` makes the SDK pydantic validator throw
        // `usage: Field required`, which causes Claude Code to silently
        // abort a tool_use response.
        let raw = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": "end_turn",
                "stop_details": {"type": "refusal", "category": null, "explanation": null},
                "container": {"id": "x"}
            },
            "usage": {
                "input_tokens": 1,
                "output_tokens": 2,
                "cache_creation_input_tokens": 3,
                "cache_read_input_tokens": 4,
                "cache_creation": {"ephemeral_1h_input_tokens": 1, "ephemeral_5m_input_tokens": 2}
            }
        });
        let usage = Usage {
            input_tokens: 1,
            output_tokens: 2,
            cache_creation_input_tokens: Some(3),
            cache_read_input_tokens: Some(4),
            cache_creation: Some(CacheCreation {
                ephemeral_1h_input_tokens: Some(1),
                ephemeral_5m_input_tokens: Some(2),
            }),
            server_tool_use: None,
            output_tokens_details: None,
            service_tier: None,
            inference_geo: None,
        };
        let payload = MessageDeltaPayload {
            stop_reason: Some("end_turn".into()),
            stop_sequence: None,
            stop_details: Some(json!({"type": "refusal", "category": null, "explanation": null})),
            container: Some(json!({"id": "x"})),
        };
        let ev = StreamEvent::MessageDelta {
            delta: payload,
            usage: Some(usage),
        };
        let v = serde_json::to_value(&ev).unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn thinking_config_display_field_roundtrip() {
        // The display field controls summarized vs omitted thinking
        // (omitted mode still returns a signature for multi-turn
        // continuity). It must roundtrip.
        let raw = json!({"type": "enabled", "budget_tokens": 4096, "display": "omitted"});
        let cfg: ThinkingConfig = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(cfg.display.as_deref(), Some("omitted"));
        let v = serde_json::to_value(&cfg).unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn thinking_config_adaptive_kind_roundtrip() {
        let raw = json!({"type": "adaptive", "display": "summarized"});
        let cfg: ThinkingConfig = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(cfg.kind, "adaptive");
        let v = serde_json::to_value(&cfg).unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn output_config_effort_and_format_roundtrip() {
        let raw = json!({
            "effort": "high",
            "format": {"type": "json_schema", "schema": {"type": "object", "properties": {"q": {"type": "string"}}}}
        });
        let cfg: OutputConfig = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(cfg.effort.as_deref(), Some("high"));
        let v = serde_json::to_value(&cfg).unwrap();
        assert_subset(&v, &raw);
    }

    #[test]
    fn extra_hashmap_carries_unknown_request_fields() {
        // The flatten extra map must capture any field the upstream
        // adds before we update the schema. If a future SDK release
        // introduces "anthropic-beta" or similar, the proxy won't drop it.
        let raw = json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "anthropic_beta": ["pdfs-2024-09-25", "prompt-caching-2024-07-31"],
            "future_flag_2027": {"x": 1}
        });
        let req: MessagesRequest = serde_json::from_value(raw.clone()).unwrap();
        let v = serde_json::to_value(&req).unwrap();
        assert_subset(&v, &raw);
    }
}
