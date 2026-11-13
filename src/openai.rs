//! OpenAI Chat Completions API types (also reused by all OpenAI-compatible providers).
//!
//! Reference: <https://platform.openai.com/docs/api-reference/chat>

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ─── Error envelope detection ─────────────────────────────────────────────

/// Detect the OpenAI-style error envelope `{"error": {...}}` returned on
/// HTTP 200 by some upstreams (notably DeepSeek and GitHub Copilot for
/// unknown models). Used by every provider that deserializes a ChatResponse
/// from a 200 body so a non-conformant body surfaces as an upstream error
/// instead of a generic "missing field `object`" 500.
///
/// Must be a top-level object with a single `error` key whose value is
/// itself an object — that shape disambiguates from a legitimate
/// assistant message that happens to contain the word "error".
pub fn looks_like_error_envelope(v: &Value) -> bool {
    let Value::Object(map) = v else {
        return false;
    };
    matches!(map.get("error"), Some(Value::Object(_)))
}

// ─── Request ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// GPT-5.x and newer models require `max_completion_tokens` and
    /// reject the legacy `max_tokens`. The conversion logic emits
    /// exactly one of the two (XOR): `max_completion_tokens` for GPT-5
    /// models, `max_tokens` for everything else.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ChatTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// OpenAI prompt-cache namespace. Set by the request translator
    /// when the Anthropic client sent any `cache_control` block AND
    /// provided `metadata.user_id`; otherwise `None` so the field is
    /// absent from the wire. See `conversion::cache_hint`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// OpenAI prompt-cache TTL. `"in_memory"` (~5–10 min) maps to
    /// Anthropic's `ephemeral` / `ephemeral_5m`; `"24h"` maps to
    /// Anthropic's `ephemeral_1h`. `None` when the request had no
    /// `cache_control` markers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_retention: Option<String>,
    /// PR-7: OpenAI `service_tier`. Forwarded from Anthropic
    /// `service_tier` per plan v0.7 mapping (auto→auto same-value
    /// passthrough; standard_only is dropped — no OpenAI equivalent).
    /// Valid OpenAI values: auto/default/flex/scale/priority/fast.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// PR-8: OpenAI `parallel_tool_calls`. Maps from Anthropic
    /// `tool_choice.disable_parallel_tool_use` (true → false, default
    /// → None; OpenAI's wire default is true so leaving this absent
    /// when disable_parallel_tool_use is unset/false is correct).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// PR-8: OpenAI `safety_identifier` (maxLength 64 per spec).
    /// String passthrough from Anthropic's user identity, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    /// PR-8: OpenAI `verbosity` (low/medium/high, default medium).
    /// Spec enum `Verbosity`. Same enum on the Responses path
    /// (text.verbosity) per plan v0.7 P1-3.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<String>,
    /// PR-9: OpenAI `n` — number of chat completion choices to
    /// generate. Anthropic has no equivalent (single-choice API);
    /// clients that need `n>1` would have to use OpenAI directly.
    /// Default = 1 upstream; not surfaced to clients, hence None
    /// unless explicitly set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// PR-9: OpenAI `logit_bias` — token-id → bias map (-100..100).
    /// Map<String, i32> per spec. Anthropic has no equivalent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<std::collections::HashMap<String, i32>>,
    /// PR-9: OpenAI `logprobs` — whether to return log probabilities.
    /// Anthropic has no equivalent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    /// PR-9: OpenAI `top_logprobs` — number of most-likely tokens to
    /// return at each position (0..=20). Requires `logprobs=true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u32>,
    /// PR-9: OpenAI `prediction` — speculative content for faster
    /// responses (`content`/`type`). Anthropic has no equivalent.
    /// `Value` here to keep the wire shape tolerant of all spec
    /// sub-fields without a full enum model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prediction: Option<Value>,
    /// PR-9: OpenAI `metadata` — arbitrary key-value tags attached to
    /// the request for billing/analytics. Anthropic has no equivalent.
    /// `Value` keeps the field shape-tolerant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    /// PR-9: OpenAI `presence_penalty` (-2.0..=2.0). Distinct from
    /// `frequency_penalty`. Anthropic has no equivalent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// PR-9: OpenAI `frequency_penalty` (-2.0..=2.0). Distinct from
    /// `presence_penalty`. Anthropic has no equivalent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    /// PR-9: OpenAI `seed` — best-effort deterministic sampling seed.
    /// Anthropic has no equivalent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(flatten)]
    pub extra: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamOptions {
    pub include_usage: bool,
    /// PR-9: OpenAI `stream_options.include_obfuscation` — whether the
    /// provider should obfuscate certain streamed data. Anthropic has
    /// no equivalent, so this is only ever set when a future PR wires a
    /// Claude Code extension surface to it; absent on the wire by
    /// default (OpenAI's default is false).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_obfuscation: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum ChatMessage {
    System {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    User {
        content: UserContent,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    Assistant {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_calls: Option<Vec<ToolCall>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_content: Option<String>,
    },
    Tool {
        content: String,
        tool_call_id: String,
    },
    Developer {
        content: String,
    },
}

impl Default for ChatMessage {
    fn default() -> Self {
        ChatMessage::System {
            content: String::new(),
            name: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UserContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String, // "function"
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatTool {
    #[serde(rename = "type")]
    pub kind: String, // "function"
    pub function: FunctionDef,
}

#[derive(Debug, Clone, Serialize)]
pub struct FunctionDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    /// Chat Completions strict-mode flag for this function. Carried so a
    /// Responses-side `strict: true` tool survives the conversion to Chat;
    /// `None` keeps the field absent from the wire (pre-existing shape).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

// ─── Response ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    /// `object` is the OpenAI discriminator (`"chat.completion"`). Some
    /// upstreams that speak OpenAI-compatible JSON omit it (notably
    /// GitHub Copilot's `/chat/completions` endpoint). Tolerate the
    /// missing field so a successful response doesn't surface as a
    /// generic "missing field `object`" 500.
    #[serde(default = "default_chat_object")]
    pub object: String,
    /// `created` is the OpenAI timestamp; Copilot's `/chat/completions`
    /// response omits it. Optional so a successful 200 body still
    /// deserializes — we don't currently surface `created` to clients
    /// anyway.
    #[serde(default)]
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Option<ChatUsage>,
}

fn default_chat_object() -> String {
    "chat.completion".to_string()
}

fn default_chunk_object() -> String {
    "chat.completion.chunk".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: AssistantMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AssistantMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// PR-6a: spec `AssistantMessage.refusal` — surfaces when the model
    /// refuses to comply. Plan v0.11: this proxy never emits audio, so
    /// `audio` is deliberately not modeled (PR-6a scope, v0.11 P0-5).
    #[serde(default)]
    pub refusal: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(default)]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// Breakdown of the completion_tokens: how many were spent on
    /// reasoning / thinking. Returned by DeepSeek-R1 and other
    /// reasoning models. Not surfaced to the Anthropic client today
    /// (Anthropic's `Usage` schema has no equivalent field) — kept
    /// here so the proxy can warn operators when output is dominated
    /// by reasoning. See fix-R6 in docs/TEST_ISSUES.md.
    #[serde(default)]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// PR-7: upstream OpenAI `service_tier` (auto/default/flex/scale/
    /// priority/fast) echoed back as an Anthropic `Usage.service_tier`
    /// string for the client to interpret. Anthropic's own response
    /// enum is standard/priority/batch; only `priority` overlaps — the
    /// rest pass through unvalidated (plan v0.12 P1-B).
    #[serde(default)]
    pub service_tier: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expect_variant;

    #[test]
    fn chat_message_default_is_empty_system() {
        let msg = ChatMessage::default();
        expect_variant!(msg, ChatMessage::System { content, name } => {
            assert_eq!(content, "");
            assert!(name.is_none());
        });
    }

    #[test]
    fn chat_response_accepts_missing_object_field() {
        // GitHub Copilot's /chat/completions response omits the `object`
        // discriminator. Treating the field as required makes a successful
        // 200 response surface as a generic 500 "missing field `object`"
        // and, worse, the Json deserialization error is not cooldownable
        // — so the router exits the fallback chain before reaching
        // downstream providers. Tolerate the missing field instead.
        let body = serde_json::json!({
            "id": "chatcmpl-x",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "model": "gpt-4o",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        });
        let resp: ChatResponse = serde_json::from_value(body).unwrap();
        assert_eq!(resp.object, "chat.completion");
        assert_eq!(resp.choices.len(), 1);
    }

    #[test]
    fn chat_response_accepts_missing_created_field() {
        // Copilot also omits the OpenAI `created` timestamp. Optional
        // because we don't surface `created` to the Anthropic client
        // anyway.
        let body = serde_json::json!({
            "id": "chatcmpl-x",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "model": "m"
        });
        let resp: ChatResponse = serde_json::from_value(body).unwrap();
        assert_eq!(resp.created, 0);
    }

    #[test]
    fn chat_response_overrides_object_when_present() {
        let body = serde_json::json!({
            "id": "chatcmpl-x",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "model": "m"
        });
        let resp: ChatResponse = serde_json::from_value(body).unwrap();
        assert_eq!(resp.object, "chat.completion");
    }

    #[test]
    fn chat_chunk_accepts_missing_object_field() {
        // Same reason as ChatResponse: Copilot's SSE chunks omit `object`.
        let body = serde_json::json!({
            "id": "c",
            "created": 0,
            "model": "m",
            "choices": [{
                "index": 0,
                "delta": {"content": "hi"},
                "finish_reason": null
            }]
        });
        let chunk: ChatChunk = serde_json::from_value(body).unwrap();
        assert_eq!(chunk.object, "chat.completion.chunk");
    }

    #[test]
    fn chat_chunk_accepts_opencode_metadata_line() {
        let body = serde_json::json!({
            "choices": [],
            "x-opencode-type": "inference-cost",
            "cost": "0.00000000",
            "normalizedUsage": {"inputTokens": 776, "outputTokens": 1}
        });
        let chunk: ChatChunk = serde_json::from_value(body).unwrap();
        assert!(chunk.id.is_none());
        assert!(chunk.model.is_none());
        assert!(chunk.choices.is_empty());
        assert!(chunk.usage.is_none());
        assert_eq!(chunk.extra["x-opencode-type"], "inference-cost");
        assert_eq!(chunk.extra["cost"], "0.00000000");
        assert_eq!(chunk.extra["normalizedUsage"]["inputTokens"], 776);
    }

    #[test]
    fn chat_chunk_accepts_missing_choices() {
        let body = serde_json::json!({"id": "c", "model": "m"});
        let chunk: ChatChunk = serde_json::from_value(body).unwrap();
        assert!(chunk.choices.is_empty());
    }

    #[test]
    fn chat_chunk_accepts_minimal_openai_chunk() {
        let body = serde_json::json!({});
        let chunk: ChatChunk = serde_json::from_value(body).unwrap();
        assert!(chunk.id.is_none());
        assert_eq!(chunk.object, "chat.completion.chunk");
        assert_eq!(chunk.created, 0);
        assert!(chunk.model.is_none());
        assert!(chunk.choices.is_empty());
        assert!(chunk.usage.is_none());
    }

    #[test]
    fn chat_chunk_preserves_extra_fields_alongside_known_fields() {
        let body = serde_json::json!({
            "id": "c",
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": null}],
            "x-opencode-type": "inference-cost"
        });
        let chunk: ChatChunk = serde_json::from_value(body).unwrap();
        assert_eq!(chunk.id.as_deref(), Some("c"));
        assert_eq!(chunk.model.as_deref(), Some("gpt-4o"));
        assert!(!chunk.choices.is_empty());
        assert_eq!(chunk.extra["x-opencode-type"], "inference-cost");
    }

    /// PR-9: `StreamOptions.include_obfuscation` is absent on the wire
    /// when `None` (the only value the conversion layer produces today —
    /// Anthropic has no source for it). Presence is gated by
    /// `skip_serializing_if`, so the field must not leak a bare `null`.
    #[test]
    fn stream_options_include_obfuscation_none_is_absent_on_wire() {
        let opts = StreamOptions {
            include_usage: true,
            include_obfuscation: None,
        };
        let v = serde_json::to_value(&opts).unwrap();
        assert_eq!(v["include_usage"], true);
        assert!(
            v.get("include_obfuscation").is_none(),
            "None include_obfuscation must be omitted, got: {v}"
        );
    }

    /// PR-9: `StreamOptions.include_obfuscation: Some(true)` must
    /// serialize to `true` — a future PR that wires a Claude Code
    /// extension surface to it needs the round-trip to hold.
    #[test]
    fn stream_options_include_obfuscation_some_serializes_to_true() {
        let opts = StreamOptions {
            include_usage: true,
            include_obfuscation: Some(true),
        };
        let v = serde_json::to_value(&opts).unwrap();
        assert_eq!(v["include_obfuscation"], true);
    }

    // ── PR-9 · P2 field wire round-trips ────────────────────────────────

    /// PR-9: every P2 field added in PR-9 must serialize onto the wire
    /// when set. Anthropic has no source for any of them today, so the
    /// conversion layer keeps them None — but the wire types must be
    /// able to carry them (that's the "write" half of plan M3c).
    #[test]
    fn chat_request_serializes_all_pr9_p2_fields() {
        use std::collections::HashMap;
        let req = ChatRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: false,
            stream_options: Some(StreamOptions {
                include_usage: true,
                include_obfuscation: Some(true),
            }),
            tools: None,
            tool_choice: None,
            user: None,
            reasoning_effort: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            service_tier: None,
            parallel_tool_calls: None,
            safety_identifier: None,
            verbosity: None,
            n: Some(2),
            logit_bias: Some(HashMap::from([("42".into(), -5)])),
            logprobs: Some(true),
            top_logprobs: Some(5),
            prediction: Some(serde_json::json!({"type": "content", "content": "x"})),
            metadata: Some(serde_json::json!({"trace": "abc"})),
            presence_penalty: Some(0.5),
            frequency_penalty: Some(-0.5),
            seed: Some(12345),
            extra: serde_json::json!({}),
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["n"], 2);
        assert_eq!(v["logit_bias"]["42"], -5);
        assert_eq!(v["logprobs"], true);
        assert_eq!(v["top_logprobs"], 5);
        assert_eq!(v["prediction"]["type"], "content");
        assert_eq!(v["metadata"]["trace"], "abc");
        assert_eq!(v["presence_penalty"], 0.5);
        assert_eq!(v["frequency_penalty"], -0.5);
        assert_eq!(v["seed"], 12345);
        assert_eq!(v["stream_options"]["include_obfuscation"], true);
    }

    /// PR-9: the same P2 fields must be absent from the wire when unset
    /// (the "explicitly not write" half of plan M3c -- every field is Option with
    /// skip_serializing_if, so a bare null must never leak).
    #[test]
    fn chat_request_default_omits_pr9_p2_fields() {
        let req = ChatRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            stream: true,
            stream_options: Some(StreamOptions {
                include_usage: true,
                include_obfuscation: None,
            }),
            tools: None,
            tool_choice: None,
            user: None,
            reasoning_effort: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            service_tier: None,
            parallel_tool_calls: None,
            safety_identifier: None,
            verbosity: None,
            n: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            prediction: None,
            metadata: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            extra: serde_json::json!({}),
        };
        let v = serde_json::to_value(&req).unwrap();
        for key in [
            "n",
            "logit_bias",
            "logprobs",
            "top_logprobs",
            "prediction",
            "metadata",
            "presence_penalty",
            "frequency_penalty",
            "seed",
        ] {
            assert!(v.get(key).is_none(), "{key} must be absent, got: {v}");
        }
        assert!(
            v.get("stream_options")
                .and_then(|o| o.get("include_obfuscation"))
                .is_none(),
            "include_obfuscation must be absent when None, got: {v}"
        );
    }
}

// ─── Streaming chunks ────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct ChatChunk {
    /// Some upstreams (e.g. OpenCode Zen) emit non-standard SSE
    /// metadata lines that lack `id`. Tolerate the missing field —
    /// it is never read by the proxy (translator only uses
    /// `choices` / `usage` / `object`).
    #[serde(default)]
    pub id: Option<String>,
    /// `object` is the OpenAI discriminator (`"chat.completion.chunk"`).
    /// Some upstreams omit it (e.g. GitHub Copilot's SSE chunks).
    /// Tolerate the missing field rather than dropping every chunk on
    /// the floor — see the `ChatResponse.object` note for the same
    /// reasoning on the non-streaming path.
    #[serde(default = "default_chunk_object")]
    pub object: String,
    /// `created` is the OpenAI timestamp; Copilot's SSE chunks omit it.
    /// Optional so deserialization still succeeds on those streams.
    #[serde(default)]
    pub created: i64,
    /// Some upstreams (e.g. OpenCode Zen metadata) emit chunks without
    /// a model. Tolerate; never read by the proxy.
    #[serde(default)]
    pub model: Option<String>,
    /// OpenCode Zen metadata lines use `"choices": []`. Tolerate a
    /// missing field too, mirroring `ChatRequest`'s extra-bag pattern.
    #[serde(default)]
    pub choices: Vec<ChunkChoice>,
    #[serde(default)]
    pub usage: Option<ChatUsage>,
    /// Catch-all for upstream-private fields (e.g. OpenCode Zen's
    /// `x-opencode-type`, `cost`, `normalizedUsage`). Same pattern as
    /// `ChatRequest.extra` (`src/openai.rs:69-70`).
    #[serde(default, flatten)]
    pub extra: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: ChunkDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChunkDelta {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ChunkToolCall>>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// PR-6a: spec `ChatCompletionStreamResponseDelta.refusal`. Plan
    /// v0.7 + v0.11 confirm `audio`/`annotations` are NOT in spec for
    /// the delta — only `content/function_call/tool_calls/role/refusal`.
    /// `audio`/`annotations` deliberately not modeled.
    #[serde(default)]
    pub refusal: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChunkToolCall {
    pub index: u32,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub r#type: Option<String>,
    #[serde(default)]
    pub function: Option<ChunkFunctionCall>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChunkFunctionCall {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<String>,
}

// ─── Error response ──────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct ApiError {
    pub error: ApiErrorBody,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ApiErrorBody {
    pub message: String,
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    #[serde(default)]
    pub code: Option<Value>,
}

#[cfg(test)]
mod looks_like_error_envelope_tests {
    use super::*;

    /// `looks_like_error_envelope` short-circuits to false for any
    /// top-level value that is not a JSON object. Without a guard test,
    /// the `Value::Object` early-return is never exercised.
    #[test]
    fn looks_like_error_envelope_rejects_non_object_values() {
        assert!(!looks_like_error_envelope(&serde_json::json!("a string")));
        assert!(!looks_like_error_envelope(&serde_json::json!(42)));
        assert!(!looks_like_error_envelope(&serde_json::json!(null)));
        assert!(!looks_like_error_envelope(&serde_json::json!([1, 2, 3])));
    }

    /// An object with an `error` field whose value is not itself an
    /// object (e.g. a string) is not an OpenAI error envelope — that
    /// shape is reserved for assistant-message payloads that happen to
    /// mention the word "error".
    #[test]
    fn looks_like_error_envelope_rejects_non_object_error_field() {
        let body = serde_json::json!({"error": "rate limited"});
        assert!(!looks_like_error_envelope(&body));
    }

    #[test]
    fn looks_like_error_envelope_accepts_object_error_field() {
        let body = serde_json::json!({
            "error": {"message": "rate limited", "type": "rate_limit"}
        });
        assert!(looks_like_error_envelope(&body));
    }

    // ── PR-6a · Chat refusal wire field ───────────────────────────────

    /// PR-6a: spec `ChatCompletionStreamResponseDelta.refusal` decodes
    /// to `ChunkDelta.refusal: Option<String>`. Other delta fields
    /// (`role`/`content`/`tool_calls`) absent in this fixture must default
    /// to `None`.
    #[test]
    fn chunk_delta_decodes_refusal_field() {
        let raw = serde_json::json!({
            "role": "assistant",
            "refusal": "I cannot help with that."
        });
        let delta: ChunkDelta = serde_json::from_value(raw).unwrap();
        assert_eq!(delta.refusal.as_deref(), Some("I cannot help with that."));
        assert!(delta.role.as_deref() == Some("assistant"));
        assert!(delta.content.is_none());
        assert!(delta.tool_calls.is_none());
        assert!(delta.reasoning_content.is_none());
    }

    /// PR-6a: a delta with no `refusal` field decodes with `refusal: None`
    /// — confirms `#[serde(default)]` is in place so tolerant upstreams
    /// (Copilot) that omit the field don't 400.
    #[test]
    fn chunk_delta_decodes_without_refusal_field() {
        let raw = serde_json::json!({"role": "assistant", "content": "hi"});
        let delta: ChunkDelta = serde_json::from_value(raw).unwrap();
        assert!(delta.refusal.is_none());
    }

    /// PR-6a: spec `AssistantMessage.refusal` decodes alongside the
    /// existing `content`/`tool_calls`/`reasoning_content` fields.
    #[test]
    fn assistant_message_decodes_refusal_field() {
        let raw = serde_json::json!({
            "role": "assistant",
            "content": null,
            "refusal": "blocked by policy"
        });
        let msg: AssistantMessage = serde_json::from_value(raw).unwrap();
        assert_eq!(msg.role, "assistant");
        assert!(msg.content.is_none());
        assert_eq!(msg.refusal.as_deref(), Some("blocked by policy"));
    }
}
