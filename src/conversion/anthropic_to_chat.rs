//! Anthropic Messages → OpenAI Chat Completions response/stream conversion.
//!
//! This is the response half of the Messages hub: Chat and Responses clients
//! can consume an Anthropic upstream by converting its response or SSE stream
//! into Chat shapes first. Hosted Anthropic server-tool blocks are not
//! fabricated into Chat tool calls; any extractable text is kept and the
//! unrepresentable metadata is dropped with a warning.

use std::collections::HashMap;

use bytes::Bytes;
use serde_json::{json, Map, Value};

use crate::anthropic::{
    BlockDelta, MessagesResponse, ResponseBlock, StreamEvent, Usage,
};
use crate::openai::{
    AssistantMessage, ChatChoice, ChatChunk, ChatResponse, ChatUsage, ChunkChoice, ChunkDelta,
    ChunkFunctionCall, ChunkToolCall, CompletionTokensDetails, FunctionCall, PromptTokensDetails,
    ToolCall,
};
use crate::responses::ResponsesStreamEvent;

/// Convert a non-streaming Anthropic Messages response into a Chat
/// Completions response.
pub fn anthropic_to_chat_response(resp: &MessagesResponse) -> ChatResponse {
    let mut text_parts: Vec<String> = Vec::new();
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    for block in &resp.content {
        match block {
            ResponseBlock::Text { text, .. } => {
                if !text.is_empty() {
                    text_parts.push(text.clone());
                }
            }
            ResponseBlock::Thinking { thinking, .. } => {
                if !thinking.is_empty() {
                    reasoning_parts.push(thinking.clone());
                }
            }
            ResponseBlock::ToolUse {
                id, name, input, ..
            } => tool_calls.push(ToolCall {
                id: id.clone(),
                kind: "function".to_string(),
                function: FunctionCall {
                    name: name.clone(),
                    arguments: input.to_string(),
                },
            }),
            ResponseBlock::ServerToolUse { id, name, .. } => {
                warn_hosted("server_tool_use", name, Some(id));
            }
            ResponseBlock::WebSearchToolResult { content, .. }
            | ResponseBlock::WebFetchToolResult { content, .. }
            | ResponseBlock::CodeExecutionToolResult { content, .. }
            | ResponseBlock::BashCodeExecutionToolResult { content, .. }
            | ResponseBlock::TextEditorCodeExecutionToolResult { content, .. }
            | ResponseBlock::ToolSearchToolResult { content, .. } => {
                if let Some(text) = hosted_text(content) {
                    text_parts.push(text);
                } else {
                    tracing::warn!("dropping hosted Anthropic tool result: no text content");
                }
            }
            ResponseBlock::RedactedThinking { .. } => {
                tracing::warn!("dropping redacted Anthropic thinking: Chat has no equivalent");
            }
            ResponseBlock::ContainerUpload { .. } => {
                tracing::warn!("dropping Anthropic container upload: Chat has no equivalent");
            }
            ResponseBlock::Unknown(value) => {
                tracing::warn!(
                    block_type = value.get("type").and_then(|v| v.as_str()).unwrap_or("unknown"),
                    "dropping unknown Anthropic response block"
                );
            }
        }
    }

    let content = join_parts(text_parts);
    let reasoning_content = join_parts(reasoning_parts);
    let finish_reason = map_stop_reason(resp.stop_reason.as_deref(), !tool_calls.is_empty());

    ChatResponse {
        id: resp.id.clone(),
        object: "chat.completion".to_string(),
        created: 0,
        model: resp.model.clone(),
        choices: vec![ChatChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant".to_string(),
                content: Some(content).filter(|c| !c.is_empty()),
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
                reasoning_content: Some(reasoning_content).filter(|c| !c.is_empty()),
                refusal: None,
            },
            finish_reason,
        }],
        usage: Some(usage_to_chat(&resp.usage)),
    }
}

fn warn_hosted(kind: &str, name: &str, id: Option<&str>) {
    tracing::warn!(
        block = kind,
        tool = name,
        tool_use_id = id.unwrap_or(""),
        "dropping hosted Anthropic tool block: Chat has no server-tool representation"
    );
}

/// Best-effort text extraction from a hosted tool result payload.
fn hosted_text(value: &Value) -> Option<String> {
    fn walk(value: &Value, out: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    if matches!(key.as_str(), "text" | "stdout" | "output") {
                        if let Some(s) = child.as_str() {
                            if !s.is_empty() {
                                out.push(s.to_string());
                            }
                            continue;
                        }
                    }
                    walk(child, out);
                }
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(value, &mut out);
    out.dedup();
    join_parts(out).into_non_empty()
}

trait IntoNonEmpty {
    fn into_non_empty(self) -> Option<String>;
}

impl IntoNonEmpty for String {
    fn into_non_empty(self) -> Option<String> {
        if self.is_empty() {
            None
        } else {
            Some(self)
        }
    }
}

fn join_parts(parts: Vec<String>) -> String {
    parts
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn map_stop_reason(reason: Option<&str>, has_tool_calls: bool) -> Option<String> {
    match reason {
        Some("tool_use") => Some("tool_calls".to_string()),
        Some("max_tokens") => Some("length".to_string()),
        Some("end_turn") | Some("stop_sequence") | Some("pause_turn") => {
            Some("stop".to_string())
        }
        Some("refusal") => Some("content_filter".to_string()),
        Some(other) => {
            tracing::debug!(stop_reason = other, "mapping unknown Anthropic stop reason to stop");
            Some("stop".to_string())
        }
        None if has_tool_calls => Some("tool_calls".to_string()),
        None => None,
    }
}

fn usage_to_chat(usage: &Usage) -> ChatUsage {
    let cached = usage.cache_read_input_tokens.unwrap_or(0);
    let created = usage.cache_creation_input_tokens.unwrap_or(0);
    let prompt_tokens = usage
        .input_tokens
        .saturating_add(cached)
        .saturating_add(created);
    let completion_tokens = usage.output_tokens;
    let reasoning_tokens = usage
        .output_tokens_details
        .as_ref()
        .and_then(|d| d.get("thinking_tokens").or_else(|| d.get("reasoning_tokens")))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok());
    ChatUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: (cached > 0).then_some(PromptTokensDetails {
            cached_tokens: Some(cached),
        }),
        completion_tokens_details: reasoning_tokens.map(|reasoning_tokens| {
            CompletionTokensDetails {
                reasoning_tokens: Some(reasoning_tokens),
            }
        }),
        service_tier: usage.service_tier.clone(),
    }
}

/// Streaming Anthropic Messages → Chat Completions chunks.
#[derive(Debug, Default)]
pub struct AnthropicToChatTranslator {
    id: String,
    model: String,
    started: bool,
    finished: bool,
    next_tool_index: u32,
    tool_indexes: HashMap<u32, u32>,
    finish_reason: Option<String>,
    usage: Option<ChatUsage>,
    saw_tool_call: bool,
}

impl AnthropicToChatTranslator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one Anthropic SSE event; returns zero or more Chat chunks.
    pub fn push_event(&mut self, event: &StreamEvent) -> Vec<ChatChunk> {
        if self.finished {
            return Vec::new();
        }
        match event {
            StreamEvent::MessageStart { message } => {
                self.id = message.id.clone();
                self.model = message.model.clone();
                self.started = true;
                vec![self.chunk(
                    ChunkDelta {
                        role: Some("assistant".to_string()),
                        ..Default::default()
                    },
                    None,
                )]
            }
            StreamEvent::ContentBlockStart {
                index,
                content_block,
            } => match content_block {
                ResponseBlock::ToolUse {
                    id, name, input, ..
                } => {
                    let tool_index = self.next_tool_index;
                    self.next_tool_index += 1;
                    self.tool_indexes.insert(*index, tool_index);
                    self.saw_tool_call = true;
                    vec![self.chunk(
                        ChunkDelta {
                            tool_calls: Some(vec![ChunkToolCall {
                                index: tool_index,
                                id: Some(id.clone()),
                                r#type: Some("function".to_string()),
                                function: Some(ChunkFunctionCall {
                                    name: Some(name.clone()),
                                    arguments: Some(if input.is_null() {
                                        String::new()
                                    } else {
                                        input.to_string()
                                    }),
                                }),
                            }]),
                            ..Default::default()
                        },
                        None,
                    )]
                }
                ResponseBlock::ServerToolUse { id, name, .. } => {
                    warn_hosted("server_tool_use", name, Some(id));
                    Vec::new()
                }
                ResponseBlock::WebSearchToolResult { content, .. }
                | ResponseBlock::WebFetchToolResult { content, .. }
                | ResponseBlock::CodeExecutionToolResult { content, .. }
                | ResponseBlock::BashCodeExecutionToolResult { content, .. }
                | ResponseBlock::TextEditorCodeExecutionToolResult { content, .. }
                | ResponseBlock::ToolSearchToolResult { content, .. } => {
                    match hosted_text(content) {
                        Some(text) => vec![self.chunk(
                            ChunkDelta {
                                content: Some(text),
                                ..Default::default()
                            },
                            None,
                        )],
                        None => {
                            tracing::warn!(
                                "dropping hosted Anthropic tool result in stream: no text content"
                            );
                            Vec::new()
                        }
                    }
                }
                ResponseBlock::Thinking { .. }
                | ResponseBlock::RedactedThinking { .. }
                | ResponseBlock::Text { .. }
                | ResponseBlock::ContainerUpload { .. }
                | ResponseBlock::Unknown(_) => Vec::new(),
            },
            StreamEvent::ContentBlockDelta { index, delta } => match delta {
                BlockDelta::TextDelta { text } => vec![self.chunk(
                    ChunkDelta {
                        content: Some(text.clone()),
                        ..Default::default()
                    },
                    None,
                )],
                BlockDelta::ThinkingDelta { thinking } => vec![self.chunk(
                    ChunkDelta {
                        reasoning_content: Some(thinking.clone()),
                        ..Default::default()
                    },
                    None,
                )],
                BlockDelta::InputJsonDelta { partial_json } => {
                    let Some(tool_index) = self.tool_indexes.get(index).copied() else {
                        tracing::warn!(
                            block_index = index,
                            "dropping tool argument delta for an unknown block"
                        );
                        return Vec::new();
                    };
                    vec![self.chunk(
                        ChunkDelta {
                            tool_calls: Some(vec![ChunkToolCall {
                                index: tool_index,
                                id: None,
                                r#type: None,
                                function: Some(ChunkFunctionCall {
                                    name: None,
                                    arguments: Some(partial_json.clone()),
                                }),
                            }]),
                            ..Default::default()
                        },
                        None,
                    )]
                }
                BlockDelta::SignatureDelta { .. } | BlockDelta::CitationsDelta { .. } => {
                    Vec::new()
                }
            },
            StreamEvent::MessageDelta { delta, usage } => {
                self.finish_reason =
                    map_stop_reason(delta.stop_reason.as_deref(), self.saw_tool_call);
                if let Some(usage) = usage {
                    self.usage = Some(usage_to_chat(usage));
                }
                Vec::new()
            }
            StreamEvent::MessageStop => self.finalize(),
            StreamEvent::Ping | StreamEvent::ContentBlockStop { .. } | StreamEvent::Error { .. } => {
                Vec::new()
            }
        }
    }

    /// Emit the terminal chunk exactly once.
    pub fn finalize(&mut self) -> Vec<ChatChunk> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let finish_reason = self
            .finish_reason
            .clone()
            .unwrap_or_else(|| if self.saw_tool_call { "tool_calls" } else { "stop" }.to_string());
        vec![ChatChunk {
            id: Some(self.id.clone()).filter(|id| !id.is_empty()),
            object: "chat.completion.chunk".to_string(),
            created: 0,
            model: Some(self.model.clone()).filter(|m| !m.is_empty()),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta::default(),
                finish_reason: Some(finish_reason),
            }],
            usage: self.usage.take(),
            extra: Value::Object(Map::new()),
        }]
    }

    fn chunk(&self, delta: ChunkDelta, finish_reason: Option<String>) -> ChatChunk {
        ChatChunk {
            id: Some(self.id.clone()).filter(|id| !id.is_empty()),
            object: "chat.completion.chunk".to_string(),
            created: 0,
            model: Some(self.model.clone()).filter(|m| !m.is_empty()),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
            usage: None,
            extra: Value::Object(Map::new()),
        }
    }
}

/// Encode a Chat response as JSON, omitting absent optional fields.
pub fn chat_response_to_value(resp: &ChatResponse) -> Value {
    let mut message = Map::new();
    message.insert("role".into(), Value::String(resp.choices[0].message.role.clone()));
    if let Some(content) = &resp.choices[0].message.content {
        message.insert("content".into(), Value::String(content.clone()));
    }
    if let Some(reasoning) = &resp.choices[0].message.reasoning_content {
        message.insert("reasoning_content".into(), Value::String(reasoning.clone()));
    }
    if let Some(refusal) = &resp.choices[0].message.refusal {
        message.insert("refusal".into(), Value::String(refusal.clone()));
    }
    if let Some(calls) = &resp.choices[0].message.tool_calls {
        message.insert("tool_calls".into(), tool_calls_to_value(calls));
    }

    let mut choice = Map::new();
    choice.insert("index".into(), json!(resp.choices[0].index));
    choice.insert("message".into(), Value::Object(message));
    if let Some(reason) = &resp.choices[0].finish_reason {
        choice.insert("finish_reason".into(), Value::String(reason.clone()));
    }

    let mut root = Map::new();
    root.insert("id".into(), Value::String(resp.id.clone()));
    root.insert("object".into(), Value::String(resp.object.clone()));
    root.insert("created".into(), json!(resp.created));
    root.insert("model".into(), Value::String(resp.model.clone()));
    root.insert("choices".into(), Value::Array(vec![Value::Object(choice)]));
    if let Some(usage) = &resp.usage {
        root.insert("usage".into(), usage_to_value(usage));
    }
    Value::Object(root)
}

fn tool_calls_to_value(calls: &[ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": c.kind,
                    "function": {"name": c.function.name, "arguments": c.function.arguments}
                })
            })
            .collect(),
    )
}

fn usage_to_value(usage: &ChatUsage) -> Value {
    let mut map = Map::new();
    map.insert("prompt_tokens".into(), json!(usage.prompt_tokens));
    map.insert("completion_tokens".into(), json!(usage.completion_tokens));
    map.insert("total_tokens".into(), json!(usage.total_tokens));
    if let Some(details) = &usage.prompt_tokens_details {
        if let Some(cached) = details.cached_tokens {
            map.insert(
                "prompt_tokens_details".into(),
                json!({"cached_tokens": cached}),
            );
        }
    }
    if let Some(details) = &usage.completion_tokens_details {
        if let Some(reasoning) = details.reasoning_tokens {
            map.insert(
                "completion_tokens_details".into(),
                json!({"reasoning_tokens": reasoning}),
            );
        }
    }
    if let Some(tier) = &usage.service_tier {
        map.insert("service_tier".into(), Value::String(tier.clone()));
    }
    Value::Object(map)
}

/// Encode one Chat chunk as an SSE `data:` frame.
pub fn encode_chat_chunk(chunk: &ChatChunk) -> Bytes {
    let mut root = Map::new();
    if let Some(id) = &chunk.id {
        root.insert("id".into(), Value::String(id.clone()));
    }
    root.insert("object".into(), Value::String(chunk.object.clone()));
    root.insert("created".into(), json!(chunk.created));
    if let Some(model) = &chunk.model {
        root.insert("model".into(), Value::String(model.clone()));
    }
    let choices: Vec<Value> = chunk
        .choices
        .iter()
        .map(|choice| {
            let mut delta = Map::new();
            if let Some(role) = &choice.delta.role {
                delta.insert("role".into(), Value::String(role.clone()));
            }
            if let Some(content) = &choice.delta.content {
                delta.insert("content".into(), Value::String(content.clone()));
            }
            if let Some(reasoning) = &choice.delta.reasoning_content {
                delta.insert("reasoning_content".into(), Value::String(reasoning.clone()));
            }
            if let Some(refusal) = &choice.delta.refusal {
                delta.insert("refusal".into(), Value::String(refusal.clone()));
            }
            if let Some(calls) = &choice.delta.tool_calls {
                delta.insert(
                    "tool_calls".into(),
                    Value::Array(
                        calls
                            .iter()
                            .map(|c| {
                                let mut call = Map::new();
                                call.insert("index".into(), json!(c.index));
                                if let Some(id) = &c.id {
                                    call.insert("id".into(), Value::String(id.clone()));
                                }
                                if let Some(kind) = &c.r#type {
                                    call.insert("type".into(), Value::String(kind.clone()));
                                }
                                if let Some(function) = &c.function {
                                    let mut f = Map::new();
                                    if let Some(name) = &function.name {
                                        f.insert("name".into(), Value::String(name.clone()));
                                    }
                                    if let Some(args) = &function.arguments {
                                        f.insert("arguments".into(), Value::String(args.clone()));
                                    }
                                    call.insert("function".into(), Value::Object(f));
                                }
                                Value::Object(call)
                            })
                            .collect(),
                    ),
                );
            }
            let mut out = Map::new();
            out.insert("index".into(), json!(choice.index));
            out.insert("delta".into(), Value::Object(delta));
            if let Some(reason) = &choice.finish_reason {
                out.insert("finish_reason".into(), Value::String(reason.clone()));
            }
            Value::Object(out)
        })
        .collect();
    root.insert("choices".into(), Value::Array(choices));
    if let Some(usage) = &chunk.usage {
        root.insert("usage".into(), usage_to_value(usage));
    }
    let payload = serde_json::to_string(&Value::Object(root)).unwrap_or_else(|_| "{}".to_string());
    Bytes::from(format!("data: {payload}\n\n"))
}

/// Encode one Responses SSE event.
pub fn encode_responses_event(event: &ResponsesStreamEvent) -> Bytes {
    let value = serde_json::to_value(event).unwrap_or(Value::Null);
    let name = value.get("type").and_then(Value::as_str).unwrap_or("message");
    let payload = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string());
    Bytes::from(format!("event: {name}\ndata: {payload}\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::MessagesResponse;

    fn text_response(text: &str) -> MessagesResponse {
        serde_json::from_value(json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2}
        }))
        .unwrap()
    }

    #[test]
    fn maps_text_response() {
        let chat = anthropic_to_chat_response(&text_response("hi"));
        assert_eq!(chat.choices[0].message.content.as_deref(), Some("hi"));
        assert_eq!(chat.choices[0].finish_reason.as_deref(), Some("stop"));
        let value = chat_response_to_value(&chat);
        assert_eq!(value["choices"][0]["message"]["content"], "hi");
        assert!(value["choices"][0].get("finish_reason").is_some());
        assert!(value["choices"][0]["message"].get("tool_calls").is_none());
    }

    #[test]
    fn maps_tool_use_and_stop_reason() {
        let resp: MessagesResponse = serde_json::from_value(json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}}],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 3, "output_tokens": 2}
        }))
        .unwrap();
        let chat = anthropic_to_chat_response(&resp);
        assert_eq!(chat.choices[0].finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(chat.choices[0].message.tool_calls.as_ref().unwrap()[0].id, "t1");
    }

    #[test]
    fn stream_translates_text_and_finishes_once() {
        let events: Vec<StreamEvent> = vec![
            serde_json::from_value(json!({
                "type": "message_start",
                "message": {
                    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude",
                    "content": [], "usage": {"input_tokens": 3, "output_tokens": 0}
                }
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "type": "content_block_start", "index": 0,
                "content_block": {"type": "text", "text": ""}
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "type": "content_block_delta", "index": 0,
                "delta": {"type": "text_delta", "text": "hi"}
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"input_tokens": 3, "output_tokens": 1}
            }))
            .unwrap(),
            StreamEvent::MessageStop,
        ];
        let mut translator = AnthropicToChatTranslator::new();
        let mut chunks = Vec::new();
        for event in &events {
            chunks.extend(translator.push_event(event));
        }
        assert!(chunks.iter().any(|c| c.choices[0].delta.content.as_deref() == Some("hi")));
        let terminal = chunks.last().unwrap();
        assert_eq!(terminal.choices[0].finish_reason.as_deref(), Some("stop"));
        assert!(terminal.usage.is_some());
        assert!(translator.finalize().is_empty());
    }

    #[test]
    fn stream_maps_tool_argument_deltas_to_one_tool_index() {
        let start: StreamEvent = serde_json::from_value(json!({
            "type": "content_block_start", "index": 2,
            "content_block": {"type": "tool_use", "id": "t1", "name": "f", "input": {}}
        }))
        .unwrap();
        let delta: StreamEvent = serde_json::from_value(json!({
            "type": "content_block_delta", "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": "{\"x\":"}
        }))
        .unwrap();
        let mut translator = AnthropicToChatTranslator::new();
        let first = translator.push_event(&start);
        let second = translator.push_event(&delta);
        assert_eq!(first[0].choices[0].delta.tool_calls.as_ref().unwrap()[0].index, 0);
        assert_eq!(
            second[0].choices[0].delta.tool_calls.as_ref().unwrap()[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref(),
            Some("{\"x\":")
        );
    }
}
