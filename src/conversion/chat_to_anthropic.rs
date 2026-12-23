//! OpenAI Chat Completions → Anthropic Messages request conversion.
//!
//! The inbound Chat body is decoded tolerantly ([`ChatInboundBody`]) so
//! unknown fields and content-part variants survive until this converter
//! decides what the Anthropic dialect can represent. Structural losses are
//! [`ProxyError::RequestNotConvertible`] (a protocol skip, never a cooldown);
//! fields with no Anthropic equivalent are dropped with a debug log.

use std::collections::HashMap;

use serde_json::{json, Value};


use crate::anthropic::{
    default_max_tokens, ContentBlock, ImageSource, Message, MessageContent, MessagesRequest,
    Metadata, OutputConfig, SystemBlock, SystemPrompt, Tool, ToolChoice, ToolResultContent,
};
use crate::chat::{ChatInboundBody, ChatInboundMessage};
use crate::error::{ProxyError, Result};

fn not_convertible(detail: impl Into<String>) -> ProxyError {
    ProxyError::RequestNotConvertible {
        detail: detail.into(),
    }
}

/// Convert a decoded Chat Completions request into an Anthropic Messages
/// request.
///
/// `client_session` is proxy-side context only; it is stored on the request
/// and never serialized upstream.
pub fn chat_to_anthropic_request(
    body: &ChatInboundBody,
    client_session: Option<String>,
) -> Result<MessagesRequest> {
    if body.n.is_some_and(|n| n > 1) {
        return Err(not_convertible(
            "n > 1 (Anthropic Messages returns exactly one choice)",
        ));
    }

    let mut system_text: Vec<String> = Vec::new();
    let mut messages: Vec<Message> = Vec::new();
    let mut saw_conversation = false;

    for message in &body.messages {
        match message.role.as_str() {
            "system" | "developer" => {
                let text = message_text(message)?;
                if text.is_empty() {
                    continue;
                }
                if saw_conversation {
                    push_blocks(
                        &mut messages,
                        "user",
                        vec![ContentBlock::MidConversationSystem {
                            content: text,
                            cache_control: None,
                        }],
                    );
                } else {
                    system_text.push(text);
                }
            }
            "user" => {
                saw_conversation = true;
                push_blocks(&mut messages, "user", user_blocks(message)?);
            }
            "assistant" => {
                saw_conversation = true;
                push_blocks(&mut messages, "assistant", assistant_blocks(message)?);
            }
            "tool" => {
                saw_conversation = true;
                push_blocks(&mut messages, "user", vec![tool_result_block(message)?]);
            }
            "function" => {
                return Err(not_convertible(
                    "legacy `function` message has no `tool_call_id` to pair with a tool result",
                ));
            }
            other => {
                return Err(not_convertible(format!(
                    "unsupported Chat message role '{other}'"
                )));
            }
        }
    }

    if messages.is_empty() {
        return Err(not_convertible(
            "Chat request has no messages after system prompts; Anthropic Messages requires at least one",
        ));
    }

    let tools = convert_tools(body)?;
    let has_tools = tools.as_ref().is_some_and(|t| !t.is_empty());
    let tool_choice = convert_tool_choice(body, has_tools);

    let system = if system_text.is_empty() {
        None
    } else {
        Some(SystemPrompt::Blocks(
            system_text
                .into_iter()
                .map(|text| SystemBlock {
                    kind: "text".to_string(),
                    text,
                    cache_control: None,
                })
                .collect(),
        ))
    };

    let mut output_config = OutputConfig {
        effort: body.reasoning_effort.clone(),
        format: None,
        verbosity: body
            .extra
            .get("verbosity")
            .and_then(Value::as_str)
            .map(str::to_string),
    };
    if let Some(format) = response_format_to_anthropic(body.response_format.as_ref())? {
        output_config.format = Some(format);
    }
    let output_config = if output_config.effort.is_none()
        && output_config.format.is_none()
        && output_config.verbosity.is_none()
    {
        None
    } else {
        Some(output_config)
    };

    let user_id = body
        .user
        .clone()
        .or_else(|| {
            body.metadata
                .as_ref()
                .and_then(|m| m.get("user_id"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .map(|u| crate::conversion::responses::truncate_user(&u));
    let metadata = user_id.map(|user_id| Metadata {
        user_id: Some(user_id),
    });

    for key in body.extra.keys() {
        tracing::debug!(
            field = %key,
            "dropping Chat Completions field: Anthropic Messages has no equivalent"
        );
    }
    for (field, present) in [
        ("logit_bias", body.logit_bias.is_some()),
        ("logprobs", body.logprobs.is_some()),
        ("top_logprobs", body.top_logprobs.is_some()),
        ("seed", body.seed.is_some()),
        ("presence_penalty", body.presence_penalty.is_some()),
        ("frequency_penalty", body.frequency_penalty.is_some()),
        ("prediction", body.prediction.is_some()),
        ("stream_options", body.stream_options.is_some()),
    ] {
        if present {
            tracing::debug!(
                field,
                "dropping Chat Completions field: Anthropic Messages has no equivalent"
            );
        }
    }

    Ok(MessagesRequest {
        model: body.model.clone(),
        messages,
        max_tokens: body.output_limit()?.unwrap_or_else(default_max_tokens),
        system,
        temperature: body.temperature,
        top_p: body.top_p,
        top_k: None,
        stop_sequences: stop_sequences(body.stop.as_ref())?,
        stream: body.stream.unwrap_or(false),
        tools,
        tool_choice,
        metadata,
        thinking: None,
        cache_control: None,
        container: None,
        inference_geo: None,
        service_tier: body.service_tier.as_deref().and_then(|tier| match tier {
            "auto" => Some("auto".to_string()),
            _ => None,
        }),
        output_config,
        user_profile_id: None,
        client_session,
        extra: HashMap::new(),
    })
}

fn push_blocks(messages: &mut Vec<Message>, role: &str, blocks: Vec<ContentBlock>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut() {
        if last.role == role {
            match &mut last.content {
                MessageContent::Blocks(existing) => existing.extend(blocks),
                MessageContent::Text(text) => {
                    let mut existing = vec![ContentBlock::Text {
                        text: std::mem::take(text),
                        cache_control: None,
                        citations: None,
                    }];
                    existing.extend(blocks);
                    last.content = MessageContent::Blocks(existing);
                }
            }
            return;
        }
    }
    messages.push(Message {
        role: role.to_string(),
        content: MessageContent::Blocks(blocks),
    });
}

fn message_text(message: &ChatInboundMessage) -> Result<String> {
    match message.content.as_ref() {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut out = Vec::new();
            for part in parts {
                let Some(kind) = part.get("type").and_then(Value::as_str) else {
                    return Err(not_convertible(
                        "system message content part without a type",
                    ));
                };
                match kind {
                    "text" | "input_text" | "output_text" => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            out.push(text.to_string());
                        }
                    }
                    "refusal" => {
                        if let Some(text) = part.get("refusal").and_then(Value::as_str) {
                            out.push(text.to_string());
                        }
                    }
                    other => {
                        return Err(not_convertible(format!(
                            "system message content part '{other}' has no Anthropic text equivalent"
                        )));
                    }
                }
            }
            Ok(out.join("\n"))
        }
        Some(_) => Err(not_convertible(
            "system message content must be a string or an array of text parts",
        )),
    }
}

fn user_blocks(message: &ChatInboundMessage) -> Result<Vec<ContentBlock>> {
    let Some(content) = message.content.as_ref() else {
        return Ok(Vec::new());
    };
    match content {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => Ok(vec![ContentBlock::Text {
            text: text.clone(),
            cache_control: None,
            citations: None,
        }]),
        Value::Array(parts) => {
            let mut out = Vec::new();
            for part in parts {
                if let Some(text) = part.as_str() {
                    out.push(ContentBlock::Text {
                        text: text.to_string(),
                        cache_control: None,
                        citations: None,
                    });
                    continue;
                }
                let Some(kind) = part.get("type").and_then(Value::as_str) else {
                    return Err(not_convertible("user content part without a type"));
                };
                match kind {
                    "text" | "input_text" | "output_text" => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            out.push(ContentBlock::Text {
                                text: text.to_string(),
                                cache_control: None,
                                citations: None,
                            });
                        }
                    }
                    "refusal" => {
                        if let Some(text) = part.get("refusal").and_then(Value::as_str) {
                            out.push(ContentBlock::Text {
                                text: text.to_string(),
                                cache_control: None,
                                citations: None,
                            });
                        }
                    }
                    "image_url" | "input_image" => {
                        let url = part
                            .get("image_url")
                            .and_then(|i| i.get("url").or(Some(i)))
                            .and_then(Value::as_str)
                            .or_else(|| part.get("image_url").and_then(Value::as_str))
                            .or_else(|| part.get("url").and_then(Value::as_str))
                            .ok_or_else(|| not_convertible("image part without a URL"))?;
                        out.push(image_block(url)?);
                    }
                    "file" | "input_file" => {
                        let file = part.get("file").unwrap_or(part);
                        out.push(file_block(file)?);
                    }
                    "input_audio" | "audio" => {
                        return Err(not_convertible(
                            "audio content has no Anthropic Messages representation",
                        ));
                    }
                    other => {
                        return Err(not_convertible(format!(
                            "user content part '{other}' has no Anthropic Messages representation"
                        )));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(not_convertible(
            "user content must be a string or an array of parts",
        )),
    }
}

fn assistant_blocks(message: &ChatInboundMessage) -> Result<Vec<ContentBlock>> {
    let mut out = Vec::new();

    if message
        .reasoning_content
        .as_deref()
        .is_some_and(|r| !r.is_empty())
    {
        // Anthropic validates thinking signatures on replayed assistant
        // turns. Chat reasoning has no signature, so emitting a thinking
        // block would make the request invalid; keeping the reasoning as
        // text would change its meaning.
        tracing::debug!(
            "dropping Chat reasoning_content: Anthropic Messages cannot replay unsigned thinking"
        );
    }

    match message.content.as_ref() {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => {
            if !text.is_empty() {
                out.push(ContentBlock::Text {
                    text: text.clone(),
                    cache_control: None,
                    citations: None,
                });
            }
        }
        Some(Value::Array(parts)) => {
            for part in parts {
                let Some(kind) = part.get("type").and_then(Value::as_str) else {
                    return Err(not_convertible("assistant content part without a type"));
                };
                match kind {
                    "text" | "output_text" | "input_text" => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            out.push(ContentBlock::Text {
                                text: text.to_string(),
                                cache_control: None,
                                citations: None,
                            });
                        }
                    }
                    "refusal" => {
                        if let Some(text) = part.get("refusal").and_then(Value::as_str) {
                            out.push(ContentBlock::Text {
                                text: text.to_string(),
                                cache_control: None,
                                citations: None,
                            });
                        }
                    }
                    other => {
                        return Err(not_convertible(format!(
                            "assistant content part '{other}' has no Anthropic Messages representation"
                        )));
                    }
                }
            }
        }
        Some(_) => {
            return Err(not_convertible(
                "assistant content must be a string or an array of parts",
            ));
        }
    }

    if message.function_call.is_some() {
        return Err(not_convertible(
            "legacy `function_call` has no tool-call id to pair with a tool result",
        ));
    }

    if let Some(calls) = &message.tool_calls {
        for call in calls {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| not_convertible("tool call without an id"))?;
            let function = call
                .get("function")
                .ok_or_else(|| not_convertible("tool call without a function object"))?;
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| not_convertible("tool call without a function name"))?;
            let arguments = function
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let input: Value = serde_json::from_str(arguments).map_err(|e| {
                not_convertible(format!(
                    "tool call '{name}' has arguments that are not valid JSON: {e}"
                ))
            })?;
            out.push(ContentBlock::ToolUse {
                id: id.to_string(),
                name: name.to_string(),
                input,
                cache_control: None,
                caller: None,
            });
        }
    }

    if let Some(refusal) = message.refusal.as_deref().filter(|r| !r.is_empty()) {
        out.push(ContentBlock::Text {
            text: refusal.to_string(),
            cache_control: None,
            citations: None,
        });
    }

    Ok(out)
}

fn tool_result_block(message: &ChatInboundMessage) -> Result<ContentBlock> {
    let tool_use_id = message.tool_call_id.clone().ok_or_else(|| {
        not_convertible("tool message without `tool_call_id`; cannot pair it with a tool use")
    })?;
    let content = match message.content.as_ref() {
        None | Some(Value::Null) => ToolResultContent::Text(String::new()),
        Some(Value::String(text)) => ToolResultContent::Text(text.clone()),
        Some(Value::Array(parts)) => {
            let blocks = user_blocks(message)?;
            let mut values = Vec::with_capacity(blocks.len());
            for block in blocks {
                values.push(serde_json::to_value(block)?);
            }
            let _ = parts;
            ToolResultContent::Blocks(values)
        }
        Some(_) => {
            return Err(not_convertible(
                "tool message content must be a string or an array of parts",
            ));
        }
    };
    Ok(ContentBlock::ToolResult {
        tool_use_id,
        content,
        cache_control: None,
        is_error: message
            .extra
            .get("is_error")
            .and_then(Value::as_bool),
    })
}

pub(crate) fn image_block(url: &str) -> Result<ContentBlock> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest
            .split_once(',')
            .ok_or_else(|| not_convertible("malformed image data URL"))?;
        let media_type = meta
            .split(';')
            .next()
            .filter(|m| !m.is_empty())
            .ok_or_else(|| not_convertible("image data URL without a media type"))?;
        if !meta.split(';').any(|p| p.eq_ignore_ascii_case("base64")) {
            return Err(not_convertible(
                "non-base64 image data URL cannot be an Anthropic image source",
            ));
        }
        return Ok(ContentBlock::Image {
            source: ImageSource {
                kind: "base64".to_string(),
                media_type: media_type.to_string(),
                data: data.to_string(),
            },
            cache_control: None,
        });
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        // Anthropic's image source has a URL form that our typed
        // `ImageSource` does not model; `Unknown` round-trips it verbatim.
        return Ok(ContentBlock::Unknown(json!({
            "type": "image",
            "source": {"type": "url", "url": url}
        })));
    }
    Err(not_convertible(format!(
        "image URL '{url}' is neither a data: URL nor an http(s) URL"
    )))
}

pub(crate) fn file_block(file: &Value) -> Result<ContentBlock> {
    let filename = file
        .get("filename")
        .or_else(|| file.get("name"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let file_data = file.get("file_data").and_then(Value::as_str);
    let file_url = file.get("file_url").and_then(Value::as_str);
    let source = if let Some(data) = file_data {
        if let Some(rest) = data.strip_prefix("data:") {
            let (meta, payload) = rest
                .split_once(',')
                .ok_or_else(|| not_convertible("malformed file data URL"))?;
            let media_type = meta
                .split(';')
                .next()
                .filter(|m| !m.is_empty())
                .ok_or_else(|| not_convertible("file data URL without a media type"))?;
            json!({"type": "base64", "media_type": media_type, "data": payload})
        } else if data.starts_with("http://") || data.starts_with("https://") {
            json!({"type": "url", "url": data})
        } else {
            json!({"type": "text", "media_type": "text/plain", "data": data})
        }
    } else if let Some(url) = file_url {
        json!({"type": "url", "url": url})
    } else if file.get("file_id").is_some() {
        return Err(not_convertible(
            "file_id-only file content cannot be resolved to an Anthropic document source",
        ));
    } else {
        return Err(not_convertible(
            "file content has neither file_data nor a URL",
        ));
    };
    Ok(ContentBlock::Document {
        source,
        cache_control: None,
        citations: None,
        context: None,
        title: filename,
    })
}

fn convert_tools(body: &ChatInboundBody) -> Result<Option<Vec<Tool>>> {
    let mut out = Vec::new();
    if let Some(tools) = &body.tools {
        for tool in tools {
            let kind = tool.get("type").and_then(Value::as_str).unwrap_or("function");
            match kind {
                "function" => {
                    let function = tool.get("function").unwrap_or(tool);
                    let name = function
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| not_convertible("function tool without a name"))?;
                    if function.get("strict").is_some() {
                        tracing::debug!(
                            tool = name,
                            "dropping tool strict flag: Anthropic Messages has no equivalent"
                        );
                    }
                    out.push(Tool {
                        name: name.to_string(),
                        description: function
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        kind: None,
                        input_schema: function
                            .get("parameters")
                            .cloned()
                            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                        extra: HashMap::new(),
                    });
                }
                other => {
                    return Err(not_convertible(format!(
                        "hosted Chat tool '{other}' has no Anthropic Messages representation"
                    )));
                }
            }
        }
    }
    if let Some(options) = &body.web_search_options {
        if !out.iter().any(|t| t.name == "web_search") {
            out.push(web_search_tool(Some(options)));
        }
    }
    Ok(if out.is_empty() { None } else { Some(out) })
}

fn web_search_tool(options: Option<&Value>) -> Tool {
    let mut extra = HashMap::new();
    if let Some(options) = options {
        if let Some(location) = options.get("user_location").cloned() {
            extra.insert("user_location".to_string(), location);
        }
        if options.get("search_context_size").is_some() {
            tracing::debug!(
                "dropping web_search_options.search_context_size: Anthropic web search has no equivalent"
            );
        }
    }
    Tool {
        name: "web_search".to_string(),
        description: None,
        kind: Some("web_search_20250305".to_string()),
        input_schema: Value::Null,
        extra,
    }
}

fn convert_tool_choice(body: &ChatInboundBody, has_tools: bool) -> Option<ToolChoice> {
    if !has_tools {
        return None;
    }
    let disable_parallel = (body.parallel_tool_calls == Some(false)).then_some(true);
    match body.tool_choice.as_ref()? {
        Value::String(choice) => match choice.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Any),
            other => {
                tracing::debug!(choice = other, "dropping unknown Chat tool_choice");
                None
            }
        },
        Value::Object(obj) => {
            let name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| obj.get("name"))
                .and_then(Value::as_str);
            name.map(|name| ToolChoice::Tool {
                name: name.to_string(),
                disable_parallel_tool_use: disable_parallel,
            })
        }
        _ => None,
    }
}

fn response_format_to_anthropic(format: Option<&Value>) -> Result<Option<Value>> {
    let Some(format) = format else {
        return Ok(None);
    };
    match format.get("type").and_then(Value::as_str) {
        Some("json_schema") => {
            let schema = format
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .cloned()
                .or_else(|| format.get("schema").cloned())
                .ok_or_else(|| not_convertible("json_schema response_format without a schema"))?;
            Ok(Some(json!({"type": "json_schema", "schema": schema})))
        }
        Some("json_object") => {
            tracing::debug!(
                "dropping response_format json_object: Anthropic requires a JSON schema"
            );
            Ok(None)
        }
        Some("text") | None => Ok(None),
        Some(other) => Err(not_convertible(format!(
            "response_format type '{other}' has no Anthropic Messages representation"
        ))),
    }
}

fn stop_sequences(stop: Option<&Value>) -> Result<Option<Vec<String>>> {
    match stop {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(vec![s.clone()])),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(not_convertible("stop array entries must be strings"));
                };
                out.push(s.to_string());
            }
            Ok(Some(out))
        }
        Some(_) => Err(not_convertible("stop must be a string or an array of strings")),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatInbound;

    fn convert(raw: Value) -> Result<MessagesRequest> {
        let inbound = ChatInbound::from_raw(&raw, Some("session-1".into()))?;
        chat_to_anthropic_request(&inbound.decode()?, inbound.client_session)
    }

    #[test]
    fn maps_text_messages_and_system_prompt() {
        let req = convert(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": [{"type": "text", "text": "again"}]}
            ]
        }))
        .unwrap();
        assert_eq!(req.model, "m");
        assert_eq!(req.max_tokens, 1024);
        assert_eq!(req.client_session.as_deref(), Some("session-1"));
        assert!(matches!(req.system, Some(SystemPrompt::Blocks(ref b)) if b[0].text == "be brief"));
        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(req.messages[1].role, "assistant");
    }

    #[test]
    fn maps_tool_calls_and_tool_results() {
        let req = convert(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "call it"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}}
                ]},
                {"role": "tool", "tool_call_id": "t1", "content": "ok"}
            ],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        }))
        .unwrap();
        assert!(matches!(
            req.messages[1].content,
            MessageContent::Blocks(ref b)
                if matches!(b[0], ContentBlock::ToolUse { ref id, .. } if id == "t1")
        ));
        assert!(matches!(
            req.messages[2].content,
            MessageContent::Blocks(ref b)
                if matches!(b[0], ContentBlock::ToolResult { ref tool_use_id, .. } if tool_use_id == "t1")
        ));
        assert_eq!(req.tools.as_ref().unwrap()[0].name, "f");
    }

    #[test]
    fn rejects_conflicting_output_limits() {
        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
            "max_completion_tokens": 20
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }

    #[test]
    fn max_completion_tokens_wins_when_alone() {
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 20
        }))
        .unwrap();
        assert_eq!(req.max_tokens, 20);
    }

    #[test]
    fn rejects_n_greater_than_one() {
        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }

    #[test]
    fn maps_data_url_image_and_rejects_audio() {
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}]
        }))
        .unwrap();
        assert!(matches!(
            req.messages[0].content,
            MessageContent::Blocks(ref b)
                if matches!(b[0], ContentBlock::Image { ref source, .. } if source.media_type == "image/png")
        ));

        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }
}
