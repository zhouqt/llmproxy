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

/// Anthropic Messages accepts temperatures in `0.0..=1.0`; values outside
/// that range have no equivalent.
pub(crate) fn anthropic_temperature(temperature: Option<f32>) -> Result<Option<f32>> {
    match temperature {
        Some(t) if !(0.0..=1.0).contains(&t) => Err(not_convertible(format!(
            "temperature {t} is outside Anthropic Messages' 0..=1 range"
        ))),
        other => Ok(other),
    }
}

/// Map an OpenAI-style reasoning effort onto Anthropic's effort
/// vocabulary. `none` disables effort; `minimal` is Anthropic `low`.
pub(crate) fn anthropic_reasoning_effort(effort: Option<&str>) -> Result<Option<String>> {
    match effort {
        None | Some("none") => Ok(None),
        Some("minimal") => Ok(Some("low".to_string())),
        Some(level @ ("low" | "medium" | "high" | "xhigh" | "max")) => {
            Ok(Some(level.to_string()))
        }
        Some(other) => Err(not_convertible(format!(
            "unsupported reasoning effort '{other}'"
        ))),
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
    for field in ["functions", "function_call"] {
        if body.extra.get(field).is_some_and(|v| !v.is_null()) {
            return Err(not_convertible(format!(
                "legacy Chat `{field}` field has no Anthropic Messages equivalent; use `tools`/`tool_choice`"
            )));
        }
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
    // Temperature validation happens in the Anthropic provider's
    // `build_body`, not here: Chat and Responses share this hub, and a
    // value above 1.0 is legal for the Responses target.
    let temperature = body.temperature;
    let reasoning_disabled = body.reasoning_effort.as_deref() == Some("none");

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
        effort: anthropic_reasoning_effort(body.reasoning_effort.as_deref())?,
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

    let output_limit = body.output_limit()?;

    Ok(MessagesRequest {
        model: body.model.clone(),
        messages,
        max_tokens: output_limit.unwrap_or_else(default_max_tokens),
        max_tokens_defaulted: output_limit.is_none(),
        reasoning_disabled,
        system,
        temperature,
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
                .map(str::trim)
                .unwrap_or("");
            let input: Value = if arguments.is_empty() {
                json!({})
            } else {
                serde_json::from_str(arguments).map_err(|e| {
                    not_convertible(format!(
                        "tool call '{name}' has arguments that are not valid JSON: {e}"
                    ))
                })?
            };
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
                url: None,
            },
            cache_control: None,
        });
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Ok(ContentBlock::Image {
            source: ImageSource {
                kind: "url".to_string(),
                media_type: String::new(),
                data: String::new(),
                url: Some(url.to_string()),
            },
            cache_control: None,
        });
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
            if !meta.split(';').any(|p| p.eq_ignore_ascii_case("base64")) {
                return Err(not_convertible(
                    "non-base64 file data URL cannot be an Anthropic document source",
                ));
            }
            json!({"type": "base64", "media_type": media_type, "data": payload})
        } else if data.starts_with("http://") || data.starts_with("https://") {
            json!({"type": "url", "url": data})
        } else {
            // A bare `file_data` value is base64-encoded bytes, not text.
            let media_type = file
                .get("media_type")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    file.get("mime_type")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                })
                .map(str::to_string)
                .unwrap_or_else(|| infer_file_media_type(filename.as_deref()).to_string());
            json!({"type": "base64", "media_type": media_type, "data": data})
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

/// Infer a document media type from a filename extension (case-insensitive),
/// falling back to `application/octet-stream` when unknown.
fn infer_file_media_type(filename: Option<&str>) -> &'static str {
    let ext = filename
        .and_then(|name| name.rsplit_once('.'))
        .map(|(_, ext)| ext.to_ascii_lowercase());
    match ext.as_deref() {
        Some("pdf") => "application/pdf",
        Some("txt" | "text") => "text/plain",
        Some("csv") => "text/csv",
        Some("md" | "markdown") => "text/markdown",
        Some("html" | "htm") => "text/html",
        Some("json") => "application/json",
        Some("xml") => "application/xml",
        Some("doc") => "application/msword",
        Some("docx") => {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        }
        Some("xls") => "application/vnd.ms-excel",
        Some("xlsx") => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        Some("ppt") => "application/vnd.ms-powerpoint",
        Some("pptx") => {
            "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        }
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        _ => "application/octet-stream",
    }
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
                    let input_schema = match function.get("parameters") {
                        None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
                        Some(v) if v.is_object() => v.clone(),
                        Some(_) => {
                            return Err(not_convertible(format!(
                                "function tool '{name}' parameters must be a JSON schema object"
                            )));
                        }
                    };
                    out.push(Tool {
                        name: name.to_string(),
                        description: function
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        kind: None,
                        input_schema,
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
    match body.tool_choice.as_ref() {
        None | Some(Value::Null) => disable_parallel.map(|disable_parallel_tool_use| {
            ToolChoice::Auto {
                disable_parallel_tool_use: Some(disable_parallel_tool_use),
            }
        }),
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => Some(ToolChoice::Auto {
                disable_parallel_tool_use: disable_parallel,
            }),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Any {
                disable_parallel_tool_use: disable_parallel,
            }),
            other => {
                tracing::debug!(choice = other, "dropping unknown Chat tool_choice");
                None
            }
        },
        Some(Value::Object(obj)) => {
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
        Some("json_object") => Ok(Some(json!({"type": "json_object"}))),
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
        assert_eq!(req.max_tokens, 4096);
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

    #[test]
    fn maps_http_image_url_to_typed_url_source() {
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]}]
        }))
        .unwrap();
        let MessageContent::Blocks(blocks) = &req.messages[0].content else {
            panic!("expected blocks");
        };
        let ContentBlock::Image { source, .. } = &blocks[0] else {
            panic!("expected typed image block");
        };
        assert_eq!(source.kind, "url");
        assert_eq!(source.url.as_deref(), Some("https://example.com/a.png"));
        let value = serde_json::to_value(&blocks[0]).unwrap();
        assert_eq!(
            value["source"],
            json!({"type": "url", "url": "https://example.com/a.png"})
        );
        assert!(value["source"].get("media_type").is_none());
        assert!(value["source"].get("data").is_none());
    }

    #[test]
    fn maps_empty_tool_call_arguments_to_empty_object() {
        for arguments in ["", "   "] {
            let req = convert(json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "call it"},
                    {"role": "assistant", "content": null, "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "f", "arguments": arguments}}
                    ]}
                ]
            }))
            .unwrap();
            assert!(matches!(
                req.messages[1].content,
                MessageContent::Blocks(ref b)
                    if matches!(&b[0], ContentBlock::ToolUse { input, .. } if *input == json!({}))
            ));
        }
    }

    #[test]
    fn rejects_legacy_functions_and_function_call() {
        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "functions": [{"name": "f", "parameters": {"type": "object"}}]
        }))
        .unwrap_err();
        assert!(matches!(
            &err,
            ProxyError::RequestNotConvertible { detail } if detail.contains("functions")
        ));

        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "function_call": "auto"
        }))
        .unwrap_err();
        assert!(matches!(
            &err,
            ProxyError::RequestNotConvertible { detail } if detail.contains("function_call")
        ));

        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "function_call": null
        }))
        .unwrap();
        assert_eq!(req.model, "m");
    }

    #[test]
    fn maps_json_object_response_format() {
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"}
        }))
        .unwrap();
        assert_eq!(
            req.output_config.as_ref().and_then(|c| c.format.as_ref()),
            Some(&json!({"type": "json_object"}))
        );
    }

    #[test]
    fn preserves_parallel_tool_calls_false_across_tool_choice_shapes() {
        for (tool_choice, expected_type) in [
            (None, "auto"),
            (Some(json!("auto")), "auto"),
            (Some(json!("required")), "any"),
            (Some(json!({"type": "function", "function": {"name": "f"}})), "tool"),
        ] {
            let mut raw = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
                "parallel_tool_calls": false
            });
            if let Some(choice) = tool_choice {
                raw["tool_choice"] = choice;
            }
            let req = convert(raw).unwrap();
            let choice = req.tool_choice.as_ref().expect("tool_choice preserved");
            assert_eq!(choice.disable_parallel_tool_use(), Some(true));
            assert_eq!(serde_json::to_value(choice).unwrap()["type"], expected_type);

            let responses =
                crate::conversion::anthropic_to_responses_request(&req, &Default::default())
                    .unwrap();
            assert_eq!(responses.parallel_tool_calls, Some(false));
            let chat = crate::conversion::anthropic_to_openai_request(
                &req,
                &Default::default(),
                false,
            )
            .unwrap();
            assert_eq!(chat.parallel_tool_calls, Some(false));
        }

        // Without parallel_tool_calls=false the field stays off the wire.
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "tool_choice": "auto"
        }))
        .unwrap();
        assert_eq!(req.tool_choice.as_ref().unwrap().disable_parallel_tool_use(), None);
        assert_eq!(
            serde_json::to_value(req.tool_choice.as_ref().unwrap()).unwrap(),
            json!({"type": "auto"})
        );
    }

    #[test]
    fn maps_raw_base64_file_data_and_infers_media_type() {
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "file", "file": {"filename": "report.PDF", "file_data": "JVBERi0="}}
            ]}]
        }))
        .unwrap();
        let MessageContent::Blocks(blocks) = &req.messages[0].content else {
            panic!("expected blocks");
        };
        let ContentBlock::Document { source, .. } = &blocks[0] else {
            panic!("expected document block");
        };
        assert_eq!(
            *source,
            json!({"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="})
        );

        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "file", "file": {"filename": "blob-without-extension", "file_data": "AAAA"}}
            ]}]
        }))
        .unwrap();
        let MessageContent::Blocks(blocks) = &req.messages[0].content else {
            panic!("expected blocks");
        };
        let ContentBlock::Document { source, .. } = &blocks[0] else {
            panic!("expected document block");
        };
        assert_eq!(
            *source,
            json!({"type": "base64", "media_type": "application/octet-stream", "data": "AAAA"})
        );

        // The `base64` flag is matched case-insensitively.
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "file", "file": {
                    "filename": "a.bin",
                    "file_data": "data:application/pdf;BASE64,PDF"
                }}
            ]}]
        }))
        .unwrap();
        let MessageContent::Blocks(blocks) = &req.messages[0].content else {
            panic!("expected blocks");
        };
        let ContentBlock::Document { source, .. } = &blocks[0] else {
            panic!("expected document block");
        };
        assert_eq!(
            *source,
            json!({"type": "base64", "media_type": "application/pdf", "data": "PDF"})
        );
    }

    #[test]
    fn rejects_non_base64_file_data_url() {
        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf,not-base64"}}
            ]}]
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }

    #[test]
    fn defaulted_max_tokens_is_not_forwarded_as_responses_output_limit() {
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(req.max_tokens, 4096);
        assert!(req.max_tokens_defaulted);
        let responses =
            crate::conversion::anthropic_to_responses_request(&req, &Default::default()).unwrap();
        assert_eq!(responses.max_output_tokens, None);

        // Anthropic wire still carries the default.
        let wire = serde_json::to_value(&req).unwrap();
        assert_eq!(wire["max_tokens"], 4096);

        let explicit = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 3
        }))
        .unwrap();
        assert!(!explicit.max_tokens_defaulted);
        let responses =
            crate::conversion::anthropic_to_responses_request(&explicit, &Default::default())
                .unwrap();
        assert_eq!(responses.max_output_tokens, Some(16));
    }

    #[test]
    fn function_tool_parameters_must_be_schema_object() {
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": null}}]
        }))
        .unwrap();
        assert_eq!(
            req.tools.as_ref().unwrap()[0].input_schema,
            json!({"type": "object", "properties": {}})
        );

        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": "bad"}}]
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }

    #[test]
    fn validates_temperature_and_maps_reasoning_effort() {
        // Chat's temperature range is wider than Anthropic's; the hub keeps
        // the value and the Anthropic provider rejects it only when that
        // dialect is actually targeted.
        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 1.5
        }))
        .unwrap();
        assert_eq!(req.temperature, Some(1.5));

        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "reasoning_effort": "minimal"
        }))
        .unwrap();
        assert_eq!(req.temperature, Some(0.7));
        assert_eq!(
            req.output_config.as_ref().and_then(|c| c.effort.as_deref()),
            Some("low")
        );

        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none"
        }))
        .unwrap();
        assert!(req.output_config.is_none());
        assert!(req.reasoning_disabled);
        let responses =
            crate::conversion::anthropic_to_responses_request(&req, &Default::default()).unwrap();
        let reasoning = responses.reasoning.expect("reasoning config");
        assert_eq!(reasoning.effort.as_deref(), Some("none"));
        assert!(reasoning.summary.is_none());

        let req = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "xhigh"
        }))
        .unwrap();
        assert_eq!(
            req.output_config.as_ref().and_then(|c| c.effort.as_deref()),
            Some("xhigh")
        );

        let err = convert(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "turbo"
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }
}
