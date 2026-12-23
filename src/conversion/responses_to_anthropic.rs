//! OpenAI Responses → Anthropic Messages request conversion.
//!
//! Responses input items are converted into Messages turns. Replayed
//! reasoning without an Anthropic signature is dropped (Anthropic validates
//! thinking signatures), and stateful continuation items are reported as
//! [`ProxyError::RequestNotConvertible`] because the proxy keeps no store.

use std::collections::HashMap;

use serde_json::{json, Value};

use crate::anthropic::{
    default_max_tokens, ContentBlock, Message, MessageContent, MessagesRequest, Metadata,
    OutputConfig, SystemBlock, SystemPrompt, Tool, ToolChoice, ToolResultContent,
};
use crate::conversion::chat_to_anthropic::image_block;
use crate::error::{ProxyError, Result};
use crate::responses::{
    KnownInputItem, KnownInputPart, ReasoningTextContent, ResponseInputContent, ResponseInputItem,
    ResponsesRequest, ResponsesTool, ToolOutputContent,
};

fn not_convertible(detail: impl Into<String>) -> ProxyError {
    ProxyError::RequestNotConvertible {
        detail: detail.into(),
    }
}

/// Convert a typed Responses request into an Anthropic Messages request.
pub fn responses_to_anthropic_request(req: &ResponsesRequest) -> Result<MessagesRequest> {
    if req.extra.get("previous_response_id").is_some() {
        return Err(not_convertible(
            "previous_response_id requires server-side conversation state that this proxy does not keep",
        ));
    }
    if req
        .extra
        .get("background")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(not_convertible(
            "background responses have no synchronous Anthropic Messages equivalent",
        ));
    }
    if req.extra.get("conversation").is_some() {
        return Err(not_convertible(
            "conversation references require server-side state that this proxy does not keep",
        ));
    }

    let mut system_text: Vec<String> = Vec::new();
    if let Some(instructions) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        system_text.push(instructions.to_string());
    }
    let mut messages: Vec<Message> = Vec::new();
    let mut saw_conversation = false;

    for item in req.input.to_items() {
        match item {
            ResponseInputItem::Known(known) => match known {
                KnownInputItem::Message { role, content } => match role.as_str() {
                    "system" | "developer" => {
                        let text = input_content_text(&content)?;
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
                        push_blocks(&mut messages, "user", input_content_blocks(&content, false)?);
                    }
                    "assistant" => {
                        saw_conversation = true;
                        push_blocks(
                            &mut messages,
                            "assistant",
                            input_content_blocks(&content, true)?,
                        );
                    }
                    other => {
                        return Err(not_convertible(format!(
                            "unsupported Responses message role '{other}'"
                        )));
                    }
                },
                KnownInputItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                } => {
                    saw_conversation = true;
                    let input: Value = serde_json::from_str(&arguments).map_err(|e| {
                        not_convertible(format!(
                            "function call '{name}' has arguments that are not valid JSON: {e}"
                        ))
                    })?;
                    push_blocks(
                        &mut messages,
                        "assistant",
                        vec![ContentBlock::ToolUse {
                            id: call_id,
                            name,
                            input,
                            cache_control: None,
                            caller: None,
                        }],
                    );
                }
                KnownInputItem::FunctionCallOutput { call_id, output } => {
                    saw_conversation = true;
                    let content = match output {
                        ToolOutputContent::Text(text) => ToolResultContent::Text(text),
                        ToolOutputContent::Parts(parts) => {
                            let mut blocks = Vec::with_capacity(parts.len());
                            for part in parts {
                                blocks.push(tool_output_part(&part)?);
                            }
                            ToolResultContent::Blocks(blocks)
                        }
                    };
                    push_blocks(
                        &mut messages,
                        "user",
                        vec![ContentBlock::ToolResult {
                            tool_use_id: call_id,
                            content,
                            cache_control: None,
                            is_error: None,
                        }],
                    );
                }
                KnownInputItem::Reasoning { id, content, .. } => {
                    let text = reasoning_text(&content);
                    tracing::debug!(
                        reasoning_id = %id,
                        chars = text.chars().count(),
                        "dropping replayed Responses reasoning: no Anthropic thinking signature"
                    );
                }
                KnownInputItem::ItemReference { id } => {
                    return Err(not_convertible(format!(
                        "item_reference '{id}' requires server-side item storage that this proxy does not keep"
                    )));
                }
            },
            ResponseInputItem::Unknown(value) => {
                return Err(not_convertible(format!(
                    "unsupported Responses input item: {value}"
                )));
            }
        }
    }

    if messages.is_empty() {
        return Err(not_convertible(
            "Responses request has no input items; Anthropic Messages requires at least one message",
        ));
    }

    let tools = convert_tools(req)?;
    let has_tools = tools.as_ref().is_some_and(|t| !t.is_empty());
    let tool_choice = convert_tool_choice(req, has_tools);

    let mut output_config = OutputConfig {
        effort: req.reasoning.as_ref().and_then(|r| r.effort.clone()),
        format: None,
        verbosity: None,
    };
    if let Some(text) = req.extra.get("text") {
        if let Some(format) = text.get("format") {
            output_config.format = responses_format_to_anthropic(format)?;
        }
        if let Some(verbosity) = text.get("verbosity").and_then(Value::as_str) {
            output_config.verbosity = Some(verbosity.to_string());
        }
    }
    let output_config = if output_config.effort.is_none()
        && output_config.format.is_none()
        && output_config.verbosity.is_none()
    {
        None
    } else {
        Some(output_config)
    };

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

    for key in ["store", "include", "prompt_cache_key", "prompt_cache_retention"] {
        if req.extra.get(key).is_some()
            || matches!(key, "prompt_cache_key" if req.prompt_cache_key.is_some())
            || matches!(key, "prompt_cache_retention" if req.prompt_cache_retention.is_some())
        {
            tracing::debug!(
                field = key,
                "dropping Responses field: Anthropic Messages has no equivalent"
            );
        }
    }
    if req.reasoning.as_ref().and_then(|r| r.summary.as_ref()).is_some() {
        tracing::debug!(
            "dropping reasoning.summary: Anthropic Messages has no summary control"
        );
    }

    Ok(MessagesRequest {
        model: req.model.clone(),
        messages,
        max_tokens: req.max_output_tokens.unwrap_or_else(default_max_tokens),
        system,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: None,
        stop_sequences: None,
        stream: req.stream,
        tools,
        tool_choice,
        metadata: req.user.as_deref().map(|user| Metadata {
            user_id: Some(crate::conversion::responses::truncate_user(user)),
        }),
        thinking: None,
        cache_control: None,
        container: None,
        inference_geo: None,
        service_tier: req.service_tier.as_deref().and_then(|tier| match tier {
            "auto" => Some("auto".to_string()),
            _ => None,
        }),
        output_config,
        user_profile_id: None,
        client_session: req.client_session.clone(),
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

fn input_content_text(content: &ResponseInputContent) -> Result<String> {
    match content {
        ResponseInputContent::Text(text) => Ok(text.clone()),
        ResponseInputContent::Parts(parts) => {
            let mut out = Vec::new();
            for part in parts {
                match part {
                    crate::responses::ResponseInputPart::Known(
                        KnownInputPart::InputText { text }
                        | KnownInputPart::OutputText { text },
                    ) => out.push(text.clone()),
                    crate::responses::ResponseInputPart::Known(KnownInputPart::Refusal {
                        refusal,
                    }) => out.push(refusal.clone()),
                    other => {
                        return Err(not_convertible(format!(
                            "system message part {other:?} has no Anthropic text equivalent"
                        )));
                    }
                }
            }
            Ok(out.join("\n"))
        }
    }
}

fn input_content_blocks(content: &ResponseInputContent, assistant: bool) -> Result<Vec<ContentBlock>> {
    let parts = match content {
        ResponseInputContent::Text(text) => {
            return Ok(if text.is_empty() {
                Vec::new()
            } else {
                vec![ContentBlock::Text {
                    text: text.clone(),
                    cache_control: None,
                    citations: None,
                }]
            });
        }
        ResponseInputContent::Parts(parts) => parts,
    };
    let mut out = Vec::new();
    for part in parts {
        match part {
            crate::responses::ResponseInputPart::Known(known) => match known {
                KnownInputPart::InputText { text } | KnownInputPart::OutputText { text } => {
                    out.push(ContentBlock::Text {
                        text: text.clone(),
                        cache_control: None,
                        citations: None,
                    });
                }
                KnownInputPart::InputImage { image_url, .. } => {
                    if assistant {
                        return Err(not_convertible(
                            "assistant image input has no Anthropic Messages representation",
                        ));
                    }
                    out.push(image_block(image_url)?);
                }
                KnownInputPart::Refusal { refusal } => out.push(ContentBlock::Text {
                    text: refusal.clone(),
                    cache_control: None,
                    citations: None,
                }),
            },
            crate::responses::ResponseInputPart::Unknown(value) => {
                let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "input_file" | "file" => {
                        if assistant {
                            return Err(not_convertible(
                                "assistant file input has no Anthropic Messages representation",
                            ));
                        }
                        let file = value.get("file").unwrap_or(value);
                        out.push(crate::conversion::chat_to_anthropic::file_block(file)?);
                    }
                    "input_audio" | "audio" => {
                        return Err(not_convertible(
                            "audio content has no Anthropic Messages representation",
                        ));
                    }
                    other => {
                        return Err(not_convertible(format!(
                            "Responses content part '{other}' has no Anthropic Messages representation"
                        )));
                    }
                }
            }
        }
    }
    Ok(out)
}

fn tool_output_part(part: &Value) -> Result<Value> {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    match kind {
        "input_text" | "text" | "output_text" => Ok(json!({
            "type": "text",
            "text": part.get("text").and_then(Value::as_str).unwrap_or("")
        })),
        "input_image" => {
            let url = part
                .get("image_url")
                .and_then(Value::as_str)
                .or_else(|| part.get("image_url").and_then(|i| i.get("url")).and_then(Value::as_str))
                .ok_or_else(|| not_convertible("tool output image without a URL"))?;
            serde_json::to_value(image_block(url)?).map_err(Into::into)
        }
        other => Err(not_convertible(format!(
            "tool output part '{other}' has no Anthropic tool-result representation"
        ))),
    }
}

fn reasoning_text(parts: &[ReasoningTextContent]) -> String {
    parts
        .iter()
        .map(|p| match p {
            ReasoningTextContent::ReasoningText { text } => text.as_str(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn convert_tools(req: &ResponsesRequest) -> Result<Option<Vec<Tool>>> {
    let Some(tools) = &req.tools else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for tool in tools {
        match tool {
            ResponsesTool::Function {
                name,
                description,
                parameters,
                strict,
            } => {
                if strict.is_some() {
                    tracing::debug!(
                        tool = name,
                        "dropping tool strict flag: Anthropic Messages has no equivalent"
                    );
                }
                out.push(Tool {
                    name: name.clone(),
                    description: description.clone(),
                    kind: None,
                    input_schema: parameters
                        .clone()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    extra: HashMap::new(),
                });
            }
            ResponsesTool::WebSearch {
                search_context_size,
                user_location,
            }
            | ResponsesTool::WebSearchPreview {
                search_context_size,
                user_location,
            } => {
                if search_context_size.is_some() {
                    tracing::debug!(
                        "dropping search_context_size: Anthropic web search has no equivalent"
                    );
                }
                let mut extra = HashMap::new();
                if let Some(location) = user_location.clone() {
                    extra.insert("user_location".to_string(), location);
                }
                out.push(Tool {
                    name: "web_search".to_string(),
                    description: None,
                    kind: Some("web_search_20250305".to_string()),
                    input_schema: Value::Null,
                    extra,
                });
            }
            ResponsesTool::Unknown => {
                return Err(not_convertible(
                    "hosted Responses tool has no Anthropic Messages representation",
                ));
            }
        }
    }
    Ok(if out.is_empty() { None } else { Some(out) })
}

fn convert_tool_choice(req: &ResponsesRequest, has_tools: bool) -> Option<ToolChoice> {
    if !has_tools {
        return None;
    }
    let disable_parallel = (req.parallel_tool_calls == Some(false)).then_some(true);
    let choice = req.tool_choice.as_ref()?;
    match choice {
        Value::String(choice) => match choice.as_str() {
            "auto" => Some(ToolChoice::Auto),
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Any),
            other => {
                tracing::debug!(choice = other, "dropping unknown Responses tool_choice");
                None
            }
        },
        Value::Object(obj) => {
            let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
            let name = match kind {
                "function" => obj.get("name").and_then(Value::as_str),
                "web_search" | "web_search_preview" => Some("web_search"),
                _ => obj.get("name").and_then(Value::as_str),
            }?;
            Some(ToolChoice::Tool {
                name: name.to_string(),
                disable_parallel_tool_use: disable_parallel,
            })
        }
        _ => None,
    }
}

fn responses_format_to_anthropic(format: &Value) -> Result<Option<Value>> {
    match format.get("type").and_then(Value::as_str) {
        Some("json_schema") => {
            let schema = format
                .get("schema")
                .cloned()
                .or_else(|| format.get("json_schema").and_then(|j| j.get("schema")).cloned())
                .ok_or_else(|| not_convertible("json_schema text format without a schema"))?;
            Ok(Some(json!({"type": "json_schema", "schema": schema})))
        }
        Some("json_object") => {
            tracing::debug!(
                "dropping text.format json_object: Anthropic requires a JSON schema"
            );
            Ok(None)
        }
        Some("text") | None => Ok(None),
        Some(other) => Err(not_convertible(format!(
            "text.format type '{other}' has no Anthropic Messages representation"
        ))),
    }
}
