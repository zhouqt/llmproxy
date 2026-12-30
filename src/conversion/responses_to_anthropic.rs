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
use crate::conversion::chat_to_anthropic::{
    anthropic_reasoning_effort, anthropic_temperature, image_block,
};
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
    if req
        .extra
        .get("previous_response_id")
        .is_some_and(|v| !v.is_null() && v.as_str().is_none_or(|s| !s.is_empty()))
    {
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
    if req.extra.get("conversation").is_some_and(|v| !v.is_null()) {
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
                    let arguments = arguments.trim();
                    let input: Value = if arguments.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(arguments).map_err(|e| {
                            not_convertible(format!(
                                "function call '{name}' has arguments that are not valid JSON: {e}"
                            ))
                        })?
                    };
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
    let tool_choice = convert_tool_choice(req, has_tools)?;
    let reasoning_effort = req.reasoning.as_ref().and_then(|r| r.effort.as_deref());
    let reasoning_disabled = reasoning_effort == Some("none");
    let max_tokens_defaulted = req.max_output_tokens.is_none();

    let mut output_config = OutputConfig {
        effort: anthropic_reasoning_effort(reasoning_effort)?,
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
        max_tokens_defaulted,
        reasoning_disabled,
        system,
        temperature: anthropic_temperature(req.temperature)?,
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
        "input_file" | "file" => {
            let file = part.get("file").unwrap_or(part);
            serde_json::to_value(crate::conversion::chat_to_anthropic::file_block(file)?)
                .map_err(Into::into)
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
                let input_schema = match parameters {
                    None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
                    Some(v) if v.is_object() => v.clone(),
                    Some(_) => {
                        return Err(not_convertible(format!(
                            "function tool '{name}' parameters must be a JSON schema object"
                        )));
                    }
                };
                out.push(Tool {
                    name: name.clone(),
                    description: description.clone(),
                    kind: None,
                    input_schema,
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

fn convert_tool_choice(req: &ResponsesRequest, has_tools: bool) -> Result<Option<ToolChoice>> {
    if !has_tools {
        return Ok(None);
    }
    let disable_parallel = (req.parallel_tool_calls == Some(false)).then_some(true);
    let default_auto = || {
        disable_parallel.map(|disable_parallel_tool_use| {
            ToolChoice::Auto {
                disable_parallel_tool_use: Some(disable_parallel_tool_use),
            }
        })
    };
    let Some(choice) = req.tool_choice.as_ref() else {
        return Ok(default_auto());
    };
    match choice {
        Value::Null => Ok(default_auto()),
        Value::String(choice) => match choice.as_str() {
            "auto" => Ok(Some(ToolChoice::Auto {
                disable_parallel_tool_use: disable_parallel,
            })),
            "none" => Ok(Some(ToolChoice::None)),
            "required" => Ok(Some(ToolChoice::Any {
                disable_parallel_tool_use: disable_parallel,
            })),
            other => Err(not_convertible(format!(
                "unsupported Responses tool_choice '{other}'"
            ))),
        },
        Value::Object(obj) => {
            let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
            let name = match kind {
                "web_search" | "web_search_preview" => Some("web_search"),
                _ => obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        obj.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    }),
            };
            let name = name
                .ok_or_else(|| not_convertible("tool_choice object without a function name"))?;
            Ok(Some(ToolChoice::Tool {
                name: name.to_string(),
                disable_parallel_tool_use: disable_parallel,
            }))
        }
        _ => Err(not_convertible("tool_choice must be a string or an object")),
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
        Some("json_object") => Ok(Some(json!({"type": "json_object"}))),
        Some("text") | None => Ok(None),
        Some(other) => Err(not_convertible(format!(
            "text.format type '{other}' has no Anthropic Messages representation"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::MessageContent;

    fn convert(raw: Value) -> Result<MessagesRequest> {
        let req: ResponsesRequest = serde_json::from_value(raw).expect("valid Responses request");
        responses_to_anthropic_request(&req)
    }

    #[test]
    fn defaults_max_tokens_when_max_output_tokens_is_omitted() {
        let req = convert(json!({"model": "m", "input": "hi"})).unwrap();
        assert_eq!(req.max_tokens, 4096);
        assert!(req.max_tokens_defaulted);

        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "max_output_tokens": 128
        }))
        .unwrap();
        assert_eq!(req.max_tokens, 128);
        assert!(!req.max_tokens_defaulted);
    }

    #[test]
    fn empty_function_call_arguments_map_to_empty_object() {
        let req = convert(json!({
            "model": "m",
            "input": [{"type": "function_call", "call_id": "c1", "name": "f", "arguments": ""}]
        }))
        .unwrap();
        assert!(matches!(
            &req.messages[0].content,
            MessageContent::Blocks(blocks)
                if matches!(&blocks[0], ContentBlock::ToolUse { input, .. } if *input == json!({}))
        ));
    }

    #[test]
    fn maps_responses_tool_choice_objects() {
        let function_tool = json!({
            "type": "function",
            "name": "f",
            "parameters": {"type": "object"}
        });
        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "tools": [function_tool],
            "tool_choice": {"type": "function", "function": {"name": "f"}}
        }))
        .unwrap();
        assert!(matches!(
            req.tool_choice,
            Some(ToolChoice::Tool { ref name, .. }) if name == "f"
        ));

        let function_tool = json!({
            "type": "function",
            "name": "f",
            "parameters": {"type": "object"}
        });
        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "tools": [function_tool],
            "tool_choice": {"type": "function", "name": "f"}
        }))
        .unwrap();
        assert!(matches!(
            req.tool_choice,
            Some(ToolChoice::Tool { ref name, .. }) if name == "f"
        ));

        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "web_search"}],
            "tool_choice": {"type": "web_search"}
        }))
        .unwrap();
        assert!(matches!(
            req.tool_choice,
            Some(ToolChoice::Tool { ref name, .. }) if name == "web_search"
        ));

        for choice in [json!("bogus"), json!({"type": "function"}), json!(42)] {
            let err = convert(json!({
                "model": "m",
                "input": "hi",
                "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
                "tool_choice": choice.clone()
            }))
            .unwrap_err();
            assert!(
                matches!(err, ProxyError::RequestNotConvertible { .. }),
                "unexpected error for {choice}"
            );
        }
    }

    #[test]
    fn allows_null_or_empty_stateful_fields_and_rejects_real_ones() {
        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "previous_response_id": null,
            "conversation": null
        }))
        .unwrap();
        assert_eq!(req.model, "m");

        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "previous_response_id": ""
        }))
        .unwrap();
        assert_eq!(req.model, "m");

        let err = convert(json!({
            "model": "m",
            "input": "hi",
            "previous_response_id": "resp_1"
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));

        let err = convert(json!({
            "model": "m",
            "input": "hi",
            "conversation": {"id": "conv_1"}
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }

    #[test]
    fn function_tool_parameters_must_be_schema_object() {
        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "f", "parameters": null}]
        }))
        .unwrap();
        assert_eq!(
            req.tools.as_ref().unwrap()[0].input_schema,
            json!({"type": "object", "properties": {}})
        );

        let err = convert(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "f", "parameters": "bad"}]
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }

    #[test]
    fn maps_json_object_text_format() {
        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "json_object"}}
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
            (Some(json!({"type": "function", "name": "f"})), "tool"),
        ] {
            let mut raw = json!({
                "model": "m",
                "input": "hi",
                "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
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
            "input": "hi",
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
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
    fn maps_input_file_in_function_call_output() {
        for part_type in ["input_file", "file"] {
            let req = convert(json!({
                "model": "m",
                "input": [
                    {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c1", "output": [
                        {"type": part_type, "file": {
                            "filename": "a.pdf",
                            "file_data": "data:application/pdf;base64,PDF"
                        }}
                    ]}
                ]
            }))
            .unwrap();
            let MessageContent::Blocks(blocks) = &req.messages[1].content else {
                panic!("expected blocks");
            };
            let ContentBlock::ToolResult { content, .. } = &blocks[0] else {
                panic!("expected tool_result block");
            };
            let ToolResultContent::Blocks(inner) = content else {
                panic!("expected block content");
            };
            assert_eq!(inner[0]["type"], "document", "{part_type}");
            assert_eq!(
                inner[0]["source"],
                json!({"type": "base64", "media_type": "application/pdf", "data": "PDF"}),
                "{part_type}"
            );
        }
    }

    #[test]
    fn validates_temperature_and_maps_reasoning_effort() {
        let err = convert(json!({
            "model": "m",
            "input": "hi",
            "temperature": 1.5
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));

        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "temperature": 0.7,
            "reasoning": {"effort": "minimal"}
        }))
        .unwrap();
        assert_eq!(req.temperature, Some(0.7));
        assert_eq!(
            req.output_config.as_ref().and_then(|c| c.effort.as_deref()),
            Some("low")
        );

        let req = convert(json!({
            "model": "m",
            "input": "hi",
            "reasoning": {"effort": "none"}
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
            "input": "hi",
            "reasoning": {"effort": "xhigh"}
        }))
        .unwrap();
        assert_eq!(
            req.output_config.as_ref().and_then(|c| c.effort.as_deref()),
            Some("xhigh")
        );

        let err = convert(json!({
            "model": "m",
            "input": "hi",
            "reasoning": {"effort": "turbo"}
        }))
        .unwrap_err();
        assert!(matches!(err, ProxyError::RequestNotConvertible { .. }));
    }
}
