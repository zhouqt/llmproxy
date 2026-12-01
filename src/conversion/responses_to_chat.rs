//! OpenAI Responses → OpenAI Chat Completions request conversion.
//!
//! Used by the client-facing `/v1/responses` endpoint when the serving
//! provider only speaks Chat Completions (`openai_compat`). The
//! `openai_responses` and `github_copilot` providers forward the raw body
//! instead — this conversion only covers what a Chat upstream can
//! represent. Anything it cannot express is `RequestNotConvertible`,
//! which the router turns into a protocol skip (no cooldown, next
//! provider in the chain) rather than a client-facing failure.
//!
//! Mapping decisions: `plans/feat-openai-responses-inbound.md` (D9 and
//! the conversion table).

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::conversion::util::strictify_schema;
use crate::error::{ProxyError, Result};
use crate::openai::{
    ChatMessage, ChatRequest, ChatTool, ContentPart, FunctionCall, FunctionDef, ImageUrl,
    StreamOptions, ToolCall, UserContent,
};
use crate::responses::{
    KnownInputItem, KnownInputPart, ResponseInputContent, ResponseInputItem, ResponseInputPart,
    ResponsesRequest, ResponsesTool,
};

/// Convert a client-facing Responses request into a Chat Completions
/// request.
///
/// `model_rewrite` maps the client model name to the provider's upstream
/// name, exactly as on the Messages path; the rewritten name also drives
/// the GPT-5 family switches (`max_completion_tokens`, 24h retention).
pub fn responses_to_chat_request(
    req: &ResponsesRequest,
    model_rewrite: &HashMap<String, String>,
) -> Result<ChatRequest> {
    let model = model_rewrite
        .get(&req.model)
        .cloned()
        .unwrap_or_else(|| req.model.clone());

    let mut messages: Vec<ChatMessage> = Vec::new();

    // `instructions` is the Responses equivalent of a system prompt; it
    // precedes every input item.
    if let Some(instructions) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        messages.push(ChatMessage::System {
            content: instructions.to_string(),
            name: None,
        });
    }

    for item in req.input.to_items() {
        convert_input_item(&item, &mut messages)?;
    }

    // Function tools are reshaped (Responses flattens `function`, Chat
    // nests it); hosted web search becomes top-level
    // `web_search_options`, matching the Messages-path translator. Any
    // other hosted tool type has no Chat representation.
    let mut tools: Option<Vec<ChatTool>> = None;
    let mut web_search_options: Option<Value> = None;
    if let Some(declared) = req.tools.as_ref() {
        let mut out = Vec::new();
        for tool in declared {
            match tool {
                ResponsesTool::Function {
                    name,
                    description,
                    parameters,
                    strict,
                } => out.push(ChatTool {
                    kind: "function".to_string(),
                    function: FunctionDef {
                        name: name.clone(),
                        description: description.clone().unwrap_or_default(),
                        parameters: parameters
                            .clone()
                            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                        strict: *strict,
                    },
                }),
                ResponsesTool::WebSearch {
                    search_context_size,
                    user_location,
                }
                | ResponsesTool::WebSearchPreview {
                    search_context_size,
                    user_location,
                } => {
                    let mut opts = Map::new();
                    if let Some(size) = search_context_size.as_ref() {
                        opts.insert("search_context_size".to_string(), json!(size));
                    }
                    if let Some(location) = user_location.as_ref() {
                        opts.insert("user_location".to_string(), location.clone());
                    }
                    web_search_options = Some(Value::Object(opts));
                }
                ResponsesTool::Unknown => {
                    return Err(not_convertible(
                        "a hosted tool type that Chat Completions cannot express".to_string(),
                    ));
                }
            }
        }
        // A request whose only tool was hosted web search must not emit
        // `"tools": []` — strict OpenAI-compat upstreams 400 on it.
        if !out.is_empty() {
            tools = Some(out);
        }
    }

    // When all tools were hosted (or none were declared) `tools`
    // collapsed to None; emitting `tool_choice` alone is rejected by
    // strict upstreams ("tool_choice only supported when tools are
    // enabled"), so it is dropped too.
    let tool_choice = if tools.is_none() {
        None
    } else {
        match req.tool_choice.as_ref() {
            None => None,
            Some(Value::String(choice))
                if matches!(choice.as_str(), "auto" | "none" | "required") =>
            {
                Some(Value::String(choice.clone()))
            }
            Some(Value::Object(obj)) => match obj.get("type").and_then(Value::as_str) {
                Some("function") => {
                    let name = obj
                        .get("name")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            obj.get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                        })
                        .ok_or_else(|| {
                            not_convertible("tool_choice function without a name".to_string())
                        })?;
                    Some(json!({"type": "function", "function": {"name": name}}))
                }
                Some(other) => {
                    return Err(not_convertible(format!(
                        "tool_choice of hosted type '{other}'"
                    )));
                }
                None => return Err(not_convertible("tool_choice object without a type".to_string())),
            },
            Some(other) => return Err(not_convertible(format!("tool_choice {other}"))),
        }
    };

    if req.reasoning.as_ref().and_then(|r| r.summary).is_some() {
        tracing::debug!(
            "dropping Responses reasoning.summary: Chat Completions has no summary channel"
        );
    }
    let reasoning_effort = req.reasoning.as_ref().and_then(|r| r.effort.clone());

    // GPT-5.x / o-series reject `max_tokens` (they require
    // `max_completion_tokens`) and the short `in_memory` cache tier.
    let (max_tokens, max_completion_tokens) = if crate::util::gpt5_family(&model) {
        (None, req.max_output_tokens)
    } else {
        (req.max_output_tokens, None)
    };
    let prompt_cache_retention = req.prompt_cache_retention.clone().map(|retention| {
        if retention == "in_memory" && crate::util::gpt5_family(&model) {
            "24h".to_string()
        } else {
            retention
        }
    });

    // D9: `previous_response_id` points at server-side stored state the
    // Chat upstream does not have. Dropping it silently would change the
    // conversation, so the whole request is not convertible.
    // The spec types the field `string | null`, and clients that
    // serialize optional fields emit an explicit `null`: that request is
    // semantically identical to omitting it, so only a real id makes it
    // unconvertible.
    if req
        .extra
        .get("previous_response_id")
        .is_some_and(|v| !v.is_null() && v.as_str().is_none_or(|s| !s.is_empty()))
    {
        return Err(not_convertible(
            "previous_response_id (Chat Completions has no stored-response state)".to_string(),
        ));
    }

    let (verbosity, response_format) = match req.extra.get("text") {
        Some(text) => (
            text.get("verbosity")
                .and_then(Value::as_str)
                .map(str::to_string),
            response_format_from_text(text)?,
        ),
        None => (None, None),
    };

    let metadata = req.extra.get("metadata").cloned();
    let safety_identifier = req
        .extra
        .get("safety_identifier")
        .and_then(Value::as_str)
        .map(str::to_string);

    let mut extra = Map::new();
    if let Some(format) = response_format {
        extra.insert("response_format".to_string(), format);
    }
    // `store` has no typed slot on ChatRequest; it travels via the
    // extra-body flatten so the upstream defaults are preserved when the
    // field is absent.
    if let Some(store) = req.store {
        extra.insert("store".to_string(), json!(store));
    }
    if let Some(opts) = web_search_options {
        extra.insert("web_search_options".to_string(), opts);
    }
    for key in dropped_extra_keys(&req.extra) {
        tracing::debug!("dropping Responses field `{key}`: no Chat Completions equivalent");
    }

    let stream_options = if req.stream {
        Some(StreamOptions {
            include_usage: true,
            include_obfuscation: None,
        })
    } else {
        None
    };

    Ok(ChatRequest {
        model,
        messages,
        max_tokens,
        max_completion_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        stop: None,
        stream: req.stream,
        stream_options,
        tools,
        tool_choice,
        user: req.user.clone(),
        reasoning_effort,
        prompt_cache_key: req.prompt_cache_key.clone(),
        prompt_cache_retention,
        service_tier: req.service_tier.clone(),
        parallel_tool_calls: req.parallel_tool_calls,
        safety_identifier,
        verbosity,
        n: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        prediction: None,
        metadata,
        presence_penalty: None,
        frequency_penalty: None,
        seed: None,
        extra: Value::Object(extra),
    })
}

fn not_convertible(detail: String) -> ProxyError {
    ProxyError::RequestNotConvertible { detail }
}

/// One `input[]` item → zero or more Chat messages.
fn convert_input_item(item: &ResponseInputItem, messages: &mut Vec<ChatMessage>) -> Result<()> {
    match item {
        ResponseInputItem::Known(known) => convert_known_item(known, messages),
        ResponseInputItem::Unknown(raw) => {
            let kind = raw
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("<untyped>");
            Err(not_convertible(format!("input item of type '{kind}'")))
        }
    }
}

fn convert_known_item(item: &KnownInputItem, messages: &mut Vec<ChatMessage>) -> Result<()> {
    match item {
        KnownInputItem::Message { role, content } => {
            let message = match role.as_str() {
                "system" | "developer" => ChatMessage::System {
                    content: content_to_text(content)?,
                    name: None,
                },
                "user" => ChatMessage::User {
                    content: user_content(content)?,
                    name: None,
                },
                "assistant" => ChatMessage::Assistant {
                    content: Some(content_to_text(content)?),
                    tool_calls: None,
                    reasoning_content: None,
                },
                other => return Err(not_convertible(format!("message role '{other}'"))),
            };
            messages.push(message);
            Ok(())
        }
        // A Responses turn represents text and tool calls as separate
        // items; Chat wants one assistant message carrying `tool_calls`.
        // Group consecutive function calls into the preceding assistant
        // message when there is one, else open a new tool-only turn.
        KnownInputItem::FunctionCall {
            call_id,
            name,
            arguments,
        } => {
            let call = ToolCall {
                id: call_id.clone(),
                kind: "function".to_string(),
                function: FunctionCall {
                    name: name.clone(),
                    arguments: arguments.clone(),
                },
            };
            match messages.last_mut() {
                Some(ChatMessage::Assistant { tool_calls, .. }) => {
                    tool_calls.get_or_insert_with(Vec::new).push(call);
                }
                _ => messages.push(ChatMessage::Assistant {
                    content: None,
                    tool_calls: Some(vec![call]),
                    reasoning_content: None,
                }),
            }
            Ok(())
        }
        KnownInputItem::FunctionCallOutput { call_id, output } => {
            // Chat carries the tool result as a plain string. The array
            // form flattens when every part is text; an image / file
            // part has no Chat equivalent, so that request is not
            // convertible (and the router moves to the next provider).
            let content = output.to_chat_string().ok_or_else(|| {
                not_convertible(
                    "function_call_output.output carries a non-text part (Chat tool messages are text-only)"
                        .to_string(),
                )
            })?;
            messages.push(ChatMessage::Tool {
                content,
                tool_call_id: call_id.clone(),
            });
            Ok(())
        }
        KnownInputItem::Reasoning { .. } => {
            // Chat Completions has no reasoning-replay channel. Dropping
            // the item keeps the turn intact — it carries no user-visible
            // content.
            tracing::debug!(
                "dropping Responses reasoning input item: Chat Completions cannot replay reasoning"
            );
            Ok(())
        }
        KnownInputItem::ItemReference { id } => Err(not_convertible(format!(
            "input item reference '{id}' (requires server-side stored items)"
        ))),
    }
}

/// Flatten a message's content into plain text (system/assistant roles).
fn content_to_text(content: &ResponseInputContent) -> Result<String> {
    match content {
        ResponseInputContent::Text(text) => Ok(text.clone()),
        ResponseInputContent::Parts(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    ResponseInputPart::Known(KnownInputPart::InputText { text })
                    | ResponseInputPart::Known(KnownInputPart::OutputText { text }) => {
                        out.push(text.clone())
                    }
                    ResponseInputPart::Known(KnownInputPart::Refusal { refusal }) => {
                        out.push(refusal.clone())
                    }
                    ResponseInputPart::Known(KnownInputPart::InputImage { .. }) => {
                        return Err(not_convertible(
                            "an image part in a message that only carries text".to_string(),
                        ));
                    }
                    ResponseInputPart::Unknown(raw) => {
                        let kind = raw
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("<untyped>");
                        return Err(not_convertible(format!(
                            "input content part of type '{kind}'"
                        )));
                    }
                }
            }
            Ok(out.join("\n"))
        }
    }
}

/// Build a Chat user message's content, preserving images.
fn user_content(content: &ResponseInputContent) -> Result<UserContent> {
    match content {
        ResponseInputContent::Text(text) => Ok(UserContent::Text(text.clone())),
        ResponseInputContent::Parts(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    ResponseInputPart::Known(KnownInputPart::InputText { text })
                    | ResponseInputPart::Known(KnownInputPart::OutputText { text }) => {
                        out.push(ContentPart::Text { text: text.clone() })
                    }
                    ResponseInputPart::Known(KnownInputPart::Refusal { refusal }) => {
                        out.push(ContentPart::Text {
                            text: refusal.clone(),
                        })
                    }
                    ResponseInputPart::Known(KnownInputPart::InputImage { image_url, detail }) => {
                        out.push(ContentPart::ImageUrl {
                            image_url: ImageUrl {
                                url: image_url.clone(),
                                detail: detail.clone(),
                            },
                        })
                    }
                    ResponseInputPart::Unknown(raw) => {
                        let kind = raw
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("<untyped>");
                        return Err(not_convertible(format!(
                            "input content part of type '{kind}'"
                        )));
                    }
                }
            }
            // Mirror the Messages-path translator: a lone text part goes
            // on the wire as a bare string, not a one-element array.
            if let [ContentPart::Text { text }] = out.as_slice() {
                return Ok(UserContent::Text(text.clone()));
            }
            Ok(UserContent::Parts(out))
        }
    }
}

/// Responses `text.format` → Chat `response_format`.
///
/// `{"type":"text"}` (the default) produces no field at all. A naked
/// `json_schema` format is rewrapped into Chat's nested
/// `{type, json_schema:{name, schema, strict}}` shape and the schema is
/// strictified — the same normalization the Messages path applies to
/// `output_config.format` (`conversion/request.rs::ensure_chat_json_schema_name`).
fn response_format_from_text(text: &Value) -> Result<Option<Value>> {
    let Some(format) = text.get("format") else {
        return Ok(None);
    };
    match format.get("type").and_then(Value::as_str) {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(format.clone())),
        Some("json_schema") => Ok(Some(chat_json_schema_format(format)?)),
        Some(_) => Ok(Some(format.clone())),
    }
}

fn chat_json_schema_format(format: &Value) -> Result<Value> {
    let Some(obj) = format.as_object() else {
        return Ok(format.clone());
    };
    // An explicit `strict: false` is honored verbatim (schema left
    // untouched); otherwise default to strict, which is what makes
    // `response_format` enforceable upstreams.
    let strict = obj.get("strict").and_then(Value::as_bool).unwrap_or(true);
    let mut schema = obj
        .get("schema")
        .cloned()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    if strict {
        strictify_schema(&mut schema)?;
    }
    let mut inner = Map::new();
    inner.insert(
        "name".to_string(),
        obj.get("name")
            .cloned()
            .unwrap_or_else(|| json!("structured_output")),
    );
    inner.insert("schema".to_string(), schema);
    inner.insert("strict".to_string(), json!(strict));
    if let Some(description) = obj.get("description") {
        inner.insert("description".to_string(), description.clone());
    }
    Ok(json!({"type": "json_schema", "json_schema": inner}))
}

/// Top-level Responses fields consumed elsewhere; every other key found
/// in the flatten catch-all has no Chat equivalent and is dropped (with a
/// debug log). Chat carries none of them, and forwarding an unknown
/// top-level field makes strict OpenAI-compat backends 400.
fn dropped_extra_keys(extra: &Value) -> Vec<String> {
    const CONSUMED: &[&str] = &["text", "metadata", "safety_identifier"];
    match extra.as_object() {
        Some(map) => map
            .keys()
            .filter(|key| !CONSUMED.contains(&key.as_str()))
            .cloned()
            .collect(),
        None => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(value: Value) -> ChatRequest {
        let req: ResponsesRequest =
            serde_json::from_value(value).expect("valid ResponsesRequest");
        responses_to_chat_request(&req, &HashMap::new()).expect("convertible")
    }

    fn convert_err(value: Value) -> ProxyError {
        let req: ResponsesRequest =
            serde_json::from_value(value).expect("valid ResponsesRequest");
        responses_to_chat_request(&req, &HashMap::new()).expect_err("should not convert")
    }

    fn wire(value: Value) -> Value {
        serde_json::to_value(convert(value)).unwrap()
    }

    fn assert_not_convertible(err: ProxyError) -> String {
        match err {
            ProxyError::RequestNotConvertible { detail } => detail,
            other => panic!("expected RequestNotConvertible, got {other:?}"),
        }
    }

    #[test]
    fn a_null_previous_response_id_is_treated_as_absent() {
        // `previous_response_id` is `string | null`; a client that
        // serializes optional fields emits `null`, which is semantically
        // the same as omitting the field.
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "previous_response_id": null
        }));
        assert_eq!(v["messages"], json!([{"role": "user", "content": "hi"}]));
    }

    #[test]
    fn an_array_tool_output_becomes_a_tool_message() {
        let v = wire(json!({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": [{"type": "input_text", "text": "a"},
                            {"type": "input_text", "text": "b"}]}
            ]
        }));
        assert_eq!(
            v["messages"][1],
            json!({"role": "tool", "tool_call_id": "c1", "content": "a\nb"})
        );
    }

    #[test]
    fn a_non_text_tool_output_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": [{"type": "function_call_output", "call_id": "c1",
                       "output": [{"type": "input_image", "image_url": "x"}]}]
        }));
        assert!(assert_not_convertible(err).contains("non-text"));
    }

    #[test]
    fn string_input_becomes_one_user_message() {
        let v = wire(json!({"model": "m", "input": "hello"}));
        assert_eq!(
            v["messages"],
            json!([{"role": "user", "content": "hello"}])
        );
        assert_eq!(v["stream"], false);
        assert!(v.get("stream_options").is_none());
    }

    #[test]
    fn instructions_precede_input_items() {
        let v = wire(json!({
            "model": "m",
            "instructions": "be terse",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}]
            }]
        }));
        assert_eq!(v["messages"][0], json!({"role": "system", "content": "be terse"}));
        // A lone text part collapses to a bare string.
        assert_eq!(v["messages"][1], json!({"role": "user", "content": "hi"}));
    }

    #[test]
    fn empty_instructions_are_omitted() {
        let v = wire(json!({"model": "m", "instructions": "", "input": "hi"}));
        assert_eq!(v["messages"].as_array().unwrap().len(), 1);
        assert_eq!(v["messages"][0]["role"], "user");
    }

    #[test]
    fn developer_role_maps_to_system() {
        let v = wire(json!({
            "model": "m",
            "input": [
                {"type": "message", "role": "developer", "content": "rules"},
                {"type": "message", "role": "user", "content": "hi"}
            ]
        }));
        assert_eq!(v["messages"][0], json!({"role": "system", "content": "rules"}));
    }

    #[test]
    fn user_text_and_image_parts_stay_an_array() {
        let v = wire(json!({
            "model": "m",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "what is this"},
                    {"type": "input_image", "image_url": "https://x/y.png", "detail": "low"}
                ]
            }]
        }));
        assert_eq!(
            v["messages"][0],
            json!({"role": "user", "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "https://x/y.png", "detail": "low"}}
            ]})
        );
    }

    #[test]
    fn image_in_text_only_role_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": [{
                "type": "message",
                "role": "system",
                "content": [{"type": "input_image", "image_url": "https://x/y.png"}]
            }]
        }));
        assert!(assert_not_convertible(err).contains("image part"));
    }

    #[test]
    fn assistant_output_text_replay_maps_to_assistant_message() {
        let v = wire(json!({
            "model": "m",
            "input": [
                {"type": "message", "role": "user", "content": "q"},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "a"}
                ]},
                {"type": "message", "role": "user", "content": "next"}
            ]
        }));
        assert_eq!(v["messages"][1], json!({"role": "assistant", "content": "a"}));
        assert_eq!(v["messages"][2], json!({"role": "user", "content": "next"}));
    }

    #[test]
    fn function_call_groups_into_preceding_assistant_message() {
        let v = wire(json!({
            "model": "m",
            "input": [
                {"type": "message", "role": "assistant", "content": "let me check"},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":1}"},
                {"type": "function_call", "call_id": "call_2", "name": "lookup", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "42"}
            ]
        }));
        let msgs = v["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2, "text + calls merge into one assistant turn: {v}");
        assert_eq!(msgs[0]["role"], "assistant");
        assert_eq!(msgs[0]["content"], "let me check");
        assert_eq!(msgs[0]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[0]["tool_calls"][0]["function"]["name"], "lookup");
        assert_eq!(msgs[0]["tool_calls"][1]["id"], "call_2");
        assert_eq!(msgs[1], json!({"role": "tool", "tool_call_id": "call_1", "content": "42"}));
    }

    #[test]
    fn leading_function_call_opens_a_tool_only_assistant_turn() {
        let v = wire(json!({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"}
            ]
        }));
        assert_eq!(v["messages"][0]["role"], "assistant");
        assert!(v["messages"][0].get("content").is_none());
        assert_eq!(v["messages"][0]["tool_calls"][0]["id"], "call_1");
    }

    #[test]
    fn reasoning_item_is_dropped_without_error() {
        let v = wire(json!({
            "model": "m",
            "input": [
                {"type": "reasoning", "id": "rs_1", "summary": [], "content": []},
                {"type": "message", "role": "user", "content": "hi"}
            ]
        }));
        assert_eq!(v["messages"].as_array().unwrap().len(), 1);
        assert_eq!(v["messages"][0]["role"], "user");
    }

    #[test]
    fn item_reference_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": [{"type": "item_reference", "id": "msg_1"}]
        }));
        assert!(assert_not_convertible(err).contains("msg_1"));
    }

    #[test]
    fn unknown_input_item_names_its_type() {
        let err = convert_err(json!({
            "model": "m",
            "input": [{"type": "web_search_call", "id": "ws_1", "status": "completed"}]
        }));
        assert!(assert_not_convertible(err).contains("web_search_call"));
    }

    #[test]
    fn unknown_part_names_its_type() {
        let err = convert_err(json!({
            "model": "m",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_file", "file_id": "file_1"}]
            }]
        }));
        assert!(assert_not_convertible(err).contains("input_file"));
    }

    #[test]
    fn unknown_role_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": [{"type": "message", "role": "critic", "content": "hm"}]
        }));
        assert!(assert_not_convertible(err).contains("critic"));
    }

    #[test]
    fn function_tools_are_nested_and_defaulted() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "tools": [
                {"type": "function", "name": "a", "parameters": {"type": "object"}},
                {"type": "function", "name": "b", "strict": true}
            ]
        }));
        assert_eq!(v["tools"][0], json!({
            "type": "function",
            "function": {"name": "a", "description": "", "parameters": {"type": "object"}}
        }));
        assert_eq!(
            v["tools"][1]["function"]["parameters"],
            json!({"type": "object", "properties": {}})
        );
        assert_eq!(v["tools"][1]["function"]["strict"], true);
        // `strict` is absent when the tool did not set it.
        assert!(v["tools"][0]["function"].get("strict").is_none());
    }

    #[test]
    fn web_search_tool_becomes_hosted_options() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "web_search", "search_context_size": "high"}]
        }));
        assert!(v.get("tools").is_none(), "hosted tool must not become a function");
        assert_eq!(v["web_search_options"], json!({"search_context_size": "high"}));
        assert!(v.get("tool_choice").is_none());
    }

    #[test]
    fn unknown_hosted_tool_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "file_search", "vector_store_ids": ["vs_1"]}]
        }));
        assert!(assert_not_convertible(err).contains("hosted tool"));
    }

    #[test]
    fn tool_choice_strings_pass_through() {
        let v = wire(json!({"model": "m", "input": "hi", "tools": [{"type": "function", "name": "a"}], "tool_choice": "required"}));
        assert_eq!(v["tool_choice"], "required");
    }

    #[test]
    fn tool_choice_function_is_nested() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "a"}],
            "tool_choice": {"type": "function", "name": "a"}
        }));
        assert_eq!(
            v["tool_choice"],
            json!({"type": "function", "function": {"name": "a"}})
        );
    }

    #[test]
    fn tool_choice_without_a_name_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "a"}],
            "tool_choice": {"type": "function"}
        }));
        assert!(assert_not_convertible(err).contains("without a name"));
    }

    #[test]
    fn hosted_tool_choice_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "a"}],
            "tool_choice": {"type": "web_search"}
        }));
        assert!(assert_not_convertible(err).contains("web_search"));
    }

    #[test]
    fn reasoning_effort_maps_and_summary_is_dropped() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "reasoning": {"effort": "high", "summary": "auto"}
        }));
        assert_eq!(v["reasoning_effort"], "high");
        assert!(v.get("reasoning").is_none());
    }

    #[test]
    fn text_verbosity_maps_to_verbosity() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "text": {"verbosity": "low"}
        }));
        assert_eq!(v["verbosity"], "low");
        assert!(v.get("text").is_none());
        assert!(v.get("response_format").is_none());
    }

    #[test]
    fn text_format_json_schema_is_rewrapped_and_strictified() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "text": {"format": {
                "type": "json_schema",
                "name": "answer",
                "schema": {"type": "object", "properties": {"a": {"type": "string"}}}
            }}
        }));
        let rf = &v["response_format"];
        assert_eq!(rf["type"], "json_schema");
        assert_eq!(rf["json_schema"]["name"], "answer");
        assert_eq!(rf["json_schema"]["strict"], true);
        assert_eq!(
            rf["json_schema"]["schema"]["additionalProperties"],
            false
        );
        assert_eq!(rf["json_schema"]["schema"]["required"], json!(["a"]));
    }

    #[test]
    fn text_format_text_produces_no_response_format() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "text"}}
        }));
        assert!(v.get("response_format").is_none());
    }

    #[test]
    fn text_format_json_object_passes_through() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "text": {"format": {"type": "json_object"}}
        }));
        assert_eq!(v["response_format"], json!({"type": "json_object"}));
    }

    #[test]
    fn store_rides_the_extra_body() {
        let v = wire(json!({"model": "m", "input": "hi", "store": true}));
        assert_eq!(v["store"], true);
    }

    #[test]
    fn store_absent_from_wire_when_not_set() {
        let v = wire(json!({"model": "m", "input": "hi"}));
        assert!(v.get("store").is_none());
    }

    #[test]
    fn previous_response_id_is_not_convertible() {
        let err = convert_err(json!({
            "model": "m",
            "input": "hi",
            "previous_response_id": "resp_1"
        }));
        assert!(assert_not_convertible(err).contains("previous_response_id"));
    }

    #[test]
    fn unrepresentable_extra_fields_are_dropped() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "background": true,
            "include": ["reasoning.encrypted_content"],
            "truncation": "auto"
        }));
        assert!(v.get("background").is_none());
        assert!(v.get("include").is_none());
        assert!(v.get("truncation").is_none());
    }

    #[test]
    fn metadata_and_safety_identifier_map_to_typed_fields() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "metadata": {"k": "v"},
            "safety_identifier": "sess_1"
        }));
        assert_eq!(v["metadata"], json!({"k": "v"}));
        assert_eq!(v["safety_identifier"], "sess_1");
    }

    #[test]
    fn sampling_fields_and_service_tier_pass_through() {
        let v = wire(json!({
            "model": "m",
            "input": "hi",
            "temperature": 0.3,
            "top_p": 0.9,
            "parallel_tool_calls": false,
            "user": "u1",
            "service_tier": "priority",
            "prompt_cache_key": "pk",
            "prompt_cache_retention": "in_memory"
        }));
        // f32 serialization makes exact JSON equality flaky; compare
        // with a tolerance instead.
        assert!((v["temperature"].as_f64().unwrap() - 0.3).abs() < 1e-5);
        assert!((v["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(v["parallel_tool_calls"], false);
        assert_eq!(v["user"], "u1");
        assert_eq!(v["service_tier"], "priority");
        assert_eq!(v["prompt_cache_key"], "pk");
        // gpt-5 family only escalates; plain models keep the tier verbatim.
        assert_eq!(v["prompt_cache_retention"], "in_memory");
    }

    #[test]
    fn gpt5_uses_max_completion_tokens_and_24h_retention() {
        let v = wire(json!({
            "model": "gpt-5.2",
            "input": "hi",
            "max_output_tokens": 512,
            "prompt_cache_retention": "in_memory"
        }));
        assert!(v.get("max_tokens").is_none());
        assert_eq!(v["max_completion_tokens"], 512);
        assert_eq!(v["prompt_cache_retention"], "24h");
    }

    #[test]
    fn non_gpt5_uses_max_tokens() {
        let v = wire(json!({
            "model": "deepseek-v3",
            "input": "hi",
            "max_output_tokens": 512
        }));
        assert_eq!(v["max_tokens"], 512);
        assert!(v.get("max_completion_tokens").is_none());
    }

    #[test]
    fn model_rewrite_applies_and_drives_gpt5_switch() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5",
            "input": "hi",
            "max_output_tokens": 100
        }))
        .unwrap();
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-sonnet-4-5".to_string(), "gpt-5-mini".to_string());
        let chat = responses_to_chat_request(&req, &rewrite).unwrap();
        assert_eq!(chat.model, "gpt-5-mini");
        assert_eq!(chat.max_completion_tokens, Some(100));
    }

    #[test]
    fn streaming_forces_usage_in_stream_options() {
        let v = wire(json!({"model": "m", "input": "hi", "stream": true}));
        assert_eq!(v["stream"], true);
        assert_eq!(v["stream_options"], json!({"include_usage": true}));
    }
}