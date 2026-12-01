//! OpenAI Chat Completions → OpenAI Responses response conversion.
//!
//! Used by the client-facing `/v1/responses` endpoint when the serving
//! provider is `openai_compat`: the upstream answers in Chat Completions
//! shape and the client must receive a Responses-shaped body.
//!
//! Field decisions: `plans/feat-openai-responses-inbound.md` (non-stream
//! mapping table).

use serde_json::{json, Value};

use crate::error::{ProxyError, Result};
use crate::openai::{ChatResponse, ChatUsage};
use crate::responses::{
    IncompleteDetails, InputTokensDetails, OutputContentPart, OutputItem, OutputTokensDetails,
    ResponsesResponse, ResponsesUsage, SummaryTextContent,
};

/// Convert an upstream Chat Completions response into a Responses body.
///
/// `model` is the client-facing model name (the request's model, before
/// any `model_rewrite`) — the server echoes it back, mirroring the
/// non-streaming passthrough path.
///
/// Output items are synthesized in the order reasoning → message →
/// function calls. Every item carries a synthesized id and
/// `status: "completed"`: the Responses schema requires both.
pub fn chat_to_responses_response(resp: &ChatResponse, model: &str) -> Result<ResponsesResponse> {
    let choice = resp.choices.first().ok_or_else(|| ProxyError::Upstream {
        // A 200 with no choices is an upstream contract violation, not
        // a client mistake: make it a cooldownable 502 so the chain
        // falls back instead of aborting the request with a 400.
        status: 502,
        body: format!("upstream returned no choices (chat id: {})", resp.id),
    })?;
    let message = &choice.message;

    let (status, incomplete_details) = terminal_status(choice.finish_reason.as_deref());

    let mut output = Vec::new();

    // Chat has no summary channel; `reasoning_content` is the closest
    // thing to the model's reasoning and becomes a single summary part
    // (documented semantic approximation — the client sees the reasoning
    // text either way).
    if let Some(reasoning) = message.reasoning_content.as_deref().filter(|s| !s.is_empty()) {
        output.push(OutputItem::Reasoning {
            id: format!("rsn_{}", resp.id),
            summary: vec![SummaryTextContent::SummaryText {
                text: reasoning.to_string(),
            }],
            content: Vec::new(),
            status: Some("completed".to_string()),
        });
    }

    let mut parts = Vec::new();
    if let Some(text) = message.content.as_deref().filter(|s| !s.is_empty()) {
        parts.push(OutputContentPart::OutputText {
            text: text.to_string(),
            // The spec's `output_text.annotations` is always present on a
            // real response; an absent key is a shape difference strict
            // SDKs notice.
            annotations: Some(Vec::new()),
        });
    }
    if let Some(refusal) = message.refusal.as_deref().filter(|s| !s.is_empty()) {
        parts.push(OutputContentPart::Refusal {
            refusal: refusal.to_string(),
        });
    }
    if !parts.is_empty() {
        output.push(OutputItem::Message {
            id: format!("msg_{}", resp.id),
            role: "assistant".to_string(),
            status: "completed".to_string(),
            content: parts,
        });
    }

    for (index, call) in message.tool_calls.iter().flatten().enumerate() {
        output.push(OutputItem::FunctionCall {
            id: format!("fc_{}_{index}", resp.id),
            // `call_id` is the id the client must echo back on the
            // matching `function_call_output` item — it is a different
            // field from the item id and must be preserved verbatim.
            call_id: call.id.clone(),
            name: call.function.name.clone(),
            arguments: call.function.arguments.clone(),
            status: "completed".to_string(),
        });
    }

    let extra = required_null_defaults(incomplete_details.as_ref());
    Ok(ResponsesResponse {
        id: format!("resp_{}", resp.id),
        object: "response".to_string(),
        created_at: resp.created,
        model: model.to_string(),
        status,
        output,
        incomplete_details,
        usage: resp.usage.as_ref().map(responses_usage),
        extra,
    })
}

/// The `Response` object fields the spec marks **required** whose values
/// a Chat conversion cannot know: they go out as spec-shaped defaults
/// rather than being omitted.
///
/// Why `extra` and not typed fields: `ResponsesResponse` is shared with
/// the Messages→Responses translator, whose outbound body must keep its
/// existing shape (absence is correctness there). Only the converted
/// Responses bodies need the full object, and strict SDK models decode
/// `Response` with those keys present.
pub(crate) fn required_null_defaults(
    incomplete_details: Option<&IncompleteDetails>,
) -> Value {
    let mut defaults = json!({
        "error": null,
        "instructions": null,
        "tools": [],
        "parallel_tool_calls": true,
        "metadata": {},
        "tool_choice": "auto",
        "temperature": 1.0,
        "top_p": 1.0,
        "access_programs": null,
    });
    // `incomplete_details` is required by the spec even when null, and
    // the typed field is omitted when `None` — so the default lives
    // here. When the response *is* incomplete the typed field and this
    // entry carry the same value.
    if let Some(obj) = defaults.as_object_mut() {
        obj.insert(
            "incomplete_details".to_string(),
            serde_json::to_value(incomplete_details).unwrap_or(Value::Null),
        );
    }
    defaults
}

/// `finish_reason` → Responses `status` (+ `incomplete_details`).
///
/// Only truncation and content filtering are incompletions; every other
/// reason (stop, tool_calls, absent) is a completed response.
pub(crate) fn terminal_status(
    finish_reason: Option<&str>,
) -> (String, Option<IncompleteDetails>) {
    match finish_reason {
        Some("length") => (
            "incomplete".to_string(),
            Some(IncompleteDetails {
                reason: Some("max_output_tokens".to_string()),
            }),
        ),
        Some("content_filter") => (
            "incomplete".to_string(),
            Some(IncompleteDetails {
                reason: Some("content_filter".to_string()),
            }),
        ),
        _ => ("completed".to_string(), None),
    }
}

pub(crate) fn responses_usage(usage: &ChatUsage) -> ResponsesUsage {
    ResponsesUsage {
        input_tokens: usage.prompt_tokens,
        output_tokens: usage.completion_tokens,
        total_tokens: usage.total_tokens,
        input_tokens_details: usage
            .prompt_tokens_details
            .as_ref()
            .map(|details| InputTokensDetails {
                cached_tokens: details.cached_tokens.unwrap_or(0),
            }),
        output_tokens_details: usage
            .completion_tokens_details
            .as_ref()
            .map(|details| OutputTokensDetails {
                reasoning_tokens: details.reasoning_tokens.unwrap_or(0),
            }),
        service_tier: usage.service_tier.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn chat_response(value: Value) -> ChatResponse {
        serde_json::from_value(value).expect("valid ChatResponse")
    }

    fn convert(value: Value) -> ResponsesResponse {
        chat_to_responses_response(&chat_response(value), "client-model").unwrap()
    }

    fn wire(value: Value) -> Value {
        serde_json::to_value(convert(value)).unwrap()
    }

    #[test]
    fn a_converted_body_carries_the_spec_required_fields() {
        let v = wire(base("stop"));
        for key in [
            "error",
            "incomplete_details",
            "instructions",
            "tools",
            "parallel_tool_calls",
            "metadata",
            "tool_choice",
            "temperature",
            "top_p",
            "access_programs",
        ] {
            assert!(v.get(key).is_some(), "missing required field {key}: {v}");
        }
    }

    fn base(finish_reason: &str) -> Value {
        json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1760000000,
            "model": "upstream-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2}
            }
        })
    }

    #[test]
    fn text_response_maps_to_one_message_item() {
        let v = wire(base("stop"));
        assert_eq!(v["id"], "resp_chatcmpl-1");
        assert_eq!(v["object"], "response");
        assert_eq!(v["created_at"], 1760000000);
        assert_eq!(v["model"], "client-model");
        assert_eq!(v["status"], "completed");
        // Required by the spec even when there is no incompletion: null,
        // not absent.
        assert_eq!(v["incomplete_details"], serde_json::Value::Null);
        assert_eq!(
            v["output"],
            json!([{
                "type": "message",
                "id": "msg_chatcmpl-1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}]
            }])
        );
    }

    #[test]
    fn usage_maps_with_details() {
        let v = wire(base("stop"));
        assert_eq!(
            v["usage"],
            json!({
                "input_tokens": 10,
                "output_tokens": 4,
                "total_tokens": 14,
                "input_tokens_details": {"cached_tokens": 3},
                "output_tokens_details": {"reasoning_tokens": 2}
            })
        );
    }

    #[test]
    fn missing_usage_stays_absent() {
        let mut raw = base("stop");
        raw["usage"] = Value::Null;
        let v = wire(raw);
        assert!(v.get("usage").is_none());
    }

    #[test]
    fn usage_without_detail_objects_omits_them() {
        let mut raw = base("stop");
        raw["usage"] = json!({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2});
        let v = wire(raw);
        assert_eq!(
            v["usage"],
            json!({"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
        );
    }

    #[test]
    fn tool_calls_become_function_call_items_with_call_id_preserved() {
        let raw = json!({
            "id": "chatcmpl-2",
            "created": 1,
            "model": "u",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_a", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}},
                        {"id": "call_b", "type": "function", "function": {"name": "g", "arguments": "{}"}}
                    ]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let v = wire(raw);
        assert_eq!(v["status"], "completed");
        let output = v["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[0]["type"], "function_call");
        assert_eq!(output[0]["id"], "fc_chatcmpl-2_0");
        assert_eq!(output[0]["call_id"], "call_a");
        assert_eq!(output[0]["name"], "f");
        assert_eq!(output[0]["arguments"], "{\"x\":1}");
        assert_eq!(output[0]["status"], "completed");
        assert_eq!(output[1]["id"], "fc_chatcmpl-2_1");
        assert_eq!(output[1]["call_id"], "call_b");
    }

    #[test]
    fn reasoning_precedes_the_message_item() {
        let mut raw = base("stop");
        raw["choices"][0]["message"]["reasoning_content"] = json!("step by step");
        let v = wire(raw);
        let output = v["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[0]["id"], "rsn_chatcmpl-1");
        assert_eq!(output[0]["status"], "completed");
        assert_eq!(
            output[0]["summary"],
            json!([{"type": "summary_text", "text": "step by step"}])
        );
        assert_eq!(output[1]["type"], "message");
    }

    #[test]
    fn refusal_becomes_a_refusal_part() {
        let raw = json!({
            "id": "chatcmpl-3",
            "created": 1,
            "model": "u",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": null, "refusal": "I can't help with that."},
                "finish_reason": "stop"
            }]
        });
        let v = wire(raw);
        assert_eq!(
            v["output"][0]["content"],
            json!([{"type": "refusal", "refusal": "I can't help with that."}])
        );
    }

    #[test]
    fn empty_message_without_calls_produces_no_output_items() {
        let raw = json!({
            "id": "chatcmpl-4",
            "created": 1,
            "model": "u",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]
        });
        let v = wire(raw);
        assert_eq!(v["output"], json!([]));
    }

    #[test]
    fn length_maps_to_incomplete_max_output_tokens() {
        let v = wire(base("length"));
        assert_eq!(v["status"], "incomplete");
        assert_eq!(v["incomplete_details"], json!({"reason": "max_output_tokens"}));
    }

    #[test]
    fn content_filter_maps_to_incomplete_content_filter() {
        let v = wire(base("content_filter"));
        assert_eq!(v["status"], "incomplete");
        assert_eq!(v["incomplete_details"], json!({"reason": "content_filter"}));
    }

    #[test]
    fn missing_finish_reason_is_completed() {
        let raw = json!({
            "id": "chatcmpl-5",
            "created": 1,
            "model": "u",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}}]
        });
        let v = wire(raw);
        assert_eq!(v["status"], "completed");
    }

    #[test]
    fn no_choices_is_an_upstream_failure_so_the_chain_can_fall_back() {
        let raw = chat_response(json!({
            "id": "chatcmpl-6",
            "created": 1,
            "model": "u",
            "choices": []
        }));
        let err = chat_to_responses_response(&raw, "m").unwrap_err();
        match err {
            ProxyError::Upstream { status, body } => {
                assert_eq!(status, 502);
                assert!(body.contains("chatcmpl-6"), "{body}");
            }
            other => panic!("expected Upstream, got {other:?}"),
        }
    }
}