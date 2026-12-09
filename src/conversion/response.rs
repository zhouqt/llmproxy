//! OpenAI Chat Completions → Anthropic Messages response conversion.
//!
//! Reference: copilot-api-py/src/routes/messages/non_stream_translation.py:293-378

use std::collections::HashMap;

use serde_json::{json, Value};

use crate::anthropic::{MessagesResponse, ResponseBlock};
use crate::conversion::util::build_usage;
use crate::error::{ProxyError, Result};
use crate::openai::ChatResponse;

/// Convert a non-streaming OpenAI ChatResponse into an Anthropic MessagesResponse.
///
/// `model` is the original model name from the client (since the provider may
/// have rewritten it). `message_id` is the Anthropic-style id to assign.
pub fn openai_to_anthropic_response(
    resp: &ChatResponse,
    model: &str,
    message_id: &str,
) -> Result<MessagesResponse> {
    let choice = resp
        .choices
        .first()
        .ok_or_else(|| ProxyError::BadRequest("upstream returned no choices".into()))?;

    let mut content: Vec<ResponseBlock> = Vec::new();

    if let Some(reasoning) = &choice.message.reasoning_content {
        if !reasoning.is_empty() {
            content.push(ResponseBlock::Thinking {
                thinking: reasoning.clone(),
                signature: None,
            });
        }
    }

    if let Some(text) = &choice.message.content {
        if !text.is_empty() {
            content.push(ResponseBlock::Text {
                text: text.clone(),
                citations: None,
            });
        }
    }

    // PR-7 (refusal inbound, Chat non-stream): surface `AssistantMessage
    // .refusal` (OpenAI spec field, modeled in PR-6a) as an Anthropic
    // Text block. The Anthropic wire has no refusal-specific block;
    // clients read it as text and the stop_reason (set by the
    // `content_filter` arm above) tells Claude Code to treat it as a
    // refusal rather than user content. Parity with PR-5 (Responses
    // refusal inbound).
    if let Some(refusal) = &choice.message.refusal {
        if !refusal.is_empty() {
            content.push(ResponseBlock::Text {
                text: refusal.clone(),
                citations: None,
            });
        }
    }

    let has_tool_calls = choice
        .message
        .tool_calls
        .as_ref()
        .is_some_and(|calls| !calls.is_empty());
    if let Some(tool_calls) = &choice.message.tool_calls {
        for tc in tool_calls {
            let input: Value =
                serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
            content.push(ResponseBlock::ToolUse {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                input,
                caller: None,
            });
        }
    }

    let usage = resp
        .usage
        .as_ref()
        .map(|u| {
            // PR-11: build_usage consolidates the cached_tokens +
            // reasoning_tokens (OpenAI read key) → Anthropic write
            // keys (cache_read_input_tokens / output_tokens_details
            // .thinking_tokens) construction that used to be inline
            // here.
            let cached = u
                .prompt_tokens_details
                .as_ref()
                .and_then(|d| d.cached_tokens)
                .unwrap_or(0);
            let reasoning = u
                .completion_tokens_details
                .as_ref()
                .and_then(|d| d.reasoning_tokens)
                .unwrap_or(0);
            build_usage(
                u.prompt_tokens,
                u.completion_tokens,
                cached,
                reasoning,
                u.service_tier.clone(),
            )
        })
        .unwrap_or_default();

    // R6: when reasoning models (DeepSeek-R1, claude-sonnet-4-5 with
    // thinking enabled) burn most or all of `max_tokens` on internal
    // reasoning, the client gets back a response with stop_reason =
    // max_tokens and zero visible text — which looks like an empty
    // response from the client's point of view. Warn at the proxy
    // layer so operators see this happening (and can tell the client
    // to send a larger max_tokens), without changing the wire
    // response (Anthropic's Usage schema has no reasoning_tokens
    // field; folding thinking into visible text would change the
    // semantics the client signed up for).
    if let Some(u) = resp.usage.as_ref() {
        if let Some(reasoning) = u
            .completion_tokens_details
            .as_ref()
            .and_then(|d| d.reasoning_tokens)
        {
            if u.completion_tokens > 0 && reasoning >= u.completion_tokens {
                tracing::warn!(
                    model = model,
                    completion_tokens = u.completion_tokens,
                    reasoning_tokens = reasoning,
                    "response consumed by reasoning; client will see no visible text — request a larger max_tokens"
                );
            }
        }
    }

    Ok(MessagesResponse {
        id: message_id.to_string(),
        kind: "message".to_string(),
        role: "assistant".to_string(),
        content,
        model: model.to_string(),
        // Tool calls win over a *completed* turn's reason: a backend
        // that answers with tool_calls and `finish_reason: "stop"` (or
        // omits it) would otherwise hand the client a `tool_use` block
        // with stop_reason `end_turn`, which Claude Code ignores. A
        // truncated (`length` → max_tokens) or filtered
        // (`content_filter` → refusal) turn keeps its reason: the tool
        // call is incomplete, and forcing `tool_use` would execute it
        // with whatever arguments happened to arrive (often `{}`). This
        // mirrors the Responses translator's T1 priority.
        stop_reason: {
            let reported = choice
                .finish_reason
                .as_deref()
                .map(map_stop_reason)
                .transpose()?
                .flatten();
            let keep_reported =
                matches!(reported.as_deref(), Some("max_tokens") | Some("refusal"));
            if has_tool_calls && !keep_reported {
                Some("tool_use".to_string())
            } else {
                reported
            }
        },
        stop_sequence: None,
        stop_details: None,
        container: None,
        usage,
        extra: HashMap::new(),
    })
}

/// Map OpenAI finish_reason → Anthropic stop_reason.
/// Returns Ok(None) if unknown (we still produce a valid response).
pub fn map_stop_reason(reason: &str) -> Result<Option<String>> {
    let mapped = match reason {
        "stop" => "end_turn",
        "length" => "max_tokens",
        "tool_calls" | "function_call" => "tool_use",
        // PR-7: content_filter → refusal (was "end_turn"). Anthropic has
        // `stop_reason:"refusal"` (litellm commit 8b4a74a69c / PR
        // #23899 confirms `refusal ≡ content_filter`). Anthropic's own
        // API emits refusal when content filtering fires, so compliant
        // clients (Claude Code) already handle this stop reason.
        // Mapping to `end_turn` would silently hide the refusal from
        // the client (litellm's prior bug).
        "content_filter" => "refusal",
        other => {
            tracing::debug!("unknown finish_reason: {other}");
            return Ok(None);
        }
    };
    Ok(Some(mapped.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_resp() -> ChatResponse {
        serde_json::from_value(serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 123,
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "tool_calls": [{
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{\"x\":1}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        }))
        .unwrap()
    }

    #[test]
    fn converts_basic_response() {
        let resp = fixture_resp();
        let out = openai_to_anthropic_response(&resp, "claude-sonnet-4-5", "msg_1").unwrap();
        assert_eq!(out.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(out.usage.output_tokens, 3);
        assert_eq!(out.content.len(), 2);
        assert!(matches!(out.content[1], ResponseBlock::ToolUse { .. }));
    }

    #[test]
    fn tool_calls_force_tool_use_over_the_reported_finish_reason() {
        // Some backends answer with tool_calls plus finish_reason
        // "stop" (or no finish_reason at all). Claude Code ignores a
        // tool_use block whose turn ends with end_turn, so the presence
        // of tool calls must win.
        let mut resp = fixture_resp();
        resp.choices[0].finish_reason = Some("stop".into());
        let out = openai_to_anthropic_response(&resp, "m", "msg_1").unwrap();
        assert_eq!(out.stop_reason.as_deref(), Some("tool_use"));

        resp.choices[0].finish_reason = None;
        let out = openai_to_anthropic_response(&resp, "m", "msg_1").unwrap();
        assert_eq!(out.stop_reason.as_deref(), Some("tool_use"));

        // Without tool calls the reported reason is preserved.
        resp.choices[0].message.tool_calls = None;
        resp.choices[0].finish_reason = Some("stop".into());
        let out = openai_to_anthropic_response(&resp, "m", "msg_1").unwrap();
        assert_eq!(out.stop_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn truncated_or_filtered_turns_keep_their_reason_over_tool_calls() {
        // A `length` finish means the tool call is partial: Claude Code
        // must not execute it, so `max_tokens` wins over tool_use.
        let mut resp = fixture_resp();
        resp.choices[0].finish_reason = Some("length".into());
        let out = openai_to_anthropic_response(&resp, "m", "msg_1").unwrap();
        assert_eq!(out.stop_reason.as_deref(), Some("max_tokens"));

        resp.choices[0].finish_reason = Some("content_filter".into());
        let out = openai_to_anthropic_response(&resp, "m", "msg_1").unwrap();
        assert_eq!(out.stop_reason.as_deref(), Some("refusal"));
    }

    #[test]
    fn maps_stop_reasons() {
        assert_eq!(map_stop_reason("stop").unwrap(), Some("end_turn".into()));
        assert_eq!(
            map_stop_reason("length").unwrap(),
            Some("max_tokens".into())
        );
        assert_eq!(
            map_stop_reason("tool_calls").unwrap(),
            Some("tool_use".into())
        );
        // PR-7: content_filter → refusal (was "end_turn"). See the
        // `map_stop_reason` doc comment and litellm PR #23899.
        assert_eq!(
            map_stop_reason("content_filter").unwrap(),
            Some("refusal".into())
        );
    }

    #[test]
    fn missing_choices_errors() {
        let empty: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0,
            "model": "m", "choices": []
        }))
        .unwrap();
        assert!(openai_to_anthropic_response(&empty, "m", "x").is_err());
    }

    #[test]
    fn maps_unknown_finish_reason_to_none() {
        // PR-7 regression: `content_filter` is a *known* finish reason
        // (mapped to refusal), not unknown — the unknown arm is reserved
        // for spec values the converter has never seen. Asserting on a
        // truly-unknown value here keeps the unknown→None behavior
        // separately covered.
        assert_eq!(map_stop_reason("totally_unknown_reason").unwrap(), None);
    }

    /// PR-7 response side: upstream OpenAI `service_tier` (e.g. `scale`)
    /// echoes back as Anthropic `Usage.service_tier` — passthrough
    /// string, no enum validation (plan v0.12 P1-B).
    #[test]
    fn usage_service_tier_passes_through() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "chatcmpl-st",
            "object": "chat.completion",
            "created": 1,
            "model": "upstream",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
                "service_tier": "scale"
            }
        }))
        .unwrap();
        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        assert_eq!(out.usage.service_tier.as_deref(), Some("scale"));
    }

    #[test]
    fn promotes_reasoning_to_thinking_block_before_text() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "final",
                    "reasoning_content": "because"
                },
                "finish_reason": "stop"
            }],
            "usage": null
        }))
        .unwrap();

        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        assert_eq!(out.content.len(), 2);
        assert!(
            matches!(out.content[0], ResponseBlock::Thinking { ref thinking, .. } if thinking == "because")
        );
        assert!(matches!(out.content[1], ResponseBlock::Text { ref text, .. } if text == "final"));
        assert_eq!(out.usage.input_tokens, 0);
        assert_eq!(out.usage.output_tokens, 0);
        assert!(out.usage.cache_read_input_tokens.is_none());
    }

    #[test]
    fn invalid_tool_arguments_default_to_empty_object() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{not json"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": null
        }))
        .unwrap();

        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        assert!(matches!(
            &out.content[0],
            ResponseBlock::ToolUse { name, input, .. } if name == "f" && input == &Value::Object(Default::default())
        ));
    }

    #[test]
    fn propagates_cache_read_tokens_when_present() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 4}
            }
        }))
        .unwrap();

        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        assert_eq!(out.usage.cache_read_input_tokens, Some(4));
        assert_eq!(out.usage.cache_creation_input_tokens, None);
    }

    /// Bug repro for Chat Completions non-streaming path — mirrors
    /// `responses.rs::input_tokens_excludes_cached_subset`. OpenAI
    /// ChatCompletions `prompt_tokens` includes the cached subset
    /// (`prompt_tokens_details.cached_tokens` has range
    /// `[0, prompt_tokens]`), so the translator must subtract the
    /// cached portion when populating Anthropic's `Usage.input_tokens`,
    /// which is non-cached-only by spec.
    #[test]
    fn input_tokens_excludes_cached_in_chat_completions() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "prompt_tokens_details": {"cached_tokens": 60}
            }
        }))
        .unwrap();

        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        // Anthropic.input_tokens must be the non-cached portion: 100 - 60 = 40.
        assert_eq!(
            out.usage.input_tokens, 40,
            "input_tokens must be non-cached only (prompt - cached); got {}, expected 40",
            out.usage.input_tokens
        );
        assert_eq!(out.usage.cache_read_input_tokens, Some(60));
        assert_eq!(out.usage.output_tokens, 10);
    }

    #[test]
    fn omits_cache_read_tokens_when_zero() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 0}
            }
        }))
        .unwrap();

        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        assert!(out.usage.cache_read_input_tokens.is_none());
    }

    #[test]
    fn uses_message_id_and_model_passthrough() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": null
            }]
        }))
        .unwrap();

        let out = openai_to_anthropic_response(&resp, "upstream", "msg_42").unwrap();
        assert_eq!(out.id, "msg_42");
        assert_eq!(out.model, "upstream");
        assert_eq!(out.kind, "message");
        assert_eq!(out.role, "assistant");
        assert!(out.stop_reason.is_none());
    }

    #[test]
    fn parses_reasoning_tokens_in_completion_details() {
        // DeepSeek-R1 / claude-sonnet-4-5 with thinking enabled return
        // completion_tokens_details.reasoning_tokens. The proxy must
        // accept the field (not fail the parse) even when the
        // reasoning_tokens count is high — we use it only for the
        // R6 warning path. See fix-R6 in docs/TEST_ISSUES.md.
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 18}
            }
        }))
        .unwrap();

        let reasoning = resp
            .usage
            .as_ref()
            .unwrap()
            .completion_tokens_details
            .as_ref()
            .and_then(|d| d.reasoning_tokens);
        assert_eq!(reasoning, Some(18));
        // Conversion still succeeds and total output_tokens stays 20
        // (we don't break out reasoning in the Anthropic Usage today).
        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        assert_eq!(out.usage.output_tokens, 20);
    }

    #[test]
    fn parses_without_completion_tokens_details() {
        // Upstreams that don't include completion_tokens_details
        // (OpenAI's standard /v1/chat/completions) must still parse
        // cleanly. The new field is Option-typed so its absence is a
        // no-op.
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }))
        .unwrap();

        assert!(resp
            .usage
            .as_ref()
            .unwrap()
            .completion_tokens_details
            .is_none());
    }

    #[test]
    fn reasoning_dominates_output_does_not_break_conversion() {
        // R6: when reasoning_tokens equals completion_tokens, the
        // model burned every output token on internal thinking and
        // the client sees no visible text. The conversion must
        // succeed (so the Thinking block reaches the client) and the
        // warn-log fires. We don't capture tracing output here — we
        // only assert the conversion succeeds with the expected
        // content blocks and usage; the warning side-effect is
        // covered by the warn-emit code path itself being exercised.
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "thinking... thinking... thinking..."
                },
                "finish_reason": "length"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 20}
            }
        }))
        .unwrap();

        let out = openai_to_anthropic_response(&resp, "model", "msg_1").unwrap();
        // The conversion succeeds — Thinking block is preserved for
        // any client that knows how to read it.
        assert_eq!(out.content.len(), 1);
        assert!(matches!(&out.content[0], ResponseBlock::Thinking { .. }));
        // stop_reason maps "length" → "max_tokens" so the client
        // sees why the response ended without visible text.
        assert_eq!(out.stop_reason.as_deref(), Some("max_tokens"));
        // usage still reports the full 20 (we don't surface reasoning
        // separately — Anthropic's schema has no field for it).
        assert_eq!(out.usage.output_tokens, 20);
    }

    // ── PR-6b · output_tokens_details.thinking_tokens (Chat non-stream) ──

    /// PR-6b: when the upstream returns `completion_tokens_details.
    /// reasoning_tokens` (OpenAI read key), the Anthropic write key is
    /// `output_tokens_details.thinking_tokens` (different key on the
    /// other side — never leak `reasoning_tokens` into the Anthropic
    /// write payload). When reasoning is present, the field is
    /// emitted; when absent (None) or zero, the field is absent too
    /// (Some(0) would change the wire shape from absent to present-
    /// zero, which Anthropic's Usage schema treats as "not provided").
    #[test]
    fn chat_non_stream_propagates_reasoning_tokens_as_thinking_tokens() {
        // (a) reasoning_tokens present → field present, key is thinking_tokens.
        let with_reasoning = serde_json::from_value::<ChatResponse>(serde_json::json!({
            "id": "chatcmpl-t1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"}
            }],
            "usage": {
                "prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60,
                "completion_tokens_details": {"reasoning_tokens": 12}
            }
        }))
        .unwrap();
        let out = openai_to_anthropic_response(&with_reasoning, "gpt-4o", "msg_t").unwrap();
        let details = out
            .usage
            .output_tokens_details
            .expect("reasoning_tokens>0 must surface output_tokens_details");
        assert_eq!(details["thinking_tokens"], 12);
        // The OpenAI-side key must NOT leak into the Anthropic write payload.
        assert!(
            details.get("reasoning_tokens").is_none(),
            "OpenAI read key `reasoning_tokens` must not appear in Anthropic write payload; got {details}"
        );

        // (b) reasoning_tokens absent (None) → field absent entirely.
        let no_details = serde_json::from_value::<ChatResponse>(serde_json::json!({
            "id": "chatcmpl-t2",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"}
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60}
        }))
        .unwrap();
        let out = openai_to_anthropic_response(&no_details, "gpt-4o", "msg_t").unwrap();
        assert!(
            out.usage.output_tokens_details.is_none(),
            "no reasoning_tokens → output_tokens_details must be absent"
        );

        // (c) reasoning_tokens == 0 → field absent (Some(0) would change shape).
        let zero = serde_json::from_value::<ChatResponse>(serde_json::json!({
            "id": "chatcmpl-t3",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"}
            }],
            "usage": {
                "prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60,
                "completion_tokens_details": {"reasoning_tokens": 0}
            }
        }))
        .unwrap();
        let out = openai_to_anthropic_response(&zero, "gpt-4o", "msg_t").unwrap();
        assert!(
            out.usage.output_tokens_details.is_none(),
            "reasoning_tokens==0 → output_tokens_details must be absent"
        );
    }

    // ── PR-7 · content_filter → refusal + Chat refusal inbound ─────────

    /// PR-7: `finish_reason: "content_filter"` from an OpenAI Chat
    /// completion must map to Anthropic `stop_reason: "refusal"` (was
    /// `end_turn` before PR-7). The Anthropic API itself emits
    /// `refusal` when content filtering fires; Claude Code already
    /// handles it. Mapping to `end_turn` would silently hide the
    /// refusal — litellm PR #23899 documents the same fix.
    #[test]
    fn content_filter_finish_reason_maps_to_refusal_stop_reason() {
        let raw = serde_json::json!({
            "id": "chatcmpl-cf",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "finish_reason": "content_filter",
                "message": {"role": "assistant", "content": ""}
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}
        });
        let resp: ChatResponse = serde_json::from_value(raw).unwrap();
        let out = openai_to_anthropic_response(&resp, "gpt-4o", "msg_cf").unwrap();
        assert_eq!(
            out.stop_reason.as_deref(),
            Some("refusal"),
            "content_filter must map to refusal, got {:?}",
            out.stop_reason
        );
    }

    /// PR-7 (refusal inbound, Chat non-stream): `AssistantMessage.refusal`
    /// (OpenAI spec field, modeled in PR-6a) must surface as an
    /// Anthropic Text block. Empty refusal is filtered out (parity with
    /// `content`).
    #[test]
    fn chat_non_stream_refusal_content_part_maps_to_text_block() {
        let raw = serde_json::json!({
            "id": "chatcmpl-rf",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "finish_reason": "content_filter",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "refusal": "blocked by policy"
                }
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        });
        let resp: ChatResponse = serde_json::from_value(raw).unwrap();
        let out = openai_to_anthropic_response(&resp, "gpt-4o", "msg_rf").unwrap();
        assert_eq!(out.content.len(), 1);
        assert!(
            matches!(&out.content[0], ResponseBlock::Text { text, .. } if text == "blocked by policy")
        );
        // And stop_reason is refusal because finish_reason=content_filter.
        assert_eq!(out.stop_reason.as_deref(), Some("refusal"));
    }

    /// PR-7: empty refusal strings are filtered out (parity with how
    /// `content: ""` is filtered) — Anthropic clients don't expect
    /// empty Text blocks.
    #[test]
    fn chat_non_stream_empty_refusal_is_dropped() {
        let raw = serde_json::json!({
            "id": "chatcmpl-rf2",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": null, "refusal": ""}
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}
        });
        let resp: ChatResponse = serde_json::from_value(raw).unwrap();
        let out = openai_to_anthropic_response(&resp, "gpt-4o", "msg_rf").unwrap();
        assert!(out.content.is_empty());
    }
}
