//! SSE pipelines that translate one dialect into another without owning a
//! transport. The framing driver lives in [`crate::providers::sse`]; these
//! pipelines only decide what each `data:` payload becomes.

use std::collections::VecDeque;

use bytes::Bytes;
use serde_json::{json, Value};

use crate::anthropic::StreamEvent;
use crate::conversion::{
    encode_chat_chunk, encode_responses_event, make_message_id, AnthropicToChatTranslator,
    ResponsesFromChatTranslator,
};
use crate::conversion::responses_stream::{is_terminal_event, ResponsesStreamTranslator};
use crate::providers::sse::{AnthropicSsePipeline, SseStep};
use crate::responses::ResponsesStreamEvent;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Output {
    Chat,
    Responses,
}

/// Anthropic Messages SSE → Chat Completions SSE, or → Responses SSE by
/// composing with [`ResponsesFromChatTranslator`].
pub(crate) struct AnthropicToClientPipeline {
    chat: AnthropicToChatTranslator,
    responses: Option<ResponsesFromChatTranslator>,
    output: Output,
    done: bool,
}

impl AnthropicToClientPipeline {
    pub(crate) fn chat(model: impl Into<String>) -> Self {
        Self {
            chat: AnthropicToChatTranslator::with_model(model),
            responses: None,
            output: Output::Chat,
            done: false,
        }
    }

    pub(crate) fn responses(model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            chat: AnthropicToChatTranslator::with_model(model.clone()),
            responses: Some(ResponsesFromChatTranslator::new(model)),
            output: Output::Responses,
            done: false,
        }
    }

    fn push_chunk(&mut self, out: &mut VecDeque<Bytes>, chunk: &crate::openai::ChatChunk) {
        match self.output {
            Output::Chat => out.push_back(encode_chat_chunk(chunk)),
            Output::Responses => {
                if let Some(responses) = &mut self.responses {
                    for event in responses.push_chunk(chunk) {
                        out.push_back(encode_responses_event(&event));
                    }
                }
            }
        }
    }

    fn push_error(&mut self, out: &mut VecDeque<Bytes>, error: &Value) {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("upstream stream error");
        let code = error.get("type").and_then(Value::as_str);
        match self.output {
            Output::Chat => out.push_back(Bytes::from(format!(
                "data: {}\n\n",
                json!({"error": {"message": message, "type": code.unwrap_or("upstream_error")}})
            ))),
            Output::Responses => {
                if let Some(responses) = &mut self.responses {
                    for event in responses.push_error(message, code) {
                        out.push_back(encode_responses_event(&event));
                    }
                }
            }
        }
    }

    fn finish(&mut self, out: &mut VecDeque<Bytes>) {
        if self.done {
            return;
        }
        self.done = true;
        for chunk in self.chat.finalize() {
            self.push_chunk(out, &chunk);
        }
        match self.output {
            Output::Chat => out.push_back(Bytes::from_static(b"data: [DONE]\n\n")),
            Output::Responses => {
                if let Some(responses) = &mut self.responses {
                    for event in responses.finalize() {
                        out.push_back(encode_responses_event(&event));
                    }
                }
            }
        }
    }
}

impl AnthropicSsePipeline for AnthropicToClientPipeline {
    fn on_data(&mut self, payload: &str, out: &mut VecDeque<Bytes>) -> SseStep {
        if self.done {
            return SseStep::Stop;
        }
        if payload == "[DONE]" {
            self.finish(out);
            return SseStep::Stop;
        }
        let event: StreamEvent = match serde_json::from_str(payload) {
            Ok(event) => event,
            Err(e) => {
                self.push_error(
                    out,
                    &json!({"type": "upstream_error", "message": format!("malformed Anthropic SSE: {e}")}),
                );
                return SseStep::Stop;
            }
        };
        if let StreamEvent::Error { error } = &event {
            self.push_error(out, error);
            return SseStep::Stop;
        }
        for chunk in self.chat.push_event(&event) {
            self.push_chunk(out, &chunk);
        }
        if matches!(event, StreamEvent::MessageStop) {
            self.finish(out);
            return SseStep::Stop;
        }
        SseStep::Continue
    }

    fn on_eof(&mut self, out: &mut VecDeque<Bytes>) {
        self.finish(out);
    }
}

/// Responses SSE → Chat Completions SSE, through the existing
/// Responses→Anthropic translator.
pub(crate) struct ResponsesToChatPipeline {
    responses: ResponsesStreamTranslator,
    chat: AnthropicToChatTranslator,
    done: bool,
}

impl ResponsesToChatPipeline {
    pub(crate) fn new(model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            responses: ResponsesStreamTranslator::new(make_message_id(), model.clone()),
            chat: AnthropicToChatTranslator::with_model(model),
            done: false,
        }
    }

    fn feed_anthropic(&mut self, out: &mut VecDeque<Bytes>, events: Vec<StreamEvent>) -> SseStep {
        for event in events {
            if let StreamEvent::Error { error } = &event {
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream stream error");
                let code = error.get("type").and_then(Value::as_str);
                out.push_back(Bytes::from(format!(
                    "data: {}\n\n",
                    json!({"error": {"message": message, "type": code.unwrap_or("upstream_error")}})
                )));
                self.done = true;
                return SseStep::Stop;
            }
            for chunk in self.chat.push_event(&event) {
                out.push_back(encode_chat_chunk(&chunk));
            }
            if matches!(event, StreamEvent::MessageStop) {
                self.finish(out);
                return SseStep::Stop;
            }
        }
        SseStep::Continue
    }

    fn finish(&mut self, out: &mut VecDeque<Bytes>) {
        if self.done {
            return;
        }
        self.done = true;
        for chunk in self.chat.finalize() {
            out.push_back(encode_chat_chunk(&chunk));
        }
        out.push_back(Bytes::from_static(b"data: [DONE]\n\n"));
    }
}

impl AnthropicSsePipeline for ResponsesToChatPipeline {
    fn on_data(&mut self, payload: &str, out: &mut VecDeque<Bytes>) -> SseStep {
        if self.done {
            return SseStep::Stop;
        }
        if payload == "[DONE]" {
            self.finish(out);
            return SseStep::Stop;
        }
        let event: ResponsesStreamEvent = match serde_json::from_str(payload) {
            Ok(event) => event,
            Err(e) => {
                out.push_back(Bytes::from(format!(
                    "data: {}\n\n",
                    json!({"error": {"message": format!("malformed Responses SSE: {e}"), "type": "upstream_error"}})
                )));
                self.done = true;
                return SseStep::Stop;
            }
        };
        let events = self.responses.push_event(&event);
        let step = self.feed_anthropic(out, events);
        if matches!(step, SseStep::Stop) {
            return step;
        }
        if is_terminal_event(&event) {
            let events = self.responses.finalize();
            let _ = self.feed_anthropic(out, events);
            self.finish(out);
            return SseStep::Stop;
        }
        SseStep::Continue
    }

    fn on_eof(&mut self, out: &mut VecDeque<Bytes>) {
        if self.done {
            return;
        }
        let events = self.responses.finalize();
        let _ = self.feed_anthropic(out, events);
        self.finish(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joined(out: &VecDeque<Bytes>) -> String {
        out.iter()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .collect()
    }

    #[test]
    fn chat_pipeline_uses_requested_model() {
        let mut pipeline = AnthropicToClientPipeline::chat("requested-model");
        let mut out = VecDeque::new();
        for payload in [
            r#"{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"upstream-model","content":[],"usage":{"input_tokens":2,"output_tokens":0}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}"#,
            r#"{"type":"message_stop"}"#,
        ] {
            if matches!(pipeline.on_data(payload, &mut out), SseStep::Stop) {
                break;
            }
        }
        let text = joined(&out);
        assert!(text.contains("\"model\":\"requested-model\""), "{text}");
        assert!(!text.contains("upstream-model"), "{text}");
        assert!(text.contains("\"content\":\"hi\""), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    }

    #[test]
    fn responses_pipeline_uses_requested_model_and_nonempty_id() {
        let mut pipeline = AnthropicToClientPipeline::responses("requested-model");
        let mut out = VecDeque::new();
        for payload in [
            r#"{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"upstream-model","content":[],"usage":{"input_tokens":2,"output_tokens":0}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}"#,
            r#"{"type":"message_stop"}"#,
        ] {
            if matches!(pipeline.on_data(payload, &mut out), SseStep::Stop) {
                break;
            }
        }
        let text = joined(&out);
        assert!(text.contains("\"model\":\"requested-model\""), "{text}");
        assert!(text.contains("\"id\":\"resp_msg_1\""), "{text}");
        assert!(!text.contains("malformed Anthropic SSE"), "{text}");
    }

    #[test]
    fn responses_to_chat_pipeline_uses_requested_model() {
        let mut pipeline = ResponsesToChatPipeline::new("requested-model");
        let mut out = VecDeque::new();
        for payload in [
            r#"{"type":"response.created","sequence_number":0,"response":{"id":"","object":"response","model":""}}"#,
            r#"{"type":"response.completed","sequence_number":1,"response":{"id":"","object":"response","model":"","status":"completed"}}"#,
        ] {
            if matches!(pipeline.on_data(payload, &mut out), SseStep::Stop) {
                break;
            }
        }
        let text = joined(&out);
        assert!(text.contains("\"model\":\"requested-model\""), "{text}");
        assert!(text.contains("\"id\":\"msg_"), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    }
}
