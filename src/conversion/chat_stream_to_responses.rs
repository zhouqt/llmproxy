//! OpenAI Chat Completions SSE → OpenAI Responses SSE translation.
//!
//! Used by the client-facing `/v1/responses` endpoint when the serving
//! provider is `openai_compat`: the upstream streams Chat Completions
//! chunks and the client must receive Responses-shaped events.
//!
//! The translator is pure — it consumes parsed [`ChatChunk`]s and yields
//! [`ResponsesStreamEvent`]s. Byte framing, `data:` parsing, `[DONE]`
//! handling and error-envelope detection live in the provider adapter
//! (`ChatSseToResponses` in `providers/openai_compat.rs`), mirroring
//! how [`crate::conversion::stream::StreamTranslator`] is fed by
//! `OpenAiSseToAnthropic`.
//!
//! Event order (the minimum an OpenAI SDK needs):
//!
//! ```text
//! response.created, response.in_progress
//!   reasoning: output_item.added, reasoning_summary_part.added,
//!              reasoning_summary_text.delta*, reasoning_summary_text.done,
//!              reasoning_summary_part.done, output_item.done
//!   message:   output_item.added, content_part.added,
//!              output_text.delta*, output_text.done,
//!              content_part.done, output_item.done
//!   tool:      output_item.added, function_call_arguments.delta*,
//!              function_call_arguments.done, output_item.done
//! response.completed | response.incomplete | response.failed
//! ```
//!
//! Exactly one terminal event is emitted. `sequence_number` is assigned
//! monotonically from 0 across every event.
//!
//! Chat has no reasoning-*summary* channel: `reasoning_content` is the
//! closest thing the model produces, so it becomes the single
//! `summary_text` part of the reasoning item (same semantic
//! approximation as the non-streaming converter).

use serde_json::json;
use uuid::Uuid;

use crate::conversion::chat_to_responses::{responses_usage, terminal_status};
use crate::openai::{ChatChunk, ChunkDelta, ChunkToolCall};
use crate::responses::{
    IncompleteDetails, OutputContentPart, OutputItem, ResponsesResponse, ResponsesStreamEvent,
    ResponsesUsage, SummaryTextContent,
};

/// Which kind of content part is currently open inside the message item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartKind {
    Text,
    Refusal,
}

struct OpenReasoning {
    item_id: String,
    output_index: u32,
    /// Accumulated reasoning text; the summary part's final text.
    text: String,
}

struct OpenMessage {
    item_id: String,
    output_index: u32,
    /// Content parts already closed (before the current one).
    parts: Vec<OutputContentPart>,
    /// The part being streamed, if any.
    current: Option<PartKind>,
    /// Text accumulated for the current part.
    text: String,
}

struct OpenFunctionCall {
    /// The Chat-side `tool_calls[].index`, used to route later deltas of
    /// the same call.
    chat_index: u32,
    item_id: String,
    output_index: u32,
    call_id: String,
    /// The id was synthesized because the first delta carried none; a
    /// later delta that supplies the real id replaces it (keeping the
    /// terminal item consistent with what the upstream issued).
    call_id_synthesized: bool,
    name: String,
    /// Accumulated JSON argument text.
    arguments: String,
}

pub struct ResponsesFromChatTranslator {
    /// `resp_<id>` — the id every event's `response` object carries.
    response_id: String,
    /// The chat completion id (without the `resp_` prefix), used to build
    /// item ids exactly like the non-streaming converter does.
    chat_id: String,
    model: String,
    created_at: i64,
    next_sequence: u64,
    /// The first choice-bearing chunk has arrived: `response.created` and
    /// `response.in_progress` have been emitted.
    started: bool,
    finalized: bool,
    saw_error: bool,
    usage: Option<ResponsesUsage>,
    finish_reason: Option<String>,
    next_output_index: u32,
    /// Counter for `fc_<chat_id>_<k>` item ids.
    next_function_call: u32,
    /// Counters for the reasoning / message item ids. A stream may close
    /// and reopen either item (a tool call in the middle, late reasoning
    /// after text), and output item ids must stay unique across the
    /// response — the first segment keeps the plain id, later ones get a
    /// suffix.
    reasoning_segments: u32,
    message_segments: u32,
    reasoning: Option<OpenReasoning>,
    message: Option<OpenMessage>,
    calls: Vec<OpenFunctionCall>,
    /// Items already closed, keyed by their `output_index` — the
    /// terminal response's `output` array is sorted by it, because a
    /// stream can close a reopened prose item after a still-open tool
    /// call and emission order alone would disagree with the indices.
    done: Vec<(u32, OutputItem)>,
}

/// `prefix_<chat_id>` for the first segment, `prefix_<chat_id>_<n>` for
/// every later one — ids must be unique within a response.
fn segment_id(prefix: &str, chat_id: &str, segment: u32) -> String {
    if segment <= 1 {
        format!("{prefix}_{chat_id}")
    } else {
        format!("{prefix}_{chat_id}_{segment}")
    }
}

impl ResponsesFromChatTranslator {
    /// `model` is the client-facing model name; the synthesized response
    /// object echoes it, mirroring the non-streaming conversion path.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            response_id: String::new(),
            chat_id: String::new(),
            model: model.into(),
            created_at: 0,
            next_sequence: 0,
            started: false,
            finalized: false,
            saw_error: false,
            usage: None,
            finish_reason: None,
            next_output_index: 0,
            next_function_call: 0,
            reasoning_segments: 0,
            message_segments: 0,
            reasoning: None,
            message: None,
            calls: Vec::new(),
            done: Vec::new(),
        }
    }

    /// The `resp_…` id announced by `response.created`. Empty until the
    /// stream has started.
    pub fn response_id(&self) -> &str {
        &self.response_id
    }

    /// Whether a terminal `response.failed` was emitted.
    pub fn saw_error(&self) -> bool {
        self.saw_error
    }

    /// Feed one parsed upstream chunk. Returns the events to emit.
    ///
    /// Chunks without choices (usage-only trailers, upstream metadata
    /// lines) never start the response; they only carry usage.
    pub fn push_chunk(&mut self, chunk: &ChatChunk) -> Vec<ResponsesStreamEvent> {
        if self.finalized {
            return Vec::new();
        }
        if let Some(usage) = &chunk.usage {
            self.usage = Some(responses_usage(usage));
        }
        let mut out = Vec::new();
        if !self.started {
            if chunk.choices.is_empty() {
                return out;
            }
            out.extend(self.start(chunk.id.as_deref(), chunk.created));
        }
        for choice in &chunk.choices {
            out.extend(self.push_delta(&choice.delta, choice.finish_reason.as_deref()));
        }
        out
    }

    /// Close every open item and emit the terminal event.
    ///
    /// Safe to call twice and safe to call on an empty stream (no chunk
    /// ever arrived): the response is started and completed with no
    /// output, which is the tolerant behaviour the plan requires for an
    /// EOF without `[DONE]`.
    pub fn finalize(&mut self) -> Vec<ResponsesStreamEvent> {
        if self.finalized {
            return Vec::new();
        }
        let mut out = Vec::new();
        if !self.started {
            out.extend(self.start(None, 0));
        }
        out.extend(self.close_reasoning());
        out.extend(self.close_message());
        let calls = std::mem::take(&mut self.calls);
        for call in &calls {
            out.extend(self.close_call(call));
        }

        let (status, incomplete) = terminal_status(self.finish_reason.as_deref());
        let output = self.done_items();
        let response = Box::new(self.snapshot(&status, output, incomplete));
        self.finalized = true;
        if status == "incomplete" {
            out.push(ResponsesStreamEvent::ResponseIncomplete {
                response,
                sequence_number: self.seq(),
            });
        } else {
            out.push(ResponsesStreamEvent::ResponseCompleted {
                response,
                sequence_number: self.seq(),
            });
        }
        out
    }

    /// Emit a terminal `response.failed` for an upstream error envelope.
    ///
    /// `message`/`code` are the text the adapter decided to expose — the
    /// `expose_upstream_details` gating happens there, not here. Items
    /// still open are not closed: the response object carries only the
    /// items that completed.
    pub fn push_error(&mut self, message: &str, code: Option<&str>) -> Vec<ResponsesStreamEvent> {
        if self.finalized {
            return Vec::new();
        }
        let mut out = Vec::new();
        if !self.started {
            out.extend(self.start(None, 0));
        }
        self.saw_error = true;
        let output = self.done_items();
        let mut response = self.snapshot("failed", output, None);
        // `snapshot` filled the spec-required defaults; the error object
        // is added *beside* them, not instead of them (a strict SDK
        // decodes `Response` on the failure event too).
        let mut extra = response.extra;
        extra["error"] = json!({
            "code": code,
            "message": message,
        });
        response.extra = extra;
        self.finalized = true;
        out.push(ResponsesStreamEvent::ResponseFailed {
            response: Box::new(response),
            sequence_number: self.seq(),
        });
        out
    }

    // ── internals ──────────────────────────────────────────────────────

    fn seq(&mut self) -> u64 {
        let n = self.next_sequence;
        self.next_sequence += 1;
        n
    }

    fn alloc_output_index(&mut self) -> u32 {
        let n = self.next_output_index;
        self.next_output_index += 1;
        n
    }

    /// Take the response id/model/timestamp from the first chunk and
    /// announce the response.
    fn start(&mut self, chat_id: Option<&str>, created: i64) -> Vec<ResponsesStreamEvent> {
        let chat_id = chat_id
            .map(str::to_string)
            .unwrap_or_else(|| Uuid::new_v4().simple().to_string());
        self.chat_id = chat_id.clone();
        self.response_id = format!("resp_{chat_id}");
        self.created_at = if created != 0 {
            created
        } else {
            unix_now()
        };
        self.started = true;
        let created_ev = ResponsesStreamEvent::ResponseCreated {
            response: Box::new(self.snapshot("in_progress", Vec::new(), None)),
            sequence_number: self.seq(),
        };
        let in_progress = ResponsesStreamEvent::ResponseInProgress {
            response: Box::new(self.snapshot("in_progress", Vec::new(), None)),
            sequence_number: self.seq(),
        };
        vec![created_ev, in_progress]
    }

    fn snapshot(
        &self,
        status: &str,
        output: Vec<OutputItem>,
        incomplete_details: Option<IncompleteDetails>,
    ) -> ResponsesResponse {
        let extra =
            crate::conversion::chat_to_responses::required_null_defaults(incomplete_details.as_ref());
        ResponsesResponse {
            id: self.response_id.clone(),
            object: "response".to_string(),
            created_at: self.created_at,
            model: self.model.clone(),
            status: status.to_string(),
            output,
            incomplete_details,
            usage: self.usage.clone(),
            extra,
        }
    }

    /// Closed items sorted by `output_index`.
    fn done_items(&self) -> Vec<OutputItem> {
        let mut items = self.done.clone();
        items.sort_by_key(|(index, _)| *index);
        items.into_iter().map(|(_, item)| item).collect()
    }

    fn push_delta(
        &mut self,
        delta: &ChunkDelta,
        finish_reason: Option<&str>,
    ) -> Vec<ResponsesStreamEvent> {
        if let Some(fr) = finish_reason {
            self.finish_reason = Some(fr.to_string());
        }
        let mut out = Vec::new();
        if let Some(reasoning) = delta.reasoning_content.as_deref().filter(|s| !s.is_empty()) {
            out.extend(self.push_reasoning(reasoning));
        }
        if let Some(text) = delta.content.as_deref().filter(|s| !s.is_empty()) {
            out.extend(self.push_text(text));
        }
        if let Some(refusal) = delta.refusal.as_deref().filter(|s| !s.is_empty()) {
            out.extend(self.push_refusal(refusal));
        }
        if let Some(calls) = &delta.tool_calls {
            for tc in calls {
                out.extend(self.push_tool_call_delta(tc));
            }
        }
        out
    }

    fn push_reasoning(&mut self, delta: &str) -> Vec<ResponsesStreamEvent> {
        let mut out = Vec::new();
        // Reasoning precedes the answer; a late reasoning delta after
        // text has started closes the message so the item order stays
        // reasoning → message.
        out.extend(self.close_message());
        if self.reasoning.is_none() {
            let output_index = self.alloc_output_index();
            self.reasoning_segments += 1;
            let item_id = segment_id("rsn", &self.chat_id, self.reasoning_segments);
            out.push(ResponsesStreamEvent::ResponseOutputItemAdded {
                output_index,
                item: OutputItem::Reasoning {
                    id: item_id.clone(),
                    summary: Vec::new(),
                    content: Vec::new(),
                    status: Some("in_progress".to_string()),
                },
                sequence_number: self.seq(),
            });
            out.push(ResponsesStreamEvent::ResponseReasoningSummaryPartAdded {
                item_id: item_id.clone(),
                output_index,
                summary_index: 0,
                part: SummaryTextContent::SummaryText {
                    text: String::new(),
                },
                sequence_number: self.seq(),
            });
            self.reasoning = Some(OpenReasoning {
                item_id,
                output_index,
                text: String::new(),
            });
        }
        let (item_id, output_index) = {
            let reasoning = self.reasoning.as_mut().expect("opened above");
            reasoning.text.push_str(delta);
            (reasoning.item_id.clone(), reasoning.output_index)
        };
        out.push(ResponsesStreamEvent::ResponseReasoningSummaryTextDelta {
            item_id,
            output_index,
            summary_index: 0,
            delta: delta.to_string(),
            sequence_number: self.seq(),
        });
        out
    }

    /// Ensure the message item exists and the current part is `kind`.
    ///
    /// Switching part kind closes the previous part (done event) and
    /// opens the next one at the following `content_index`.
    fn ensure_message_part(&mut self, kind: PartKind) -> Vec<ResponsesStreamEvent> {
        let mut out = Vec::new();
        if self.message.is_none() {
            let output_index = self.alloc_output_index();
            self.message_segments += 1;
            let item_id = segment_id("msg", &self.chat_id, self.message_segments);
            out.push(ResponsesStreamEvent::ResponseOutputItemAdded {
                output_index,
                item: OutputItem::Message {
                    id: item_id.clone(),
                    role: "assistant".to_string(),
                    status: "in_progress".to_string(),
                    content: Vec::new(),
                },
                sequence_number: self.seq(),
            });
            self.message = Some(OpenMessage {
                item_id,
                output_index,
                parts: Vec::new(),
                current: None,
                text: String::new(),
            });
            out.extend(self.open_part(kind));
            return out;
        }
        let switch = self
            .message
            .as_ref()
            .map(|m| m.current != Some(kind))
            .unwrap_or(false);
        if switch {
            out.extend(self.close_part());
            out.extend(self.open_part(kind));
        }
        out
    }

    fn open_part(&mut self, kind: PartKind) -> Vec<ResponsesStreamEvent> {
        let Some(message) = self.message.as_mut() else {
            return Vec::new();
        };
        let content_index = message.parts.len() as u32;
        let part = match kind {
            PartKind::Text => OutputContentPart::OutputText {
                text: String::new(),
                annotations: Some(Vec::new()),
            },
            PartKind::Refusal => OutputContentPart::Refusal {
                refusal: String::new(),
            },
        };
        message.current = Some(kind);
        message.text.clear();
        let (item_id, output_index) = (message.item_id.clone(), message.output_index);
        let sequence_number = self.seq();
        vec![ResponsesStreamEvent::ResponseContentPartAdded {
            item_id,
            output_index,
            content_index,
            part,
            sequence_number,
        }]
    }

    /// Close the current content part (done event for the part) and fold
    /// its full content into `message.parts`.
    fn close_part(&mut self) -> Vec<ResponsesStreamEvent> {
        let Some(message) = self.message.as_mut() else {
            return Vec::new();
        };
        let Some(kind) = message.current.take() else {
            return Vec::new();
        };
        let content_index = message.parts.len() as u32;
        let text = std::mem::take(&mut message.text);
        let item_id = message.item_id.clone();
        let output_index = message.output_index;
        let mut out = Vec::new();
        let part = match kind {
            PartKind::Text => {
                out.push(ResponsesStreamEvent::ResponseOutputTextDone {
                    item_id: item_id.clone(),
                    output_index,
                    content_index,
                    text: text.clone(),
                    sequence_number: self.seq(),
                });
                OutputContentPart::OutputText {
                    text: text.clone(),
                    annotations: Some(Vec::new()),
                }
            }
            PartKind::Refusal => {
                out.push(ResponsesStreamEvent::ResponseRefusalDone {
                    item_id: item_id.clone(),
                    output_index,
                    content_index,
                    refusal: text.clone(),
                    sequence_number: self.seq(),
                });
                OutputContentPart::Refusal { refusal: text }
            }
        };
        out.push(ResponsesStreamEvent::ResponseContentPartDone {
            item_id,
            output_index,
            content_index,
            part: part.clone(),
            sequence_number: self.seq(),
        });
        self.message
            .as_mut()
            .expect("checked above")
            .parts
            .push(part);
        out
    }

    fn push_text(&mut self, delta: &str) -> Vec<ResponsesStreamEvent> {
        let mut out = self.close_reasoning();
        out.extend(self.ensure_message_part(PartKind::Text));
        let (item_id, output_index, content_index) = {
            let message = self.message.as_mut().expect("opened above");
            message.text.push_str(delta);
            (
                message.item_id.clone(),
                message.output_index,
                message.parts.len() as u32,
            )
        };
        out.push(ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id,
            output_index,
            content_index,
            delta: delta.to_string(),
            sequence_number: self.seq(),
        });
        out
    }

    fn push_refusal(&mut self, delta: &str) -> Vec<ResponsesStreamEvent> {
        let mut out = self.close_reasoning();
        out.extend(self.ensure_message_part(PartKind::Refusal));
        let (item_id, output_index, content_index) = {
            let message = self.message.as_mut().expect("opened above");
            message.text.push_str(delta);
            (
                message.item_id.clone(),
                message.output_index,
                message.parts.len() as u32,
            )
        };
        out.push(ResponsesStreamEvent::ResponseRefusalDelta {
            item_id,
            output_index,
            content_index,
            delta: delta.to_string(),
            sequence_number: self.seq(),
        });
        out
    }

    fn push_tool_call_delta(&mut self, tc: &ChunkToolCall) -> Vec<ResponsesStreamEvent> {
        let fragment = tc
            .function
            .as_ref()
            .and_then(|f| f.arguments.clone())
            .unwrap_or_default();
        if let Some(pos) = self
            .calls
            .iter()
            .position(|c| c.chat_index == tc.index)
        {
            let call = &mut self.calls[pos];
            // Some upstreams send the id in the first delta and the
            // function name in a later one. The item was already
            // announced (with the name we had, possibly empty), so the
            // late name has to be captured for the terminal
            // `output_item.done` / `response.completed` objects.
            // `name` is a delta channel in the spec (fragments append),
            // but some backends repeat the whole name on later deltas.
            // Both shapes are handled: a repeated prefix is ignored, a
            // longer whole name replaces, anything else appends.
            if let Some(name) = tc.function.as_ref().and_then(|f| f.name.as_deref()) {
                if !name.is_empty() {
                    if call.name.is_empty() || name.starts_with(call.name.as_str()) {
                        call.name = name.to_string();
                    } else if !call.name.starts_with(name) {
                        call.name.push_str(name);
                    }
                }
            }
            // Same for the call id: if the first delta lacked it we
            // synthesized one. A real id arriving later must replace the
            // placeholder, or the client echoes an id the upstream never
            // issued.
            if call.call_id_synthesized {
                if let Some(id) = tc.id.as_deref().filter(|s| !s.is_empty()) {
                    call.call_id = id.to_string();
                    call.call_id_synthesized = false;
                }
            }
            call.arguments.push_str(&fragment);
            if fragment.is_empty() {
                return Vec::new();
            }
            let (item_id, output_index) = (call.item_id.clone(), call.output_index);
            return vec![ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
                item_id,
                output_index,
                delta: fragment,
                sequence_number: self.seq(),
            }];
        }

        // A new call: tool calls come after the answer, so anything still
        // open closes first.
        let mut out = self.close_reasoning();
        out.extend(self.close_message());
        let output_index = self.alloc_output_index();
        let item_id = format!("fc_{}_{}", self.chat_id, self.next_function_call);
        self.next_function_call += 1;
        let call_id_synthesized = tc.id.is_none();
        let call_id = tc
            .id
            .clone()
            .unwrap_or_else(|| format!("call_{}", Uuid::new_v4().simple()));
        let name = tc
            .function
            .as_ref()
            .and_then(|f| f.name.clone())
            .unwrap_or_default();
        out.push(ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index,
            item: OutputItem::FunctionCall {
                id: item_id.clone(),
                call_id: call_id.clone(),
                name: name.clone(),
                arguments: String::new(),
                status: "in_progress".to_string(),
            },
            sequence_number: self.seq(),
        });
        if !fragment.is_empty() {
            out.push(ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
                item_id: item_id.clone(),
                output_index,
                delta: fragment.clone(),
                sequence_number: self.seq(),
            });
        }
        self.calls.push(OpenFunctionCall {
            chat_index: tc.index,
            item_id,
            output_index,
            call_id,
            call_id_synthesized,
            name,
            arguments: fragment,
        });
        out
    }

    fn close_reasoning(&mut self) -> Vec<ResponsesStreamEvent> {
        let Some(reasoning) = self.reasoning.take() else {
            return Vec::new();
        };
        let part = SummaryTextContent::SummaryText {
            text: reasoning.text.clone(),
        };
        let mut out = vec![
            ResponsesStreamEvent::ResponseReasoningSummaryTextDone {
                item_id: reasoning.item_id.clone(),
                output_index: reasoning.output_index,
                summary_index: 0,
                text: reasoning.text.clone(),
                sequence_number: self.seq(),
            },
            ResponsesStreamEvent::ResponseReasoningSummaryPartDone {
                item_id: reasoning.item_id.clone(),
                output_index: reasoning.output_index,
                summary_index: 0,
                part: part.clone(),
                status: Some("completed".to_string()),
                sequence_number: self.seq(),
            },
        ];
        let item = OutputItem::Reasoning {
            id: reasoning.item_id,
            summary: vec![part],
            content: Vec::new(),
            status: Some("completed".to_string()),
        };
        out.push(ResponsesStreamEvent::ResponseOutputItemDone {
            output_index: reasoning.output_index,
            item: item.clone(),
            sequence_number: self.seq(),
        });
        self.done.push((reasoning.output_index, item));
        out
    }

    fn close_message(&mut self) -> Vec<ResponsesStreamEvent> {
        if self.message.is_none() {
            return Vec::new();
        }
        let mut out = self.close_part();
        let message = self.message.take().expect("checked above");
        let item = OutputItem::Message {
            id: message.item_id,
            role: "assistant".to_string(),
            status: "completed".to_string(),
            content: message.parts,
        };
        out.push(ResponsesStreamEvent::ResponseOutputItemDone {
            output_index: message.output_index,
            item: item.clone(),
            sequence_number: self.seq(),
        });
        self.done.push((message.output_index, item));
        out
    }

    fn close_call(&mut self, call: &OpenFunctionCall) -> Vec<ResponsesStreamEvent> {
        let item = OutputItem::FunctionCall {
            id: call.item_id.clone(),
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            status: "completed".to_string(),
        };
        let out = vec![
            ResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
                item_id: call.item_id.clone(),
                output_index: call.output_index,
                arguments: call.arguments.clone(),
                sequence_number: self.seq(),
            },
            ResponsesStreamEvent::ResponseOutputItemDone {
                output_index: call.output_index,
                item: item.clone(),
                sequence_number: self.seq(),
            },
        ];
        self.done.push((call.output_index, item));
        out
    }
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::ChatChunk;
    use serde_json::Value;

    fn chunk(value: Value) -> ChatChunk {
        serde_json::from_value(value).expect("valid ChatChunk")
    }

    fn chunk_of(delta: Value, finish_reason: Option<&str>) -> ChatChunk {
        chunk(json!({
            "id": "chatcmpl-1",
            "created": 1760000000,
            "model": "upstream-model",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }]
        }))
    }

    fn types(events: &[ResponsesStreamEvent]) -> Vec<String> {
        events
            .iter()
            .map(|e| {
                serde_json::to_value(e).unwrap()["type"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect()
    }

    fn seqs(events: &[ResponsesStreamEvent]) -> Vec<u64> {
        events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap()["sequence_number"].as_u64().unwrap())
            .collect()
    }

    #[test]
    fn a_function_name_arriving_late_reaches_the_terminal_item() {
        // Some upstreams send the id first and the function name in a
        // later delta. The item-added event cannot be revised, but the
        // terminal item must carry the name or the client cannot
        // dispatch the call.
        let mut t = ResponsesFromChatTranslator::new("client-model");
        let mut events = t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "id": "call_1",
                                   "function": {"arguments": ""}}]}),
            None,
        ));
        events.extend(t.push_chunk(
            &chunk_of(
                json!({"tool_calls": [{"index": 0,
                                       "function": {"name": "lookup", "arguments": ""}}]}),
                None,
            ),
        ));
        events.extend(t.push_chunk(
            &chunk_of(
                json!({"tool_calls": [{"index": 0,
                                       "function": {"arguments": "{\"q\":1}"}}]}),
                None,
            ),
        ));
        events.extend(t.push_chunk(&chunk_of(json!({}), Some("tool_calls"))));
        events.extend(t.finalize());

        let done = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .find(|v| v["type"] == "response.output_item.done")
            .expect("a tool call item is closed");
        assert_eq!(done["item"]["name"], "lookup");
        assert_eq!(done["item"]["arguments"], "{\"q\":1}");
        assert_eq!(done["item"]["call_id"], "call_1");
    }

    #[test]
    fn a_function_name_split_across_deltas_is_accumulated() {
        // `function.name` is a delta channel: "get_" + "weather" must
        // reach the terminal item as "get_weather", not be truncated at
        // the first non-empty fragment.
        let mut t = ResponsesFromChatTranslator::new("client-model");
        let mut events = t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "id": "call_1",
                                   "function": {"name": "get_", "arguments": ""}}]}),
            None,
        ));
        events.extend(t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "function": {"name": "weather"}}]}),
            None,
        )));
        events.extend(t.finalize());

        let done = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .find(|v| v["type"] == "response.output_item.done")
            .expect("a tool call item is closed");
        assert_eq!(done["item"]["name"], "get_weather");
    }

    #[test]
    fn a_late_call_id_replaces_the_synthesized_one() {
        // The first delta carries no id, so one is synthesized and
        // announced. A real id arriving later must replace it on the
        // terminal item — otherwise the client echoes an id the
        // upstream never issued.
        let mut t = ResponsesFromChatTranslator::new("client-model");
        let mut events = t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0,
                                   "function": {"name": "f", "arguments": ""}}]}),
            None,
        ));
        events.extend(t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "id": "call_real"}]}),
            None,
        )));
        events.extend(t.finalize());

        let done = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .find(|v| v["type"] == "response.output_item.done")
            .expect("a tool call item is closed");
        assert_eq!(done["item"]["call_id"], "call_real");
    }

    #[test]
    fn output_is_sorted_by_output_index_when_prose_reopens_after_a_call() {
        // text (index 0) → tool call (1) → more text (2). Finalize
        // closes the live message before the still-open call, so the
        // emission order is 0, 2, 1 — `response.output` must still be
        // ordered by the indices it advertises.
        let mut t = ResponsesFromChatTranslator::new("client-model");
        let mut events = t.push_chunk(&chunk_of(json!({"content": "a"}), None));
        events.extend(t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "id": "call_1",
                                   "function": {"name": "f", "arguments": "{}"}}]}),
            None,
        )));
        events.extend(t.push_chunk(&chunk_of(json!({"content": "b"}), None)));
        events.extend(t.finalize());

        let terminal = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .find(|v| v["type"] == "response.completed")
            .expect("completed");
        let output = terminal["response"]["output"].as_array().unwrap();
        let kinds: Vec<&str> = output
            .iter()
            .map(|item| item["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, vec!["message", "function_call", "message"]);
        assert_eq!(output[0]["id"], "msg_chatcmpl-1");
        assert_eq!(output[2]["id"], "msg_chatcmpl-1_2");
    }

    #[test]
    fn a_failed_terminal_event_keeps_the_required_response_fields() {
        let mut t = ResponsesFromChatTranslator::new("client-model");
        let _ = t.push_chunk(&chunk_of(json!({"content": "x"}), None));
        let events = t.push_error("boom", None);
        let failed = serde_json::to_value(events.last().unwrap()).unwrap();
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
            assert!(
                failed["response"].get(key).is_some(),
                "missing required field {key}: {failed}"
            );
        }
    }

    #[test]
    fn reopened_segments_get_unique_item_ids() {
        // reasoning → text → late reasoning reopens the reasoning item.
        // Output item ids must stay unique across the whole response.
        let mut t = ResponsesFromChatTranslator::new("client-model");
        let mut events = t.push_chunk(&chunk_of(json!({"reasoning_content": "a"}), None));
        events.extend(t.push_chunk(&chunk_of(json!({"content": "b"}), None)));
        events.extend(t.push_chunk(&chunk_of(json!({"reasoning_content": "c"}), None)));
        events.extend(t.finalize());

        let added: Vec<Value> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .filter(|v| v["type"] == "response.output_item.added")
            .collect();
        let ids: Vec<&str> = added
            .iter()
            .map(|v| v["item"]["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids.len(), 3, "two reasoning segments and one message: {ids:?}");
        let mut unique = ids.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), ids.len(), "duplicate item ids: {ids:?}");
        assert_eq!(ids[0], "rsn_chatcmpl-1");
        assert_eq!(ids[2], "rsn_chatcmpl-1_2");
    }

    #[test]
    fn text_only_stream_emits_the_golden_sequence() {
        let mut t = ResponsesFromChatTranslator::new("client-model");
        let mut events = t.push_chunk(&chunk_of(json!({"role": "assistant", "content": "Hel"}), None));
        events.extend(t.push_chunk(&chunk_of(json!({"content": "lo"}), None)));
        events.extend(t.push_chunk(&chunk_of(json!({}), Some("stop"))));
        events.extend(t.finalize());

        assert_eq!(
            types(&events),
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert_eq!(seqs(&events), (0..events.len() as u64).collect::<Vec<_>>());

        let added = serde_json::to_value(&events[2]).unwrap();
        assert_eq!(added["output_index"], 0);
        assert_eq!(added["item"]["type"], "message");
        assert_eq!(added["item"]["id"], "msg_chatcmpl-1");
        assert_eq!(added["item"]["status"], "in_progress");
        assert_eq!(added["item"]["content"], json!([]));

        let part = serde_json::to_value(&events[3]).unwrap();
        assert_eq!(part["content_index"], 0);
        assert_eq!(
            part["part"],
            json!({"type": "output_text", "text": "", "annotations": []})
        );

        let deltas: Vec<_> = events[4..6]
            .iter()
            .map(|e| serde_json::to_value(e).unwrap()["delta"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(deltas, vec!["Hel", "lo"]);

        let done = serde_json::to_value(&events[8]).unwrap();
        assert_eq!(done["item"]["status"], "completed");
        assert_eq!(
            done["item"]["content"],
            json!([{"type": "output_text", "text": "Hello", "annotations": []}])
        );

        let terminal = serde_json::to_value(&events[9]).unwrap();
        assert_eq!(terminal["response"]["id"], "resp_chatcmpl-1");
        assert_eq!(terminal["response"]["object"], "response");
        assert_eq!(terminal["response"]["model"], "client-model");
        assert_eq!(terminal["response"]["created_at"], 1760000000);
        assert_eq!(terminal["response"]["status"], "completed");
        assert_eq!(terminal["response"]["output"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn empty_deltas_emit_nothing() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let events = t.push_chunk(&chunk_of(json!({"content": "", "reasoning_content": ""}), None));
        // Only the response announcement — an empty delta opens no item.
        assert_eq!(
            types(&events),
            vec!["response.created", "response.in_progress"]
        );
    }

    #[test]
    fn usage_only_chunk_does_not_start_the_response() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let events = t.push_chunk(&chunk(json!({
            "id": "chatcmpl-1",
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        })));
        assert!(events.is_empty());
        let terminal = t.finalize();
        let last = serde_json::to_value(terminal.last().unwrap()).unwrap();
        assert_eq!(last["type"], "response.completed");
        assert_eq!(
            last["response"]["usage"],
            json!({"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})
        );
    }

    #[test]
    fn reasoning_precedes_the_message_items() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(json!({"reasoning_content": "thin"}), None));
        events.extend(t.push_chunk(&chunk_of(json!({"reasoning_content": "king"}), None)));
        events.extend(t.push_chunk(&chunk_of(json!({"content": "hi"}), None)));
        events.extend(t.finalize());

        let got = types(&events);
        assert_eq!(
            &got[2..9],
            &[
                "response.output_item.added",
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
            ]
        );
        // Reasoning closes before the message item opens.
        let message_added = got
            .iter()
            .position(|t| t == "response.output_item.added")
            .map(|i| i + 1)
            .unwrap();
        let second_added = got
            .iter()
            .skip(message_added)
            .position(|t| t == "response.output_item.added")
            .map(|i| i + message_added)
            .unwrap();
        assert!(second_added > 8, "message opens after reasoning closes: {got:?}");

        let done = serde_json::to_value(&events[8]).unwrap();
        assert_eq!(done["item"]["type"], "reasoning");
        assert_eq!(done["item"]["id"], "rsn_chatcmpl-1");
        assert_eq!(done["item"]["status"], "completed");
        assert_eq!(
            done["item"]["summary"],
            json!([{"type": "summary_text", "text": "thinking"}])
        );

        let terminal = serde_json::to_value(events.last().unwrap()).unwrap();
        let output = terminal["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[1]["content"][0]["text"], "hi");
    }

    #[test]
    fn tool_call_arguments_stream_and_keep_call_id() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                    "function": {"name": "get", "arguments": "{\"a\""}}]}),
            None,
        ));
        events.extend(t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]}),
            None,
        )));
        events.extend(t.push_chunk(&chunk_of(json!({}), Some("tool_calls"))));
        events.extend(t.finalize());

        let added = serde_json::to_value(&events[2]).unwrap();
        assert_eq!(added["item"]["type"], "function_call");
        assert_eq!(added["item"]["id"], "fc_chatcmpl-1_0");
        assert_eq!(added["item"]["call_id"], "call_a");
        assert_eq!(added["item"]["name"], "get");
        assert_eq!(added["item"]["status"], "in_progress");

        let deltas: Vec<_> = events
            .iter()
            .filter_map(|e| {
                let v = serde_json::to_value(e).unwrap();
                (v["type"] == "response.function_call_arguments.delta")
                    .then(|| v["delta"].as_str().unwrap().to_string())
            })
            .collect();
        assert_eq!(deltas, vec!["{\"a\"", ":1}"]);

        let args_done = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .find(|v| v["type"] == "response.function_call_arguments.done")
            .unwrap();
        assert_eq!(args_done["arguments"], "{\"a\":1}");

        let terminal = serde_json::to_value(events.last().unwrap()).unwrap();
        let output = terminal["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"], "function_call");
        assert_eq!(output[0]["status"], "completed");
        assert_eq!(output[0]["arguments"], "{\"a\":1}");
        assert_eq!(output[0]["call_id"], "call_a");
    }

    #[test]
    fn parallel_tool_calls_open_one_item_each_in_index_order() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(
            json!({"tool_calls": [
                {"index": 0, "id": "call_a", "function": {"name": "f", "arguments": "{}"}},
                {"index": 1, "id": "call_b", "function": {"name": "g", "arguments": "{}"}}
            ]}),
            None,
        ));
        events.extend(t.finalize());

        let ids: Vec<_> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .filter(|v| v["type"] == "response.output_item.added")
            .map(|v| v["item"]["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(ids, vec!["fc_chatcmpl-1_0", "fc_chatcmpl-1_1"]);
        let indices: Vec<_> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .filter(|v| v["type"] == "response.output_item.added")
            .map(|v| v["output_index"].as_u64().unwrap())
            .collect();
        assert_eq!(indices, vec![0, 1]);
    }

    #[test]
    fn reasoning_text_and_tool_calls_interleave_without_reopening_items() {
        // Reasoning → text → tool call: each item opens once, and the
        // earlier items are closed in order.
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(json!({"reasoning_content": "r"}), None));
        events.extend(t.push_chunk(&chunk_of(json!({"content": "t"}), None)));
        events.extend(t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "f"}}]}),
            None,
        )));
        events.extend(t.finalize());

        let added: Vec<_> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .filter(|v| v["type"] == "response.output_item.added")
            .map(|v| (v["item"]["type"].as_str().unwrap().to_string(),
                      v["output_index"].as_u64().unwrap()))
            .collect();
        assert_eq!(
            added,
            vec![
                ("reasoning".to_string(), 0),
                ("message".to_string(), 1),
                ("function_call".to_string(), 2)
            ]
        );
        let terminal = serde_json::to_value(events.last().unwrap()).unwrap();
        let kinds: Vec<_> = terminal["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["type"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(kinds, vec!["reasoning", "message", "function_call"]);
    }

    #[test]
    fn refusal_becomes_a_refusal_part() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(json!({"refusal": "I can"}), None));
        events.extend(t.push_chunk(&chunk_of(json!({"refusal": "'t."}), None)));
        events.extend(t.finalize());

        let part = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .find(|v| v["type"] == "response.content_part.added")
            .unwrap();
        assert_eq!(part["part"], json!({"type": "refusal", "refusal": ""}));

        let deltas: Vec<_> = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .filter(|v| v["type"] == "response.refusal.delta")
            .map(|v| v["delta"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(deltas, vec!["I can", "'t."]);

        let done = events
            .iter()
            .map(|e| serde_json::to_value(e).unwrap())
            .find(|v| v["type"] == "response.refusal.done")
            .unwrap();
        assert_eq!(done["refusal"], "I can't.");

        let terminal = serde_json::to_value(events.last().unwrap()).unwrap();
        assert_eq!(
            terminal["response"]["output"][0]["content"],
            json!([{"type": "refusal", "refusal": "I can't."}])
        );
    }

    #[test]
    fn length_finishes_as_incomplete() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(json!({"content": "x"}), Some("length")));
        events.extend(t.finalize());
        let terminal = serde_json::to_value(events.last().unwrap()).unwrap();
        assert_eq!(terminal["type"], "response.incomplete");
        assert_eq!(terminal["response"]["status"], "incomplete");
        assert_eq!(
            terminal["response"]["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(
            types(&events)
                .iter()
                .filter(|t| t.starts_with("response.completed")
                    || t.starts_with("response.incomplete"))
                .count(),
            1,
            "exactly one terminal event"
        );
    }

    #[test]
    fn content_filter_finishes_as_incomplete() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(json!({"content": "x"}), Some("content_filter")));
        events.extend(t.finalize());
        let terminal = serde_json::to_value(events.last().unwrap()).unwrap();
        assert_eq!(terminal["type"], "response.incomplete");
        assert_eq!(
            terminal["response"]["incomplete_details"],
            json!({"reason": "content_filter"})
        );
    }

    #[test]
    fn finalize_on_an_empty_stream_completes_with_no_output() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let events = t.finalize();
        assert_eq!(
            types(&events),
            vec![
                "response.created",
                "response.in_progress",
                "response.completed"
            ]
        );
        let created = serde_json::to_value(&events[0]).unwrap();
        assert!(created["response"]["id"].as_str().unwrap().starts_with("resp_"));
        let terminal = serde_json::to_value(&events[2]).unwrap();
        assert_eq!(terminal["response"]["output"], json!([]));
    }

    #[test]
    fn events_after_finalize_are_ignored() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let _ = t.finalize();
        assert!(t.push_chunk(&chunk_of(json!({"content": "late"}), None)).is_empty());
        assert!(t.finalize().is_empty());
        assert!(t.push_error("boom", None).is_empty());
    }

    #[test]
    fn push_error_emits_a_single_failed_terminal_event() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(json!({"content": "par"}), None));
        events.extend(t.push_error("upstream exploded", Some("server_error")));

        assert!(t.saw_error());
        assert_eq!(types(&events).last().unwrap(), "response.failed");
        let failed = serde_json::to_value(events.last().unwrap()).unwrap();
        assert_eq!(failed["response"]["status"], "failed");
        assert_eq!(
            failed["response"]["error"],
            json!({"code": "server_error", "message": "upstream exploded"})
        );
        assert_eq!(
            types(&events)
                .iter()
                .filter(|t| t.starts_with("response.completed")
                    || t.starts_with("response.incomplete")
                    || t.starts_with("response.failed"))
                .count(),
            1
        );
        assert!(t.finalize().is_empty(), "failed is terminal");
    }

    #[test]
    fn sequence_numbers_are_monotonic_across_a_mixed_stream() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let mut events = t.push_chunk(&chunk_of(json!({"reasoning_content": "r"}), None));
        events.extend(t.push_chunk(&chunk_of(json!({"content": "t"}), None)));
        events.extend(t.push_chunk(&chunk_of(
            json!({"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "f", "arguments": "{}"}}]}),
            Some("tool_calls"),
        )));
        events.extend(t.finalize());
        assert_eq!(seqs(&events), (0..events.len() as u64).collect::<Vec<_>>());
    }

    #[test]
    fn a_chunk_without_id_gets_a_synthesized_response_id() {
        let mut t = ResponsesFromChatTranslator::new("m");
        let chunk: ChatChunk = serde_json::from_value(json!({
            "choices": [{"index": 0, "delta": {"content": "x"}}]
        }))
        .unwrap();
        let mut events = t.push_chunk(&chunk);
        events.extend(t.finalize());
        let created = serde_json::to_value(&events[0]).unwrap();
        let id = created["response"]["id"].as_str().unwrap();
        assert!(id.starts_with("resp_"), "{id}");
        assert!(created["response"]["created_at"].as_i64().unwrap() > 0);
        let done = serde_json::to_value(&events[events.len() - 2]).unwrap();
        assert_eq!(done["item"]["id"], format!("msg_{}", &id["resp_".len()..]));
    }
}
