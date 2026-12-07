//! OpenAI Responses SSE → Anthropic SSE streaming translation.
//!
//! Reference: <https://platform.openai.com/docs/guides/streaming-responses>
//! Copilot-equivalent event handlers:
//! `copilot-api-py/src/services/copilot/responses_to_chat.py:130-260`.
//!
//! Event mapping (Responses → Anthropic):
//! - `response.created`             → `message_start` (placeholder)
//! - `response.output_item.added`   → `content_block_start` (text or tool_use)
//! - `response.output_text.delta`   → `content_block_delta` (text_delta)
//! - `response.reasoning_text.delta` / `response.reasoning_summary_text.delta`
//!                                  → `content_block_delta` (thinking_delta)
//! - `response.function_call_arguments.delta`
//!                                  → `content_block_delta` (input_json_delta)
//! - `response.output_item.done`    → `content_block_stop`
//! - `response.completed` / `failed` / `incomplete`
//!                                  → `message_delta` (stop_reason + usage) + `message_stop`

use crate::anthropic::{
    BlockDelta, MessageDeltaPayload, MessagesResponse, ResponseBlock, StreamEvent, Usage,
};
use crate::conversion::util::build_usage;
use crate::responses::{OutputItem, ResponsesStreamEvent};

/// Which upstream channel supplied the text of a thinking block: raw
/// `reasoning_text` content or a `reasoning_summary_text` summary.
///
/// A reasoning item may emit both. Streaming cannot retract text that was
/// already sent to the client, so the **first channel that emits text
/// wins** for an item; deltas from the other channel are dropped (see
/// `push_reasoning_delta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkingChannel {
    Raw,
    Summary,
}

pub struct ResponsesStreamTranslator {
    message_id: String,
    model: String,
    started: bool,
    block_index: u32,
    /// Map Responses `output_index` → Anthropic content_block index.
    /// Each Responses output item maps to one Anthropic content block.
    block_map: std::collections::HashMap<u32, u32>,
    /// Anthropic block indices already closed by an explicit `*.done`
    /// event, so `finalize` doesn't emit a second `content_block_stop`
    /// for them.
    closed_blocks: std::collections::HashSet<u32>,
    final_stop_reason: Option<String>,
    /// `incomplete_details.reason` captured from the terminal
    /// `response.incomplete` event. `finalize` uses it to distinguish a
    /// content-filter refusal (`refusal`, B2) and to let an incomplete
    /// stream's stop reason override mid-stream function_call items
    /// (`max_tokens`, B3).
    incomplete_reason: Option<String>,
    final_usage: Option<crate::responses::ResponsesUsage>,
    /// Set to true when the stream contains at least one function_call
    /// output item. Forces the final stop_reason to `tool_use` so Claude
    /// Code does not interpret `end_turn` as "model finished speaking"
    /// and drop the tool call.
    has_tool_calls: bool,
    /// Maps `function_call` item IDs to their `output_index`, recorded on
    /// `output_item.added`. Copilot sometimes sends function-call argument
    /// deltas with a *different* `output_index` than the item was created
    /// with. By routing through this map we land on the correct block
    /// instead of creating a phantom block for the mismatched index.
    fc_item_index: std::collections::HashMap<String, u32>,
    /// Set of Anthropic block indices that have received at least one
    /// `output_text.delta`. Used to detect text blocks that only carry
    /// content on the `output_text.done` event (snapshot-only, no deltas
    /// arrived). When no delta was seen, the done event's `text` is emitted
    /// as a fallback text delta so the client does not see an empty block.
    deltas_seen: std::collections::HashSet<u32>,
    /// The value of `server.expose_upstream_details` (default `true`).
    /// When `false`, the upstream text in `response.failed` / `error` events
    /// (message and code) is replaced with the generic wording.
    expose_upstream_details: bool,
    /// Anthropic block index of the currently-open thinking block (driven
    /// by `response.reasoning_text.*` events). `None` when no thinking
    /// block is open. Thinking blocks are allocated independently of the
    /// `block_map` (reasoning items don't map to `block_map` entries).
    thinking_block_index: Option<u32>,
    /// Item ID of the reasoning item currently streaming into the open
    /// thinking block, matched by `reasoning_text.done` and by the first
    /// delta of a new reasoning item.
    thinking_item_id: Option<String>,
    /// Set of reasoning item IDs whose thinking blocks were already closed,
    /// so `finalize` doesn't emit a second `content_block_stop`.
    closed_thinking_items: std::collections::HashSet<String>,
    /// Maps a reasoning item ID to the channel that owns its thinking
    /// block (first channel to emit text wins). Kept after the block
    /// closes so a late delta from the losing channel can neither append
    /// to an already-sent block nor reopen it.
    reasoning_channel: std::collections::HashMap<String, ThinkingChannel>,
    /// Anthropic block index of the currently-open text block. Thinking
    /// and text blocks are mutually exclusive: opening one closes the
    /// other.
    text_block_index: Option<u32>,
    /// Set to true when an upstream `error` SSE event was handled.
    /// Signals to the adapter that it should stop processing the stream
    /// immediately and avoid calling `finalize()` on EOF.
    pub(crate) finalized: bool,
}

/// Returns `true` for SSE events that signal the upstream response is
/// complete: `response.completed`, `response.failed`, or
/// `response.incomplete`. When one of these arrives without a subsequent
/// `[DONE]` sentinel (common in Copilot's gpt-5.x responses), the
/// adapter layer should call `finalize()` immediately rather than waiting
/// for `[DONE]` or EOF.
///
/// This is intentional: once a terminal event is received the adapter
/// stops polling the upstream stream and calls `finalize()`, which
/// causes any data that arrives after the terminal event to be
/// discarded. The upstream is not expected to send further meaningful
/// data past this point.
pub fn is_terminal_event(event: &ResponsesStreamEvent) -> bool {
    matches!(
        event,
        ResponsesStreamEvent::ResponseCompleted { .. }
            | ResponsesStreamEvent::ResponseFailed { .. }
            | ResponsesStreamEvent::ResponseIncomplete { .. }
    )
}

impl ResponsesStreamTranslator {
    pub fn new(message_id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            message_id: message_id.into(),
            model: model.into(),
            started: false,
            block_index: 0,
            block_map: std::collections::HashMap::new(),
            closed_blocks: std::collections::HashSet::new(),
            final_stop_reason: None,
            incomplete_reason: None,
            final_usage: None,
            has_tool_calls: false,
            fc_item_index: std::collections::HashMap::new(),
            deltas_seen: std::collections::HashSet::new(),
            thinking_block_index: None,
            thinking_item_id: None,
            closed_thinking_items: std::collections::HashSet::new(),
            reasoning_channel: std::collections::HashMap::new(),
            text_block_index: None,
            finalized: false,
            expose_upstream_details: true,
        }
    }

    /// Sets `server.expose_upstream_details` (see `providers::openai_responses`).
    pub fn set_expose_upstream_details(&mut self, expose: bool) {
        self.expose_upstream_details = expose;
    }

    fn ensure_started(&mut self, out: &mut Vec<StreamEvent>) {
        if !self.started {
            self.started = true;
            let placeholder = MessagesResponse {
                id: self.message_id.clone(),
                kind: "message".to_string(),
                role: "assistant".to_string(),
                content: Vec::new(),
                model: self.model.clone(),
                stop_reason: None,
                stop_sequence: None,
                stop_details: None,
                container: None,
                usage: Usage::default(),
                extra: std::collections::HashMap::new(),
            };
            out.push(StreamEvent::MessageStart {
                message: placeholder,
            });
        }
    }

    fn allocate_block(&mut self, output_index: u32) -> u32 {
        if let Some(&existing) = self.block_map.get(&output_index) {
            existing
        } else {
            let idx = self.block_index;
            self.block_index += 1;
            self.block_map.insert(output_index, idx);
            idx
        }
    }

    /// Close the open thinking block (if any), emitting a
    /// `content_block_stop` exactly once per reasoning item.
    fn close_open_thinking_block(&mut self, out: &mut Vec<StreamEvent>) {
        let Some(idx) = self.thinking_block_index.take() else {
            return;
        };
        let already_closed = self
            .thinking_item_id
            .take()
            .map(|id| !self.closed_thinking_items.insert(id))
            .unwrap_or(false);
        if !already_closed {
            out.push(StreamEvent::ContentBlockStop { index: idx });
        }
    }

    /// Close the open text block (if any), emitting `content_block_stop`
    /// exactly once. Used to enforce mutual exclusivity between thinking
    /// and text blocks.
    fn close_open_text_block(&mut self, out: &mut Vec<StreamEvent>) {
        let Some(idx) = self.text_block_index.take() else {
            return;
        };
        if self.closed_blocks.insert(idx) {
            out.push(StreamEvent::ContentBlockStop { index: idx });
        }
    }

    /// Push a reasoning delta (raw `reasoning_text` or a summary) into
    /// the thinking-block state machine.
    ///
    /// Channel arbitration is per reasoning item: the first channel that
    /// emits text owns the item's thinking block, and any delta from the
    /// other channel for that item is dropped. The rule exists because
    /// streaming cannot retract text already sent to the client — folding
    /// both channels in would duplicate the reasoning in the client's
    /// thinking block.
    fn push_reasoning_delta(
        &mut self,
        item_id: &str,
        delta: &str,
        channel: ThinkingChannel,
        out: &mut Vec<StreamEvent>,
    ) {
        if self.reasoning_channel.get(item_id).is_some_and(|owner| *owner != channel) {
            return;
        }
        // An empty summary delta carries no text: it must not open a block
        // nor claim the item's channel (so a raw delta that follows still
        // wins). Raw deltas keep their historical behaviour.
        if channel == ThinkingChannel::Summary && delta.is_empty() {
            return;
        }
        self.reasoning_channel.insert(item_id.to_string(), channel);
        // First delta of a reasoning item opens a fresh thinking block
        // (mutually exclusive with any open text block); a new reasoning
        // item closes the previous thinking block.
        let idx = match self.thinking_block_index {
            Some(idx) if self.thinking_item_id.as_deref() == Some(item_id) => idx,
            _ => {
                self.close_open_thinking_block(out);
                self.close_open_text_block(out);
                let idx = self.block_index;
                self.block_index += 1;
                self.thinking_block_index = Some(idx);
                self.thinking_item_id = Some(item_id.to_string());
                out.push(StreamEvent::ContentBlockStart {
                    index: idx,
                    content_block: ResponseBlock::Thinking {
                        thinking: String::new(),
                        signature: None,
                    },
                });
                idx
            }
        };
        out.push(StreamEvent::ContentBlockDelta {
            index: idx,
            delta: BlockDelta::ThinkingDelta {
                thinking: delta.to_string(),
            },
        });
    }

    pub fn push_event(&mut self, event: &ResponsesStreamEvent) -> Vec<StreamEvent> {
        let mut out = Vec::new();
        match event {
            ResponsesStreamEvent::ResponseCreated { response, .. }
            | ResponsesStreamEvent::ResponseInProgress { response, .. } => {
                self.ensure_started(&mut out);
                // Capture id/model from the response in case it differs.
                if !response.id.is_empty() {
                    self.message_id = response.id.clone();
                }
                if !response.model.is_empty() {
                    self.model = response.model.clone();
                }
            }
            ResponsesStreamEvent::ResponseOutputItemAdded { output_index, item, .. } => {
                self.ensure_started(&mut out);
                // Hosted tools (web_search_call) and unknown/reasoning
                // items don't produce content blocks — skip them here so
                // the caller doesn't hit unreachable! in
                // output_item_to_block. Reasoning reasoning_* delta/done
                // events arrive independently (response.reasoning_text.*)
                // and own the Thinking block themselves.
                if matches!(
                    item,
                    OutputItem::Unknown
                        | OutputItem::WebSearchCall { .. }
                        | OutputItem::Reasoning { .. }
                ) {
                    return out;
                }
                if let OutputItem::FunctionCall { id, .. } = item {
                    self.has_tool_calls = true;
                    self.fc_item_index.insert(id.clone(), *output_index);
                }
                // Thinking and text blocks are mutually exclusive: a message
                // item opening a text block closes any open thinking block.
                if matches!(item, OutputItem::Message { .. }) {
                    self.close_open_thinking_block(&mut out);
                }
                let block_idx = self.allocate_block(*output_index);
                let block = output_item_to_block(item);
                if matches!(item, OutputItem::Message { .. }) {
                    self.text_block_index = Some(block_idx);
                }
                out.push(StreamEvent::ContentBlockStart {
                    index: block_idx,
                    content_block: block,
                });
            }
            ResponsesStreamEvent::ResponseContentPartAdded {
                output_index, part, ..
            } => {
                // A single Responses item may have multiple content parts.
                // For now, fold them into the same block — the first part
                // opens the block on `output_item.added`. Extra parts emit
                // their own start if we already opened a Text block and
                // this is something different (rare).
                let _ = (output_index, part);
            }
            ResponsesStreamEvent::ResponseOutputTextDelta {
                output_index,
                delta,
                ..
            } => {
                self.ensure_started(&mut out);
                let Some(&block_idx) = self.block_map.get(output_index) else {
                    tracing::warn!(?output_index, "text delta for unseen block; ignoring");
                    return out;
                };
                self.deltas_seen.insert(block_idx);
                out.push(StreamEvent::ContentBlockDelta {
                    index: block_idx,
                    delta: BlockDelta::TextDelta {
                        text: delta.clone(),
                    },
                });
            }
            ResponsesStreamEvent::ResponseOutputTextDone {
                output_index, text, ..
            } => {
                let Some(&block_idx) = self.block_map.get(output_index) else {
                    tracing::warn!(?output_index, "text.done for unseen block; ignoring");
                    return out;
                };
                // If this text block never received any delta, emit the
                // done event's full text as a fallback delta. This handles
                // the case where the upstream sends the complete reply only
                // on the done event (snapshot-only, no incremental deltas).
                if !self.deltas_seen.contains(&block_idx) {
                    out.push(StreamEvent::ContentBlockDelta {
                        index: block_idx,
                        delta: BlockDelta::TextDelta { text: text.clone() },
                    });
                }
                if self.closed_blocks.insert(block_idx) {
                    out.push(StreamEvent::ContentBlockStop { index: block_idx });
                }
                if self.text_block_index == Some(block_idx) {
                    self.text_block_index = None;
                }
            }
            ResponsesStreamEvent::ResponseReasoningTextDelta { item_id, delta, .. } => {
                self.ensure_started(&mut out);
                self.push_reasoning_delta(item_id, delta, ThinkingChannel::Raw, &mut out);
            }
            ResponsesStreamEvent::ResponseReasoningSummaryTextDelta {
                item_id, delta, ..
            } => {
                // Summary-only upstreams (chat-backed Responses shims) emit
                // no raw reasoning_text at all; the summary is the only
                // text channel and becomes the thinking block.
                self.ensure_started(&mut out);
                self.push_reasoning_delta(item_id, delta, ThinkingChannel::Summary, &mut out);
            }
            ResponsesStreamEvent::ResponseReasoningTextDone { item_id, .. } => {
                // The reasoning item finished — close its thinking block.
                if self.thinking_item_id.as_deref() == Some(item_id.as_str()) {
                    self.close_open_thinking_block(&mut out);
                }
            }
            ResponsesStreamEvent::ResponseReasoningSummaryTextDone { item_id, .. } => {
                // Close only a block the summary channel opened; a block
                // opened by raw `reasoning_text` is closed by its own
                // `.done` (or by `finalize`).
                if self.thinking_item_id.as_deref() == Some(item_id.as_str())
                    && self.reasoning_channel.get(item_id) == Some(&ThinkingChannel::Summary)
                {
                    self.close_open_thinking_block(&mut out);
                }
            }
            // `summary_part.*` events only bracket a summary part; the text
            // itself arrives through `reasoning_summary_text.*`.
            ResponsesStreamEvent::ResponseReasoningSummaryPartAdded { .. }
            | ResponsesStreamEvent::ResponseReasoningSummaryPartDone { .. } => {}
            ResponsesStreamEvent::ResponseRefusalDelta {
                output_index,
                delta,
                ..
            } => {
                // PR-5 (G3/G4 streaming): map refusal deltas to text deltas
                // on the same text block the upstream will use. We open a
                // text block if needed (mirrors text_delta path) and route
                // the delta through the same block. finalize() will land
                // stop_reason="refusal" because the request-side refusal
                // (output_text emission + no tool calls) plus any
                // incomplete_details.reason="content_filter" turn this into
                // a refusal-shape stop reason.
                self.ensure_started(&mut out);
                let Some(&block_idx) = self.block_map.get(output_index) else {
                    tracing::warn!(?output_index, "refusal delta for unseen block; ignoring");
                    return out;
                };
                self.deltas_seen.insert(block_idx);
                out.push(StreamEvent::ContentBlockDelta {
                    index: block_idx,
                    delta: BlockDelta::TextDelta {
                        text: delta.clone(),
                    },
                });
            }
            ResponsesStreamEvent::ResponseRefusalDone {
                output_index,
                refusal,
                ..
            } => {
                // Close the refusal/text block. If no delta was seen (rare:
                // upstream sends the full refusal only on .done), emit the
                // full text as a fallback delta so the client doesn't see
                // an empty block.
                let Some(&block_idx) = self.block_map.get(output_index) else {
                    tracing::warn!(?output_index, "refusal.done for unseen block; ignoring");
                    return out;
                };
                if !self.deltas_seen.contains(&block_idx) {
                    out.push(StreamEvent::ContentBlockDelta {
                        index: block_idx,
                        delta: BlockDelta::TextDelta {
                            text: refusal.clone(),
                        },
                    });
                }
                if self.closed_blocks.insert(block_idx) {
                    out.push(StreamEvent::ContentBlockStop { index: block_idx });
                }
                if self.text_block_index == Some(block_idx) {
                    self.text_block_index = None;
                }
            }
            ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
                output_index,
                delta,
                item_id,
                ..
            } => {
                self.ensure_started(&mut out);
                // Route by item_id when available — Copilot sometimes
                // sends deltas with a different output_index than the
                // item was created with.
                let fc_index = self
                    .fc_item_index
                    .get(item_id)
                    .copied()
                    .unwrap_or(*output_index);
                let Some(&block_idx) = self.block_map.get(&fc_index) else {
                    tracing::warn!(
                        ?output_index,
                        ?item_id,
                        ?fc_index,
                        "fc args delta for unseen block; ignoring"
                    );
                    return out;
                };
                out.push(StreamEvent::ContentBlockDelta {
                    index: block_idx,
                    delta: BlockDelta::InputJsonDelta {
                        partial_json: delta.clone(),
                    },
                });
            }
            ResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
                output_index,
                item_id,
                ..
            } => {
                let fc_index = self
                    .fc_item_index
                    .get(item_id)
                    .copied()
                    .unwrap_or(*output_index);
                let Some(&block_idx) = self.block_map.get(&fc_index) else {
                    tracing::warn!(
                        ?fc_index,
                        ?item_id,
                        "fc_args.done for unseen block; ignoring"
                    );
                    return out;
                };
                if self.closed_blocks.insert(block_idx) {
                    out.push(StreamEvent::ContentBlockStop { index: block_idx });
                }
            }
            ResponsesStreamEvent::ResponseOutputItemDone { .. } => {
                // Closing a whole output item — already covered by the
                // per-text / per-function-call done events above. No-op.
            }
            ResponsesStreamEvent::ResponseContentPartDone { .. } => {}
            // Web-search progress events are informational (no data to
            // map to Anthropic SSE). Silently skip.
            ResponsesStreamEvent::ResponseWebSearchCallInProgress { .. }
            | ResponsesStreamEvent::ResponseWebSearchCallSearching { .. }
            | ResponsesStreamEvent::ResponseWebSearchCallCompleted { .. } => {}
            ResponsesStreamEvent::ResponseCompleted { response, .. }
            | ResponsesStreamEvent::ResponseIncomplete { response, .. } => {
                self.ensure_started(&mut out);
                self.final_usage = response.usage.clone();
                self.final_stop_reason = Some(match response.status.as_str() {
                    "incomplete" => "max_tokens".to_string(),
                    "completed" => "end_turn".to_string(),
                    _ => "end_turn".to_string(),
                });
                self.incomplete_reason = response
                    .incomplete_details
                    .as_ref()
                    .and_then(|d| d.reason.clone());
            }
            ResponsesStreamEvent::ResponseFailed { response, .. } => {
                self.ensure_started(&mut out);
                let msg = response
                    .extra
                    .get("error")
                    .and_then(|v| v.get("message"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_owned())
                    .unwrap_or_else(|| "upstream error".to_string());
                let code = response
                    .extra
                    .get("error")
                    .and_then(|v| v.get("code"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_owned());
                // `expose_upstream_details=false`: the upstream message and code are both
                // upstream text, so the pair becomes the generic wording.
                let (msg, code) = if self.expose_upstream_details {
                    (msg, code.clone())
                } else {
                    (
                        crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE.to_string(),
                        None,
                    )
                };
                let mut error_body = serde_json::json!({
                    "type": "upstream_error",
                    "message": msg,
                });
                if let Some(ref c) = code {
                    error_body["code"] = serde_json::Value::String(c.clone());
                }
                out.push(StreamEvent::Error { error: error_body });
                self.final_stop_reason = None;
                self.finalized = true;
            }
            ResponsesStreamEvent::Error {
                code,
                message,
                extra,
                ..
            } => {
                self.ensure_started(&mut out);
                let msg = message
                    .as_ref()
                    .cloned()
                    .or_else(|| {
                        extra
                            .get("error")
                            .and_then(|v| v.get("message"))
                            .and_then(|v| v.as_str().map(|s| s.to_owned()))
                    })
                    .unwrap_or_else(|| "upstream error".to_string());
                // `expose_upstream_details=false`: as above, message and code both
                // become the generic wording.
                let (msg, code) = if self.expose_upstream_details {
                    (msg, code.clone())
                } else {
                    (
                        crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE.to_string(),
                        None,
                    )
                };
                let mut error_body = serde_json::json!({
                    "type": "upstream_error",
                    "message": msg,
                });
                if let Some(ref code) = code {
                    error_body["code"] = serde_json::Value::String(code.clone());
                }
                out.push(StreamEvent::Error { error: error_body });
                // Clear final_stop_reason so EOF finalize does not emit
                // message_delta after the error event.
                self.final_stop_reason = None;
                self.finalized = true;
            }
            ResponsesStreamEvent::Unknown => {}
        }
        out
    }

    pub fn finalize(&mut self) -> Vec<StreamEvent> {
        if self.finalized {
            return Vec::new();
        }
        self.finalized = true;
        let mut out = Vec::new();
        if !self.started {
            return out;
        }
        // Close any blocks that weren't already closed by an explicit
        // `*.done` event. Emit in ascending index order so the client
        // sees a deterministic sequence.
        let mut open: Vec<u32> = self
            .block_map
            .values()
            .copied()
            .filter(|idx| !self.closed_blocks.contains(idx))
            .collect();
        open.sort_unstable();
        for block_idx in open {
            out.push(StreamEvent::ContentBlockStop { index: block_idx });
        }
        // Close any still-open thinking block — a `reasoning_text.done` may
        // not arrive before the terminal event, so finalize is the backstop.
        self.close_open_thinking_block(&mut out);
        let stop_reason = self.final_stop_reason.take();
        let incomplete_reason = self.incomplete_reason.take();
        // B2 + B3 stop-reason priority:
        //  1. content_filter → refusal (spec-confirmed reason value)
        //  2. an incomplete stream keeps max_tokens — overriding any
        //     function_call items seen mid-stream, so a truncated tool
        //     call does not read as a completed tool_use request
        //  3. only a *completed* stream lets has_tool_calls force tool_use
        //     (Claude Code uses stop_reason to decide whether to execute
        //     tools; an "end_turn" with tools present causes the client
        //     to discard the tool_use blocks)
        let stop_reason = if incomplete_reason.as_deref() == Some("content_filter") {
            Some("refusal".to_string())
        } else if stop_reason.as_deref() == Some("max_tokens") {
            stop_reason
        } else if self.has_tool_calls {
            Some("tool_use".to_string())
        } else {
            stop_reason
        };
        let raw = self.final_usage.take().unwrap_or_default();
        let cached = raw
            .input_tokens_details
            .as_ref()
            .map(|d| d.cached_tokens)
            .unwrap_or(0);
        let reasoning = raw
            .output_tokens_details
            .as_ref()
            .map(|d| d.reasoning_tokens)
            .unwrap_or(0);
        let usage = Some(build_usage(
            raw.input_tokens,
            raw.output_tokens,
            cached,
            reasoning,
            raw.service_tier,
        ));
        out.push(StreamEvent::MessageDelta {
            delta: MessageDeltaPayload {
                stop_reason,
                stop_sequence: None,
                stop_details: None,
                container: None,
            },
            usage,
        });
        out.push(StreamEvent::MessageStop);
        out
    }
}

fn output_item_to_block(item: &OutputItem) -> ResponseBlock {
    match item {
        // `content_block_start` must open an *empty* block. The text
        // arrives via `response.output_text.delta` events. Seeding the
        // block from the item's content would emit the reply twice when
        // the upstream includes a text snapshot on `output_item.added`
        // (Copilot's gpt-5.x does this): once here and again through the
        // deltas, which the client concatenates into a duplicated reply.
        OutputItem::Message { .. } => ResponseBlock::Text {
            text: String::new(),
            citations: None,
        },
        OutputItem::FunctionCall { call_id, name, .. } => {
            // Arguments arrive via `response.function_call_arguments.delta`
            // and the Anthropic client builds tool input purely from the
            // concatenated `input_json_delta` fragments. Open with empty
            // input so a snapshot on `output_item.added` can't collide
            // with the streamed fragments.
            ResponseBlock::ToolUse {
                id: call_id.clone(),
                name: name.clone(),
                input: serde_json::Value::Object(Default::default()),
                caller: None,
            }
        }
        // Caller (`ResponseOutputItemAdded` arm) early-returns on
        // `OutputItem::Unknown`, `WebSearchCall`, and `Reasoning`, so this
        // variant is unreachable here.
        OutputItem::Unknown => {
            unreachable!("OutputItem::Unknown is filtered before output_item_to_block")
        }
        // Caller early-returns on WebSearchCall (same as Unknown) — this
        // arm is a compile-time safety net.
        OutputItem::WebSearchCall { .. } => {
            unreachable!("OutputItem::WebSearchCall is filtered before output_item_to_block")
        }
        // Caller early-returns on Reasoning — reasoning_* delta/done
        // events own the Thinking block themselves.
        OutputItem::Reasoning { .. } => {
            unreachable!("OutputItem::Reasoning is filtered before output_item_to_block")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::responses::{
        IncompleteDetails, InputTokensDetails, OutputContentPart, ResponsesResponse, ResponsesUsage,
    };
    use serde_json::json;

    fn placeholder_response(status: &str) -> ResponsesResponse {
        ResponsesResponse {
            id: "resp_1".into(),
            object: "response".into(),
            created_at: 0,
            model: "gpt-5".into(),
            status: status.into(),
            output: vec![],
            incomplete_details: None,
            usage: Some(ResponsesUsage::default()),
            extra: json!({}),
        }
    }

    #[test]
    fn created_event_emits_message_start_once() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let events = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], StreamEvent::MessageStart { .. }));

        // A second created event must not emit another MessageStart.
        let events2 = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        assert!(events2.is_empty());
    }

    #[test]
    fn output_item_added_with_text_snapshot_does_not_duplicate_reply() {
        // Copilot's gpt-5.x includes the accumulated text in the item on
        // `output_item.added`. The content_block_start must still open
        // EMPTY — otherwise the reply is emitted twice (once in the start
        // block, once via the deltas) and the client renders it twice.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let start = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_x".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![OutputContentPart::OutputText {
                    text: "Hello world".into(),
                    annotations: None,
                }],
            },
            sequence_number: 0,
        });
        match &start[0] {
            StreamEvent::ContentBlockStart {
                content_block: ResponseBlock::Text { text, .. },
                ..
            } => {
                assert!(text.is_empty(), "start block must be empty, got {text:?}");
            }
            _ => panic!("expected empty Text ContentBlockStart"),
        }

        // The whole reply now arrives via deltas — exactly once.
        let d1 = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            delta: "Hello world".into(),
            sequence_number: 0,
        });
        let accumulated: String = std::iter::once(&start[0])
            .chain(d1.iter())
            .filter_map(|e| match e {
                StreamEvent::ContentBlockDelta {
                    delta: BlockDelta::TextDelta { text },
                    ..
                } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(accumulated, "Hello world");
    }

    #[test]
    fn output_text_done_then_finalize_emits_single_content_block_stop() {
        // `output_text.done` closes the block; finalize must NOT emit a
        // second content_block_stop for the same index.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_x".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![],
            },
            sequence_number: 0,
        });
        let done = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDone {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            text: "hi".into(),
            sequence_number: 0,
        });
        assert_eq!(
            done.iter()
                .filter(|e| matches!(e, StreamEvent::ContentBlockStop { index: 0 }))
                .count(),
            1
        );
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert_eq!(
            tail.iter()
                .filter(|e| matches!(e, StreamEvent::ContentBlockStop { .. }))
                .count(),
            0,
            "finalize must not re-close a block already closed by output_text.done"
        );
    }

    #[test]
    fn text_delta_flow_emits_block_events() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        // Open a text output item.
        let item = OutputItem::Message {
            id: "msg_x".into(),
            role: "assistant".into(),
            status: "in_progress".into(),
            content: vec![OutputContentPart::OutputText {
                text: String::new(),
                annotations: None,
            }],
        };
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item,
            sequence_number: 0,
        });
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockStart { index: 0, .. }
        ));

        // Push a delta.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            delta: "hi".into(),
            sequence_number: 0,
        });
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockDelta { index: 0, delta: BlockDelta::TextDelta { ref text } } if text == "hi"
        ));
    }

    #[test]
    fn function_call_arguments_delta_emits_input_json_delta() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        let item = OutputItem::FunctionCall {
            id: "fc_1".into(),
            call_id: "call_1".into(),
            name: "f".into(),
            arguments: "{}".into(),
            status: "in_progress".into(),
        };
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item,
            sequence_number: 0,
        });
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockStart {
                index: 0,
                content_block: ResponseBlock::ToolUse { .. }
            }
        ));

        let evs = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            item_id: "fc_1".into(),
            output_index: 0,
            delta: "{\"x\":1}".into(),
            sequence_number: 0,
        });
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockDelta { index: 0, delta: BlockDelta::InputJsonDelta { ref partial_json } } if partial_json == "{\"x\":1}"
        ));
    }

    #[test]
    fn completed_event_triggers_message_delta_and_stop() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        let mut resp = placeholder_response("completed");
        resp.usage = Some(ResponsesUsage {
            input_tokens: 10,
            output_tokens: 5,
            total_tokens: 15,
            input_tokens_details: None,
            output_tokens_details: None,
            service_tier: None,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(resp),
            sequence_number: 0,
        });
        // No immediate emit — finalize() emits the message_delta + stop.
        assert!(evs.is_empty());

        let tail = t.finalize();
        assert_eq!(tail.len(), 2);
        assert!(matches!(tail[0], StreamEvent::MessageDelta { .. }));
        assert!(matches!(tail[1], StreamEvent::MessageStop));
        if let StreamEvent::MessageDelta { delta, usage } = &tail[0] {
            assert_eq!(delta.stop_reason.as_deref(), Some("end_turn"));
            let usage = usage.as_ref().unwrap();
            assert_eq!(usage.input_tokens, 10);
            assert_eq!(usage.output_tokens, 5);
        }
    }

    /// Bug repro for the streaming path — see the matching non-streaming
    /// test in `responses.rs::input_tokens_excludes_cached_subset` for the
    /// full rationale. The same fix (`input_tokens - cached`) must apply
    /// to the streaming translator's final MessageDelta, otherwise
    /// Claude Code receives a `message_delta` event whose `usage` over-
    /// counts cached tokens and the harness triggers auto-compact
    /// prematurely.
    #[test]
    fn input_tokens_in_final_delta_excludes_cached_subset() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let mut resp = placeholder_response("completed");
        resp.usage = Some(ResponsesUsage {
            input_tokens: 100,
            output_tokens: 10,
            total_tokens: 110,
            input_tokens_details: Some(InputTokensDetails { cached_tokens: 60 }),
            output_tokens_details: None,
            service_tier: None,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(resp),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let usage = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { usage, .. } => usage.as_ref(),
                _ => None,
            })
            .expect("finalize must emit a MessageDelta with usage");
        // Anthropic.input_tokens must be the non-cached portion: 100 - 60 = 40.
        assert_eq!(
            usage.input_tokens, 40,
            "input_tokens must be non-cached only (input - cached); got {}, expected 40",
            usage.input_tokens
        );
        assert_eq!(usage.cache_read_input_tokens, Some(60));
        assert_eq!(usage.output_tokens, 10);
    }

    // ── PR-2 · B2 + B3 (streaming) ─────────────────────────────────────

    /// B2 (streaming): a terminal `response.incomplete` with
    /// `incomplete_details.reason == "content_filter"` must finalize with
    /// stop_reason `refusal`.
    #[test]
    fn stream_incomplete_with_content_filter_emits_refusal_message_delta() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let mut resp = placeholder_response("incomplete");
        resp.incomplete_details = Some(IncompleteDetails {
            reason: Some("content_filter".into()),
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseIncomplete {
            response: Box::new(resp),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize must emit a MessageDelta");
        assert_eq!(
            delta.stop_reason.as_deref(),
            Some("refusal"),
            "content_filter must finalize as refusal, got {:?}",
            delta.stop_reason
        );
    }

    /// B3 core (streaming): an incomplete stream that emitted a
    /// function_call item mid-stream must finalize with `max_tokens`, NOT
    /// `tool_use` — a truncated tool call must not read as a completed
    /// tool_use request.
    #[test]
    fn stream_incomplete_with_function_call_returns_max_tokens_not_tool_use() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // A function_call output item arrives mid-stream (sets has_tool_calls).
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::FunctionCall {
                id: "fc_1".into(),
                call_id: "c_1".into(),
                name: "get_weather".into(),
                arguments: "{\"city\":".into(),
                status: "incomplete".into(),
            },
            sequence_number: 0,
        });
        let mut resp = placeholder_response("incomplete");
        resp.incomplete_details = Some(IncompleteDetails {
            reason: Some("max_output_tokens".into()),
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseIncomplete {
            response: Box::new(resp),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize must emit a MessageDelta");
        assert_eq!(
            delta.stop_reason.as_deref(),
            Some("max_tokens"),
            "incomplete stream with function_call must finalize max_tokens, got {:?}",
            delta.stop_reason
        );
    }

    /// B3 positive regression (streaming): a *completed* stream with a
    /// function_call still finalizes with `tool_use`.
    #[test]
    fn stream_completed_with_function_call_returns_tool_use() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::FunctionCall {
                id: "fc_1".into(),
                call_id: "c_1".into(),
                name: "get_weather".into(),
                arguments: "{\"city\":\"SF\"}".into(),
                status: "completed".into(),
            },
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize must emit a MessageDelta");
        assert_eq!(delta.stop_reason.as_deref(), Some("tool_use"));
    }

    /// v0.11: a terminal event with an unknown status (including the
    /// official `cancelled`, which has no dedicated SSE event) falls through
    /// to the `_ => end_turn` fallback — it must NOT be misread as
    /// `max_tokens` and must not read as `tool_use` without a completed item.
    #[test]
    fn stream_terminal_event_with_unknown_status_maps_to_end_turn() {
        for status in ["cancelled", "some_future_status"] {
            let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
            let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
                response: Box::new(placeholder_response("in_progress")),
                sequence_number: 0,
            });
            let _ = t.push_event(&ResponsesStreamEvent::ResponseIncomplete {
                response: Box::new(placeholder_response(status)),
                sequence_number: 0,
            });
            let tail = t.finalize();
            let delta = tail
                .iter()
                .find_map(|e| match e {
                    StreamEvent::MessageDelta { delta, .. } => Some(delta),
                    _ => None,
                })
                .expect("finalize must emit a MessageDelta");
            assert_eq!(
                delta.stop_reason.as_deref(),
                Some("end_turn"),
                "unknown terminal status {status} must map to end_turn, got {:?}",
                delta.stop_reason
            );
        }
    }

    // ── PR-4 · streaming reasoning (G2) ────────────────────────────────

    fn reasoning_delta(item_id: &str, delta: &str, seq: u64) -> ResponsesStreamEvent {
        ResponsesStreamEvent::ResponseReasoningTextDelta {
            item_id: item_id.into(),
            output_index: 0,
            content_index: 0,
            delta: delta.into(),
            sequence_number: seq,
        }
    }

    #[test]
    fn reasoning_text_delta_opens_thinking_block_and_streams() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // First delta opens the thinking block and emits the first fragment.
        let evs = t.push_event(&reasoning_delta("rsn_1", "let me think", 1));
        assert_eq!(evs.len(), 2, "expected start + delta, got {evs:?}");
        assert!(
            matches!(
                &evs[0],
                StreamEvent::ContentBlockStart {
                    index: 0,
                    content_block: ResponseBlock::Thinking { .. }
                }
            ),
            "first event must open a Thinking block, got {:?}",
            evs[0]
        );
        assert!(
            matches!(&evs[1], StreamEvent::ContentBlockDelta { index: 0, delta: BlockDelta::ThinkingDelta { thinking } } if thinking == "let me think"),
            "second event must be a ThinkingDelta, got {:?}",
            evs[1]
        );
        // Subsequent deltas for the same item reuse the open block.
        let evs2 = t.push_event(&reasoning_delta("rsn_1", " more", 2));
        assert_eq!(evs2.len(), 1);
        assert!(
            matches!(&evs2[0], StreamEvent::ContentBlockDelta { index: 0, delta: BlockDelta::ThinkingDelta { thinking } } if thinking == " more")
        );
    }

    #[test]
    fn reasoning_text_done_closes_thinking_block() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&reasoning_delta("rsn_1", "think", 1));
        let evs = t.push_event(&ResponsesStreamEvent::ResponseReasoningTextDone {
            item_id: "rsn_1".into(),
            output_index: 0,
            content_index: 0,
            text: "think".into(),
            sequence_number: 2,
        });
        assert_eq!(evs.len(), 1);
        assert!(matches!(evs[0], StreamEvent::ContentBlockStop { index: 0 }));
        // A second done for the same item must not double-close.
        let evs2 = t.push_event(&ResponsesStreamEvent::ResponseReasoningTextDone {
            item_id: "rsn_1".into(),
            output_index: 0,
            content_index: 0,
            text: "think".into(),
            sequence_number: 3,
        });
        assert!(evs2.is_empty());
    }

    #[test]
    fn multiple_reasoning_items_get_distinct_thinking_blocks() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // First reasoning item.
        let _ = t.push_event(&reasoning_delta("rsn_1", "first", 1));
        let _ = t.push_event(&ResponsesStreamEvent::ResponseReasoningTextDone {
            item_id: "rsn_1".into(),
            output_index: 0,
            content_index: 0,
            text: "first".into(),
            sequence_number: 2,
        });
        // Second reasoning item starts a fresh block (index 1).
        let evs = t.push_event(&reasoning_delta("rsn_2", "second", 3));
        assert!(
            evs.iter().any(|e| matches!(
                e,
                StreamEvent::ContentBlockStart {
                    index: 1,
                    content_block: ResponseBlock::Thinking { .. }
                }
            )),
            "second reasoning item must open block 1, got {evs:?}"
        );
    }

    #[test]
    fn text_after_thinking_opens_text_block_mutually_exclusive() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&reasoning_delta("rsn_1", "reason", 1));
        let _ = t.push_event(&ResponsesStreamEvent::ResponseReasoningTextDone {
            item_id: "rsn_1".into(),
            output_index: 0,
            content_index: 0,
            text: "reason".into(),
            sequence_number: 2,
        });
        // Message item arrives after the thinking block — opens text block 1.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 1,
            item: OutputItem::Message {
                id: "msg_x".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![],
            },
            sequence_number: 0,
        });
        assert!(
            evs.iter().any(|e| matches!(
                e,
                StreamEvent::ContentBlockStart {
                    index: 1,
                    content_block: ResponseBlock::Text { .. }
                }
            )),
            "message item must open text block 1 after thinking, got {evs:?}"
        );
    }

    #[test]
    fn reasoning_after_text_closes_open_text_block() {
        // Reverse mutual-exclusivity direction: a reasoning delta arriving
        // while a text block is open must close the text block first.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_x".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![],
            },
            sequence_number: 0,
        });
        let evs = t.push_event(&reasoning_delta("rsn_1", "think", 1));
        assert!(
            evs.iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockStop { index: 0 })),
            "open text block must be closed before the thinking block, got {evs:?}"
        );
        assert!(
            evs.iter().any(|e| matches!(
                e,
                StreamEvent::ContentBlockStart {
                    index: 1,
                    content_block: ResponseBlock::Thinking { .. }
                }
            )),
            "thinking block must open at index 1, got {evs:?}"
        );
    }

    fn summary_delta(item_id: &str, delta: &str, seq: u64) -> ResponsesStreamEvent {
        ResponsesStreamEvent::ResponseReasoningSummaryTextDelta {
            item_id: item_id.into(),
            output_index: 0,
            summary_index: 0,
            delta: delta.into(),
            sequence_number: seq,
        }
    }

    fn summary_done(item_id: &str, text: &str, seq: u64) -> ResponsesStreamEvent {
        ResponsesStreamEvent::ResponseReasoningSummaryTextDone {
            item_id: item_id.into(),
            output_index: 0,
            summary_index: 0,
            text: text.into(),
            sequence_number: seq,
        }
    }

    /// Collects the thinking text of every `ThinkingDelta` in `events`.
    fn thinking_text(events: &[StreamEvent]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ContentBlockDelta {
                    delta: BlockDelta::ThinkingDelta { thinking },
                    ..
                } => Some(thinking.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn reasoning_summary_delta_opens_thinking_block_and_done_closes() {
        // Summary-only upstreams emit no reasoning_text; the summary delta
        // must open the thinking block and stream its text.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let evs = t.push_event(&summary_delta("rsn_1", "the summary", 1));
        assert_eq!(evs.len(), 2, "expected start + delta, got {evs:?}");
        assert!(
            matches!(
                &evs[0],
                StreamEvent::ContentBlockStart {
                    index: 0,
                    content_block: ResponseBlock::Thinking { .. }
                }
            ),
            "summary delta must open a Thinking block, got {:?}",
            evs[0]
        );
        assert_eq!(thinking_text(&evs), "the summary");
        // A later delta for the same item reuses the open block.
        let evs2 = t.push_event(&summary_delta("rsn_1", " more", 2));
        assert_eq!(evs2.len(), 1);
        assert_eq!(thinking_text(&evs2), " more");
        // `summary_text.done` closes the block it opened.
        let evs3 = t.push_event(&summary_done("rsn_1", "the summary more", 3));
        assert!(
            matches!(evs3.as_slice(), [StreamEvent::ContentBlockStop { index: 0 }]),
            "summary done must close block 0, got {evs3:?}"
        );
        // Finalize must not double-close.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert!(
            !tail
                .iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockStop { .. })),
            "finalize must not re-close a summary-opened block, got {tail:?}"
        );
    }

    #[test]
    fn empty_reasoning_summary_delta_emits_nothing() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let evs = t.push_event(&summary_delta("rsn_1", "", 1));
        assert!(evs.is_empty(), "empty summary delta must emit nothing, got {evs:?}");
        // It must not claim the item either: a raw delta still opens the
        // block afterwards.
        let evs = t.push_event(&reasoning_delta("rsn_1", "raw text", 2));
        assert!(
            matches!(
                evs.first(),
                Some(StreamEvent::ContentBlockStart {
                    index: 0,
                    content_block: ResponseBlock::Thinking { .. }
                })
            ),
            "raw delta must still open the block, got {evs:?}"
        );
        assert_eq!(thinking_text(&evs), "raw text");
    }

    #[test]
    fn raw_then_summary_same_item_emits_only_raw_text() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let first = t.push_event(&reasoning_delta("rsn_1", "raw thought", 1));
        // The summary channel loses the item; its deltas are dropped.
        let evs = t.push_event(&summary_delta("rsn_1", "summary text", 2));
        assert!(
            evs.is_empty(),
            "summary deltas for a raw-owned item must be ignored, got {evs:?}"
        );
        assert_eq!(thinking_text(&first), "raw thought");
        // `summary_text.done` must not close a raw-opened block.
        let evs = t.push_event(&summary_done("rsn_1", "summary text", 3));
        assert!(
            evs.is_empty(),
            "summary done must not close a raw-opened block, got {evs:?}"
        );
        // The raw channel's own done closes it.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseReasoningTextDone {
            item_id: "rsn_1".into(),
            output_index: 0,
            content_index: 0,
            text: "raw thought".into(),
            sequence_number: 4,
        });
        assert!(
            matches!(evs.as_slice(), [StreamEvent::ContentBlockStop { index: 0 }]),
            "raw done must close block 0, got {evs:?}"
        );
    }

    #[test]
    fn summary_then_raw_same_item_emits_only_summary_text() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let first = t.push_event(&summary_delta("rsn_1", "summary text", 1));
        let evs = t.push_event(&reasoning_delta("rsn_1", "raw thought", 2));
        assert!(
            evs.is_empty(),
            "raw deltas for a summary-owned item must be ignored, got {evs:?}"
        );
        assert_eq!(thinking_text(&first), "summary text");
        // The summary channel's done closes it.
        let evs = t.push_event(&summary_done("rsn_1", "summary text", 3));
        assert!(
            matches!(evs.as_slice(), [StreamEvent::ContentBlockStop { index: 0 }]),
            "summary done must close block 0, got {evs:?}"
        );
    }

    #[test]
    fn two_summary_reasoning_items_get_distinct_thinking_blocks() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&summary_delta("rsn_1", "first", 1));
        let _ = t.push_event(&summary_done("rsn_1", "first", 2));
        // A new reasoning item opens a fresh block and closes nothing
        // (the previous one was already closed by its done event).
        let evs = t.push_event(&summary_delta("rsn_2", "second", 3));
        assert!(
            evs.iter().any(|e| matches!(
                e,
                StreamEvent::ContentBlockStart {
                    index: 1,
                    content_block: ResponseBlock::Thinking { .. }
                }
            )),
            "second summary item must open block 1, got {evs:?}"
        );
        assert_eq!(thinking_text(&evs), "second");
    }

    #[test]
    fn reasoning_summary_part_events_are_noops() {
        use crate::responses::SummaryTextContent;

        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseReasoningSummaryPartAdded {
            item_id: "rsn_1".into(),
            output_index: 0,
            summary_index: 0,
            part: SummaryTextContent::SummaryText {
                text: String::new(),
            },
            sequence_number: 1,
        });
        assert!(evs.is_empty(), "summary_part.added must be a no-op, got {evs:?}");
        let evs = t.push_event(&ResponsesStreamEvent::ResponseReasoningSummaryPartDone {
            item_id: "rsn_1".into(),
            output_index: 0,
            summary_index: 0,
            part: SummaryTextContent::SummaryText {
                text: "sum".into(),
            },
            status: None,
            sequence_number: 2,
        });
        assert!(evs.is_empty(), "summary_part.done must be a no-op, got {evs:?}");
    }

    /// P2-9: a completed response carrying only reasoning (no text/tool
    /// items) must finalize as end_turn with no leftover open blocks — the
    /// thinking block is closed and no text block is created.
    #[test]
    fn reasoning_only_completed_emits_end_turn_with_empty_text() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&reasoning_delta("rsn_1", "deep reasoning", 1));
        let _ = t.push_event(&ResponsesStreamEvent::ResponseReasoningTextDone {
            item_id: "rsn_1".into(),
            output_index: 0,
            content_index: 0,
            text: "deep reasoning".into(),
            sequence_number: 2,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize must emit MessageDelta");
        assert_eq!(
            delta.stop_reason.as_deref(),
            Some("end_turn"),
            "reasoning-only completed must be end_turn, got {:?}",
            delta.stop_reason
        );
        // No ContentBlockStart for a text block, and the thinking block was
        // closed by the done event (no stray stop in finalize).
        assert!(
            !tail.iter().any(|e| matches!(
                e,
                StreamEvent::ContentBlockStart {
                    content_block: ResponseBlock::Text { .. },
                    ..
                }
            )),
            "reasoning-only response must not open a text block, got {tail:?}"
        );
    }

    #[test]
    fn finalize_closes_untouched_open_thinking_block() {
        // If `reasoning_text.done` never arrives, finalize must still close
        // the open thinking block (backstop).
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&reasoning_delta("rsn_1", "partial", 1));
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert!(
            tail.iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockStop { index: 0 })),
            "finalize must close the open thinking block, got {tail:?}"
        );
    }

    #[test]
    fn finalize_without_started_emits_nothing() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        assert!(t.finalize().is_empty());
    }

    #[test]
    fn failed_status_emits_error_and_finalizes() {
        // response.failed now surfaces upstream error details instead of
        // mapping silently to end_turn.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let tail = t.push_event(&ResponsesStreamEvent::ResponseFailed {
            response: Box::new(placeholder_response("failed")),
            sequence_number: 0,
        });
        // Must emit an Error event immediately (no end_turn).
        assert!(
            tail.iter().any(|e| matches!(e, StreamEvent::Error { .. })),
            "response.failed must emit Error event"
        );
        assert!(
            !tail
                .iter()
                .any(|e| matches!(e, StreamEvent::MessageDelta { .. })),
            "response.failed must not emit MessageDelta"
        );
        assert!(
            t.finalized,
            "translator must be finalized after response.failed"
        );
        // finalize() should emit nothing.
        let final_events = t.finalize();
        assert!(
            final_events.is_empty(),
            "finalize after response.failed must be empty"
        );
    }

    #[test]
    fn incomplete_status_maps_to_max_tokens() {
        // response.incomplete surfaces as max_tokens so the client
        // knows the response was cut off at the token budget.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseIncomplete {
            response: Box::new(placeholder_response("incomplete")),
            sequence_number: 0,
        });
        let final_events = t.finalize();
        let message_delta = final_events
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize should emit MessageDelta");
        assert_eq!(message_delta.stop_reason.as_deref(), Some("max_tokens"));
    }

    #[test]
    fn multiple_output_items_get_distinct_block_indices() {
        // The Responses stream can emit several output items in
        // parallel (e.g. text + function_call). Each must map to a
        // distinct Anthropic block index, so deltas for output_index=1
        // don't leak into output_index=0's block.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_a".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![OutputContentPart::OutputText {
                    text: String::new(),
                    annotations: None,
                }],
            },
            sequence_number: 0,
        });
        // First block is at index 0.
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockStart { index: 0, .. }
        ));

        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 1,
            item: OutputItem::FunctionCall {
                id: "fc_b".into(),
                call_id: "call_b".into(),
                name: "lookup".into(),
                arguments: "{}".into(),
                status: "in_progress".into(),
            },
            sequence_number: 0,
        });
        // Second block is at index 1, not 0.
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockStart { index: 1, .. }
        ));

        // A delta on output_index=1 must land on block 1.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            item_id: "fc_b".into(),
            output_index: 1,
            delta: "{\"x\":1}".into(),
            sequence_number: 0,
        });
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockDelta { index: 1, .. }
        ));
    }

    #[test]
    fn content_part_added_and_done_events_are_noops() {
        // response.content_part.added / done are not modeled — they
        // must not panic and must not emit extra events. (For now we
        // fold multiple parts into the same block opened by
        // response.output_item.added.)
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseContentPartAdded {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            part: OutputContentPart::OutputText {
                text: String::new(),
                annotations: None,
            },
            sequence_number: 0,
        });
        assert!(evs.is_empty());
        let evs = t.push_event(&ResponsesStreamEvent::ResponseContentPartDone {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            part: OutputContentPart::OutputText {
                text: "full".into(),
                annotations: None,
            },
            sequence_number: 0,
        });
        assert!(evs.is_empty());
    }

    #[test]
    fn finalize_closes_unclosed_blocks() {
        // If the upstream stream ends mid-block (no
        // response.output_item.done), finalize() must still emit
        // content_block_stop for every block we've opened so the
        // client's content block accounting stays balanced.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_a".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![OutputContentPart::OutputText {
                    text: String::new(),
                    annotations: None,
                }],
            },
            sequence_number: 0,
        });
        // Stream ends without done events for this block.
        let final_events = t.finalize();
        let stops: Vec<u32> = final_events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ContentBlockStop { index } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(stops, vec![0]);
        // And the tail must include message_delta + message_stop.
        assert!(matches!(
            final_events.last(),
            Some(StreamEvent::MessageStop)
        ));
    }

    #[test]
    fn unknown_stream_event_does_not_panic_or_emit() {
        // Future Responses API events we haven't modeled fall through
        // to the Unknown variant. The translator must skip them
        // without producing phantom Anthropic events.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let evs = t.push_event(&ResponsesStreamEvent::Unknown);
        assert!(evs.is_empty());
    }

    #[test]
    fn in_progress_event_starts_message_and_captures_id_model() {
        // response.in_progress shares the ResponseCreated arm.
        // It must open the message stream; the id/model capture
        // updates internal state AFTER ensure_started has already
        // emitted MessageStart, so that first event still carries the
        // constructor placeholders — the captured values would surface
        // on later events. We assert MessageStart is emitted exactly
        // once here (the capture path is exercised regardless).
        let mut t = ResponsesStreamTranslator::new("msg_placeholder", "unset");
        let mut resp = placeholder_response("in_progress");
        resp.id = "resp_real".into();
        resp.model = "gpt-5-mini".into();
        let evs = t.push_event(&ResponsesStreamEvent::ResponseInProgress {
            response: Box::new(resp),
            sequence_number: 0,
        });
        assert_eq!(evs.len(), 1);
        assert!(matches!(evs[0], StreamEvent::MessageStart { .. }));
        // A second in_progress must not re-emit MessageStart.
        let evs2 = t.push_event(&ResponsesStreamEvent::ResponseInProgress {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        assert!(evs2.is_empty());
    }

    #[test]
    fn output_text_done_emits_content_block_stop() {
        // response.output_text.done closes the text block
        // by mapping the output_index back to its allocated block and
        // emitting content_block_stop.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_a".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![OutputContentPart::OutputText {
                    text: String::new(),
                    annotations: None,
                }],
            },
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDone {
            item_id: "msg_a".into(),
            output_index: 0,
            content_index: 0,
            text: "done".into(),
            sequence_number: 0,
        });
        // No deltas were sent, so the done text is emitted as a fallback
        // delta before the stop (P1-1: snapshot-only text blocks).
        assert_eq!(evs.len(), 2);
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::TextDelta { .. }
            }
        ));
        assert!(matches!(evs[1], StreamEvent::ContentBlockStop { index: 0 }));
    }

    #[test]
    fn function_call_arguments_done_emits_content_block_stop() {
        // response.function_call_arguments.done closes the tool_use
        // block.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::FunctionCall {
                id: "fc_1".into(),
                call_id: "call_1".into(),
                name: "f".into(),
                arguments: "{}".into(),
                status: "in_progress".into(),
            },
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
            item_id: "fc_1".into(),
            output_index: 0,
            arguments: "{\"x\":1}".into(),
            sequence_number: 0,
        });
        assert_eq!(evs.len(), 1);
        assert!(matches!(evs[0], StreamEvent::ContentBlockStop { index: 0 }));
    }

    #[test]
    fn output_item_done_is_a_noop() {
        // response.output_item.done is redundant with the per-text /
        // per-function-call done events. It must not
        // emit anything on its own.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemDone {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_a".into(),
                role: "assistant".into(),
                status: "completed".into(),
                content: vec![OutputContentPart::OutputText {
                    text: "full".into(),
                    annotations: None,
                }],
            },
            sequence_number: 0,
        });
        assert!(evs.is_empty());
    }

    #[test]
    fn unknown_final_status_defaults_to_end_turn() {
        // A completed/failed/incomplete event whose status string is
        // none of the recognized values still resolves to end_turn via
        // the catch-all arm. We drive this through the
        // ResponseCompleted variant carrying an odd status.
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("some_new_status")),
            sequence_number: 0,
        });
        let final_events = t.finalize();
        let delta = final_events
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize emits MessageDelta");
        assert_eq!(delta.stop_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn output_item_added_with_unknown_content_part_opens_empty_text_block() {
        // A message item whose only content part is an unrecognized type
        // yields an empty-text block (output_item_to_block: the Unknown
        // part is skipped by find_map → unwrap_or_default).
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_u".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![OutputContentPart::Unknown],
            },
            sequence_number: 0,
        });
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            StreamEvent::ContentBlockStart {
                index: 0,
                content_block,
            } => match content_block {
                ResponseBlock::Text { text, .. } => assert!(text.is_empty()),
                _ => panic!("expected empty Text block"),
            },
            _ => panic!("expected ContentBlockStart"),
        }
    }

    #[test]
    fn output_item_added_with_unknown_item_is_ignored() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Unknown,
            sequence_number: 0,
        });
        assert!(evs.is_empty());
        assert!(!t.block_map.contains_key(&0));
    }

    #[test]
    fn unknown_reasoning_item_before_json_message_does_not_create_empty_block() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        let reasoning = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Unknown,
            sequence_number: 0,
        });
        assert!(reasoning.is_empty());

        let start = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 1,
            item: OutputItem::Message {
                id: "msg_json".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![],
            },
            sequence_number: 0,
        });
        assert!(matches!(
            start.as_slice(),
            [StreamEvent::ContentBlockStart {
                index: 0,
                content_block: ResponseBlock::Text { .. }
            }]
        ));

        let delta = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_json".into(),
            output_index: 1,
            content_index: 0,
            delta: r#"{"ok":true,"reason":"done","impossible":false}"#.into(),
            sequence_number: 0,
        });
        assert!(matches!(
            delta.as_slice(),
            [StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::TextDelta { text }
            }] if text == r#"{"ok":true,"reason":"done","impossible":false}"#
        ));
        assert_eq!(t.block_map.len(), 1);
        assert_eq!(t.block_map.get(&1), Some(&0));
        assert!(!t.block_map.contains_key(&0));
    }

    /// T1: P0-1 regression — a stream containing a function_call output
    /// item must produce `stop_reason: "tool_use"` in the final
    /// MessageDelta, even when response.status says "completed". Without
    /// this fix, the translator falls through to the status-based mapping
    /// and emits `end_turn`, causing Claude Code to discard the tool call.
    #[test]
    fn streaming_function_call_response_reports_tool_use_stop_reason() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // Add a function_call output item — no text deltas.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::FunctionCall {
                id: "fc_1".into(),
                call_id: "call_1".into(),
                name: "f".into(),
                arguments: "{}".into(),
                status: "in_progress".into(),
            },
            sequence_number: 0,
        });
        // Push an arguments delta so the block gets a delta event.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            item_id: "fc_1".into(),
            output_index: 0,
            delta: "{\"x\":1}".into(),
            sequence_number: 0,
        });
        // Stream completes with status "completed".
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let message_delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize should emit MessageDelta");
        assert_eq!(
            message_delta.stop_reason.as_deref(),
            Some("tool_use"),
            "function_call stream must report tool_use, not end_turn"
        );
    }

    /// T3: P0-3 regression — Copilot sometimes sends
    /// `function_call_arguments.delta` / `.done` with a *different*
    /// `output_index` than the `output_item.added` used. The translator
    /// must route by `item_id` via `fc_item_index`, not by the raw
    /// `output_index` on the delta/done event.
    #[test]
    fn function_call_args_with_mismatched_output_index_routes_by_item_id() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // Add a function_call with output_index=0, item_id="fc_1".
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::FunctionCall {
                id: "fc_1".into(),
                call_id: "call_1".into(),
                name: "f".into(),
                arguments: "{}".into(),
                status: "in_progress".into(),
            },
            sequence_number: 0,
        });
        // Delta arrives with output_index=1 (mismatched!) but correct
        // item_id. Must route to block 0, not create a phantom block 1.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            item_id: "fc_1".into(),
            output_index: 1,
            delta: "{\"x\":1}".into(),
            sequence_number: 0,
        });
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::InputJsonDelta { .. },
            } => {}
            other => panic!("expected delta on block 0, got {other:?}"),
        }
        // Done also arrives with mismatched output_index=1.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
            item_id: "fc_1".into(),
            output_index: 1,
            arguments: "{\"x\":1}".into(),
            sequence_number: 0,
        });
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            StreamEvent::ContentBlockStop { index: 0 } => {}
            other => panic!("expected stop on block 0, got {other:?}"),
        }
        // Finalize should not emit any extra content_block_stop (block 0
        // already closed, and no phantom block 1 exists).
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let stops: Vec<&StreamEvent> = tail
            .iter()
            .filter(|e| matches!(e, StreamEvent::ContentBlockStop { .. }))
            .collect();
        assert!(stops.is_empty(), "no extra stops after finalize: {stops:?}");
    }

    /// T5 (responses_stream.rs): P0-5 regression — `response.created` with
    /// `"usage": null` must not prevent finalization. The translator
    /// should produce default-zero usage rather than erroring.
    #[test]
    fn response_created_with_null_usage_decodes_and_finalizes_cleanly() {
        // Build a response.created event with None usage (simulates the
        // JSON `"usage": null` case which deserializes to Option::None).
        let resp = ResponsesResponse {
            id: "resp_n".into(),
            object: "response".into(),
            created_at: 0,
            model: "gpt-5".into(),
            status: "in_progress".into(),
            output: vec![],
            incomplete_details: None,
            usage: None,
            extra: json!({}),
        };
        let mut t = ResponsesStreamTranslator::new("msg_n", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(resp),
            sequence_number: 0,
        });
        // A text block so finalize has something to emit.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_x".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![OutputContentPart::OutputText {
                    text: String::new(),
                    annotations: None,
                }],
            },
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            delta: "hello".into(),
            sequence_number: 0,
        });
        // Complete with a response that ALSO has None usage.
        let complete_resp = ResponsesResponse {
            id: "resp_n".into(),
            object: "response".into(),
            created_at: 0,
            model: "gpt-5".into(),
            status: "completed".into(),
            output: vec![],
            incomplete_details: None,
            usage: None,
            extra: json!({}),
        };
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(complete_resp),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let message_delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, usage } => Some((delta, usage)),
                _ => None,
            })
            .expect("finalize should emit MessageDelta");
        // stop_reason defaults to "end_turn" for completed status
        assert_eq!(message_delta.0.stop_reason.as_deref(), Some("end_turn"));
        // usage should be Some with default values when upstream usage is None
        let usage = message_delta
            .1
            .as_ref()
            .expect("usage should be Some, not None");
        assert_eq!(usage.input_tokens, 0);
        assert_eq!(usage.output_tokens, 0);
    }

    /// T6: P1-1 regression — text blocks that only carry content on the
    /// `output_text.done` event (no `output_text.delta` in between) must
    /// emit the done text as a fallback delta. Without this fix the client
    /// sees an empty content block because the start block was intentionally
    /// seeded empty (db0e67b) and no delta ever arrived.
    #[test]
    fn text_block_without_deltas_emits_done_text_as_fallback_delta() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // Open a text output item with a snapshot (seeded empty).
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_x".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![OutputContentPart::OutputText {
                    text: "snapshot".into(),
                    annotations: None,
                }],
            },
            sequence_number: 0,
        });
        // NO deltas — only the done event carrying the full text.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDone {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            text: "Hello from done".into(),
            sequence_number: 0,
        });
        // Must emit a fallback text delta before the stop.
        assert_eq!(evs.len(), 2);
        match &evs[0] {
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::TextDelta { text },
            } => {
                assert_eq!(text, "Hello from done");
            }
            other => panic!("expected fallback text delta on block 0, got {other:?}"),
        }
        match &evs[1] {
            StreamEvent::ContentBlockStop { index: 0 } => {}
            other => panic!("expected stop on block 0, got {other:?}"),
        }
        // Finalize must not emit an extra delta or stop for this block.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert!(!tail
            .iter()
            .any(|e| matches!(e, StreamEvent::ContentBlockStop { .. })));
        assert!(!tail
            .iter()
            .any(|e| matches!(e, StreamEvent::ContentBlockDelta { .. })));
    }

    /// T8: P1-5 — a `text.done` event for an output_index that was never
    /// opened by `output_item.added` must be silently ignored (not create
    /// a phantom block via allocate_block).
    #[test]
    fn done_event_for_unseen_output_index_is_ignored() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // Send text.done for index 0 without any prior output_item.added
        // or text.delta — should not allocate a phantom block.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDone {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            text: "orphan text".into(),
            sequence_number: 0,
        });
        assert!(
            evs.is_empty(),
            "must not emit events for unseen output_index"
        );
        // Complete and finalize: must not emit a stop for index 0 either.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert!(!tail
            .iter()
            .any(|e| matches!(e, StreamEvent::ContentBlockStop { .. })));
    }

    /// T9: P1-5 — a `function_call_arguments.done` with an item_id that
    /// was never registered (no prior `output_item.added` for that fc
    /// item) must not allocate a phantom block via block_map.
    #[test]
    fn fc_args_done_with_unknown_item_id_does_not_allocate_phantom() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // Send function_call_arguments.done for an item_id unseen.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
            item_id: "unknown_fc".into(),
            output_index: 0,
            arguments: "{}".into(),
            sequence_number: 0,
        });
        assert!(
            evs.is_empty(),
            "must not emit events for unknown fc item_id"
        );
        // Finalize: must not emit a stop for the phantom block.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert!(!tail
            .iter()
            .any(|e| matches!(e, StreamEvent::ContentBlockStop { .. })));
    }

    /// T15: P1-G — calling finalize() after an Error event has already
    /// set finalized=true must return an empty vec (no message_delta or
    /// message_stop re-emitted).
    #[test]
    fn finalize_after_error_event_emits_nothing() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        // Push an Error event — this sets finalized=true and stores the
        // raw error payload. The returned StreamEvents contain only
        // whatever ensure_started emitted (message_start if first event).
        let _ = t.push_event(&ResponsesStreamEvent::Error {
            code: Some("server_error".into()),
            message: Some("upstream is overloaded".into()),
            param: None,
            extra: serde_json::Value::default(),
            sequence_number: 0,
        });
        // finalize() should notice finalized=true and return empty.
        let tail = t.finalize();
        assert!(
            tail.is_empty(),
            "finalize after error must be a no-op, got {} events",
            tail.len()
        );
    }

    /// T16: P1-G — calling finalize() twice is idempotent; the second
    /// call returns an empty vec.
    #[test]
    fn finalize_called_twice_emits_nothing_second_time() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        // Prime the translator with real events so the first finalize
        // produces output.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let first = t.finalize();
        assert!(!first.is_empty(), "first finalize must emit events");
        let second = t.finalize();
        assert!(
            second.is_empty(),
            "second finalize must be a no-op, got {} events",
            second.len()
        );
    }

    /// T20: P1-1 — in a multi-part output item, once ANY part receives a
    /// text delta (`deltas_seen` is keyed by `block_idx`, not
    /// `content_index`), the done event for other parts must NOT emit a
    /// fallback delta. This pins the current invariant — the translator
    /// treats the entire output item as a single Anthropic content block
    /// and does not track per-part delta state.
    #[test]
    fn multipart_item_snapshot_fallback_invariant() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // Add a multi-part output item (2 text parts).
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_x".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![
                    OutputContentPart::OutputText {
                        text: String::new(),
                        annotations: None,
                    },
                    OutputContentPart::OutputText {
                        text: String::new(),
                        annotations: None,
                    },
                ],
            },
            sequence_number: 0,
        });
        // Part 0 receives a delta — marks deltas_seen for the block.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            delta: "delta from part 0".into(),
            sequence_number: 0,
        });
        assert_eq!(evs.len(), 1);
        assert!(
            matches!(&evs[0], StreamEvent::ContentBlockDelta { index: 0, .. }),
            "expected delta for block 0"
        );

        // Part 1's done event — since deltas_seen already contains the
        // block index (set by part 0's delta), the done text must NOT
        // emit a second fallback ContentBlockDelta.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDone {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 1,
            text: "done text from part 1".into(),
            sequence_number: 0,
        });
        // Must NOT contain a delta; only the stop is allowed.
        assert!(
            !evs.iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockDelta { .. })),
            "part 1 done must not emit a fallback delta when deltas_seen is set"
        );
        // Should emit ContentBlockStop (first close of the block).
        assert!(
            evs.iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockStop { index: 0 })),
            "part 1 done should close block 0"
        );

        // Part 0's done event — block already closed, no output.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDone {
            item_id: "msg_x".into(),
            output_index: 0,
            content_index: 0,
            text: "done text from part 0".into(),
            sequence_number: 0,
        });
        assert!(
            evs.is_empty(),
            "part 0 done must not emit anything when block is already closed"
        );

        // Finalize produces MessageDelta + MessageStop (no extra stop).
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(placeholder_response("completed")),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert!(
            !tail
                .iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockStop { .. })),
            "finalize must not emit extra content_block_stop"
        );
    }

    /// T23: Error event with missing or nested `message` field still
    /// produces a terminating error event instead of panicking or being
    /// silently dropped.
    #[test]
    fn error_event_with_missing_or_nested_message_still_terminates() {
        use serde_json::json;
        // Fixture 1: top-level message present.
        let ev = serde_json::from_value::<ResponsesStreamEvent>(json!({
            "type": "error",
            "message": "oops",
        }))
        .unwrap();
        assert!(
            matches!(&ev, ResponsesStreamEvent::Error { code, message, extra, .. }
                     if code.is_none() && message.as_deref() == Some("oops") && extra.is_object())
        );

        // Fixture 2: nested error.message.
        let ev = serde_json::from_value::<ResponsesStreamEvent>(json!({
            "type": "error",
            "error": {"message": "nested"},
        }))
        .unwrap();
        assert!(
            matches!(&ev, ResponsesStreamEvent::Error { code, message, .. }
                     if code.is_none() && message.is_none())
        );
        // The nested message is accessible via extra.error.message.
        if let ResponsesStreamEvent::Error { extra, .. } = &ev {
            let nested = extra["error"]["message"].as_str().unwrap_or("");
            assert_eq!(nested, "nested", "nested error.message should be in extra");
        }

        // Fixture 3: empty body — no message at all.
        let ev = serde_json::from_value::<ResponsesStreamEvent>(json!({
            "type": "error",
        }))
        .unwrap();
        assert!(
            matches!(&ev, ResponsesStreamEvent::Error { code, message, .. }
                     if code.is_none() && message.is_none())
        );

        // Now run through the translator and verify all three produce a
        // terminating error event.
        for fixture in [
            json!({"type":"error","message":"oops"}),
            json!({"type":"error","error":{"message":"nested"}}),
            json!({"type":"error"}),
        ] {
            let ev = serde_json::from_value::<ResponsesStreamEvent>(fixture).unwrap();
            let mut t = ResponsesStreamTranslator::new("msg_t23", "gpt-4o");
            let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
                response: Box::new(placeholder_response("in_progress")),
                sequence_number: 0,
            });
            let out = t.push_event(&ev);
            // The translator should set finalized = true, clear
            // final_stop_reason so finalize emits nothing, and emit
            // a StreamEvent::Error.
            assert!(
                t.finalized,
                "translator must be finalized after error event"
            );
            assert!(
                t.final_stop_reason.is_none(),
                "final_stop_reason must be cleared"
            );
            // finalize() should emit nothing.
            let tail = t.finalize();
            assert!(
                tail.iter()
                    .all(|e| !matches!(e, StreamEvent::MessageDelta { .. })),
                "finalize must not emit message_delta after error"
            );
            // The output must contain a StreamEvent::Error.
            assert!(
                out.iter().any(|e| matches!(e, StreamEvent::Error { .. })),
                "output must contain error event"
            );
        }
    }

    /// T24: response.failed event surfaces error details as an Error event
    /// instead of being silently mapped to end_turn.
    #[test]
    fn response_failed_event_surfaces_error_details_not_end_turn() {
        let mut t = ResponsesStreamTranslator::new("msg_t24", "gpt-4o");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        // Build a failed response with error details in extra.
        let mut failed_resp = placeholder_response("failed");
        failed_resp.extra = json!({"error": {"code": "rate_limited", "message": "too fast"}});

        let out = t.push_event(&ResponsesStreamEvent::ResponseFailed {
            response: Box::new(failed_resp),
            sequence_number: 0,
        });

        // Must emit an Error event (not end_turn).
        assert!(
            out.iter().any(|e| matches!(e, StreamEvent::Error { .. })),
            "response.failed must emit an Error event"
        );
        // Must NOT emit end_turn semantics — no message_delta.
        assert!(
            !out.iter()
                .any(|e| matches!(e, StreamEvent::MessageDelta { .. })),
            "response.failed must not emit message_delta"
        );
        // Finalized flag must be set.
        assert!(
            t.finalized,
            "translator must be finalized after response.failed"
        );
        // final_stop_reason must be cleared.
        assert!(
            t.final_stop_reason.is_none(),
            "final_stop_reason must be cleared after response.failed"
        );

        // Verify the error payload.
        let error_ev = out
            .iter()
            .find(|e| matches!(e, StreamEvent::Error { .. }))
            .unwrap();
        let StreamEvent::Error { error } = error_ev else {
            unreachable!()
        };
        assert_eq!(error["type"], "upstream_error");
        assert_eq!(error["message"], "too fast");
        assert_eq!(error["code"], "rate_limited");
    }

    /// T24b: response.failed without error details still emits an Error
    /// event with a fallback message.
    #[test]
    fn response_failed_without_error_details_uses_fallback_message() {
        let mut t = ResponsesStreamTranslator::new("msg_t24b", "gpt-4o");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        let out = t.push_event(&ResponsesStreamEvent::ResponseFailed {
            response: Box::new(placeholder_response("failed")),
            sequence_number: 0,
        });

        assert!(
            out.iter().any(|e| matches!(e, StreamEvent::Error { .. })),
            "response.failed must emit Error event even without error details"
        );
        assert!(t.finalized, "translator must be finalized");
    }

    /// A1: with `server.expose_upstream_details=false`, an in-stream error frame
    /// carries no upstream text (message and code both become generic wording).
    #[test]
    fn error_frames_hide_upstream_text_when_details_are_not_exposed() {
        let mut t = ResponsesStreamTranslator::new("msg_a1", "gpt-4o");
        t.set_expose_upstream_details(false);
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });

        // response.failed branch
        let mut failed_resp = placeholder_response("failed");
        failed_resp.extra = json!({"error": {"code": "rate_limited", "message": "too fast"}});
        let out = t.push_event(&ResponsesStreamEvent::ResponseFailed {
            response: Box::new(failed_resp),
            sequence_number: 0,
        });
        let error_ev = out
            .iter()
            .find(|e| matches!(e, StreamEvent::Error { .. }))
            .unwrap();
        let StreamEvent::Error { error } = error_ev else {
            unreachable!()
        };
        assert_eq!(error["type"], "upstream_error");
        assert_eq!(
            error["message"],
            crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE
        );
        assert!(
            error.get("code").is_none(),
            "the upstream code is upstream text too and must not appear: {error}"
        );

        // error branch
        let mut t2 = ResponsesStreamTranslator::new("msg_a1b", "gpt-4o");
        t2.set_expose_upstream_details(false);
        let out = t2.push_event(&ResponsesStreamEvent::Error {
            code: Some("server_error".into()),
            message: Some("upstream is overloaded".into()),
            param: None,
            extra: json!({}),
            sequence_number: 0,
        });
        let error_ev = out
            .iter()
            .find(|e| matches!(e, StreamEvent::Error { .. }))
            .unwrap();
        let StreamEvent::Error { error } = error_ev else {
            unreachable!()
        };
        assert_eq!(
            error["message"],
            crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE
        );
        assert!(error.get("code").is_none(), "{error}");
    }

    /// T21: P2-2 — a text delta for an output_index that was never opened
    /// (no prior output_item.added) must be silently ignored. Without this
    /// guard, the translator would allocate a phantom block via block_map.
    /// Note: ensure_started() still fires a MessageStart, so the output
    /// may contain that; what matters is no block-level event.
    #[test]
    fn output_text_delta_with_unseen_output_index_emits_nothing() {
        let mut t = ResponsesStreamTranslator::new("msg_x", "gpt-5");
        // No output_item.added → block_map is empty.
        let out = t.push_event(&ResponsesStreamEvent::ResponseOutputTextDelta {
            item_id: "msg_1".into(),
            output_index: 99,
            content_index: 0,
            delta: "orphan".into(),
            sequence_number: 0,
        });
        assert!(
            !out.iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockDelta { .. })),
            "must not emit a content_block_delta for unseen output_index; got {out:?}"
        );
    }

    /// T22: P2-2 — a function_call_arguments delta for an item_id that was
    /// never registered (no prior output_item.added for that fc item) must
    /// not allocate a phantom block via block_map.
    #[test]
    fn function_call_arguments_delta_with_unknown_item_id_emits_nothing() {
        let mut t = ResponsesStreamTranslator::new("msg_x", "gpt-5");
        // Both fc_item_index miss AND output_index miss.
        let out = t.push_event(&ResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            item_id: "fc_unknown".into(),
            output_index: 42,
            delta: "{}".into(),
            sequence_number: 0,
        });
        assert!(
            !out.iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockDelta { .. })),
            "must not emit a content_block_delta for unknown item_id; got {out:?}"
        );
    }

    // ── PR-5 · refusal (streaming) ───────────────────────────────────

    /// PR-5 (G3/G4 streaming): a `response.refusal.delta` stream must
    /// land on the same text block as the message item that opens it,
    /// delivered as a TextDelta (Anthropic has no refusal-specific
    /// delta type). The downstream stop_reason is decided by the
    /// `response.incomplete` event's `incomplete_details.reason` —
    /// `content_filter` flips finalize to `refusal`.
    #[test]
    fn refusal_delta_routes_through_text_block_as_text_delta() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        // Message item opens a text block.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_r".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![],
            },
            sequence_number: 0,
        });
        // Refusal delta lands on the same block as text delta.
        let evs = t.push_event(&ResponsesStreamEvent::ResponseRefusalDelta {
            item_id: "msg_r".into(),
            output_index: 0,
            content_index: 0,
            delta: "no".into(),
            sequence_number: 1,
        });
        assert_eq!(evs.len(), 1);
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::TextDelta { ref text }
            } if text == "no"
        ));
    }

    /// PR-5: `response.refusal.done` closes the text block; if no delta
    /// preceded it, the done text is emitted as a fallback delta so the
    /// client doesn't see an empty block (parity with `output_text.done`).
    #[test]
    fn refusal_done_with_no_delta_emits_fallback_then_stop() {
        let mut t = ResponsesStreamTranslator::new("msg_1", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseOutputItemAdded {
            output_index: 0,
            item: OutputItem::Message {
                id: "msg_r".into(),
                role: "assistant".into(),
                status: "in_progress".into(),
                content: vec![],
            },
            sequence_number: 0,
        });
        let evs = t.push_event(&ResponsesStreamEvent::ResponseRefusalDone {
            item_id: "msg_r".into(),
            output_index: 0,
            content_index: 0,
            refusal: "I cannot help with that.".into(),
            sequence_number: 1,
        });
        assert_eq!(evs.len(), 2, "expected fallback delta + stop, got {evs:?}");
        assert!(matches!(
            evs[0],
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::TextDelta { ref text }
            } if text == "I cannot help with that."
        ));
        assert!(matches!(evs[1], StreamEvent::ContentBlockStop { index: 0 }));
        // finalize must not double-close.
        let _ = t.push_event(&ResponsesStreamEvent::ResponseIncomplete {
            response: Box::new({
                let mut r = placeholder_response("incomplete");
                r.incomplete_details = Some(IncompleteDetails {
                    reason: Some("content_filter".into()),
                });
                r
            }),
            sequence_number: 0,
        });
        let tail = t.finalize();
        assert!(
            !tail
                .iter()
                .any(|e| matches!(e, StreamEvent::ContentBlockStop { .. })),
            "finalize must not re-close the refusal block"
        );
        // refusal stop_reason comes from the incomplete_details path.
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .expect("finalize must emit MessageDelta");
        assert_eq!(delta.stop_reason.as_deref(), Some("refusal"));
    }

    // ── PR-6b · output_tokens_details.thinking_tokens (Responses stream) ──

    /// PR-6b (Responses stream): the final MessageDelta's usage must
    /// carry `output_tokens_details.thinking_tokens` when the upstream
    /// returned `output_tokens_details.reasoning_tokens`, and must
    /// omit the field entirely when absent or zero.
    #[test]
    fn responses_stream_propagates_reasoning_tokens_as_thinking_tokens() {
        use crate::responses::OutputTokensDetails;

        // (a) reasoning_tokens present → thinking_tokens surfaced.
        let mut t = ResponsesStreamTranslator::new("msg_s", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let mut resp = placeholder_response("completed");
        resp.usage = Some(ResponsesUsage {
            input_tokens: 10,
            output_tokens: 50,
            total_tokens: 60,
            input_tokens_details: None,
            output_tokens_details: Some(OutputTokensDetails {
                reasoning_tokens: 21,
            }),
            service_tier: None,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(resp),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { usage, .. } => usage.as_ref(),
                _ => None,
            })
            .expect("finalize must emit MessageDelta with usage");
        let details = delta
            .output_tokens_details
            .as_ref()
            .expect("reasoning_tokens>0 must surface output_tokens_details");
        assert_eq!(details["thinking_tokens"], 21);
        assert!(
            details.get("reasoning_tokens").is_none(),
            "OpenAI read key must not leak; got {details}"
        );

        // (b) output_tokens_details absent → field absent.
        let mut t = ResponsesStreamTranslator::new("msg_s", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let mut resp = placeholder_response("completed");
        resp.usage = Some(ResponsesUsage {
            input_tokens: 10,
            output_tokens: 50,
            total_tokens: 60,
            input_tokens_details: None,
            output_tokens_details: None,
            service_tier: None,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(resp),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { usage, .. } => usage.as_ref(),
                _ => None,
            })
            .expect("finalize must emit MessageDelta");
        assert!(
            delta.output_tokens_details.is_none(),
            "no output_tokens_details → must be absent"
        );

        // (c) reasoning_tokens == 0 → field absent (Some(0) changes wire shape).
        let mut t = ResponsesStreamTranslator::new("msg_s", "gpt-5");
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCreated {
            response: Box::new(placeholder_response("in_progress")),
            sequence_number: 0,
        });
        let mut resp = placeholder_response("completed");
        resp.usage = Some(ResponsesUsage {
            input_tokens: 10,
            output_tokens: 50,
            total_tokens: 60,
            input_tokens_details: None,
            output_tokens_details: Some(OutputTokensDetails {
                reasoning_tokens: 0,
            }),
            service_tier: None,
        });
        let _ = t.push_event(&ResponsesStreamEvent::ResponseCompleted {
            response: Box::new(resp),
            sequence_number: 0,
        });
        let tail = t.finalize();
        let delta = tail
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { usage, .. } => usage.as_ref(),
                _ => None,
            })
            .expect("finalize must emit MessageDelta");
        assert!(
            delta.output_tokens_details.is_none(),
            "reasoning_tokens==0 → must be absent"
        );
    }
}
