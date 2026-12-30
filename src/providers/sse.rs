//! Shared transport machinery for adapters that turn an upstream SSE byte
//! stream into Anthropic SSE bytes.
//!
//! Only framing, buffering, EOF/error handling and Anthropic event encoding
//! live here. Each protocol adapter supplies an [`AnthropicSsePipeline`] that
//! owns its translator and its own terminal-event / error-frame policy.

use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::{Buf, Bytes, BytesMut};
use futures_util::Stream;

use crate::anthropic::StreamEvent;
use crate::error::ProxyError;

/// What a pipeline wants the driver to do after handling one `data:` payload.
pub(crate) enum SseStep {
    /// Keep reading the upstream stream.
    Continue,
    /// End the stream now. The pipeline has already queued any final events,
    /// and the driver must not call [`AnthropicSsePipeline::on_eof`].
    Stop,
}

/// Protocol-specific behaviour for [`AnthropicSseDriver`].
pub(crate) trait AnthropicSsePipeline {
    /// Handle one non-empty trimmed `data:` payload and enqueue zero or more
    /// encoded Anthropic events.
    ///
    /// Return [`SseStep::Stop`] when the stream is finished or abandoned;
    /// the driver suppresses `on_eof` because Stop means "already finalized".
    fn on_data(&mut self, payload: &str, out: &mut VecDeque<Bytes>) -> SseStep;

    /// The upstream ended cleanly. Finalize any remaining translator state.
    fn on_eof(&mut self, out: &mut VecDeque<Bytes>);
}

/// Drives an upstream byte stream through an [`AnthropicSsePipeline`] and
/// yields encoded Anthropic SSE frames.
pub(crate) struct AnthropicSseDriver<S, P> {
    inner: S,
    pipeline: P,
    pending: BytesMut,
    output_buffer: VecDeque<Bytes>,
    finished: bool,
}

impl<S, P> AnthropicSseDriver<S, P>
where
    P: AnthropicSsePipeline,
{
    pub(crate) fn new(inner: S, pipeline: P) -> Self {
        Self {
            inner,
            pipeline,
            pending: BytesMut::new(),
            output_buffer: VecDeque::new(),
            finished: false,
        }
    }

    pub(crate) fn pipeline_mut(&mut self) -> &mut P {
        &mut self.pipeline
    }

    fn process_lines(&mut self) {
        loop {
            let Some(pos) = self.pending.iter().position(|&b| b == b'\n') else {
                break;
            };
            let line_bytes = self.pending.split_to(pos);
            self.pending.advance(1); // consume the '\n'
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches('\r');
            let Some(rest) = line.strip_prefix("data:") else {
                continue;
            };
            let payload = rest.trim();
            if payload.is_empty() {
                continue;
            }
            if let SseStep::Stop =
                self.pipeline
                    .on_data(payload, &mut self.output_buffer)
            {
                self.finished = true;
                return;
            }
        }
    }
}

impl<S, P, E> Stream for AnthropicSseDriver<S, P>
where
    S: Stream<Item = std::result::Result<Bytes, E>> + Unpin,
    P: AnthropicSsePipeline + Unpin,
    E: Into<ProxyError>,
{
    type Item = std::result::Result<Bytes, ProxyError>;


    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        if let Some(b) = this.output_buffer.pop_front() {
            return Poll::Ready(Some(Ok(b)));
        }
        if this.finished {
            return Poll::Ready(None);
        }

        loop {
            match Pin::new(&mut this.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    this.pending.extend_from_slice(&chunk);
                    this.process_lines();
                    if let Some(b) = this.output_buffer.pop_front() {
                        return Poll::Ready(Some(Ok(b)));
                    }
                    if this.finished {
                        return Poll::Ready(None);
                    }
                    continue;
                }
                Poll::Ready(Some(Err(e))) => {
                    this.finished = true;
                    return Poll::Ready(Some(Err(e.into())));
                }
                Poll::Ready(None) => {
                    this.pipeline.on_eof(&mut this.output_buffer);
                    this.finished = true;
                    if let Some(b) = this.output_buffer.pop_front() {
                        return Poll::Ready(Some(Ok(b)));
                    }
                    return Poll::Ready(None);
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

/// Encode one Anthropic SSE event in the wire format clients expect.
pub(crate) fn encode_anthropic_event(ev: &StreamEvent) -> Bytes {
    let payload = serde_json::to_string(ev).unwrap_or_default();
    Bytes::from(format!(
        "event: {}\ndata: {}\n\n",
        anthropic_event_name(ev),
        payload
    ))
}

/// The SSE `event:` name for each Anthropic event variant.
pub(crate) fn anthropic_event_name(ev: &StreamEvent) -> &'static str {
    match ev {
        StreamEvent::MessageStart { .. } => "message_start",
        StreamEvent::ContentBlockStart { .. } => "content_block_start",
        StreamEvent::Ping => "ping",
        StreamEvent::ContentBlockDelta { .. } => "content_block_delta",
        StreamEvent::ContentBlockStop { .. } => "content_block_stop",
        StreamEvent::MessageDelta { .. } => "message_delta",
        StreamEvent::MessageStop => "message_stop",
        StreamEvent::Error { .. } => "error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::{BlockDelta, MessageDeltaPayload, MessagesResponse, ResponseBlock};
    use futures_util::stream::{self, StreamExt};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct PipelineLog {
        calls: Vec<String>,
        eofs: usize,
    }

    struct RecordingPipeline {
        log: Arc<Mutex<PipelineLog>>,
    }

    impl RecordingPipeline {
        fn new() -> (Self, Arc<Mutex<PipelineLog>>) {
            let log = Arc::new(Mutex::new(PipelineLog::default()));
            (Self { log: log.clone() }, log)
        }
    }

    impl AnthropicSsePipeline for RecordingPipeline {
        fn on_data(&mut self, payload: &str, out: &mut VecDeque<Bytes>) -> SseStep {
            self.log.lock().unwrap().calls.push(payload.to_string());
            if payload == "stop" {
                out.push_back(Bytes::from_static(b"stopped"));
                return SseStep::Stop;
            }
            out.push_back(Bytes::from(format!("out:{payload}")));
            SseStep::Continue
        }

        fn on_eof(&mut self, out: &mut VecDeque<Bytes>) {
            self.log.lock().unwrap().eofs += 1;
            out.push_back(Bytes::from_static(b"eof-1"));
            out.push_back(Bytes::from_static(b"eof-2"));
        }
    }

    fn poll_driver<S, P>(driver: &mut AnthropicSseDriver<S, P>) -> Poll<Option<std::result::Result<Bytes, ProxyError>>>
    where
        S: Stream<Item = reqwest::Result<Bytes>> + Unpin,
        P: AnthropicSsePipeline + Unpin,
    {
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = Context::from_waker(waker);
        Pin::new(driver).poll_next(&mut cx)
    }

    fn transport_error() -> reqwest::Error {
        reqwest::Client::new()
            .get("http://[invalid")
            .build()
            .unwrap_err()
    }

    #[test]
    fn encode_anthropic_event_pins_wire_format() {
        assert_eq!(
            encode_anthropic_event(&StreamEvent::Ping),
            Bytes::from_static(b"event: ping\ndata: {\"type\":\"ping\"}\n\n")
        );
    }

    #[test]
    fn anthropic_event_names_cover_all_variants() {
        let message = MessagesResponse {
            id: "m".to_string(),
            kind: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![],
            model: "model".to_string(),
            stop_reason: None,
            stop_sequence: None,
            stop_details: None,
            container: None,
            usage: Default::default(),
            extra: Default::default(),
        };
        let events = [
            StreamEvent::MessageStart { message },
            StreamEvent::ContentBlockStart {
                index: 0,
                content_block: ResponseBlock::Text {
                    text: String::new(),
                    citations: None,
                },
            },
            StreamEvent::Ping,
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::TextDelta {
                    text: "x".to_string(),
                },
            },
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::MessageDelta {
                delta: MessageDeltaPayload {
                    stop_reason: None,
                    stop_sequence: None,
                    stop_details: None,
                    container: None,
                },
                usage: None,
            },
            StreamEvent::MessageStop,
            StreamEvent::Error { error: json!({}) },
        ];

        assert_eq!(
            events.iter().map(anthropic_event_name).collect::<Vec<_>>(),
            vec![
                "message_start",
                "content_block_start",
                "ping",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
                "error",
            ]
        );
    }

    #[tokio::test]
    async fn driver_splits_lines_and_normalizes_payloads() {
        let chunks: Vec<reqwest::Result<Bytes>> = vec![
            Ok(Bytes::from_static(b"data: al")),
            Ok(Bytes::from_static(
                b"pha\nevent: ignored\n: comment\nid: 1\n",
            )),
            Ok(Bytes::from_static(b"data: one\r\ndata: two\n")),
            Ok(Bytes::from_static(b"data:   padded  \n\n\n")),
            Ok(Bytes::from_static(b"data:\ndata:   \n")),
            Ok(Bytes::from_static(b"data: \xff\n")),
        ];
        let (pipeline, log) = RecordingPipeline::new();
        let mut driver = AnthropicSseDriver::new(stream::iter(chunks), pipeline);

        let items: Vec<std::result::Result<Bytes, ProxyError>> = (&mut driver).collect().await;
        let rendered: Vec<String> = items
            .into_iter()
            .map(|item| {
                String::from_utf8(item.unwrap().to_vec()).unwrap()
            })
            .collect();
        assert_eq!(
            rendered,
            vec!["out:alpha", "out:one", "out:two", "out:padded", "out:\u{FFFD}", "eof-1", "eof-2"]
        );
        let log = log.lock().unwrap();
        assert_eq!(
            log.calls,
            vec!["alpha", "one", "two", "padded", "\u{FFFD}"]
        );
        assert_eq!(log.eofs, 1);
    }

    #[test]
    fn driver_drains_buffered_output_before_polling_inner_again() {
        let polls = Arc::new(AtomicUsize::new(0));
        let polls_inner = polls.clone();
        let mut step = 0;
        let inner = stream::poll_fn(move |_cx| {
            polls_inner.fetch_add(1, Ordering::SeqCst);
            step += 1;
            match step {
                1 => Poll::Ready(Some(Ok::<_, reqwest::Error>(Bytes::from_static(
                    b"data: a\ndata: b\n",
                )))),
                2 => Poll::Ready(Some(Ok::<_, reqwest::Error>(Bytes::from_static(
                    b"data: c\n",
                )))),
                _ => Poll::Ready(None),
            }
        });
        let (pipeline, log) = RecordingPipeline::new();
        let mut driver = AnthropicSseDriver::new(inner, pipeline);

        let mut next = || match poll_driver(&mut driver) {
            Poll::Ready(Some(Ok(b))) => {
                Some(String::from_utf8(b.to_vec()).unwrap())
            }
            other => panic!("expected event, got {other:?}"),
        };
        assert_eq!(next(), Some("out:a".to_string()));
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert_eq!(next(), Some("out:b".to_string()));
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert_eq!(next(), Some("out:c".to_string()));
        assert_eq!(polls.load(Ordering::SeqCst), 2);
        assert_eq!(next(), Some("eof-1".to_string()));
        assert_eq!(polls.load(Ordering::SeqCst), 3);
        assert_eq!(next(), Some("eof-2".to_string()));
        assert_eq!(polls.load(Ordering::SeqCst), 3);
        assert!(matches!(poll_driver(&mut driver), Poll::Ready(None)));
        assert_eq!(polls.load(Ordering::SeqCst), 3);

        let log = log.lock().unwrap();
        assert_eq!(log.calls, vec!["a", "b", "c"]);
        assert_eq!(log.eofs, 1);
    }

    #[tokio::test]
    async fn driver_stop_skips_remaining_lines_and_never_finalizes() {
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: a\ndata: stop\ndata: c\n",
        ))];
        let (pipeline, log) = RecordingPipeline::new();
        let mut driver = AnthropicSseDriver::new(stream::iter(chunks), pipeline);

        let items: Vec<std::result::Result<Bytes, ProxyError>> = (&mut driver).collect().await;
        let rendered: Vec<String> = items
            .into_iter()
            .map(|item| {
                String::from_utf8(item.unwrap().to_vec()).unwrap()
            })
            .collect();
        assert_eq!(rendered, vec!["out:a", "stopped"]);
        assert!(matches!(poll_driver(&mut driver), Poll::Ready(None)));
        let log = log.lock().unwrap();
        assert_eq!(log.calls, vec!["a", "stop"]);
        assert_eq!(log.eofs, 0);
    }

    #[tokio::test]
    async fn driver_transport_error_is_http_without_finalizing() {
        let chunks: Vec<reqwest::Result<Bytes>> = vec![
            Ok(Bytes::from_static(b"data: before\n")),
            Err(transport_error()),
        ];
        let (pipeline, log) = RecordingPipeline::new();
        let mut driver = AnthropicSseDriver::new(stream::iter(chunks), pipeline);

        let items: Vec<std::result::Result<Bytes, ProxyError>> = (&mut driver).collect().await;
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap().as_ref(), b"out:before");
        assert!(matches!(
            items[1],
            Err(ProxyError::Http(_))
        ));
        assert!(matches!(poll_driver(&mut driver), Poll::Ready(None)));
        let log = log.lock().unwrap();
        assert_eq!(log.calls, vec!["before"]);
        assert_eq!(log.eofs, 0);
    }

    #[test]
    fn driver_preserves_pending_and_polls_again() {
        let polls = Arc::new(AtomicUsize::new(0));
        let polls_inner = polls.clone();
        let inner = stream::poll_fn(move |_cx| {
            let n = polls_inner.fetch_add(1, Ordering::SeqCst);
            match n {
                0 => Poll::Pending,
                1 => Poll::Ready(Some(Ok::<_, reqwest::Error>(Bytes::from_static(
                    b"data: ready\n",
                )))),
                2 => Poll::Pending,
                _ => Poll::Ready(None),
            }
        });
        let (pipeline, log) = RecordingPipeline::new();
        let mut driver = AnthropicSseDriver::new(inner, pipeline);

        assert!(matches!(poll_driver(&mut driver), Poll::Pending));
        match poll_driver(&mut driver) {
            Poll::Ready(Some(Ok(b))) => assert_eq!(b.as_ref(), b"out:ready"),
            other => panic!("expected event, got {other:?}"),
        }
        assert!(matches!(poll_driver(&mut driver), Poll::Pending));
        match poll_driver(&mut driver) {
            Poll::Ready(Some(Ok(b))) => assert_eq!(b.as_ref(), b"eof-1"),
            other => panic!("expected eof event, got {other:?}"),
        }
        match poll_driver(&mut driver) {
            Poll::Ready(Some(Ok(b))) => assert_eq!(b.as_ref(), b"eof-2"),
            other => panic!("expected eof event, got {other:?}"),
        }
        assert!(matches!(poll_driver(&mut driver), Poll::Ready(None)));
        assert_eq!(polls.load(Ordering::SeqCst), 4);
        let log = log.lock().unwrap();
        assert_eq!(log.calls, vec!["ready"]);
        assert_eq!(log.eofs, 1);
    }
}
