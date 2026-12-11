//! Generic OpenAI Responses API provider.
//!
//! Used by any backend that exposes `POST /v1/responses` (OpenAI's
//! GPT-5.x Responses endpoint, direct OpenAI reverse proxies, etc.).
//! Always converts Anthropic requests to the Responses input[] shape
//! and converts the response back; for Chat-Completions-style
//! backends use `openai_compat` instead.
//!
//! Mirrors `openai_compat.rs` 1:1 in surface area (`complete`/`stream`,
//! `model_rewrite`, `use_proxy`, etc.) but the wire format and SSE
//! event vocabulary are the Responses ones defined in
//! `src/responses.rs` and `src/conversion/responses*.rs`.

use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::task::{Context, Poll};

use async_trait::async_trait;
use bytes::{Buf, Bytes, BytesMut};
use futures_util::Stream;
use secrecy::{ExposeSecret, SecretString};

use crate::anthropic::{MessagesRequest, StreamEvent};
use crate::conversion::responses::{
    anthropic_to_responses_request, make_message_id, responses_to_anthropic_response,
};
use crate::conversion::responses_stream::ResponsesStreamTranslator;
use crate::error::{ProxyError, Result};
use crate::identity::OutboundIdentity;
use crate::providers::{Provider, ProviderOutput, ResponsesOutput, PassthroughErrorScrub};
use crate::responses::{ResponsesRequest, ResponsesResponse};

pub struct OpenaiResponsesProvider {
    name: String,
    api_base: String,
    api_key: SecretString,
    model_rewrite: HashMap<String, String>,
    http: reqwest::Client,
    /// `server.expose_upstream_details` (default `true`).
    /// Passed to the SSE adapter: when `false`, the `event: error` frames
    /// it synthesises itself carry no upstream text.
    expose_upstream_details: bool,
    /// This provider's outbound identity (User-Agent override, referer,
    /// custom headers). Set by `providers::build` from the provider's
    /// config block; the default is the empty identity, i.e. the global
    /// User-Agent applies and nothing else is sent.
    identity: OutboundIdentity,
}

impl OpenaiResponsesProvider {
    pub fn new(
        name: String,
        api_base: String,
        api_key: SecretString,
        model_rewrite: HashMap<String, String>,
        http: reqwest::Client,
    ) -> Result<Self> {
        let api_base = api_base.trim_end_matches('/').to_string();
        Ok(Self {
            name,
            api_base,
            api_key,
            model_rewrite,
            http,
            expose_upstream_details: true,
            identity: OutboundIdentity::default(),
        })
    }

    /// Sets this provider's outbound identity (see `providers::build`).
    pub fn set_outbound_identity(&mut self, identity: OutboundIdentity) {
        self.identity = identity;
    }

    /// Sets `server.expose_upstream_details` (see `providers::build`).
    pub fn set_expose_upstream_details(&mut self, expose: bool) {
        self.expose_upstream_details = expose;
    }

    fn responses_url(&self) -> String {
        format!("{}/responses", self.api_base)
    }

    fn models_url(&self) -> String {
        format!("{}/models", self.api_base)
    }

    /// Clone the client's raw Responses body and patch the two fields the
    /// proxy owns: `model` (through `model_rewrite`) and `stream` on the
    /// streaming path. Everything else — modelled or not — is the
    /// client's own bytes.
    fn passthrough_body(
        &self,
        raw: &serde_json::Value,
        model_rewrite: &HashMap<String, String>,
        stream: bool,
    ) -> serde_json::Value {
        let mut body = raw.clone();
        let model = raw.get("model").and_then(|v| v.as_str()).unwrap_or("");
        let merged = self.merged_rewrite(model_rewrite);
        let effective = merged
            .get(model)
            .cloned()
            .unwrap_or_else(|| model.to_string());
        body["model"] = serde_json::json!(effective);
        if stream {
            body["stream"] = serde_json::json!(true);
        }
        body
    }
}

#[async_trait]
impl Provider for OpenaiResponsesProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn can_serve_model(&self, model: &str) -> bool {
        // Same semantics as OpenAiCompatProvider: empty rewrite = pass
        // through verbatim (the upstream has its own model catalog);
        // non-empty = explicit allow-list. See fix-R11.
        self.model_rewrite.is_empty() || self.model_rewrite.contains_key(model)
    }

    fn merged_rewrite<'a>(
        &'a self,
        runtime: &'a HashMap<String, String>,
    ) -> HashMap<String, String> {
        let mut merged = self.model_rewrite.clone();
        merged.extend(runtime.iter().map(|(k, v)| (k.clone(), v.clone())));
        merged
    }

    async fn list_models(&self) -> Option<Vec<serde_json::Value>> {
        let url = self.models_url();
        let rb = self
            .http
            .get(&url)
            .bearer_auth(self.api_key.expose_secret())
            .header("accept", "application/json");
        let resp = self.identity.apply(rb).send().await.ok()?;
        if !resp.status().is_success() {
            tracing::warn!(
                status = %resp.status(),
                provider = %self.name,
                "list_models returned non-success"
            );
            return None;
        }
        let body: serde_json::Value = resp.json().await.ok()?;
        let data = body.get("data")?.as_array()?;
        Some(
            data.iter()
                .filter_map(|entry| {
                    let id = entry.get("id")?.as_str()?;
                    let display_name = entry
                        .get("display_name")
                        .or_else(|| entry.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or(id);
                    // Upstream `owned_by` is passed through verbatim (the
                    // handler fills in `owned_by` with the configured
                    // provider name); no type-label fallback here.
                    let mut out = serde_json::json!({
                        "id": id,
                        "object": "model",
                        "created": entry.get("created").and_then(|v| v.as_i64()).unwrap_or(0),
                        "display_name": display_name,
                    });
                    if let Some(owned_by) = entry.get("owned_by").and_then(|v| v.as_str()) {
                        out["upstream_owned_by"] = serde_json::Value::String(owned_by.to_string());
                    }
                    Some(out)
                })
                .collect(),
        )
    }

    async fn complete(
        &self,
        req: &MessagesRequest,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        let merged = self.merged_rewrite(model_rewrite);

        let mut responses_req = anthropic_to_responses_request(req, &merged)?;
        responses_req.stream = false;

        let rb = self
            .http
            .post(self.responses_url())
            .bearer_auth(self.api_key.expose_secret())
            .header("content-type", "application/json")
            .json(&responses_req);
        let resp = self
            .identity
            .apply_with_session(rb, req.client_session.as_deref())
            .send()
            .await?;

        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            return Err(ProxyError::Upstream {
                status: status.as_u16(),
                body,
            });
        }

        // A 200 carrying an error envelope is an upstream failure, not a
        // Response. Without this check the typed parse fails and the
        // envelope becomes a 500 (`ProxyError::Json`) instead of an
        // upstream error the chain can fall back from.
        if serde_json::from_str::<serde_json::Value>(&body)
            .is_ok_and(|v| crate::openai::looks_like_error_envelope(&v))
        {
            return Err(ProxyError::Upstream { status: 400, body });
        }

        let parsed: ResponsesResponse = serde_json::from_str(&body)?;
        let msg_id = make_message_id();
        let anthropic_resp = responses_to_anthropic_response(&parsed, &req.model, &msg_id)?;
        Ok(ProviderOutput::Json(serde_json::to_value(anthropic_resp)?))
    }

    async fn stream(
        &self,
        req: &MessagesRequest,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        let merged = self.merged_rewrite(model_rewrite);

        let mut responses_req = anthropic_to_responses_request(req, &merged)?;
        responses_req.stream = true;

        let rb = self
            .http
            .post(self.responses_url())
            .bearer_auth(self.api_key.expose_secret())
            .header("content-type", "application/json")
            .json(&responses_req);
        let resp = self
            .identity
            .apply_with_session(rb, req.client_session.as_deref())
            .send()
            .await?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await?;
            return Err(ProxyError::Upstream {
                status: status.as_u16(),
                body,
            });
        }

        // A 200 `application/json` body is not a stream; forwarding it
        // as SSE would hand the client a zero-byte/malformed stream
        // while the router records a success and never falls back.
        let resp = crate::providers::reject_json_stream(resp).await?;
        let byte_stream = resp.bytes_stream();
        let sse = ResponsesSseToAnthropic::new(byte_stream, &req.model)
            .with_expose_upstream_details(self.expose_upstream_details);
        Ok(ProviderOutput::Stream(Box::new(sse)))
    }

    /// Native passthrough for a client that speaks the Responses API.
    ///
    /// The upstream already speaks the client's protocol, so the body is
    /// the client's own bytes (raw-value fidelity: every field survives,
    /// modelled or not) with exactly two patches — `model` (through the
    /// same rewrite table the Messages path uses) and, on the streaming
    /// entry point, `stream: true`.
    ///
    /// This is *not* a bare forward: the per-request outbound identity
    /// (`identity.apply_with_session`) is applied here exactly as on the
    /// Messages path (D13).
    async fn responses_complete(
        &self,
        req: &ResponsesRequest,
        raw: &serde_json::Value,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        let body = self.passthrough_body(raw, model_rewrite, false);

        let rb = self
            .http
            .post(self.responses_url())
            .bearer_auth(self.api_key.expose_secret())
            .header("content-type", "application/json")
            .json(&body);
        let resp = self
            .identity
            .apply_with_session(rb, req.client_session.as_deref())
            .send()
            .await?;

        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            return Err(ProxyError::Upstream {
                status: status.as_u16(),
                body,
            });
        }
        let value: serde_json::Value = serde_json::from_str(&body)?;
        // Some OpenAI-compatible gateways answer 200 with an error
        // envelope instead of a response object. Surface it as an
        // upstream failure so the router can fall back; forwarding it as
        // a "successful" response would hand the client a 200 with an
        // error body.
        if value.get("error").is_some() && value.get("object").is_none() {
            return Err(ProxyError::Upstream { status: 400, body });
        }
        Ok(ResponsesOutput::Json(value))
    }

    /// Streaming counterpart of [`Provider::responses_complete`].
    ///
    /// Bytes are forwarded as they arrive. The only intervention is the
    /// exposure scrub when `server.expose_upstream_details=false`: an
    /// upstream `response.failed` / `error` frame is `Ok(bytes)`, so the
    /// server-level wrapper can never see it (same reason the Anthropic
    /// adapter takes the flag itself).
    async fn responses_stream(
        &self,
        req: &ResponsesRequest,
        raw: &serde_json::Value,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        let body = self.passthrough_body(raw, model_rewrite, true);

        let rb = self
            .http
            .post(self.responses_url())
            .bearer_auth(self.api_key.expose_secret())
            .header("content-type", "application/json")
            .json(&body);
        let resp = self
            .identity
            .apply_with_session(rb, req.client_session.as_deref())
            .send()
            .await?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await?;
            return Err(ProxyError::Upstream {
                status: status.as_u16(),
                body,
            });
        }

        // A 200 `application/json` body is an error envelope, not a
        // stream: surface it so the router can fall back instead of
        // forwarding a "successful" empty stream (the non-streaming
        // twin above does the same).
        let resp = crate::providers::reject_json_stream(resp).await?;
        let stream = PassthroughErrorScrub::new(
            resp.bytes_stream(),
            self.expose_upstream_details,
        );
        Ok(ResponsesOutput::Stream(Box::new(stream)))
    }
}

/// Adapter: reads a Responses API SSE byte stream and emits an
/// Anthropic SSE byte stream.
pub struct ResponsesSseToAnthropic<S> {
    inner: S,
    translator: Option<ResponsesStreamTranslator>,
    pending: BytesMut,
    finished: bool,
    output_buffer: VecDeque<Bytes>,
    /// The value of `server.expose_upstream_details` (default `true`).
    /// When `false`, the text in upstream `response.failed` / `error` events is
    /// replaced with the generic wording.
    expose_upstream_details: bool,
}

impl<S> ResponsesSseToAnthropic<S>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Unpin,
{
    pub fn new(inner: S, model: &str) -> Self {
        Self {
            inner,
            translator: Some(ResponsesStreamTranslator::new(make_message_id(), model)),
            pending: BytesMut::new(),
            finished: false,
            output_buffer: VecDeque::new(),
            expose_upstream_details: true,
        }
    }

    /// Sets `server.expose_upstream_details`.
    ///
    /// When `false`, the `event: error` frames this adapter synthesises no
    /// longer carry upstream text (the frame is `Ok(bytes)`, invisible to the
    /// server-level handling); they use `ProxyError::GENERIC_UPSTREAM_MESSAGE`.
    /// The default (`true`) leaves the wire bytes unchanged, character for character.
    pub fn with_expose_upstream_details(mut self, expose: bool) -> Self {
        self.expose_upstream_details = expose;
        if let Some(t) = self.translator.as_mut() {
            t.set_expose_upstream_details(expose);
        }
        self
    }

    fn encode(ev: &StreamEvent) -> Bytes {
        let payload = serde_json::to_string(ev).unwrap_or_default();
        Bytes::from(format!("event: {}\ndata: {}\n\n", event_name(ev), payload))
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
            if payload == "[DONE]" {
                if let Some(mut t) = self.translator.take() {
                    for ev in t.finalize() {
                        self.output_buffer.push_back(Self::encode(&ev));
                    }
                }
                self.finished = true;
                return;
            }
            match serde_json::from_str::<crate::responses::ResponsesStreamEvent>(payload) {
                Ok(ev) => {
                    if let Some(t) = self.translator.as_mut() {
                        for out in t.push_event(&ev) {
                            self.output_buffer.push_back(Self::encode(&out));
                        }
                        if t.finalized {
                            self.finished = true;
                            return;
                        }
                    }
                    // Copilot often omits [DONE] after response.completed.
                    // Finalize inline on terminal events so the client
                    // always gets message_delta + message_stop.
                    if crate::conversion::responses_stream::is_terminal_event(&ev) {
                        if let Some(mut t) = self.translator.take() {
                            for ev in t.finalize() {
                                self.output_buffer.push_back(Self::encode(&ev));
                            }
                        }
                        self.finished = true;
                        return;
                    }
                }
                Err(e) => {
                    tracing::debug!(
                        "skipping malformed Responses SSE line: {} ({e})",
                        crate::util::summarize_for_log(payload, "<empty payload>")
                    );
                }
            }
        }
    }
}

impl<S> Stream for ResponsesSseToAnthropic<S>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Unpin,
{
    type Item = Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(b) = self.output_buffer.pop_front() {
            return Poll::Ready(Some(Ok(b)));
        }
        if self.finished {
            return Poll::Ready(None);
        }

        loop {
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    self.pending.extend_from_slice(&chunk);
                    self.process_lines();
                    if let Some(b) = self.output_buffer.pop_front() {
                        return Poll::Ready(Some(Ok(b)));
                    }
                    if self.finished {
                        return Poll::Ready(None);
                    }
                    continue;
                }
                Poll::Ready(Some(Err(e))) => {
                    self.finished = true;
                    return Poll::Ready(Some(Err(ProxyError::Http(e))));
                }
                Poll::Ready(None) => {
                    if let Some(mut t) = self.translator.take() {
                        for ev in t.finalize() {
                            self.output_buffer.push_back(Self::encode(&ev));
                        }
                    }
                    self.finished = true;
                    if let Some(b) = self.output_buffer.pop_front() {
                        return Poll::Ready(Some(Ok(b)));
                    }
                    return Poll::Ready(None);
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

fn event_name(ev: &StreamEvent) -> &'static str {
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
    use crate::expect_variant;
    use crate::secrets::secret_string;
    use futures_util::{stream, StreamExt};
    use serde_json::json;
    use serde_json::Value;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Wire-level matcher + wire fixtures shared with openai_compat
    /// (PR-10 consolidated them into crate::test_support).
    use crate::test_support::{cache_request_with, openai_request as request, JsonFieldAbsent};

    fn responses_body() -> Value {
        json!({
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-5",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "world"}]
            }],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
        })
    }

    #[tokio::test]
    async fn complete_posts_to_responses_endpoint_and_converts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_partial_json(json!({
                "model": "runtime-model",
                "stream": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let mut configured_rewrite = HashMap::new();
        configured_rewrite.insert(
            "claude-sonnet-4-20250514".to_string(),
            "configured-model".to_string(),
        );
        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            format!("{}/v1/", server.uri()),
            secret_string("test-key"),
            configured_rewrite,
            reqwest::Client::new(),
        )
        .unwrap();
        let mut runtime_rewrite = HashMap::new();
        runtime_rewrite.insert(
            "claude-sonnet-4-20250514".to_string(),
            "runtime-model".to_string(),
        );

        let output = provider
            .complete(&request(false), &runtime_rewrite)
            .await
            .unwrap();

        assert_eq!(provider.name(), "test");
        expect_variant!(output, ProviderOutput::Json(body) => {
            assert_eq!(body["type"], "message");
            assert_eq!(body["model"], "claude-sonnet-4-20250514");
            assert_eq!(body["content"][0]["text"], "world");
            assert_eq!(body["stop_reason"], "end_turn");
            assert_eq!(body["usage"]["input_tokens"], 3);
            assert_eq!(body["usage"]["output_tokens"], 2);
        });
    }

    #[tokio::test]
    async fn complete_preserves_upstream_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(429).set_body_string("rate limited"))
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let error = provider
            .complete(&request(false), &HashMap::new())
            .await
            .err()
            .expect("request should fail");

        expect_variant!(error, ProxyError::Upstream { status, body } => {
            assert_eq!(status, 429);
            assert_eq!(body, "rate limited");
        });
    }

    #[tokio::test]
    async fn stream_converts_responses_sse() {
        let server = MockServer::start().await;
        let sse = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[{\"type\":\"output_text\",\"text\":\"\"}]}}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hello\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":4,\"output_tokens\":1,\"total_tokens\":5}}}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_partial_json(json!({
                "model": "stream-model",
                "stream": true
            })))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        let mut rewrite = HashMap::new();
        rewrite.insert(
            "claude-sonnet-4-20250514".to_string(),
            "stream-model".to_string(),
        );

        let output = provider.stream(&request(true), &rewrite).await.unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut output) => {
            let mut encoded = String::new();
            while let Some(item) = output.next().await {
                encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }

            assert!(encoded.contains("event: message_start"));
            assert!(encoded.contains("event: content_block_delta"));
            assert!(encoded.contains("\"text\":\"hello\""));
            assert!(encoded.contains("\"input_tokens\":4"));
            assert!(encoded.contains("event: message_stop"));
        });
    }

    #[tokio::test]
    async fn stream_preserves_upstream_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(503).set_body_string("unavailable"))
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let error = provider
            .stream(&request(true), &HashMap::new())
            .await
            .err()
            .expect("request should fail");

        assert!(matches!(
            error,
            ProxyError::Upstream { status: 503, ref body } if body == "unavailable"
        ));
    }

    #[tokio::test]
    async fn stream_rejects_a_200_json_error_envelope() {
        // The Responses endpoint can answer stream:true with 200 plus
        // application/json; forwarding it as SSE would hand the client a
        // zero-byte stream and the chain would never fall back.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(json!({"error": {"message": "model not found"}})),
            )
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let error = provider
            .stream(&request(true), &HashMap::new())
            .await
            .err()
            .expect("a JSON 200 must not become an SSE stream");
        expect_variant!(error, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
    }

    #[tokio::test]
    async fn complete_rejects_a_200_error_envelope() {
        // Before this check the envelope failed the typed Response parse
        // and surfaced as a 500 (`ProxyError::Json`), which the router
        // treats as a proxy bug instead of falling back.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"error": {"message": "model not found"}})),
            )
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let error = provider
            .complete(&request(false), &HashMap::new())
            .await
            .err()
            .expect("an error envelope is not a Response");
        expect_variant!(error, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
    }

    #[tokio::test]
    async fn adapter_handles_fragmented_lines_and_eof() {
        let chunks: Vec<reqwest::Result<Bytes>> = vec![
            Ok(Bytes::from_static(
                b"data: not-json\ndata: {\"type\":\"response.created\",\"response\":",
            )),
            Ok(Bytes::from_static(
                b"{\"id\":\"r\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n",
            )),
        ];
        let mut adapter = ResponsesSseToAnthropic::new(stream::iter(chunks), "model");
        let mut encoded = String::new();
        while let Some(item) = adapter.next().await {
            encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
        }
        assert!(encoded.contains("message_start"));
    }

    #[tokio::test]
    async fn adapter_finalizes_on_eof_when_no_done_marker() {
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data:{\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n",
        ))];
        let mut adapter = ResponsesSseToAnthropic::new(stream::iter(chunks), "model");
        let mut encoded = String::new();
        while let Some(item) = adapter.next().await {
            encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
        }
        assert!(encoded.contains("message_start"));
        assert!(encoded.contains("message_stop"));
    }

    fn provider_with_rewrite(rewrite: HashMap<String, String>) -> OpenaiResponsesProvider {
        OpenaiResponsesProvider::new(
            "p".to_string(),
            "https://x/v1/".to_string(),
            secret_string("k"),
            rewrite,
            reqwest::Client::new(),
        )
        .unwrap()
    }

    #[test]
    fn can_serve_model_accepts_anything_when_rewrite_is_empty() {
        let p = provider_with_rewrite(HashMap::new());
        assert!(p.can_serve_model("any-random-name"));
        assert!(p.can_serve_model("gpt-5"));
    }

    #[test]
    fn can_serve_model_matches_keys_when_rewrite_is_non_empty() {
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-sonnet-4.6".to_string(), "gpt-5".to_string());
        let p = provider_with_rewrite(rewrite);
        assert!(p.can_serve_model("claude-sonnet-4.6"));
        assert!(!p.can_serve_model("gpt-5"));
        assert!(!p.can_serve_model(""));
    }

    #[test]
    fn merged_rewrite_combines_configured_and_runtime_maps() {
        let mut configured = HashMap::new();
        configured.insert("claude-a".to_string(), "configured-model".to_string());
        configured.insert("claude-c".to_string(), "configured-only-model".to_string());
        let p = provider_with_rewrite(configured);

        let mut runtime = HashMap::new();
        runtime.insert("claude-a".to_string(), "runtime-model".to_string());
        runtime.insert("claude-b".to_string(), "runtime-b".to_string());

        let merged = p.merged_rewrite(&runtime);
        // runtime wins on key collision; configured-only entries survive.
        assert_eq!(
            merged.get("claude-a").map(String::as_str),
            Some("runtime-model")
        );
        assert_eq!(
            merged.get("claude-b").map(String::as_str),
            Some("runtime-b")
        );
        assert_eq!(
            merged.get("claude-c").map(String::as_str),
            Some("configured-only-model")
        );
        assert_eq!(merged.len(), 3);
    }

    #[test]
    fn trailing_slash_on_api_base_is_stripped() {
        // Operators frequently write api_base as `https://x/v1/` —
        // the constructor must normalize so we don't end up with
        // `/v1//responses` on the wire (some servers reject double
        // slashes, some accept them but it's noise in logs).
        let p = OpenaiResponsesProvider::new(
            "p".to_string(),
            "https://example.test/v1/".to_string(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        assert_eq!(p.responses_url(), "https://example.test/v1/responses");
    }

    #[test]
    fn multiple_trailing_slashes_are_stripped() {
        let p = OpenaiResponsesProvider::new(
            "p".to_string(),
            "https://example.test/v1///".to_string(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        // trim_end_matches('/') removes all trailing slashes; we
        // then re-append exactly one. The result has no //.
        assert_eq!(p.responses_url(), "https://example.test/v1/responses");
    }

    #[tokio::test]
    async fn complete_merges_runtime_rewrite_with_configured() {
        // Mirrors OpenAiCompatProvider's behavior: when both
        // configured and runtime rewrite maps contain the same key,
        // runtime wins. The merged table is what gets applied to
        // req.model before sending upstream.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_partial_json(json!({"model": "runtime-rewrite-wins"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;
        let mut configured = HashMap::new();
        configured.insert(
            "claude-sonnet-4-20250514".to_string(),
            "configured-loses".to_string(),
        );
        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            server.uri(),
            secret_string("k"),
            configured,
            reqwest::Client::new(),
        )
        .unwrap();
        let mut runtime = HashMap::new();
        runtime.insert(
            "claude-sonnet-4-20250514".to_string(),
            "runtime-rewrite-wins".to_string(),
        );

        let output = provider.complete(&request(false), &runtime).await.unwrap();
        expect_variant!(output, ProviderOutput::Json(_body) => {});
    }

    #[tokio::test]
    async fn complete_sends_request_as_json_with_expected_fields() {
        // Verify the actual wire body shape: model (unchanged when
        // no rewrite applies), stream=false, input[] with role+content,
        // max_output_tokens, and bearer auth header. This is what an
        // OpenAI-side log would see.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer secret-key-xyz"))
            .and(body_partial_json(json!({
                "model": "claude-sonnet-4-20250514",
                "stream": false,
                "max_output_tokens": 64,
                "input": [{"role": "user", "content": "hello"}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            format!("{}/v1/", server.uri()),
            secret_string("secret-key-xyz"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let _ = provider
            .complete(&request(false), &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn complete_emits_instructions_field_when_request_has_system() {
        // Anthropic's `system` must reach the wire as Responses'
        // `instructions`. body_partial_json with `instructions`
        // verifies presence + value. The model name on the wire
        // matches req.model since no rewrite applies.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_partial_json(json!({
                "model": "claude-sonnet-4-20250514",
                "instructions": "be terse"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            server.uri(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        let mut req = request(false);
        req.system = Some(crate::anthropic::SystemPrompt::Text("be terse".into()));

        let _ = provider.complete(&req, &HashMap::new()).await.unwrap();
    }

    #[tokio::test]
    async fn complete_propagates_malformed_response_body() {
        // A 200 with a body that doesn't decode as ResponsesResponse
        // (e.g. truncated JSON) must surface as ProxyError::Json so
        // the caller sees the parse failure, not a misleading 500.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            server.uri(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let error = provider
            .complete(&request(false), &HashMap::new())
            .await
            .err()
            .expect("malformed body should fail");
        assert!(matches!(error, ProxyError::Json(_)), "got: {error:?}");
    }

    #[tokio::test]
    async fn stream_skips_malformed_sse_chunks_without_terminating() {
        // Streaming upstreams often interleave heartbeats or partial
        // data, so the adapter silently skips SSE lines that fail to
        // parse rather than terminating the whole stream. This
        // verifies that: a chunk of "garbage" followed by a valid
        // event must still produce the valid event downstream.
        let server = MockServer::start().await;
        let sse = concat!(
            "data: not-json\n\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&server)
            .await;
        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            server.uri(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let output = provider
            .stream(&request(true), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            let mut encoded = String::new();
            while let Some(item) = stream.next().await {
                encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }
            // The malformed chunk was skipped; the valid event still
            // produced its MessageStart.
            assert!(encoded.contains("event: message_start"));
        });
    }

    #[tokio::test]
    async fn complete_emits_prompt_cache_key_and_in_memory_when_cache_control_ephemeral() {
        // Anthropic cache_control.ephemeral + metadata.user_id → wire
        // must carry prompt_cache_key=user_id and
        // prompt_cache_retention=in_memory. The whole point: the
        // client-side cache hint has to reach the upstream so the
        // upstream actually treats the tokens as cached (and bills
        // them at the discounted rate).
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer key"))
            .and(body_partial_json(json!({
                "prompt_cache_key": "u-42",
                "prompt_cache_retention": "in_memory"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            format!("{}/v1/", server.uri()),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let _ = provider
            .complete(
                &cache_request_with("ephemeral", Some("u-42")),
                &HashMap::new(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn complete_emits_24h_retention_when_cache_control_ephemeral_1h() {
        // Anthropic cache_control.ephemeral_1h → retention=24h on the
        // wire. This is the longest tier both APIs offer (Anthropic
        // bills 1h tier; OpenAI's nearest equivalent is 24h).
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(json!({
                "prompt_cache_key": "u-9",
                "prompt_cache_retention": "24h"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            format!("{}/v1/", server.uri()),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let _ = provider
            .complete(
                &cache_request_with("ephemeral_1h", Some("u-9")),
                &HashMap::new(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn complete_omits_prompt_cache_key_when_cache_control_without_user_id() {
        // cache_control present + no metadata.user_id → wire must
        // emit retention (client wants caching) but NOT
        // prompt_cache_key (we have no namespace to scope to; emitting
        // an empty key would lump unrelated requests into one cache
        // bucket).
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(json!({
                "prompt_cache_retention": "in_memory"
            })))
            .and(JsonFieldAbsent("prompt_cache_key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            format!("{}/v1/", server.uri()),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let _ = provider
            .complete(&cache_request_with("ephemeral", None), &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn complete_omits_cache_fields_when_request_has_no_cache_control() {
        // Default Anthropic request (no cache_control, but
        // metadata.user_id may or may not be present) → wire body
        // must NOT carry prompt_cache_key / prompt_cache_retention.
        // The proxy must not pollute requests with cache hints when
        // the client didn't ask — that would change billing semantics
        // (caching is opt-in on the client side).
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(JsonFieldAbsent("prompt_cache_key"))
            .and(JsonFieldAbsent("prompt_cache_retention"))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "p".to_string(),
            format!("{}/v1/", server.uri()),
            secret_string("key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let _ = provider
            .complete(&request(false), &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn adapter_emits_clean_message_start_and_stop_on_minimal_sse() {
        // End-to-end shape of a minimal successful Responses SSE
        // exchange: created → text delta → completed → [DONE]. The
        // adapter must emit message_start, at least one content
        // delta, and message_stop with no other framing noise.
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n\
              data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[{\"type\":\"output_text\",\"text\":\"\"}]}}\n\n\
              data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\n\
              data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n\
              data: [DONE]\n\n",
        ))];
        let mut adapter = ResponsesSseToAnthropic::new(stream::iter(chunks), "m");
        let mut encoded = String::new();
        while let Some(item) = adapter.next().await {
            encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
        }
        // Order: message_start must come before content_block_delta,
        // which must come before message_stop.
        let pos_start = encoded.find("event: message_start").expect("message_start");
        let pos_delta = encoded
            .find("event: content_block_delta")
            .expect("content_block_delta");
        let pos_stop = encoded.find("event: message_stop").expect("message_stop");
        assert!(pos_start < pos_delta);
        assert!(pos_delta < pos_stop);
        assert!(encoded.contains("\"text\":\"hi\""));
    }

    #[tokio::test]
    async fn adapter_skips_empty_data_lines_without_dropping_subsequent_events() {
        // OpenAI SSE often has trailing `data:` lines (empty payload)
        // interleaved with valid events. The adapter must skip them
        // silently rather than crashing on the empty payload or
        // dropping the next event. See openai_responses.rs:188.
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data:\n\n\
              data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n\
              data:   \n\n\
              data: [DONE]\n\n",
        ))];
        let mut adapter = ResponsesSseToAnthropic::new(stream::iter(chunks), "m");
        let mut encoded = String::new();
        while let Some(item) = adapter.next().await {
            encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
        }
        // Empty lines were skipped; the one real event still came
        // through.
        assert!(encoded.contains("event: message_start"));
        assert!(encoded.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn adapter_emits_finalized_message_stop_when_done_marker_seen_after_completed() {
        // When the upstream sends [DONE] after response.completed, the
        // adapter's process_lines() takes the [DONE] branch and calls
        // translator.finalize() — but at that point the completed event
        // already added message_stop to the buffer. We verify that the
        // [DONE] branch doesn't emit a *second* message_stop and that
        // the stream terminates cleanly. See openai_responses.rs:190-198.
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n\
              data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"completed\",\"output\":[],\"usage\":{}}}\n\n\
              data: [DONE]\n\n",
        ))];
        let mut adapter = ResponsesSseToAnthropic::new(stream::iter(chunks), "m");
        let mut encoded = String::new();
        while let Some(item) = adapter.next().await {
            encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
        }
        let stop_count = encoded.matches("event: message_stop").count();
        assert_eq!(
            stop_count, 1,
            "exactly one message_stop expected, got {stop_count}: {encoded}"
        );
    }

    #[tokio::test]
    async fn adapter_emits_error_event_on_inner_stream_failure() {
        // If the upstream HTTP body stream returns Err mid-stream
        // (connection drop, etc.), the adapter must surface it as a
        // ProxyError so the server layer can wrap it in the
        // `event: error` envelope (see server::MappedStream). The
        // outer Stream::poll_next drives the adapter — we feed a
        // stream that yields one chunk then an Err. See
        // openai_responses.rs:242-244.
        let s = stream::iter(vec![
            Ok(Bytes::from_static(
                b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n",
            )),
            Err(reqwest::Error::from(
                reqwest::Client::new()
                    .get("http://[invalid")
                    .build()
                    .unwrap_err(),
            )),
        ]);
        let mut adapter = ResponsesSseToAnthropic::new(s, "m");
        let mut items: Vec<Result<Bytes>> = Vec::new();
        while let Some(item) = adapter.next().await {
            items.push(item);
        }
        // The first item should be the message_start chunk; the
        // second should be the propagated error.
        assert!(items.len() >= 2, "expected >=2 items, got {}", items.len());
        assert!(
            items[0].is_ok(),
            "first chunk should be the message_start bytes"
        );
        assert!(
            items[1].is_err(),
            "second item should be the propagated Http error, got Ok"
        );
        match &items[1] {
            Err(crate::error::ProxyError::Http(_)) => {}
            other => panic!("expected ProxyError::Http, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn adapter_finalizes_on_eof_after_chunk_with_no_done_marker() {
        // End-of-stream without a [DONE] marker. The poll_next
        // Poll::Ready(None) branch (lines 246-251) must call
        // translator.finalize() so the client still sees
        // message_stop — otherwise the body just truncates. We feed
        // one valid event then a chunk that ends the stream.
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n",
        ))];
        let mut adapter = ResponsesSseToAnthropic::new(stream::iter(chunks), "m");
        let mut encoded = String::new();
        while let Some(item) = adapter.next().await {
            encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
        }
        assert!(encoded.contains("event: message_start"));
        assert!(
            encoded.contains("event: message_stop"),
            "EOF must finalize the translator and emit message_stop, got: {encoded}"
        );
    }

    /// T2: P0-2 regression — when the upstream emits
    /// `response.completed` but never sends `[DONE]` and keeps the TCP
    /// connection open, the adapter must still finalize and emit
    /// `message_stop`. Without this fix, the adapter would wait forever
    /// (or until EOF) for the sentinel, and the client would hang.
    #[tokio::test]
    async fn stream_finalizes_on_response_completed_without_done_sentinel() {
        use std::time::Duration;
        use tokio::time::timeout;

        // Feed a complete SSE sequence ending with response.completed,
        // then hang the inner stream (stream::pending) to simulate a
        // Copilot upstream that never sends [DONE] after completion.
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n\
              data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[{\"type\":\"output_text\",\"text\":\"\"}]}}\n\n\
              data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\n\
              data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n",
        ))];
        let inner = stream::iter(chunks).chain(stream::pending());
        let mut adapter = ResponsesSseToAnthropic::new(inner, "m");

        let mut encoded = String::new();
        // Collect events with a 500ms timeout — the adapter should emit
        // message_stop from the inline finalize on response.completed
        // and then terminate immediately (not hang).
        let result = timeout(Duration::from_millis(500), async {
            while let Some(item) = adapter.next().await {
                encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }
        })
        .await;

        assert!(
            result.is_ok(),
            "adapter must terminate within 500ms after terminal event, not hang until timeout; got: {encoded}"
        );
        assert!(
            encoded.contains("event: message_stop"),
            "expected message_stop within timeout (inner stream never ends), got: {encoded}"
        );
        assert!(
            encoded.contains("event: message_delta"),
            "expected message_delta, got: {encoded}"
        );
        assert!(
            encoded.contains("\"text\":\"hi\""),
            "expected content delta text, got: {encoded}"
        );

        // Subsequent poll must return None immediately (not hang).
        let after_none = timeout(Duration::from_millis(200), adapter.next())
            .await
            .expect("subsequent poll after stream end must not hang");
        assert!(after_none.is_none(), "expected None after stream ended");
    }

    /// T7: P0-A regression — after a terminal event (response.completed)
    /// without [DONE], the adapter must terminate immediately instead of
    /// hanging on the inner stream, which is chained with stream::pending()
    /// so it would never return on its own.
    #[tokio::test]
    async fn adapter_terminates_immediately_after_terminal_event_no_hang() {
        use std::time::Duration;
        use tokio::time::timeout;

        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n\
              data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"completed\",\"output\":[],\"usage\":{}}}\n\n",
        ))];
        let inner = stream::iter(chunks).chain(stream::pending());
        let mut adapter = ResponsesSseToAnthropic::new(inner, "m");

        let result = timeout(Duration::from_secs(1), async {
            let mut encoded = String::new();
            while let Some(item) = adapter.next().await {
                encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }
            encoded
        })
        .await;

        let encoded =
            result.expect("adapter must return None within 1s after terminal event, not hang");
        assert!(
            encoded.contains("event: message_start"),
            "expected message_start, got: {encoded}"
        );
        assert!(
            encoded.contains("event: message_stop"),
            "expected message_stop, got: {encoded}"
        );
        assert!(
            encoded.contains("event: message_delta"),
            "expected message_delta, got: {encoded}"
        );
    }

    /// T10: P1-B regression — an upstream `error` SSE event must
    /// surface as `event: error` with `type_:"upstream_error"` and
    /// immediately terminate the stream (no hang, no message_stop).
    #[tokio::test]
    async fn adapter_hides_the_upstream_error_message_when_details_are_not_exposed() {
        // `expose_upstream_details=false`: this adapter's own error frame carries no upstream text.
        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: {\"type\":\"error\",\"code\":\"server_error\",\"message\":\"upstream is overloaded\"}\n\n",
        ))];
        let inner = stream::iter(chunks).chain(stream::pending());
        let mut adapter =
            ResponsesSseToAnthropic::new(inner, "m").with_expose_upstream_details(false);

        let mut encoded = String::new();
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while let Some(item) = adapter.next().await {
                encoded.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }
        })
        .await;
        assert!(
            result.is_ok(),
            "the adapter must terminate after an error event"
        );

        assert!(encoded.contains("event: error"), "{encoded}");
        assert!(
            !encoded.contains("upstream is overloaded"),
            "upstream text must not appear in an in-stream error frame: {encoded}"
        );
        assert!(
            encoded.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE),
            "should have become the generic wording: {encoded}"
        );
    }

    #[tokio::test]
    async fn midstream_error_event_surfaces_as_anthropic_error_and_terminates() {
        use std::time::Duration;
        use tokio::time::timeout;

        let chunks: Vec<reqwest::Result<Bytes>> = vec![Ok(Bytes::from_static(
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n\
              data: {\"type\":\"error\",\"code\":\"server_error\",\"message\":\"upstream is overloaded\"}\n\n",
        ))];
        let inner = stream::iter(chunks).chain(stream::pending());
        let mut adapter = ResponsesSseToAnthropic::new(inner, "m");

        let result = timeout(Duration::from_secs(1), async {
            let mut items = Vec::new();
            while let Some(item) = adapter.next().await {
                items.push(item.unwrap());
            }
            items
        })
        .await;

        let items = result.expect("adapter must terminate within 1s after error event, not hang");

        let encoded: String = items
            .iter()
            .map(|b| std::str::from_utf8(b).unwrap())
            .collect();

        // Must contain the error event.
        assert!(
            encoded.contains("event: error"),
            "expected event: error, got: {encoded}"
        );
        // Must NOT contain message_stop (final_stop_reason was cleared).
        assert!(
            !encoded.contains("event: message_stop"),
            "must NOT emit message_stop after error event, got: {encoded}"
        );
        // Must contain the upstream_error marker with correct Anthropic shape.
        assert!(
            encoded.contains("\"type\":\"error\""),
            "expected 'type: error' in envelope, got: {encoded}"
        );
        assert!(
            encoded.contains("\"type\":\"upstream_error\""),
            "expected upstream_error subtype, got: {encoded}"
        );
        // Must contain the error message text.
        assert!(
            encoded.contains("upstream is overloaded"),
            "expected error message, got: {encoded}"
        );
    }

    /// T14: P1-E regression — the error SSE envelope must use `"type"`
    /// not `"type_"`, and match the Anthropic error wire shape exactly.
    #[test]
    fn error_event_envelope_uses_type_not_type_under_score() {
        use crate::anthropic::StreamEvent;
        use crate::conversion::responses_stream::ResponsesStreamTranslator;
        use crate::responses::ResponsesStreamEvent;

        let mut t = ResponsesStreamTranslator::new("test_id", "test_model");
        let ev = ResponsesStreamEvent::Error {
            code: Some("server_error".into()),
            message: Some("upstream is overloaded".into()),
            param: None,
            sequence_number: 0,
            extra: serde_json::Value::default(),
        };
        let events = t.push_event(&ev);

        // push_event now returns StreamEvent::Error directly (no bypass).
        let error_ev = events
            .iter()
            .find(|e| matches!(e, StreamEvent::Error { .. }))
            .expect("should have error event");
        let payload = serde_json::to_string(error_ev).unwrap();
        let raw = format!("event: error\ndata: {}\n\n", payload);

        assert!(
            raw.starts_with("event: error"),
            "SSE event type must be 'error': {raw}"
        );
        assert!(
            raw.contains("\"type\":\"error\""),
            "wire envelope must use 'type' not 'type_': {raw}"
        );
        assert!(
            raw.contains("\"type\":\"upstream_error\""),
            "error subtype must be 'upstream_error': {raw}"
        );
        // Verify the payload is valid JSON matching Anthropic's error shape.
        let data_part = raw
            .strip_prefix("event: error\ndata: ")
            .and_then(|s| s.strip_suffix("\n\n"))
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(data_part).unwrap();
        assert_eq!(parsed["type"], "error");
        assert_eq!(parsed["error"]["type"], "upstream_error");
        assert_eq!(parsed["error"]["message"], "upstream is overloaded");
    }

    #[tokio::test]
    async fn event_name_emits_ping_for_ping_variant() {
        // The Responses translator never emits a Ping, but the
        // event_name() match must still handle it for completeness
        // (if a future Responses variant maps to an Anthropic
        // Ping, this arm is the one that takes it). Locking the
        // encoding here so a future rename of the wire-format name
        // is caught.
        assert_eq!(event_name(&StreamEvent::Ping), "ping");
    }

    #[test]
    fn event_name_emits_error_for_error_variant() {
        // Same rationale as ping: future-proofing the
        // event_name() match for the Error variant. The Responses
        // translator surfaces upstream errors via the chunk's HTTP
        // status (handled before SSE starts), so this arm is
        // currently only reachable when an Error event is injected
        // by the translator itself — but the wire-name contract is
        // still part of the public surface.
        use crate::anthropic::StreamEvent;
        let ev = StreamEvent::Error {
            error: serde_json::json!({"type": "upstream_error", "message": "boom"}),
        };
        assert_eq!(event_name(&ev), "error");
    }

    #[tokio::test]
    async fn list_models_returns_normalized_entries_on_success() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(header("authorization", "Bearer test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": [
                    {"id": "model-a", "display_name": "Model A", "owned_by": "org1", "created": 1000},
                    {"id": "model-b", "name": "Model B", "created": 2000},
                    {"id": "model-c"}
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("test-key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        let models = provider.list_models().await;
        let models = models.expect("expected Some(_)");
        assert_eq!(models.len(), 3);

        assert_eq!(models[0]["id"], "model-a");
        assert_eq!(models[0]["display_name"], "Model A");
        assert_eq!(models[0]["upstream_owned_by"], "org1");
        assert_eq!(models[0]["created"], 1000);

        assert_eq!(models[1]["id"], "model-b");
        assert_eq!(models[1]["display_name"], "Model B");
        // owned_by is filled in by the handler layer, not here.
        assert!(models[1].get("owned_by").is_none());

        assert_eq!(models[2]["id"], "model-c");
        assert_eq!(models[2]["display_name"], "model-c");
        assert!(models[2].get("owned_by").is_none());
    }

    #[tokio::test]
    async fn list_models_returns_none_on_non_success_status() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(401))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("test-key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        assert!(provider.list_models().await.is_none());
    }

    #[tokio::test]
    async fn list_models_returns_none_on_network_error() {
        // A port nothing listens on: the connect fails right away with
        // ECONNREFUSED, so `list_models` sees a transport error.
        //
        // Deliberately NOT `MockServer` + `drop(server)`: wiremock keeps
        // the listener bound after the public handle is dropped (the handle
        // only goes back to a process-global pool), so the request would
        // still be served — the test would assert nothing, and the leftover
        // request would leak into whichever test reuses the port.
        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            "http://127.0.0.1:1".to_string(),
            secret_string("test-key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        assert!(provider.list_models().await.is_none());
    }

    #[tokio::test]
    async fn list_models_returns_none_on_malformed_json() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("test-key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        assert!(provider.list_models().await.is_none());
    }

    #[tokio::test]
    async fn list_models_returns_none_when_data_field_is_missing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenaiResponsesProvider::new(
            "test".to_string(),
            server.uri(),
            secret_string("test-key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();

        assert!(provider.list_models().await.is_none());
    }

    // ── Client-facing Responses passthrough ─────────────────────────

    fn raw_responses_request() -> serde_json::Value {
        json!({
            "model": "claude-model",
            "input": "hello",
            "instructions": "be brief",
            "max_output_tokens": 64,
            "store": true,
            "text": {"verbosity": "low", "format": {"type": "json_object"}},
            "reasoning": {"effort": "medium", "summary": "auto"},
            // Modelled nowhere — raw fidelity means this must survive.
            "future_field": {"nested": [1, 2, 3]}
        })
    }

    fn typed_responses_request() -> crate::responses::ResponsesRequest {
        serde_json::from_value(json!({"model": "claude-model", "input": "hello"})).unwrap()
    }

    fn passthrough_provider(server: &MockServer) -> OpenaiResponsesProvider {
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-model".to_string(), "upstream-model".to_string());
        OpenaiResponsesProvider::new(
            "responses".to_string(),
            server.uri(),
            secret_string("test-key"),
            rewrite,
            reqwest::Client::new(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn responses_complete_passes_the_client_body_through_with_only_the_model_patched() {
        use std::sync::{Arc, Mutex};
        let server = MockServer::start().await;
        let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
        let sink = captured.clone();
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(move |req: &wiremock::Request| {
                *sink.lock().unwrap() = serde_json::from_slice(&req.body).ok();
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "resp_1",
                    "object": "response",
                    "status": "completed",
                    "output": []
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = passthrough_provider(&server);
        let raw = raw_responses_request();
        let out = provider
            .responses_complete(
                &typed_responses_request(),
                &raw,
                &HashMap::new(),
            )
            .await
            .unwrap();

        let sent = captured.lock().unwrap().clone().expect("body captured");
        let mut expected = raw.clone();
        expected["model"] = json!("upstream-model");
        assert_eq!(
            sent, expected,
            "passthrough must forward the client's body verbatim apart from the model"
        );
        expect_variant!(out, ResponsesOutput::Json(v) => {
            assert_eq!(v["id"], "resp_1");
        });
    }

    #[tokio::test]
    async fn responses_stream_forces_stream_true_and_forwards_bytes() {
        use futures_util::StreamExt;
        let server = MockServer::start().await;
        let sse = "event: response.created\ndata: {\"type\":\"response.created\"}\n\n\
                   event: response.completed\ndata: {\"type\":\"response.completed\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(wiremock::matchers::body_partial_json(json!({
                "model": "upstream-model",
                "stream": true,
                "future_field": {"nested": [1, 2, 3]}
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(sse.as_bytes(), "text/event-stream"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = passthrough_provider(&server);
        let out = provider
            .responses_stream(
                &typed_responses_request(),
                &raw_responses_request(),
                &HashMap::new(),
            )
            .await
            .unwrap();
        let ResponsesOutput::Stream(stream) = out else {
            panic!("expected a stream");
        };
        let mut body = Vec::new();
        let mut stream = stream;
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(
            String::from_utf8(body).unwrap(),
            sse,
            "passthrough must be byte-identical when upstream details are exposed"
        );
    }

    #[tokio::test]
    async fn responses_complete_surfaces_upstream_http_errors() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(401).set_body_string("{\"error\":\"bad key\"}"))
            .mount(&server)
            .await;

        let provider = passthrough_provider(&server);
        let err = provider
            .responses_complete(
                &typed_responses_request(),
                &raw_responses_request(),
                &HashMap::new(),
            )
            .await
            .err()
            .expect("401 must become an upstream error");
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 401);
        });
    }

    #[tokio::test]
    async fn responses_complete_treats_a_200_error_envelope_as_an_upstream_failure() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "error": {"message": "model not found", "type": "invalid_request_error"}
            })))
            .mount(&server)
            .await;

        let provider = passthrough_provider(&server);
        let err = provider
            .responses_complete(
                &typed_responses_request(),
                &raw_responses_request(),
                &HashMap::new(),
            )
            .await
            .err()
            .expect("a 200 error envelope must not be handed to the client as a success");
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
    }

    #[tokio::test]
    async fn responses_stream_scrubs_error_frames_when_details_are_hidden() {
        use futures_util::StreamExt;
        let server = MockServer::start().await;
        let sse = "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"secret upstream text\"}}}\n\n";
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(sse.as_bytes(), "text/event-stream"),
            )
            .mount(&server)
            .await;

        let mut provider = passthrough_provider(&server);
        provider.set_expose_upstream_details(false);
        let out = provider
            .responses_stream(
                &typed_responses_request(),
                &raw_responses_request(),
                &HashMap::new(),
            )
            .await
            .unwrap();
        let ResponsesOutput::Stream(stream) = out else {
            panic!("expected a stream");
        };
        let mut body = Vec::new();
        let mut stream = stream;
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        let text = String::from_utf8(body).unwrap();
        assert!(!text.contains("secret upstream text"), "{text}");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use crate::expect_variant;
    use crate::identity::OutboundIdentity;
    use crate::secrets::secret_string;
    use crate::test_support::HeaderAbsent;
    use serde_json::json;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Match, Mock, MockServer, Request, ResponseTemplate};

    /// wiremock's `header()` matcher splits values on commas, which
    /// breaks a User-Agent like `claude-cli/2.1.224 (external, ...)`.
    /// Compare the raw value verbatim instead.
    struct HeaderVerbatim(&'static str, &'static str);

    impl Match for HeaderVerbatim {
        fn matches(&self, request: &Request) -> bool {
            request.headers.get(self.0).and_then(|v| v.to_str().ok()) == Some(self.1)
        }
    }

    fn request() -> MessagesRequest {
        serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 32,
            "stream": false,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap()
    }

    fn provider(server: &MockServer, identity: OutboundIdentity) -> OpenaiResponsesProvider {
        let mut provider = OpenaiResponsesProvider::new(
            "responses".to_string(),
            server.uri(),
            secret_string("test-key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        provider.set_outbound_identity(identity);
        provider
    }

    fn headers(pairs: &[(&str, &str)]) -> std::collections::BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn responses_body() -> serde_json::Value {
        json!({
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-5",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "world"}]
            }],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
        })
    }

    #[tokio::test]
    async fn the_user_agent_override_reaches_the_wire() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(HeaderVerbatim("user-agent", "omp/18.14.0"))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let identity = OutboundIdentity::from_parts(
            "responses",
            Some("omp/18.14.0"),
            None,
            &Default::default(),
        );
        let provider = provider(&server, identity);
        let output = provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Json(_) => {});
    }

    #[tokio::test]
    async fn the_referer_and_custom_headers_reach_the_wire() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(header("http-referer", "https://omp.sh/"))
            .and(header("x-title", "omp"))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let identity = OutboundIdentity::from_parts(
            "responses",
            None,
            Some("https://omp.sh/"),
            &headers(&[("x-title", "omp")]),
        );
        let provider = provider(&server, identity);
        let output = provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Json(_) => {});
    }

    #[tokio::test]
    async fn an_unset_referer_is_not_sent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(HeaderAbsent("http-referer"))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider(&server, OutboundIdentity::default());
        let output = provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Json(_) => {});
    }
}
