//! Dual-protocol gateway provider.
//!
//! One provider entry that owns up to two protocol-specific upstream
//! implementations for the same account: an Anthropic-Messages endpoint
//! ([`AnthropicProvider`]) and an OpenAI endpoint (either
//! [`OpenAiCompatProvider`] for `api: chat` or [`OpenaiResponsesProvider`]
//! for `api: responses`).
//!
//! The gateway adds **no conversion code and no HTTP code of its own**:
//! every dispatch is delegated to the wrapper that already implements that
//! protocol. The composite exists so that one provider *name* — one
//! cooldown entry, one client-side rate-limit window, one `model_rewrite`
//! table — can own both dialects, which lets the router and the server
//! stay protocol-agnostic and untouched. Routing by inbound route and
//! protocol-skip rules: `docs/architecture/05-gateway.md`.
//!
//! Config validation rejects a gateway with neither an `anthropic:` nor
//! an `openai:` endpoint, so `build` always produces at least one LLM
//! side. The `systemone:` side is strictly additive — a systemone-only
//! gateway would leave `/v1/messages` with no side and no protocol-skip
//! path, so it is rejected too. The dispatch methods still fail closed
//! (an `Internal` error) instead of panicking if that invariant is ever
//! violated programmatically.

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use serde_json::Value;

use crate::anthropic::MessagesRequest;
use crate::error::{ProxyError, Result};
use crate::providers::anthropic::AnthropicProvider;
use crate::providers::openai_compat::OpenAiCompatProvider;
use crate::providers::openai_responses::OpenaiResponsesProvider;
use crate::providers::systemone::SystemOneProvider;
use crate::providers::{ChatOutput, Provider, ProviderOutput, ResponsesOutput};
use crate::responses::ResponsesRequest;
use crate::systemone::SystemOneInbound;

pub struct GatewayProvider {
    name: String,
    /// One table for every endpoint: empty = pass any name through
    /// verbatim, non-empty = explicit allow-list, exactly as on the
    /// single-protocol provider types.
    model_rewrite: HashMap<String, String>,
    /// The Anthropic-Messages endpoint, when configured.
    anthropic: Option<AnthropicProvider>,
    /// The OpenAI Chat Completions endpoint, when configured.
    openai_chat: Option<OpenAiCompatProvider>,
    /// The OpenAI Responses endpoint, when configured.
    openai_responses: Option<OpenaiResponsesProvider>,
    /// The System One endpoint, when configured. Strictly additive.
    systemone: Option<SystemOneProvider>,
}

/// Legacy two-way view used by the existing gateway tests. Production code
/// configures each OpenAI dialect independently through `from_sides`.
#[cfg(test)]
pub enum OpenAiSide {
    Chat(OpenAiCompatProvider),
    Responses(OpenaiResponsesProvider),
}
impl GatewayProvider {
    pub fn from_sides(
        name: String,
        model_rewrite: HashMap<String, String>,
        anthropic: Option<AnthropicProvider>,
        openai_chat: Option<OpenAiCompatProvider>,
        openai_responses: Option<OpenaiResponsesProvider>,
    ) -> Self {
        Self {
            name,
            model_rewrite,
            anthropic,
            openai_chat,
            openai_responses,
            systemone: None,
        }
    }

    #[cfg(test)]
    pub fn new(
        name: String,
        model_rewrite: HashMap<String, String>,
        anthropic: Option<AnthropicProvider>,
        openai: Option<OpenAiSide>,
    ) -> Self {
        let (openai_chat, openai_responses) = match openai {
            Some(OpenAiSide::Chat(p)) => (Some(p), None),
            Some(OpenAiSide::Responses(p)) => (None, Some(p)),
            None => (None, None),
        };
        Self::from_sides(name, model_rewrite, anthropic, openai_chat, openai_responses)
    }

    /// Attach the optional System One side. Kept as a builder so the many
    /// existing two-side call sites (tests included) stay untouched.
    pub fn with_systemone(mut self, systemone: Option<SystemOneProvider>) -> Self {
        self.systemone = systemone;
        self
    }

    /// The no-endpoint state config validation rejects. Fail closed with a
    /// 500 rather than panic on the request path.
    fn no_endpoint(&self) -> ProxyError {
        ProxyError::Internal(format!(
            "gateway provider '{}' has no endpoint configured",
            self.name
        ))
    }
}

/// Append `models` to `out`, skipping entries whose `id` was already
/// seen. The sub-provider catalogs are normalised and always carry an
/// `id`; an entry without one is kept rather than silently dropped.
fn push_deduped(out: &mut Vec<Value>, seen: &mut HashSet<String>, models: Vec<Value>) {
    for model in models {
        if let Some(id) = model.get("id").and_then(Value::as_str) {
            if !seen.insert(id.to_string()) {
                continue;
            }
        }
        out.push(model);
    }
}

#[async_trait]
impl Provider for GatewayProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn configured_model_rewrite(&self) -> &HashMap<String, String> {
        &self.model_rewrite
    }

    async fn list_models(&self) -> Option<Vec<Value>> {
        // Union of both catalogs, deduped by `id` (Anthropic first). The
        // `/v1/models` aggregator already tolerates `None` and merges
        // across providers; this is the only new aggregation.
        let mut out: Vec<Value> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        if let Some(anthropic) = &self.anthropic {
            if let Some(models) = anthropic.list_models().await {
                push_deduped(&mut out, &mut seen, models);
            }
        }
        if let Some(openai) = &self.openai_chat {
            if let Some(models) = openai.list_models().await {
                push_deduped(&mut out, &mut seen, models);
            }
        }
        if let Some(openai) = &self.openai_responses {
            if let Some(models) = openai.list_models().await {
                push_deduped(&mut out, &mut seen, models);
            }
        }
        if let Some(systemone) = &self.systemone {
            if let Some(models) = systemone.list_models().await {
                push_deduped(&mut out, &mut seen, models);
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    async fn complete(
        &self,
        req: &MessagesRequest,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        let mut last: Option<ProxyError> = None;
        if let Some(p) = &self.anthropic {
            match p.complete(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_responses {
            match p.complete(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_chat {
            match p.complete(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        Err(last.unwrap_or_else(|| self.no_endpoint()))
    }

    async fn stream(
        &self,
        req: &MessagesRequest,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        let mut last: Option<ProxyError> = None;
        if let Some(p) = &self.anthropic {
            match p.stream(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_responses {
            match p.stream(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_chat {
            match p.stream(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        Err(last.unwrap_or_else(|| self.no_endpoint()))
    }

    async fn responses_complete(
        &self,
        req: &ResponsesRequest,
        raw: &Value,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        let mut last: Option<ProxyError> = None;
        if let Some(p) = &self.openai_responses {
            match p.responses_complete(req, raw, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_chat {
            match p.responses_complete(req, raw, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.anthropic {
            match p.responses_complete(req, raw, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        Err(last.unwrap_or_else(|| self.no_endpoint()))
    }

    async fn responses_stream(
        &self,
        req: &ResponsesRequest,
        raw: &Value,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        let mut last: Option<ProxyError> = None;
        if let Some(p) = &self.openai_responses {
            match p.responses_stream(req, raw, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_chat {
            match p.responses_stream(req, raw, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.anthropic {
            match p.responses_stream(req, raw, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        Err(last.unwrap_or_else(|| self.no_endpoint()))
    }

    async fn chat_complete(
        &self,
        req: &crate::chat::ChatInbound<'_>,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ChatOutput> {
        let mut last: Option<ProxyError> = None;
        if let Some(p) = &self.openai_chat {
            match p.chat_complete(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_responses {
            match p.chat_complete(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.anthropic {
            match p.chat_complete(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        Err(last.unwrap_or_else(|| self.no_endpoint()))
    }

    async fn chat_stream(
        &self,
        req: &crate::chat::ChatInbound<'_>,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ChatOutput> {
        let mut last: Option<ProxyError> = None;
        if let Some(p) = &self.openai_chat {
            match p.chat_stream(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.openai_responses {
            match p.chat_stream(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        if let Some(p) = &self.anthropic {
            match p.chat_stream(req, model_rewrite).await {
                Err(e) if should_try_next(&e) => last = Some(e),
                other => return other,
            }
        }
        Err(last.unwrap_or_else(|| self.no_endpoint()))
    }

    /// `/v1/systemone` is served by the System One side only. An
    /// LLM-only gateway is a protocol skip (the same answer the trait
    /// default gives, which is why no cooldown is recorded).
    async fn systemone_complete(
        &self,
        req: &SystemOneInbound<'_>,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<Value> {
        match &self.systemone {
            Some(p) => p.systemone_complete(req, model_rewrite).await,
            None => Err(ProxyError::SystemOneProtocolUnsupported),
        }
    }
}


/// Errors that mean "this dialect could not encode the request", not "the
/// upstream failed". Only these advance to the next gateway side. Schema
/// strictification failures (e.g. an unresolvable `$ref`) are conversion
/// skips too, not upstream failures.
fn should_try_next(err: &ProxyError) -> bool {
    matches!(
        err,
        ProxyError::RequestNotConvertible { .. }
            | ProxyError::Schema(_)
            | ProxyError::ResponsesProtocolUnsupported
            | ProxyError::ChatProtocolUnsupported
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, ThinkingWhenAbsent};
    use crate::expect_variant;
    use crate::test_support::{chat_response, openai_request as request, JsonFieldAbsent};
    use crate::providers::{build, ProviderOutput, ResponsesOutput};
    use crate::secrets::secret_string;
    use futures_util::StreamExt;
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn anthropic_body() -> Value {
        json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "world"}],
            "model": "m",
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })
    }

    fn responses_body() -> Value {
        json!({
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "m",
            "status": "completed",
            "output": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        })
    }

    fn anthropic_side(server: &MockServer, name: &str) -> AnthropicProvider {
        AnthropicProvider::new(
            name.to_string(),
            secret_string("anthropic-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap()
    }

    fn chat_side(server: &MockServer, rewrite: HashMap<String, String>) -> OpenAiCompatProvider {
        OpenAiCompatProvider::new(
            "gw".to_string(),
            server.uri(),
            secret_string("openai-key"),
            rewrite,
            None,
            false,
            reqwest::Client::new(),
        )
        .unwrap()
    }

    fn responses_side(server: &MockServer, rewrite: HashMap<String, String>) -> OpenaiResponsesProvider {
        OpenaiResponsesProvider::new(
            "gw".to_string(),
            server.uri(),
            secret_string("openai-key"),
            rewrite,
            reqwest::Client::new(),
        )
        .unwrap()
    }

    fn upstream_rewrite() -> HashMap<String, String> {
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-model".to_string(), "upstream-model".to_string());
        rewrite
    }

    fn typed_responses(raw: &Value) -> ResponsesRequest {
        serde_json::from_value(raw.clone()).unwrap()
    }

    async fn drain(output: ProviderOutput) -> String {
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            let mut body = String::new();
            while let Some(item) = stream.next().await {
                body.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }
            body
        })
    }

    async fn drain_responses(output: ResponsesOutput) -> String {
        expect_variant!(output, ResponsesOutput::Stream(mut stream) => {
            let mut body = String::new();
            while let Some(item) = stream.next().await {
                body.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }
            body
        })
    }

    async fn drain_chat(output: ChatOutput) -> String {
        expect_variant!(output, ChatOutput::Stream(mut stream) => {
            let mut body = String::new();
            while let Some(item) = stream.next().await {
                body.push_str(std::str::from_utf8(&item.unwrap()).unwrap());
            }
            body
        })
    }

    fn chat_sse() -> &'static str {
        concat!(
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,\"total_tokens\":5}}\n\n",
            "data: [DONE]\n\n"
        )
    }

    #[tokio::test]
    async fn messages_route_serves_through_the_anthropic_endpoint() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("authorization", "Bearer anthropic-key"))
            .and(body_partial_json(json!({
                "model": "claude-sonnet-4-20250514",
                "messages": [{"role": "user", "content": "hello"}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_body()))
            .expect(1)
            .mount(&server)
            .await;
        // The OpenAI side must not be touched on the native path.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Chat(chat_side(&server, HashMap::new()))),
        );

        let out = gateway.complete(&request(false), &HashMap::new()).await.unwrap();
        expect_variant!(out, ProviderOutput::Json(v) => {
            assert_eq!(v["content"][0]["text"], "world");
        });
    }

    #[tokio::test]
    async fn messages_stream_route_serves_through_the_anthropic_endpoint() {
        let server = MockServer::start().await;
        let sse = "event: message_start\ndata: {\"type\":\"message_start\"}\n\n\
                   event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({"stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Chat(chat_side(&server, HashMap::new()))),
        );

        let out = gateway.stream(&request(true), &HashMap::new()).await.unwrap();
        assert_eq!(drain(out).await, sse);
    }

    #[tokio::test]
    async fn responses_route_passes_through_the_responses_endpoint_verbatim() {
        let server = MockServer::start().await;
        let raw = json!({
            "model": "claude-model",
            "input": "hello",
            "store": true,
            "future_field": {"nested": [1, 2, 3]}
        });
        let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
        let sink = captured.clone();
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(header("authorization", "Bearer openai-key"))
            .respond_with(move |req: &wiremock::Request| {
                *sink.lock().unwrap() = serde_json::from_slice(&req.body).ok();
                ResponseTemplate::new(200).set_body_json(responses_body())
            })
            .expect(1)
            .mount(&server)
            .await;
        // The Anthropic side exists but must not serve this route.
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Responses(responses_side(&server, upstream_rewrite()))),
        );

        let out = gateway
            .responses_complete(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();
        expect_variant!(out, ResponsesOutput::Json(v) => {
            assert_eq!(v["id"], "resp_1");
        });

        let sent = captured.lock().unwrap().clone().expect("body captured");
        let mut expected = raw.clone();
        expected["model"] = json!("upstream-model");
        assert_eq!(
            sent, expected,
            "passthrough must forward the client's body verbatim apart from the model"
        );
    }

    #[tokio::test]
    async fn responses_stream_route_passes_through_the_responses_endpoint() {
        let server = MockServer::start().await;
        let raw = json!({"model": "claude-model", "input": "hello"});
        let sse = "event: response.created\ndata: {\"type\":\"response.created\"}\n\n\
                   event: response.completed\ndata: {\"type\":\"response.completed\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_partial_json(json!({"model": "upstream-model", "stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Responses(responses_side(&server, upstream_rewrite()))),
        );

        let out = gateway
            .responses_stream(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();
        assert_eq!(drain_responses(out).await, sse);
    }

    #[tokio::test]
    async fn responses_route_converts_through_the_chat_endpoint() {
        let server = MockServer::start().await;
        let raw = json!({"model": "claude-model", "input": "hello"});
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer openai-key"))
            .and(body_partial_json(json!({"model": "upstream-model"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Chat(chat_side(&server, upstream_rewrite()))),
        );

        let out = gateway
            .responses_complete(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();
        expect_variant!(out, ResponsesOutput::Json(v) => {
            assert_eq!(v["object"], "response");
            assert_eq!(v["output"][0]["content"][0]["text"], "world");
        });
    }

    #[tokio::test]
    async fn responses_stream_route_converts_through_the_chat_endpoint() {
        let server = MockServer::start().await;
        let raw = json!({"model": "claude-model", "input": "hello"});
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(json!({"stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(chat_sse(), "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Chat(chat_side(&server, upstream_rewrite()))),
        );

        let out = gateway
            .responses_stream(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();
        let body = drain_responses(out).await;
        assert!(body.contains("event: response.created"), "got {body}");
        assert!(body.contains("event: response.completed"), "got {body}");
        assert!(body.contains("\"text\":\"hello\""), "got {body}");
    }

    #[tokio::test]
    async fn responses_route_on_an_anthropic_only_gateway_converts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_body()))
            .expect(1)
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            None,
        );
        let raw = json!({"model": "claude-model", "input": "hello"});
        let typed = typed_responses(&raw);

        let out = gateway
            .responses_complete(&typed, &raw, &HashMap::new())
            .await
            .unwrap();
        expect_variant!(out, ResponsesOutput::Json(v) => {
            assert_eq!(v["object"], "response");
            assert_eq!(v["output"][0]["content"][0]["text"], "world");
        });
    }

    // ── Chat Completions route ────────────────────────────────────────

    fn chat_inbound(raw: &Value) -> crate::chat::ChatInbound<'_> {
        crate::chat::ChatInbound::from_raw(raw, None).unwrap()
    }

    #[tokio::test]
    async fn chat_route_uses_the_chat_endpoint_and_patches_the_model() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(json!({
                "model": "upstream-model",
                "stream": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
            .expect(1)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            // The Anthropic side exists but must be ignored: protocol match
            // beats natural preference.
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Chat(chat_side(&server, upstream_rewrite()))),
        );

        let raw = json!({
            "model": "claude-model",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let out = gateway
            .chat_complete(&chat_inbound(&raw), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(out, ChatOutput::Json(v) => {
            assert_eq!(v["choices"][0]["message"]["content"], "world");
        });
    }

    #[tokio::test]
    async fn chat_stream_route_uses_the_chat_endpoint() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(json!({"stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(chat_sse(), "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            None,
            Some(OpenAiSide::Chat(chat_side(&server, upstream_rewrite()))),
        );
        let raw = json!({
            "model": "claude-model",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let out = gateway
            .chat_stream(&chat_inbound(&raw), &HashMap::new())
            .await
            .unwrap();
        let body = drain_chat(out).await;
        assert_eq!(body, chat_sse());
    }

    #[tokio::test]
    async fn chat_on_a_responses_only_gateway_converts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(responses_body()))
            .expect(1)
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            None,
            Some(OpenAiSide::Responses(responses_side(
                &server,
                HashMap::new(),
            ))),
        );
        let raw = json!({
            "model": "claude-model",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let out = gateway
            .chat_complete(&chat_inbound(&raw), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(out, ChatOutput::Json(v) => {
            assert_eq!(v["object"], "chat.completion");
            assert!(v["choices"].is_array());
        });
    }

    #[tokio::test]
    async fn chat_on_an_anthropic_only_gateway_converts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_body()))
            .expect(1)
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            None,
        );
        let raw = json!({
            "model": "claude-model",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let out = gateway
            .chat_complete(&chat_inbound(&raw), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(out, ChatOutput::Json(v) => {
            assert_eq!(v["choices"][0]["message"]["content"], "world");
        });
    }

    #[tokio::test]
    async fn messages_route_on_an_openai_only_gateway_uses_the_converter() {
        // Chat side serves /v1/messages by converting.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
            .expect(1)
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            None,
            Some(OpenAiSide::Chat(chat_side(&server, HashMap::new()))),
        );
        let out = gateway.complete(&request(false), &HashMap::new()).await.unwrap();
        expect_variant!(out, ProviderOutput::Json(v) => {
            assert_eq!(v["content"][0]["text"], "world");
        });

        // Responses side serves /v1/messages by converting too.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "model": "m",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "world"}]
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            None,
            Some(OpenAiSide::Responses(responses_side(&server, HashMap::new()))),
        );
        let out = gateway.complete(&request(false), &HashMap::new()).await.unwrap();
        expect_variant!(out, ProviderOutput::Json(v) => {
            assert_eq!(v["content"][0]["text"], "world");
        });

    }

    #[tokio::test]
    async fn stream_dispatches_to_each_openai_side() {
        // Chat side stream.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(json!({"stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(chat_sse(), "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            None,
            Some(OpenAiSide::Chat(chat_side(&server, HashMap::new()))),
        );
        let body = drain(gateway.stream(&request(true), &HashMap::new()).await.unwrap()).await;
        assert!(body.contains("event: message_start"), "got {body}");

        // Responses side stream.
        let server = MockServer::start().await;
        let sse = "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"in_progress\",\"output\":[],\"usage\":{}}}\n\n\
                   data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r\",\"object\":\"response\",\"created_at\":0,\"model\":\"m\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_partial_json(json!({"stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            None,
            Some(OpenAiSide::Responses(responses_side(&server, HashMap::new()))),
        );
        let body = drain(gateway.stream(&request(true), &HashMap::new()).await.unwrap()).await;
        assert!(body.contains("event: message_start"), "got {body}");
        assert!(body.contains("event: message_stop"), "got {body}");
    }

    #[tokio::test]
    async fn gateway_without_endpoints_fails_closed() {
        // Config validation rejects this, but a programmatic build must
        // not panic.
        let gateway = GatewayProvider::new("gw".to_string(), HashMap::new(), None, None);
        assert!(matches!(
            gateway.complete(&request(false), &HashMap::new()).await,
            Err(ProxyError::Internal(_))
        ));
        assert!(matches!(
            gateway.stream(&request(true), &HashMap::new()).await,
            Err(ProxyError::Internal(_))
        ));
    }

    #[test]
    fn can_serve_model_uses_the_shared_table() {
        let empty = GatewayProvider::new("gw".to_string(), HashMap::new(), None, None);
        assert!(empty.can_serve_model("any-name"));

        let gateway = GatewayProvider::new("gw".to_string(), upstream_rewrite(), None, None);
        assert!(gateway.can_serve_model("claude-model"));
        assert!(!gateway.can_serve_model("other-model"));
    }

    #[test]
    fn merged_rewrite_combines_configured_and_runtime_maps() {
        let gateway = GatewayProvider::new("gw".to_string(), upstream_rewrite(), None, None);
        let mut runtime = HashMap::new();
        runtime.insert("extra".to_string(), "runtime-model".to_string());

        let merged = gateway.merged_rewrite(&runtime);
        assert_eq!(
            merged.get("claude-model").map(String::as_str),
            Some("upstream-model")
        );
        assert_eq!(merged.get("extra").map(String::as_str), Some("runtime-model"));
        assert_eq!(merged.len(), 2);
    }

    #[tokio::test]
    async fn list_models_unions_both_catalogs_and_dedupes_by_id() {
        let server = MockServer::start().await;
        // The Anthropic wrapper lists `{base}/v1/models`, the OpenAI one
        // `{base}/models`. Both return the same catalog, which must not
        // duplicate entries in the union.
        let catalog = json!({
            "data": [
                {"id": "model-a", "display_name": "A"},
                {"id": "model-b", "display_name": "B"}
            ]
        });
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(catalog.clone()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(catalog))
            .expect(1)
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Chat(chat_side(&server, HashMap::new()))),
        );
        let models = gateway.list_models().await.expect("catalog");
        let ids: Vec<&str> = models
            .iter()
            .filter_map(|m| m.get("id").and_then(Value::as_str))
            .collect();
        assert_eq!(ids, vec!["model-a", "model-b"]);
    }

    #[tokio::test]
    async fn list_models_returns_none_when_both_catalogs_are_unavailable() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let gateway = GatewayProvider::new(
            "gw".to_string(),
            HashMap::new(),
            Some(anthropic_side(&server, "gw")),
            Some(OpenAiSide::Chat(chat_side(&server, HashMap::new()))),
        );
        assert!(gateway.list_models().await.is_none());
    }

    /// Build the gateway through the real factory so the identity
    /// materialisation (once, cloned twice) is what is under test.
    fn built_gateway(yaml: &str) -> crate::providers::SharedProvider {
        let cfg = Config::parse(yaml).expect("gateway config parses");
        build(&cfg.providers[0], reqwest::Client::new(), true).expect("gateway builds")
    }

    fn gateway_yaml(server: &MockServer, openai_field: &str, extra: &str) -> String {
        format!(
            r#"
providers:
  - name: gw
    type: gateway
    api_key: provider-key
    anthropic: "{}"
    {openai_field}: "{}"
{extra}models:
  - name: claude-model
    primary: gw
"#,
            server.uri(),
            server.uri(),
        )
    }

    #[tokio::test]
    async fn build_materialises_one_identity_for_both_endpoints() {
        let server = MockServer::start().await;
        let session_headers: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));

        let sink = session_headers.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                sink.lock().unwrap().push(
                    req.headers
                        .get("x-session")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string),
                );
                ResponseTemplate::new(200).set_body_json(anthropic_body())
            })
            .expect(1)
            .mount(&server)
            .await;

        let session_headers2 = session_headers.clone();
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(move |req: &wiremock::Request| {
                session_headers2.lock().unwrap().push(
                    req.headers
                        .get("x-session")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string),
                );
                ResponseTemplate::new(200).set_body_json(responses_body())
            })
            .expect(1)
            .mount(&server)
            .await;

        let yaml = gateway_yaml(
            &server,
            "openai_responses",
            "    user_agent: \"ua-test/1.0\"\n    referer: \"https://ref.test/\"\n    headers:\n      x-session: auto\n      x-title: custom\n",
        );
        let gateway = built_gateway(&yaml);

        gateway.complete(&request(false), &HashMap::new()).await.unwrap();
        let raw = json!({"model": "claude-model", "input": "hello"});
        gateway
            .responses_complete(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();

        let sessions = session_headers.lock().unwrap().clone();
        assert_eq!(sessions.len(), 2, "both endpoints must be hit");
        assert!(sessions[0].is_some(), "the auto sentinel must emit an id");
        assert_eq!(
            sessions[0], sessions[1],
            "one provider must carry one stable id on both endpoints"
        );
    }

    #[tokio::test]
    async fn endpoint_key_override_wins_on_the_wire() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("authorization", "Bearer anthropic-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_body()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer provider-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
            .expect(1)
            .mount(&server)
            .await;

        let yaml = format!(
            r#"
providers:
  - name: gw
    type: gateway
    api_key: provider-key
    anthropic: "{}"
    anthropic_api_key: anthropic-key
    openai_chat: "{}"
models:
  - name: claude-model
    primary: gw
"#,
            server.uri(),
            server.uri(),
        );
        let gateway = built_gateway(&yaml);

        gateway.complete(&request(false), &HashMap::new()).await.unwrap();
        let raw = json!({"model": "claude-model", "input": "hello"});
        gateway
            .responses_complete(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn thinking_when_absent_stays_on_the_anthropic_side() {
        let server = MockServer::start().await;
        // Default `disabled`: the Anthropic endpoint sees the injection.
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({"thinking": {"type": "disabled"}})))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_body()))
            .expect(1)
            .mount(&server)
            .await;
        // The Chat endpoint — used only for the Responses inbound — must
        // never see Anthropic vocabulary.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
            .expect(1)
            .mount(&server)
            .await;

        let yaml = gateway_yaml(&server, "openai_chat", "");
        let gateway = built_gateway(&yaml);

        gateway.complete(&request(false), &HashMap::new()).await.unwrap();
        let raw = json!({"model": "claude-model", "input": "hello"});
        gateway
            .responses_complete(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn responses_side_uses_the_configured_api_variant() {
        // A gateway with `api: chat` must not post to /responses.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
            .expect(1)
            .mount(&server)
            .await;

        let yaml = gateway_yaml(&server, "openai_chat", "");
        let gateway = built_gateway(&yaml);
        let raw = json!({"model": "claude-model", "input": "hello"});
        gateway
            .responses_complete(&typed_responses(&raw), &raw, &HashMap::new())
            .await
            .unwrap();
    }

    // --- System One side -------------------------------------------------

    fn systemone_side(server: &MockServer) -> crate::providers::systemone::SystemOneProvider {
        crate::providers::systemone::SystemOneProvider::new(
            "gw".to_string(),
            server.uri(),
            secret_string("systemone-key"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap()
    }

    fn typed_systemone<'a>(raw: &'a Value) -> crate::systemone::SystemOneInbound<'a> {
        crate::systemone::SystemOneInbound {
            raw,
            model: "jev-1.14",
            client_session: None,
            danger_zone_images: false,
            danger_zone_long_context: false,
        }
    }

    #[tokio::test]
    async fn the_systemone_side_serves_the_route_and_unions_the_catalog() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-1.14.0",
                "answers": {},
                "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "jev-latest", "description": "jev", "release_date": "2026-09-15"}]
            })))
            .mount(&server)
            .await;

        let gateway = GatewayProvider::new("gw".into(), HashMap::new(), None, None)
            .with_systemone(Some(systemone_side(&server)));
        let raw = json!({
            "model": "jev-1.14", "state": "x",
            "questions": {"q": {"type": "noul", "instructions": "yes?"}}
        });
        let out = gateway
            .systemone_complete(&typed_systemone(&raw), &HashMap::new())
            .await
            .unwrap();
        assert_eq!(out["model"], "jev-1.14.0");

        let models = gateway.list_models().await.unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["id"], "jev-latest");
    }

    #[tokio::test]
    async fn an_llm_only_gateway_skips_the_systemone_route() {
        let gateway = GatewayProvider::new("gw".into(), HashMap::new(), None, None);
        let raw = json!({
            "model": "jev-1.14", "state": "x",
            "questions": {"q": {"type": "noul", "instructions": "yes?"}}
        });
        let err = gateway
            .systemone_complete(&typed_systemone(&raw), &HashMap::new())
            .await
            .unwrap_err();
        expect_variant!(err, ProxyError::SystemOneProtocolUnsupported => {});
    }

    #[tokio::test]
    async fn the_systemone_side_shares_the_identity_and_the_rewrite_table() {
        let server = MockServer::start().await;
        let ids: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));

        let sink = ids.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                sink.lock().unwrap().push(
                    req.headers
                        .get("x-session")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string),
                );
                ResponseTemplate::new(200).set_body_json(anthropic_body())
            })
            .expect(1)
            .mount(&server)
            .await;

        let sink2 = ids.clone();
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .and(body_partial_json(json!({"model": "jev-1.14"})))
            .respond_with(move |req: &wiremock::Request| {
                sink2.lock().unwrap().push(
                    req.headers
                        .get("x-session")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string),
                );
                ResponseTemplate::new(200).set_body_json(json!({
                    "model": "jev-1.14.0", "answers": {},
                    "usage": {"input_tokens": 1, "output_tokens": 0}
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let yaml = format!(
            r#"
providers:
  - name: gw
    type: gateway
    api_key: provider-key
    anthropic: "{}"
    systemone: "{}"
    model_rewrite:
      "judge": "jev-1.14"
    headers:
      x-session: auto
models:
  - name: judge
    primary: gw
"#,
            server.uri(),
            server.uri()
        );
        let gateway = built_gateway(&yaml);

        gateway.complete(&request(false), &HashMap::new()).await.unwrap();
        let raw = json!({
            "model": "judge", "state": "x",
            "questions": {"q": {"type": "noul", "instructions": "yes?"}}
        });
        let req = crate::systemone::SystemOneInbound {
            raw: &raw,
            model: "judge",
            client_session: None,
            danger_zone_images: false,
            danger_zone_long_context: false,
        };
        gateway
            .systemone_complete(&req, &HashMap::new())
            .await
            .unwrap();

        let seen = ids.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "both sides must be hit");
        assert!(seen[0].is_some());
        assert_eq!(
            seen[0], seen[1],
            "one provider must carry one stable id on every side"
        );
    }

    #[test]
    fn schema_errors_are_conversion_skips() {
        let err = ProxyError::Schema(crate::conversion::util::SchemaError {
            message: "strictify_schema: external $ref not supported".into(),
        });
        assert!(should_try_next(&err));
        assert!(!should_try_next(&ProxyError::Upstream {
            status: 500,
            body: "x".into(),
            recovery: None,
        }));
    }
}
