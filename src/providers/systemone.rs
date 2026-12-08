//! Jev / TypeSafe System One passthrough provider.
//!
//! Sends the client's raw JSON body to `{api_base}/systemone`, patching only
//! `model` through the provider's rewrite table. The response body is
//! returned unmodified — the System One route has no model echo and no
//! response-header contract.
//!
//! The protocol has no streaming mode, so there is exactly one dispatch
//! method.

use async_trait::async_trait;
use secrecy::{ExposeSecret, SecretString};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

use crate::error::{ProxyError, Result};
use crate::identity::OutboundIdentity;
use crate::providers::Provider;
use crate::systemone::{
    SystemOneInbound, DANGER_ZONE_IMAGES, DANGER_ZONE_LONG_CONTEXT,
};

pub struct SystemOneProvider {
    name: String,
    /// Base URL with any trailing slash removed; requests go to
    /// `{api_base}/systemone`.
    api_base: String,
    api_key: SecretString,
    /// Empty = pass any model name verbatim; non-empty = explicit
    /// allow-list, exactly as on the other provider types.
    model_rewrite: HashMap<String, String>,
    identity: OutboundIdentity,
    http: reqwest::Client,
}

impl SystemOneProvider {
    pub fn new(
        name: String,
        api_base: String,
        api_key: SecretString,
        model_rewrite: HashMap<String, String>,
        http: reqwest::Client,
    ) -> Result<Self> {
        Ok(Self {
            name: name.clone(),
            api_base: api_base.trim_end_matches('/').to_string(),
            api_key,
            model_rewrite,
            identity: OutboundIdentity::from_parts(&name, None, None, &BTreeMap::new()),
            http,
        })
    }

    pub fn set_outbound_identity(&mut self, identity: OutboundIdentity) {
        self.identity = identity;
    }

    fn url(&self) -> String {
        format!("{}/systemone", self.api_base)
    }

    fn models_url(&self) -> String {
        format!("{}/models", self.api_base)
    }

    /// The error the Messages entry points return: this provider has no
    /// LLM dialect to convert to.
    fn wrong_protocol(&self) -> ProxyError {
        ProxyError::BadRequest(format!(
            "provider '{}' speaks the Jev System One API only; use /v1/systemone",
            self.name
        ))
    }

    /// Clone the client's raw body and patch `model` through the provider's
    /// rewrite table. Everything else — modelled or not — is the client's
    /// own bytes.
    fn passthrough_body(
        &self,
        raw: &Value,
        model: &str,
        model_rewrite: &HashMap<String, String>,
    ) -> Value {
        let mut body = raw.clone();
        let merged = self.merged_rewrite(model_rewrite);
        let effective = merged.get(model).cloned().unwrap_or_else(|| model.to_string());
        body["model"] = Value::String(effective);
        body
    }
}

#[async_trait]
impl Provider for SystemOneProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn can_serve_model(&self, model: &str) -> bool {
        // Same semantics as the other providers: empty rewrite = pass
        // through verbatim (the upstream has its own catalog); non-empty =
        // explicit allow-list.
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

    /// This provider speaks System One only. The Messages chain has no
    /// protocol-skip classification, so a misconfigured chain surfaces a
    /// clear 400 instead of an internal 500.
    async fn complete(
        &self,
        _req: &crate::anthropic::MessagesRequest,
        _model_rewrite: &HashMap<String, String>,
    ) -> Result<crate::providers::ProviderOutput> {
        Err(self.wrong_protocol())
    }

    async fn stream(
        &self,
        _req: &crate::anthropic::MessagesRequest,
        _model_rewrite: &HashMap<String, String>,
    ) -> Result<crate::providers::ProviderOutput> {
        Err(self.wrong_protocol())
    }

    async fn list_models(&self) -> Option<Vec<Value>> {
        let rb = self
            .http
            .get(self.models_url())
            .bearer_auth(self.api_key.expose_secret())
            .header("accept", "application/json");
        let resp = self.identity.apply(rb).send().await.ok()?;
        if !resp.status().is_success() {
            tracing::warn!(
                status = %resp.status(),
                provider = %self.name,
                "systemone list_models returned non-success"
            );
            return None;
        }
        let body: Value = resp.json().await.ok()?;
        let models = body.get("models")?.as_array()?;
        Some(
            models
                .iter()
                .filter_map(|entry| {
                    let id = entry.get("name")?.as_str()?;
                    let display_name = entry
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or(id);
                    // The handler fills in `owned_by` with the configured
                    // provider name. The catalog carries no `created`
                    // timestamp; `release_date` is a YYYY-MM-DD string.
                    Some(serde_json::json!({
                        "id": id,
                        "object": "model",
                        "created": 0,
                        "display_name": display_name,
                        "release_date": entry.get("release_date").cloned().unwrap_or(Value::Null),
                    }))
                })
                .collect(),
        )
    }

    async fn systemone_complete(
        &self,
        req: &SystemOneInbound<'_>,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<Value> {
        let body = self.passthrough_body(req.raw, req.model, model_rewrite);
        let rb = self
            .http
            .post(self.url())
            .bearer_auth(self.api_key.expose_secret())
            .header("accept", "application/json")
            .json(&body);
        // Identity first, then the per-request capability headers, applied
        // as a header map so they *replace* a static `headers:` entry of the
        // same name (`RequestBuilder::header` appends, which would leave a
        // stale `false` first in line).
        let mut rb = self
            .identity
            .apply_with_session(rb, req.client_session.as_deref());
        let mut capability = reqwest::header::HeaderMap::new();
        if req.danger_zone_images || req.body_requires_images() {
            capability.insert(
                reqwest::header::HeaderName::from_static(DANGER_ZONE_IMAGES),
                reqwest::header::HeaderValue::from_static("true"),
            );
        }
        if req.danger_zone_long_context {
            capability.insert(
                reqwest::header::HeaderName::from_static(DANGER_ZONE_LONG_CONTEXT),
                reqwest::header::HeaderValue::from_static("true"),
            );
        }
        if !capability.is_empty() {
            rb = rb.headers(capability);
        }

        let resp = rb.send().await?;
        let status = resp.status();
        let bytes = resp.bytes().await?;
        if !status.is_success() {
            return Err(ProxyError::Upstream {
                status: status.as_u16(),
                body: String::from_utf8_lossy(&bytes).to_string(),
            });
        }
        let value: Value = serde_json::from_slice(&bytes).map_err(|e| {
            ProxyError::Internal(format!(
                "systemone upstream returned a non-JSON body: {e}"
            ))
        })?;
        // A 200 carrying an error envelope is an upstream failure, not an
        // answer (some gateways reuse the success status for errors). The
        // official success body has no `error` key, so this cannot reject a
        // valid response.
        if crate::openai::looks_like_error_envelope(&value) {
            return Err(ProxyError::Upstream {
                status: 400,
                body: value.to_string(),
            });
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::secret_string;
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn provider(server: &MockServer, rewrite: HashMap<String, String>) -> SystemOneProvider {
        SystemOneProvider::new(
            "typesafe".to_string(),
            format!("{}/", server.uri()),
            secret_string("sk-test"),
            rewrite,
            reqwest::Client::new(),
        )
        .unwrap()
    }

    fn inbound<'a>(raw: &'a Value, model: &'a str) -> SystemOneInbound<'a> {
        SystemOneInbound {
            raw,
            model,
            client_session: None,
            danger_zone_images: false,
            danger_zone_long_context: false,
        }
    }

    fn body() -> Value {
        json!({
            "model": "judge",
            "state": "The customer was billed twice.",
            "questions": {"escalate": {"type": "noul", "instructions": "Needs a human?"}}
        })
    }

    #[tokio::test]
    async fn rewrites_model_and_sends_bearer_and_content_type() {
        let server = MockServer::start().await;
        let mut rewrite = HashMap::new();
        rewrite.insert("judge".to_string(), "jev-1.14".to_string());
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .and(header("authorization", "Bearer sk-test"))
            .and(header("content-type", "application/json"))
            .and(body_partial_json(json!({"model": "jev-1.14"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-1.14.0",
                "answers": {"escalate": {"type": "noul", "noul": 0.2}},
                "usage": {"input_tokens": 10, "output_tokens": 2}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let raw = body();
        let out = provider(&server, rewrite)
            .systemone_complete(&inbound(&raw, "judge"), &HashMap::new())
            .await
            .unwrap();
        // The response body is not rewritten: provenance survives.
        assert_eq!(out["model"], "jev-1.14.0");
    }

    #[tokio::test]
    async fn empty_rewrite_passes_the_model_verbatim() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .and(body_partial_json(json!({"model": "jev-1.14"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-1.14", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let raw = body();
        provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "jev-1.14"), &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn assets_auto_inject_the_images_header() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .and(header("typesafe-danger-zone-images", "true"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let raw = json!({
            "model": "m", "state": "see img-1",
            "questions": {"q": {"type": "noul", "instructions": "visible?"}},
            "assets": {"img-1": {"type": "image", "format": "png", "data_base64": ""}}
        });
        provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "m"), &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn box_question_auto_injects_the_images_header() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .and(header("typesafe-danger-zone-images", "true"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let raw = json!({
            "model": "m", "state": "x",
            "questions": {"where": {"type": "box", "instructions": "find it"}}
        });
        provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "m"), &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn long_context_header_is_forwarded_only_when_the_client_sent_it() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .and(header("typesafe-danger-zone-long-context", "true"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let raw = body();
        let mut req = inbound(&raw, "judge");
        req.danger_zone_long_context = true;
        provider(&server, HashMap::new())
            .systemone_complete(&req, &HashMap::new())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_200_error_envelope_is_an_upstream_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "error": {"type": "RegionError", "message": "not available"}
            })))
            .mount(&server)
            .await;
        let raw = body();
        let err = provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "judge"), &HashMap::new())
            .await
            .unwrap_err();
        crate::expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
    }

    #[tokio::test]
    async fn a_non_2xx_becomes_an_upstream_error_with_the_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(
                ResponseTemplate::new(403)
                    .set_body_string(r#"{"type":"error","error":{"type":"RegionError"}}"#),
            )
            .mount(&server)
            .await;
        let raw = body();
        let err = provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "judge"), &HashMap::new())
            .await
            .unwrap_err();
        crate::expect_variant!(err, ProxyError::Upstream { status, body } => {
            assert_eq!(status, 403);
            assert!(body.contains("RegionError"));
        });
    }

    #[tokio::test]
    async fn a_non_json_200_is_an_internal_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
            .mount(&server)
            .await;
        let raw = body();
        let err = provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "judge"), &HashMap::new())
            .await
            .unwrap_err();
        crate::expect_variant!(err, ProxyError::Internal(_) => {});
    }

    #[tokio::test]
    async fn list_models_normalizes_the_official_catalog() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [
                    {"name": "jev-latest", "description": "General-purpose", "release_date": "2026-09-15"},
                    {"name": "jev-preview", "description": "Latest", "release_date": "2026-10-14"}
                ]
            })))
            .mount(&server)
            .await;
        let models = provider(&server, HashMap::new()).list_models().await.unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["id"], "jev-latest");
        assert_eq!(models[0]["object"], "model");
        assert_eq!(models[0]["display_name"], "General-purpose");
        assert_eq!(models[0]["release_date"], "2026-09-15");
    }

    #[tokio::test]
    async fn list_models_is_none_on_non_success_or_malformed() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;
        assert!(provider(&server, HashMap::new()).list_models().await.is_none());
    }

    #[tokio::test]
    async fn the_outbound_body_is_the_client_body_with_only_model_patched() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .mount(&server)
            .await;
        let raw = json!({
            "model": "judge",
            "state": {"ticket": "T-1", "content": "hi"},
            "questions": {
                "route": {"type": "choice", "instructions": "where?",
                          "criteria": {"a": "A", "b": "B"}},
                "escalate": {"type": "noul", "instructions": "human?"}
            },
            "assets": {"img-1": {"type": "image", "url": "https://example.test/a.png"}},
            "vendor_field": {"keep": true}
        });
        provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "judge"), &HashMap::new())
            .await
            .unwrap();

        let requests = server.received_requests().await.unwrap();
        let sent: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(sent["model"], "judge");
        assert_eq!(sent["state"], raw["state"]);
        assert_eq!(sent["questions"], raw["questions"]);
        assert_eq!(sent["assets"], raw["assets"]);
        assert_eq!(sent["vendor_field"], raw["vendor_field"]);
        // Nothing else was invented.
        let mut keys: Vec<&str> = sent.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec!["assets", "model", "questions", "state", "vendor_field"]
        );
    }

    #[tokio::test]
    async fn capability_headers_are_absent_for_a_text_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .mount(&server)
            .await;
        let raw = body();
        provider(&server, HashMap::new())
            .systemone_complete(&inbound(&raw, "judge"), &HashMap::new())
            .await
            .unwrap();
        let requests = server.received_requests().await.unwrap();
        let headers = &requests[0].headers;
        assert!(headers.get(DANGER_ZONE_IMAGES).is_none());
        assert!(headers.get(DANGER_ZONE_LONG_CONTEXT).is_none());
    }

    #[tokio::test]
    async fn a_static_header_cannot_override_the_mandatory_images_header() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .mount(&server)
            .await;
        let mut headers = BTreeMap::new();
        headers.insert(DANGER_ZONE_IMAGES.to_string(), "false".to_string());
        let mut p = SystemOneProvider::new(
            "typesafe".to_string(),
            server.uri(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        p.set_outbound_identity(OutboundIdentity::from_parts(
            "typesafe",
            None,
            None,
            &headers,
        ));
        let raw = json!({
            "model": "m", "state": "x",
            "questions": {"q": {"type": "noul", "instructions": "yes?"}},
            "assets": {"img-1": {"type": "image", "url": "https://example.test/a.png"}}
        });
        p.systemone_complete(&inbound(&raw, "m"), &HashMap::new())
            .await
            .unwrap();
        let requests = server.received_requests().await.unwrap();
        let values: Vec<_> = requests[0]
            .headers
            .get_all(DANGER_ZONE_IMAGES)
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(values, vec!["true"], "the capability value must replace the static one");
    }

    #[tokio::test]
    async fn the_client_session_reaches_the_sentinel_header() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}
            })))
            .mount(&server)
            .await;
        let mut headers = BTreeMap::new();
        headers.insert("x-opencode-session".to_string(), "client-session".to_string());
        let mut p = SystemOneProvider::new(
            "oc_go".to_string(),
            server.uri(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        p.set_outbound_identity(OutboundIdentity::from_parts(
            "oc_go",
            None,
            None,
            &headers,
        ));
        let raw = body();
        let mut req = inbound(&raw, "judge");
        req.client_session = Some("sess-42".to_string());
        p.systemone_complete(&req, &HashMap::new()).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        assert_eq!(
            requests[0]
                .headers
                .get("x-opencode-session")
                .unwrap()
                .to_str()
                .unwrap(),
            "sess-42"
        );
    }

    #[tokio::test]
    async fn the_messages_entry_points_reject_with_a_clear_400() {
        let p = SystemOneProvider::new(
            "typesafe".into(),
            "http://x".into(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        let req: crate::anthropic::MessagesRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 1, "messages": []
        }))
        .unwrap();
        let complete = p
            .complete(&req, &HashMap::new())
            .await
            .err()
            .expect("Messages complete is rejected");
        let stream = p
            .stream(&req, &HashMap::new())
            .await
            .err()
            .expect("Messages stream is rejected");
        for err in [complete, stream] {
            crate::expect_variant!(err, ProxyError::BadRequest(message) => {
                assert!(message.contains("/v1/systemone"), "message={message}");
            });
        }
    }

    #[tokio::test]
    async fn list_models_is_none_on_malformed_shapes() {
        for body in [
            "not json".to_string(),
            json!({"models": 5}).to_string(),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path("/models"))
                .respond_with(ResponseTemplate::new(200).set_body_string(body))
                .mount(&server)
                .await;
            assert!(provider(&server, HashMap::new()).list_models().await.is_none());
        }
        // An entry without a `name` is dropped; the list becomes empty
        // (still `Some`, so the aggregator keeps unioning).
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"description": "no name"}]
            })))
            .mount(&server)
            .await;
        let models = provider(&server, HashMap::new()).list_models().await.unwrap();
        assert!(models.is_empty());
        // An entry without a description still yields a model (display_name
        // falls back to the id).
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{"name": "jev-latest"}]
            })))
            .mount(&server)
            .await;
        let models = provider(&server, HashMap::new()).list_models().await.unwrap();
        assert_eq!(models[0]["display_name"], "jev-latest");
    }

    #[tokio::test]
    async fn trailing_slash_on_api_base_is_stripped() {
        let p = SystemOneProvider::new(
            "x".into(),
            "https://example.test/v1///".into(),
            secret_string("k"),
            HashMap::new(),
            reqwest::Client::new(),
        )
        .unwrap();
        assert_eq!(p.url(), "https://example.test/v1/systemone");
        assert_eq!(p.models_url(), "https://example.test/v1/models");
    }

    #[test]
    fn can_serve_model_follows_the_allow_list_rule() {
        let mut rewrite = HashMap::new();
        rewrite.insert("judge".to_string(), "jev-1.14".to_string());
        let p = SystemOneProvider::new(
            "x".into(),
            "https://example.test".into(),
            secret_string("k"),
            rewrite,
            reqwest::Client::new(),
        )
        .unwrap();
        assert!(p.can_serve_model("judge"));
        assert!(!p.can_serve_model("other"));
    }
}
