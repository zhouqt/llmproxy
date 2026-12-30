//! End-to-end integration tests for the fallback router using a real
//! wiremock HTTP server as a mock LLM provider.
//!
//! Goal: every test below exercises the *full* routing path
//! (Router::complete / Router::stream / messages_handler / stream_response)
//! through actual HTTP frames, not in-process mocks. This is the only
//! way to verify wire-level behaviour (request body shape, retry
//! sequencing, response status mapping, fallback chain behaviour,
//! header injection) end-to-end.
//!
//! Strategy:
//! - Each test spins up its own MockServer instance so per-test routing
//!   is isolated.
//! - The Anthropic-format proxy endpoint is exercised through
//!   `tower::ServiceExt::oneshot` (no TCP listener required) so the
//!   tests stay fast and don't conflict on ports.
//! - Where the test only needs to exercise the router (and not the
//!   HTTP layer), we exercise the Router directly.
//!
//! These tests must NOT modify any production code to make them
//! pass — see `docs/TEST_PLAN.md` and the project memory entry
//! "no test-only functional code".

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use llmproxy::anthropic::MessagesRequest;
use llmproxy::config::{Config, ModelConfig, ProviderConfig, RateLimitConfig, ServerConfig};
use llmproxy::cooldown::CooldownCache;
use llmproxy::error::{ProxyError, Result};
use llmproxy::providers::{Provider, ProviderOutput, SharedProvider};
use llmproxy::router::{LocalSkipReason, RouteStep, Router};
use llmproxy::secrets::secret_string;
use llmproxy::state::AppState;
use llmproxy::usage::UsageStats;

fn no_rewrite() -> &'static HashMap<String, String> {
    static EMPTY: std::sync::LazyLock<HashMap<String, String>> =
        std::sync::LazyLock::new(HashMap::new);
    &EMPTY
}

// ────────────────────────────────────────────────────────────────────────
// Mock LLM provider that talks real HTTP via wiremock.
// ────────────────────────────────────────────────────────────────────────

/// Real-shape Anthropic-compatible response (the proxy translates OpenAI
/// upstream responses into this before returning to the client).
fn anthropic_ok(text: &str, model: &str) -> Value {
    json!({
        "id": "msg_integration",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "model": model,
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 5, "output_tokens": 3}
    })
}

/// Build a wiremock-complete-test provider config that points at the
/// given MockServer and treats itself as an OpenAI-compatible endpoint.
fn wiremock_provider(name: &str, server: &MockServer) -> SharedProvider {
    Arc::new(WiremockOpenAiProvider {
        name: name.to_string(),
        base_url: server.uri(),
        api_key: "wiremock-key".to_string(),
    })
}

struct WiremockOpenAiProvider {
    name: String,
    base_url: String,
    api_key: String,
}

#[async_trait]
impl Provider for WiremockOpenAiProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn configured_model_rewrite(&self) -> &HashMap<String, String> {
        no_rewrite()
    }

    async fn complete(
        &self,
        req: &MessagesRequest,
        _model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        let body = json!({
            "model": req.model,
            "messages": [{"role": "user", "content": req.messages[0].to_string_value()}],
            "stream": false
        });
        let url = format!("{}/v1/messages", self.base_url.trim_end_matches('/'));
        let resp = reqwest::Client::new()
            .post(&url)
            .header("authorization", format!("Bearer {}", self.api_key))
            .json(&body)
            .send()
            .await
            .map_err(ProxyError::Http)?;

        let status = resp.status();
        let text = resp.text().await.map_err(ProxyError::Http)?;
        if !status.is_success() {
            return Err(ProxyError::Upstream {
                status: status.as_u16(),
                body: text,
                recovery: None,
            });
        }
        let parsed: Value = serde_json::from_str(&text).map_err(ProxyError::Json)?;
        Ok(ProviderOutput::Json(parsed))
    }

    async fn stream(
        &self,
        _req: &MessagesRequest,
        _model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        unimplemented!("stream path covered by tests/server.rs unit tests")
    }
}

// Helper: convert the first message to a string for wiremock body.
trait MessageContentToString {
    fn to_string_value(&self) -> String;
}

impl MessageContentToString for llmproxy::anthropic::Message {
    fn to_string_value(&self) -> String {
        match &self.content {
            llmproxy::anthropic::MessageContent::Text(t) => t.clone(),
            llmproxy::anthropic::MessageContent::Blocks(_) => "[blocks]".to_string(),
        }
    }
}

// ────────────────────────────────────────────────────────────────────────
// Router-level tests using real wiremock servers.
// ────────────────────────────────────────────────────────────────────────

fn make_req(model: &str) -> MessagesRequest {
    serde_json::from_value(json!({
        "model": model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap()
}

/// Multi-turn request whose history carries an assistant thinking block
/// (with a signature) — the exact scenario that makes the
/// AnthropicProvider's strip-and-retry fire on a thinking 400.
fn make_thinking_history_req(model: &str) -> MessagesRequest {
    serde_json::from_value(json!({
        "model": model,
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 2000},
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "let me think", "signature": "sig-1"},
                {"type": "text", "text": "previous answer"}
            ]},
            {"role": "user", "content": "continue"}
        ]
    }))
    .unwrap()
}

#[tokio::test]
async fn mock_llm_provider_primary_succeeds_returns_anthropic_response() {
    // A primary provider whose /v1/messages endpoint returns a valid
    // Anthropic-shaped JSON response must round-trip through
    // Router::complete without touching any fallback chain.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("hello back", "claude-test")),
        )
        .expect(1)
        .mount(&server)
        .await;

    let mut providers = HashMap::new();
    providers.insert("primary".to_string(), wiremock_provider("primary", &server));
    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        cooldown_max_backoff_seconds:
            llmproxy::config::default_cooldown_max_backoff_seconds(),
        secrets: Default::default(),
        providers: vec![ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: "primary".to_string(),
            api_key: secret_string("k"),
            api_base: server.uri(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        }],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec![],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 1,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "hello back");
    assert!(
        attempts.is_empty(),
        "primary succeeded; no fallback expected"
    );
}

#[tokio::test]
async fn mock_llm_provider_falls_back_when_primary_returns_429() {
    // Primary returns 429; the router must (a) record an attempt and (b)
    // call backup. backup's response must be the one returned to the
    // caller (with the failed-providers header fed by the attempts list).
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(429).set_body_string("rate limited"))
        .expect(1)
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from backup", "claude-test")),
        )
        .expect(1)
        .mount(&backup)
        .await;

    let primary_provider = wiremock_provider("primary", &primary);
    let backup_provider = wiremock_provider("backup", &backup);

    let mut providers = HashMap::new();
    providers.insert("primary".to_string(), primary_provider);
    providers.insert("backup".to_string(), backup_provider);

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "from backup");
    assert_eq!(attempts.len(), 1, "exactly one attempt (primary's 429)");
    match &attempts[0] {
        RouteStep::Failed {
            provider,
            status,
            body,
        } => {
            assert_eq!(provider, "primary");
            assert_eq!(*status, 429);
            assert_eq!(body, "rate limited");
        }
        other => panic!("expected RouteStep::Failed, got {other:?}"),
    }
}

// ────────────────────────────────────────────────────────────────────────
// Client-side rate limit (`rate_limit:` provider block).
// ────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn rate_limit_rpm_exhaustion_falls_back_without_cooldown() {
    // rpm 1 + max_wait 0: the first request admits and serves from the
    // primary; the second request's gate refuses instantly (the window
    // entry from the first is still inside the 60 s window) and the
    // chain moves on. Crucially the throttle is a *local skip*: the
    // provider must NOT land in the cooldown cache — a third request
    // made after the window has room again would go straight to it.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from primary", "claude-test")),
        )
        .expect(1)
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from backup", "claude-test")),
        )
        .expect(1)
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert("primary".to_string(), wiremock_provider("primary", &primary));
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,
                rate_limit: Some(RateLimitConfig {
                    rpm: Some(1),
                    tpm: None,
                    max_concurrency: None,
                    max_wait_ms: Some(0),
                }),

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();

    // First request: admitted, served by the primary.
    let (out, attempts) = {
        let (out, attempts, _served) = router
            .complete(model_cfg, &make_req("claude-test"))
            .await
            .unwrap();
        (out, attempts)
    };
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "from primary");
    assert!(
        attempts.is_empty(),
        "healthy dispatch records no attempts, got {attempts:?}"
    );

    // Second request: the gate throttles the primary instantly (max_wait
    // 0 — never waits), the chain advances to backup. No cooldown was
    // recorded, so this is a LocalSkip, not a Failed step.
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "from backup");
    assert_eq!(attempts.len(), 1, "the throttled primary is the only step");
    llmproxy::expect_variant!(&attempts[0], RouteStep::LocalSkip { provider, reason } => {
        assert_eq!(provider, "primary");
        assert_eq!(*reason, LocalSkipReason::Throttled);
    });
}

#[tokio::test]
async fn rate_limit_generous_window_serves_every_request_from_primary() {
    // A window the two requests never exhaust must not perturb
    // dispatch: both requests go straight to the primary, no attempts
    // recorded, no fallback log noise.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from primary", "claude-test")),
        )
        .expect(2)
        .mount(&primary)
        .await;

    let mut providers = HashMap::new();
    providers.insert("primary".to_string(), wiremock_provider("primary", &primary));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: "primary".to_string(),
            api_key: secret_string("k"),
            api_base: primary.uri(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: Some(RateLimitConfig {
                rpm: Some(100),
                tpm: None,
                max_concurrency: None,
                max_wait_ms: None,
            }),
        }],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec![],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
    let model_cfg = router.find_model("claude-test").unwrap();

    for _ in 0..2 {
        let (out, attempts, _served) = router
            .complete(model_cfg, &make_req("claude-test"))
            .await
            .unwrap();
        let ProviderOutput::Json(body) = out else {
            panic!("expected JSON output");
        };
        assert_eq!(body["content"][0]["text"], "from primary");
        assert!(attempts.is_empty(), "got {attempts:?}");
    }
}

#[tokio::test]
async fn rate_limit_concurrency_slot_sends_the_second_request_to_backup() {
    // max_concurrency 1: while the first request is in flight (the
    // primary's mock answers with a small delay to hold the slot), a
    // concurrent second request cannot admit within max_wait 0 and
    // falls to the backup. Exactly one request may reach each mock.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(anthropic_ok("from primary", "claude-test"))
                .set_delay(Duration::from_millis(150)),
        )
        .expect(1)
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from backup", "claude-test")),
        )
        .expect(1)
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert("primary".to_string(), wiremock_provider("primary", &primary));
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,
                rate_limit: Some(RateLimitConfig {
                    rpm: None,
                    tpm: None,
                    max_concurrency: Some(1),
                    max_wait_ms: Some(0),
                }),

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Arc::new(Router::new(Arc::new(cfg), providers, CooldownCache::new()));

    let mut handles = Vec::new();
    for _ in 0..2 {
        let router = Arc::clone(&router);
        handles.push(tokio::spawn(async move {
            let model_cfg = router.find_model("claude-test").unwrap();
            router
                .complete(model_cfg, &make_req("claude-test"))
                .await
                .unwrap()
        }));
    }
    let mut bodies = Vec::new();
    for h in handles {
        let (out, _attempts, _served) = h.await.unwrap();
        let ProviderOutput::Json(body) = out else {
            panic!("expected JSON output");
        };
        bodies.push(body["content"][0]["text"].as_str().unwrap().to_string());
    }
    bodies.sort();
    assert_eq!(
        bodies,
        vec!["from backup".to_string(), "from primary".to_string()],
        "exactly one request per backend: the in-flight slot admits one, the other throttles to the fallback"
    );
}

#[tokio::test]
async fn copilot_endpoint_rejection_400_triggers_fallback() {
    // Copilot rejects a responses-only model sent to the chat
    // endpoint with a 400 body that `is_model_unsupported` now
    // recognizes ("is not accessible via the /"). The router must
    // classify it as model-unsupported, record the attempt, and
    // advance to the fallback provider instead of leaking the 400
    // to the client. This is the end-to-end guard for the
    // responses-default routing change in copilot.rs.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "error": {"message": "model \"grok-4.5\" is not accessible via the /chat/completions endpoint"}
        })))
        .expect(1)
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from backup", "claude-test")),
        )
        .expect(1)
        .mount(&backup)
        .await;

    let primary_provider = wiremock_provider("primary", &primary);
    let backup_provider = wiremock_provider("backup", &backup);

    let mut providers = HashMap::new();
    providers.insert("primary".to_string(), primary_provider);
    providers.insert("backup".to_string(), backup_provider);

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "from backup");
    assert_eq!(attempts.len(), 1, "exactly one attempt (primary's 400)");
    match &attempts[0] {
        RouteStep::Failed {
            provider, status, ..
        } => {
            assert_eq!(provider, "primary");
            assert_eq!(*status, 400);
        }
        other => panic!("expected RouteStep::Failed, got {other:?}"),
    }
}

#[tokio::test]
async fn mock_llm_provider_falls_back_when_primary_returns_402_quota() {
    // Copilot can reject inference with HTTP 402 ("You have exceeded your
    // monthly quota"). The router must (a) treat 402 as a cooldownable
    // quota failure, (b) record the attempt with the original body, and
    // (c) call backup. Without this, 402 surfaced directly to the client.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(402).set_body_string("You have exceeded your monthly quota"),
        )
        .expect(1)
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from backup", "claude-test")),
        )
        .expect(1)
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "from backup");
    assert_eq!(attempts.len(), 1);
    match &attempts[0] {
        RouteStep::Failed {
            provider,
            status,
            body,
        } => {
            assert_eq!(provider, "primary");
            assert_eq!(*status, 402);
            assert_eq!(body, "You have exceeded your monthly quota");
        }
        other => panic!("expected RouteStep::Failed, got {other:?}"),
    }
}

#[tokio::test]
async fn mock_llm_provider_falls_back_when_primary_returns_empty_body_402() {
    // 402 fallback classification must be status-based, not body-based:
    // an empty body must still trigger fallback/cooldown because
    // is_cooldownable() inspects the status code only.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(402))
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("from backup", "claude-test")),
        )
        .expect(1)
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "from backup");
    assert_eq!(attempts.len(), 1);
    match &attempts[0] {
        RouteStep::Failed { status, body, .. } => {
            assert_eq!(*status, 402);
            assert_eq!(body, "");
        }
        other => panic!("expected RouteStep::Failed, got {other:?}"),
    }
}

#[tokio::test]
async fn mock_llm_provider_does_not_fall_back_on_403() {
    // 403 Forbidden must surface immediately: it is NOT cooldownable,
    // so backup must never be called and primary must not enter
    // cooldown. This is the negative control that guards against an
    // over-eager expansion of the cooldownable status set.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(403).set_body_string("forbidden"))
        .expect(1)
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(anthropic_ok("must not be called", "claude-test")),
        )
        .expect(0)
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let err = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .err()
        .expect("403 must surface as Err, not silently fall back");
    match err {
        ProxyError::Upstream { status, body, .. } => {
            assert_eq!(status, 403);
            assert_eq!(body, "forbidden");
        }
        other => panic!("expected Upstream 403, got {other:?}"),
    }
    assert!(
        !router.cooldown().is_cooling_down("primary").await,
        "primary must NOT be on cooldown for a non-cooldownable 403"
    );
}

#[tokio::test]
async fn mock_llm_provider_chain_exhausted_returns_last_upstream_error() {
    // Every provider returns 500 — the chain is exhausted. The router
    // must surface `AllProvidersFailed` with both attempts and the last
    // upstream body so the operator sees what really happened.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(500).set_body_string("primary-error"))
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(500).set_body_string("backup-error"))
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let err = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .err()
        .expect("chain exhausted should fail");

    match err {
        ProxyError::AllProvidersFailed { attempts, last, .. } => {
            assert_eq!(attempts.len(), 2);
            match (&attempts[0], &attempts[1]) {
                (
                    RouteStep::Failed {
                        provider: p0,
                        body: b0,
                        ..
                    },
                    RouteStep::Failed {
                        provider: p1,
                        body: b1,
                        ..
                    },
                ) => {
                    assert_eq!(p0, "primary");
                    assert_eq!(b0, "primary-error");
                    assert_eq!(p1, "backup");
                    assert_eq!(b1, "backup-error");
                }
                _ => panic!("expected two RouteStep::Failed entries"),
            }
            match last.as_ref() {
                ProxyError::Upstream { status, body, .. } => {
                    assert_eq!(*status, 500);
                    assert_eq!(body, "backup-error");
                }
                other => panic!("expected wrapped Upstream, got {other:?}"),
            }
        }
        other => panic!("expected AllProvidersFailed, got {other:?}"),
    }
}

#[tokio::test]
async fn mock_llm_provider_per_provider_retry_three_times_before_chain_advance() {
    // Primary is configured with max_retries_per_provider=3 and must
    // actually be hit 3 times (2 failures + 1 success) before we yield
    // a result. Primary returns a transient 503 twice then 200. We expect
    // the server to record exactly 3 requests and the response text "third
    // time lucky" to come back.
    //
    // The failures must be transient: a quota-class failure (402/429 or an
    // error with an explicit recovery hint) is benched and the chain
    // advances instead of burning the retry budget in place.
    let primary = MockServer::start().await;
    // wiremock's Mock can be re-mounted for the same matcher and serve
    // a different response each call. We use an atomic counter inside
    // a closure-based responder so we can assert the request count.
    let counter = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let counter_clone = counter.clone();
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |_req: &wiremock::Request| {
            let n = counter_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n < 2 {
                ResponseTemplate::new(503).set_body_string("please retry")
            } else {
                ResponseTemplate::new(200)
                    .set_body_json(anthropic_ok("third time lucky", "claude-test"))
            }
        })
        .expect(3)
        .mount(&primary)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &primary));

    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 3,
            max_retries_total: 5,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "third time lucky");
    // Two transient attempts before the success.
    assert_eq!(attempts.len(), 2);
    assert_eq!(
        attempts
            .iter()
            .filter(|a| matches!(a, RouteStep::Failed { status: 503, .. }))
            .count(),
        2
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 3);
}

#[tokio::test]
async fn http_end_to_end_anthropic_provider_strips_and_succeeds() {
    // Real AnthropicProvider (type: anthropic, DeepSeek-style compat
    // endpoint) against a mock upstream. First request — carrying an
    // assistant-thinking history block — gets the canonical thinking 400;
    // the provider strips thinking blocks from the outgoing body and
    // retries; the second attempt returns 200. Wiremock receives exactly
    // 2 requests and the retried body carries no thinking /
    // redacted_thinking block.
    let server = MockServer::start().await;
    let captured: Arc<std::sync::Mutex<Option<Value>>> = Arc::new(std::sync::Mutex::new(None));
    let captured_for_responder = captured.clone();
    let counter = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let counter_clone = counter.clone();
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |req: &wiremock::Request| {
            let n = counter_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                ResponseTemplate::new(400).set_body_json(json!({
                    "error": {"message": "The `content[].thinking` in the thinking mode must be passed back to the API."}
                }))
            } else {
                *captured_for_responder.lock().unwrap() = Some(
                    serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({}))
                );
                ResponseTemplate::new(200)
                    .set_body_json(anthropic_ok("stripped answer", "claude-test"))
            }
        })
        .expect(2)
        .mount(&server)
        .await;

    let real = llmproxy::providers::anthropic::AnthropicProvider::new(
        "deepseek".to_string(),
        secret_string("k"),
        format!("{}/v1", server.uri()),
        HashMap::new(),
        None,
        llmproxy::config::ThinkingWhenAbsent::Omit,
        reqwest::Client::new(),
    )
    .unwrap();

    let mut providers = HashMap::new();
    providers.insert("deepseek".to_string(), Arc::new(real) as SharedProvider);
    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![ProviderConfig::Anthropic {
            auto_mode_model: None,
            name: "deepseek".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/v1", server.uri()),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            thinking_when_absent: llmproxy::config::ThinkingWhenAbsent::Omit,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        }],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "deepseek".into(),
            fallback_chain: vec![],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 1,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_thinking_history_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "stripped answer");
    assert!(
        attempts.is_empty(),
        "strip-retry is internal to the provider; no fallback attempt expected"
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 2);

    // The retried request body must be stripped of all thinking and
    // redacted_thinking blocks across every message — and it must NOT
    // drop non-thinking content: all 3 messages survive and the
    // assistant message (index 1) keeps its text block. These pinned
    // assertions make a "strip everything / strip nothing" false green
    // impossible.
    let sent = captured
        .lock()
        .unwrap()
        .clone()
        .expect("second body captured");
    assert_eq!(sent["messages"].as_array().unwrap().len(), 3);
    let assistant = &sent["messages"][1];
    assert_eq!(assistant["role"], "assistant");
    let text_block = assistant["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["type"] == "text")
        .expect("assistant message must keep its text block after strip");
    assert_eq!(text_block["text"], "previous answer");
    for msg in sent["messages"].as_array().unwrap() {
        if let Some(blocks) = msg["content"].as_array() {
            for b in blocks {
                let t = b["type"].as_str();
                assert_ne!(t, Some("thinking"));
                assert_ne!(t, Some("redacted_thinking"));
            }
        }
    }
}

#[tokio::test]
async fn http_end_to_end_anthropic_provider_strip_max_attempts_then_passthrough() {
    // The mock upstream always answers with the thinking 400. The provider
    // strips and retries exactly once (wiremock expect(2)) and then
    // surfaces the LAST upstream body verbatim — not a friendly envelope.
    // Because 400 is not cooldownable (error.rs is_cooldownable only covers
    // 401/402/404/408/429/5xx) and is_model_unsupported does not match the
    // thinking body, the router returns the error directly: no fallback
    // chain is entered, no RouteAttempt is recorded.
    let server = MockServer::start().await;
    let counter = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let counter_clone = counter.clone();
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |_req: &wiremock::Request| {
            counter_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "The `content[].thinking` in the thinking mode must be passed back to the API."}
            }))
        })
        .expect(2)
        .mount(&server)
        .await;

    let real = llmproxy::providers::anthropic::AnthropicProvider::new(
        "deepseek".to_string(),
        secret_string("k"),
        format!("{}/v1", server.uri()),
        HashMap::new(),
        None,
        llmproxy::config::ThinkingWhenAbsent::Omit,
        reqwest::Client::new(),
    )
    .unwrap();

    let mut providers = HashMap::new();
    providers.insert("deepseek".to_string(), Arc::new(real) as SharedProvider);
    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![ProviderConfig::Anthropic {
            auto_mode_model: None,
            name: "deepseek".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/v1", server.uri()),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            thinking_when_absent: llmproxy::config::ThinkingWhenAbsent::Omit,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        }],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "deepseek".into(),
            fallback_chain: vec![],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 1,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let err = router
        .complete(model_cfg, &make_thinking_history_req("claude-test"))
        .await
        .err()
        .expect("second 400 must surface as Err, not fall back");
    match err {
        ProxyError::Upstream { status, body, .. } => {
            assert_eq!(status, 400);
            assert!(
                body.contains("must be passed back"),
                "must surface the raw upstream thinking body, got: {body}"
            );
            let parsed: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({}));
            assert_ne!(
                parsed["error"]["type"], "thinking_not_supported",
                "after the strip retry, the raw body (not the friendly envelope) must surface"
            );
        }
        other => panic!("expected direct Upstream, got: {other:?}"),
    }
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 2);
}

// ────────────────────────────────────────────────────────────────────────
// Axum HTTP-layer end-to-end tests.
// ────────────────────────────────────────────────────────────────────────

fn build_axum_app(
    providers: HashMap<String, SharedProvider>,
    provider_configs: Vec<ProviderConfig>,
    model_chain: Vec<String>,
) -> axum::Router {
    // Thread the usage stats capacity into both Config and AppState.
    // `..Config::default()` would leave `usage_capacity:
    // DEFAULT_USAGE_CAPACITY (100_000)` while AppState holds
    // `UsageStats::new(8)` — a 4-order-of-magnitude drift; assertions
    // on `body["capacity"]` or `body["evicted_total"]` would fail.
    let usage = UsageStats::new(8);
    let cfg = Config {
        auto_mode_review: Default::default(),
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        cooldown_max_backoff_seconds:
            llmproxy::config::default_cooldown_max_backoff_seconds(),
        providers: provider_configs,
        models: vec![ModelConfig {
            name: "claude-test".to_string(),
            primary: model_chain[0].clone(),
            fallback_chain: model_chain[1..].to_vec(),
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: model_chain.len() as u32,
        }],
        usage_capacity: usage.capacity(),
    };
    let cfg = Arc::new(cfg);
    let cooldown = CooldownCache::new();
    let router = Arc::new(Router::new(cfg.clone(), providers, cooldown.clone()));
    let state = AppState {
        config: cfg,
        router,
        cooldown,
        http: reqwest::Client::new(),
        copilot: None,
        usage,
        auth_limiter: llmproxy::auth::AuthRateLimiter::new(),
        expose_upstream_details: true,
    };
    llmproxy::server::build_router(state)
}

fn messages_body(stream: bool) -> Value {
    json!({
        "model": "claude-test",
        "max_tokens": 32,
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}]
    })
}

fn post(uri: &str, body: Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn collect_bytes(
    resp: axum::response::Response,
) -> (StatusCode, Vec<(String, String)>, Bytes) {
    let status = resp.status();
    let mut headers = Vec::new();
    for (k, v) in resp.headers() {
        if let Ok(vs) = v.to_str() {
            headers.push((k.as_str().to_string(), vs.to_string()));
        }
    }
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes)
}

#[tokio::test]
async fn http_end_to_end_primary_succeeds_returns_requested_model_name() {
    // Verify the messages_handler rewrites resp.model back to the
    // *requested* model name (not whatever the upstream returned). This
    // is the test that locks the contract: the client must see the
    // alias they used, even if the upstream model name differs.
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_partial_json(json!({"stream": false})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(anthropic_ok("ack", "different-upstream-name")),
        )
        .mount(&upstream)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &upstream),
    );
    let configs = vec![ProviderConfig::OpenaiCompat {
        auto_mode_model: None,
        name: "primary".to_string(),
        api_key: secret_string("k"),
        api_base: upstream.uri(),
        model_rewrite: HashMap::new(),
        use_proxy: false,
        provider_routing: None,
        reasoning_echo: false,

        user_agent: None,
        referer: None,
        headers: std::collections::BTreeMap::new(),
        rate_limit: None,
    }];
    let app = build_axum_app(providers, configs, vec!["primary".to_string()]);

    let resp = app
        .oneshot(post("/v1/messages", messages_body(false)))
        .await
        .unwrap();
    let (status, _headers, body) = collect_bytes(resp).await;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_slice(&body).unwrap();
    // Model override: server always rewrites resp.model to req.model.
    assert_eq!(body["model"], "claude-test");
    assert_eq!(body["content"][0]["text"], "ack");
}

#[tokio::test]
async fn http_end_to_end_hosted_web_search_tool_passes_through_extractor() {
    // Regression guard for the entry-level 400 on requests with
    // `tools: [{type: "web_search_20250305", ...}]` (no `input_schema`),
    // which used to fail serde's required-field check at the
    // AppJson extractor layer. This test sends the exact Claude Code
    // wire shape through the full axum stack and asserts:
    // 1. AppJson accepts it (status != 400 Bad Request)
    // 2. The real OpenAiCompatProvider converter injects web_search_options
    // 3. The upstream receives the converted request
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_partial_json(json!({
            "web_search_options": {},
            "model": "claude-test"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl_1",
            "object": "chat.completion",
            "created": 0,
            "model": "claude-test",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "searched"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    // Use real OpenAiCompatProvider, not WiremockOpenAiProvider
    let real_provider = llmproxy::providers::openai_compat::OpenAiCompatProvider::new(
        "primary".to_string(),
        upstream.uri(),
        secret_string("wiremock-key"),
        HashMap::new(),
        None,
        false,
        reqwest::Client::new(),
    )
    .unwrap();

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        Arc::new(real_provider) as SharedProvider,
    );

    let configs = vec![ProviderConfig::OpenaiCompat {
        auto_mode_model: None,
        name: "primary".to_string(),
        api_key: secret_string("k"),
        api_base: upstream.uri(),
        model_rewrite: HashMap::new(),
        use_proxy: false,
        provider_routing: None,
        reasoning_echo: false,

        user_agent: None,
        referer: None,
        headers: std::collections::BTreeMap::new(),
        rate_limit: None,
    }];
    let app = build_axum_app(providers, configs, vec!["primary".to_string()]);

    let body = json!({
        "model": "claude-test",
        "max_tokens": 32,
        "stream": false,
        "messages": [{"role": "user", "content": "search this"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}]
    });
    let resp = app.oneshot(post("/v1/messages", body)).await.unwrap();
    let (status, _headers, _body) = collect_bytes(resp).await;
    // The point of this test is to assert:
    // 1. AppJson accepts the request (no 400)
    // 2. The real converter path works (upstream gets the request)
    assert_ne!(
        status,
        StatusCode::BAD_REQUEST,
        "AppJson must accept Claude Code's hosted-tool wire shape"
    );
}

#[tokio::test]
async fn http_end_to_end_429_falls_back_to_backup_with_failed_providers_header() {
    // Same scenario as the router-level test, but exercised through the
    // full axum stack (extractor → handler → router → SSE adapter →
    // response builder). The client must see 200 OK with the body
    // returned by backup and the x-llmproxy-failed-providers header.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(429).set_body_string("rate-limited"))
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("via backup", "claude-test")),
        )
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));
    let configs = vec![
        ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: "primary".to_string(),
            api_key: secret_string("k"),
            api_base: primary.uri(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        },
        ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: "backup".to_string(),
            api_key: secret_string("k"),
            api_base: backup.uri(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        },
    ];
    let app = build_axum_app(providers, configs, vec!["primary".into(), "backup".into()]);

    let resp = app
        .oneshot(post("/v1/messages", messages_body(false)))
        .await
        .unwrap();
    let (status, headers, body) = collect_bytes(resp).await;
    assert_eq!(status, StatusCode::OK);
    let failed_header = headers
        .iter()
        .find(|(k, _)| k == "x-llmproxy-failed-providers")
        .map(|(_, v)| v.clone())
        .expect("x-llmproxy-failed-providers header must be set on fallback");
    assert_eq!(failed_header, "primary:429");
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["content"][0]["text"], "via backup");
}

#[tokio::test]
async fn http_end_to_end_chain_exhausted_returns_status_and_failed_providers_header() {
    // Both providers return 500 — the chain is exhausted. The end-to-end
    // view must surface the LAST upstream error status (500) plus the
    // failed-providers summary. Without that, callers see a generic 502
    // and can't tell which provider failed.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(500).set_body_string("primary-error"))
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(500).set_body_string("backup-error"))
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));
    let configs = vec![
        ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: "primary".to_string(),
            api_key: secret_string("k"),
            api_base: primary.uri(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        },
        ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: "backup".to_string(),
            api_key: secret_string("k"),
            api_base: backup.uri(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        },
    ];
    let app = build_axum_app(providers, configs, vec!["primary".into(), "backup".into()]);

    let resp = app
        .oneshot(post("/v1/messages", messages_body(false)))
        .await
        .unwrap();
    let (status, headers, body) = collect_bytes(resp).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let failed_header = headers
        .iter()
        .find(|(k, _)| k == "x-llmproxy-failed-providers")
        .map(|(_, v)| v.clone())
        .expect("x-llmproxy-failed-providers header must be set");
    assert_eq!(failed_header, "primary:500,backup:500");
    let body_str = std::str::from_utf8(&body).unwrap();
    assert!(
        body_str.contains("backup-error"),
        "body must surface the last upstream error body, got: {body_str}"
    );
}

#[tokio::test]
async fn http_end_to_end_unknown_model_returns_anthropic_envelope_400() {
    // A request for a model that doesn't exist in the router's config
    // must surface as a 400 with the Anthropic envelope, not as an
    // opaque 502. This test locks the Anthropic-error-envelope behavior
    // at the HTTP boundary.
    let providers = HashMap::new();
    let app = build_axum_app(providers, vec![], vec!["primary".into()]);

    let body = json!({
        "model": "no-such-model",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let resp = app.oneshot(post("/v1/messages", body)).await.unwrap();
    let (status, _headers, body_bytes) = collect_bytes(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "Bad Request");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("unknown model"));
}

#[tokio::test]
async fn http_end_to_end_malformed_json_returns_anthropic_envelope_400() {
    // Same error-envelope contract — ensures the proxy never emits a
    // raw "Failed to parse the request body as JSON..." text response.
    let providers = HashMap::new();
    let app = build_axum_app(providers, vec![], vec!["primary".into()]);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from("{"))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let (status, headers, body_bytes) = collect_bytes(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let ct = headers
        .iter()
        .find(|(k, _)| k == "content-type")
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    assert!(
        ct.starts_with("application/json"),
        "expected JSON content-type, got: {ct}"
    );
    let body: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "Bad Request");
}

// ────────────────────────────────────────────────────────────────────────
// Additional fallback-flow tests with deterministic provider state.
// ────────────────────────────────────────────────────────────────────────

/// A provider that wraps another provider's body in a ProviderOutput::Json
/// or returns a programmable upstream error. Lets the integration tests
/// exercise the Router's retry / cooldown paths without spinning up an
/// extra wiremock instance for the simpler scenarios.
struct DeferredProvider {
    name: String,
    behavior: Arc<std::sync::Mutex<DeferredBehavior>>,
}

#[derive(Debug)]
enum DeferredBehavior {
    Ok(Value),
    /// Return ProxyError::Upstream with the given status/body until the
    /// call count reaches `fail_count`, then return Ok(body).
    FailThenOk {
        fail_count: u32,
        ok: Value,
        status: u16,
    },
}

#[async_trait]
impl Provider for DeferredProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn configured_model_rewrite(&self) -> &HashMap<String, String> {
        no_rewrite()
    }

    async fn complete(
        &self,
        _req: &MessagesRequest,
        _model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        let mut g = self.behavior.lock().unwrap();
        match &mut *g {
            DeferredBehavior::Ok(v) => Ok(ProviderOutput::Json(v.clone())),
            DeferredBehavior::FailThenOk {
                fail_count,
                ok,
                status,
            } => {
                if *fail_count > 0 {
                    *fail_count -= 1;
                    Err(ProxyError::Upstream {
                        status: *status,
                        body: format!("synthetic-{status}"),
                        recovery: None,
                    })
                } else {
                    Ok(ProviderOutput::Json(ok.clone()))
                }
            }
        }
    }
    async fn stream(
        &self,
        _req: &MessagesRequest,
        _model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        Ok(ProviderOutput::Stream(Box::new(stream::empty())))
    }
}

#[tokio::test]
async fn mock_llm_provider_short_cooldown_for_non_429_upstream_error() {
    // A 503 from a primary provider marks the provider on cooldown for
    // the *short* default TTL, not the model's configured cooldown_seconds.
    // Verifying this prevents accidentally giving flaky 5xx upstreams the
    // same grace period as rate-limited (429) ones.
    let behavior = Arc::new(std::sync::Mutex::new(DeferredBehavior::Ok(anthropic_ok(
        "secondary body",
        "claude-test",
    ))));
    let primary_behavior = Arc::new(std::sync::Mutex::new(DeferredBehavior::FailThenOk {
        fail_count: u32::MAX,
        ok: serde_json::json!({}),
        status: 503,
    }));

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        Arc::new(DeferredProvider {
            name: "primary".into(),
            behavior: primary_behavior,
        }) as SharedProvider,
    );
    providers.insert(
        "backup".to_string(),
        Arc::new(DeferredProvider {
            name: "backup".into(),
            behavior,
        }) as SharedProvider,
    );
    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: "http://x".into(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: "http://x".into(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 120,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers.clone(), CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "secondary body");

    // The 503 cooldown TTL must be the *short* default (5s), NOT the
    // model's configured cooldown_seconds (120). If the router gave a
    // 503 the same 120s grace period as a 429, the primary would
    // accidentally stay out of the rotation for any flaky 5xx — we
    // want flaky upstreams back online ASAP.
    let active = router.cooldown().active().await;
    let primary_entry = active
        .iter()
        .find(|(name, _, _)| name == "primary")
        .expect("primary must be on cooldown after 503");
    let ttl = primary_entry.2;
    assert_eq!(
        primary_entry.1, 503,
        "cooldown entry status should match the upstream's 503"
    );
    assert!(
        ttl <= Duration::from_secs(5) && ttl > Duration::from_secs(1),
        "non-429 cooldown must use the short default TTL (~5s), got {ttl:?}"
    );
    assert_eq!(attempts.len(), 1);
    match &attempts[0] {
        RouteStep::Failed { status, .. } => assert_eq!(*status, 503),
        other => panic!("expected RouteStep::Failed, got {other:?}"),
    }
}

#[tokio::test]
async fn mock_llm_provider_402_uses_configured_cooldown_seconds_and_skips_primary() {
    // A 402 (e.g. monthly quota) must use the configured
    // cooldown_seconds, not the 5-second transient fallback. Verify
    // both the TTL on the entry AND that a subsequent request skips
    // the primary entirely while it's on cooldown.
    let primary = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(402).set_body_string("You have exceeded your monthly quota"),
        )
        .expect(1)
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("backup served", "claude-test")),
        )
        .expect(2)
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));
    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let req = make_req("claude-test");

    // First request: primary returns 402 → backup takes over. The
    // primary entry's remaining TTL must be close to the configured
    // 60s (allow scheduler drift), not the 5s transient window.
    let (_out, _attempts, _served) = router.complete(model_cfg, &req).await.unwrap();
    let active = router.cooldown().active().await;
    let primary_entry = active
        .iter()
        .find(|(name, _, _)| name == "primary")
        .expect("primary must be on cooldown after 402");
    assert_eq!(
        primary_entry.1, 402,
        "cooldown entry status should match the upstream's 402"
    );
    let ttl = primary_entry.2;
    assert!(
        ttl <= Duration::from_secs(60) && ttl > Duration::from_secs(55),
        "402 cooldown must use the configured cooldown_seconds (~60s), got {ttl:?}"
    );

    // Second request: primary must be actively skipped (its call
    // count stays at 1 because the wiremock expectation already
    // pinned the limit).
    let (_out, attempts2, _served) = router.complete(model_cfg, &req).await.unwrap();
    assert!(
        attempts2.iter().any(|s| matches!(
            s,
            RouteStep::LocalSkip {
                reason: LocalSkipReason::Cooldown,
                ..
            }
        )),
        "primary skip must be recorded as RouteStep::LocalSkip::Cooldown on second request; got {attempts2:?}"
    );
    assert!(
        !attempts2.iter().any(|s| s.is_upstream_failure()),
        "no upstream call should have fired against cooling-down primary"
    );
}

#[tokio::test]
async fn mock_llm_provider_subsequent_request_skips_cooldown_provider_directly() {
    // After the first fallback succeeds, the next request should:
    // - see primary still on cooldown
    // - record ZERO attempts (skip without HTTP call)
    // - go straight to backup, returning its body
    let primary = MockServer::start().await;
    // The primary mock will count calls; if it's hit on the second
    // request we know the cooldown wasn't respected.
    let primary_calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let primary_calls_clone = primary_calls.clone();
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |_req: &wiremock::Request| {
            primary_calls_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            ResponseTemplate::new(429).set_body_string("still rate-limited")
        })
        .mount(&primary)
        .await;
    let backup = MockServer::start().await;
    let backup_calls = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let backup_calls_clone = backup_calls.clone();
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |_req: &wiremock::Request| {
            backup_calls_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            ResponseTemplate::new(200).set_body_json(anthropic_ok("backup", "claude-test"))
        })
        .mount(&backup)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary),
    );
    providers.insert("backup".to_string(), wiremock_provider("backup", &backup));
    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let req = make_req("claude-test");

    // First request: primary should be hit once (429), backup takes over.
    let (_out, attempts, _served) = router.complete(model_cfg, &req).await.unwrap();
    assert_eq!(attempts.len(), 1);
    assert_eq!(primary_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(backup_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Second request: primary is on cooldown — backup must be called
    // directly with no HTTP attempt against primary.
    let (_out, attempts, _served) = router.complete(model_cfg, &req).await.unwrap();
    assert!(
        attempts.iter().any(|s| matches!(
            s,
            RouteStep::LocalSkip {
                reason: LocalSkipReason::Cooldown,
                ..
            }
        )),
        "primary skip must be recorded as RouteStep::LocalSkip::Cooldown; got {attempts:?}"
    );
    assert!(
        !attempts.iter().any(|s| s.is_upstream_failure()),
        "no upstream call should have fired against cooling-down primary"
    );
    assert_eq!(
        primary_calls.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "primary must not be called while on cooldown"
    );
    assert_eq!(backup_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[tokio::test]
async fn mock_llm_provider_skips_provider_with_unsupported_model_via_runtime_400() {
    // Mock provider returns 400 + a body that triggers the
    // is_model_unsupported runtime detection. The router must treat the
    // provider as a model-unsupported skip (separate path from cooldown),
    // record the attempt, and successfully fall back.
    let behavior = Arc::new(std::sync::Mutex::new(DeferredBehavior::FailThenOk {
        fail_count: u32::MAX,
        ok: serde_json::json!({}),
        status: 400,
    }));
    let ok_body = anthropic_ok("backup worked", "claude-test");
    let backup_behavior = Arc::new(std::sync::Mutex::new(DeferredBehavior::Ok(ok_body)));

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        Arc::new(DeferredProvider {
            name: "primary".into(),
            behavior,
        }) as SharedProvider,
    );
    providers.insert(
        "backup".to_string(),
        Arc::new(DeferredProvider {
            name: "backup".into(),
            behavior: backup_behavior,
        }) as SharedProvider,
    );

    // Use a custom provider type with the model_unsupported body. We
    // can't easily inject a custom body via wiremock in this Deferred-
    // Provider wrapper, so we use a separate path: configure the wrapper
    // via a custom upstream body on the wiremock side and re-use the
    // wiremock test instead.
    let _ = providers; // mark-unused to suppress drift
    let primary_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(400).set_body_string(
            r#"{"error":{"code":"model_not_supported","message":"The requested model is not supported.","param":"model","type":"invalid_request_error"}}"#,
        ))
        .mount(&primary_server)
        .await;
    let backup_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(anthropic_ok("backup ok", "claude-test")),
        )
        .mount(&backup_server)
        .await;

    let mut providers = HashMap::new();
    providers.insert(
        "primary".to_string(),
        wiremock_provider("primary", &primary_server),
    );
    providers.insert(
        "backup".to_string(),
        wiremock_provider("backup", &backup_server),
    );
    let cfg = Config {
        server: ServerConfig {
            listen: "127.0.0.1:0".to_string(),
            api_key: None,
            expose_upstream_details: true,
            max_request_bytes: llmproxy::config::default_max_request_bytes(),
        },
        proxy: Default::default(),
        user_agent: llmproxy::config::default_user_agent(),
        secrets: Default::default(),
        providers: vec![
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".to_string(),
                api_key: secret_string("k"),
                api_base: primary_server.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "backup".to_string(),
                api_key: secret_string("k"),
                api_base: backup_server.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
        ],
        models: vec![ModelConfig {
            name: "claude-test".into(),
            primary: "primary".into(),
            fallback_chain: vec!["backup".into()],
            cooldown_seconds: 60,
            max_retries_per_provider: 1,
            max_retries_total: 2,
        }],
        ..Config::default()
    };
    let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());

    let model_cfg = router.find_model("claude-test").unwrap();
    let (out, attempts, _served) = router
        .complete(model_cfg, &make_req("claude-test"))
        .await
        .unwrap();
    let ProviderOutput::Json(body) = out else {
        panic!("expected JSON output");
    };
    assert_eq!(body["content"][0]["text"], "backup ok");
    assert_eq!(attempts.len(), 1);
    match &attempts[0] {
        RouteStep::Failed {
            provider,
            status,
            body,
        } => {
            assert_eq!(provider, "primary");
            assert_eq!(*status, 400);
            assert!(body.contains("model_not_supported"));
        }
        other => panic!("expected RouteStep::Failed, got {other:?}"),
    }
    // The model-unsupported branch puts primary on a short (60s) cooldown.
    assert!(router.cooldown().is_cooling_down("primary").await);
}

// ────────────────────────────────────────────────────────────────────────
// output_config propagation through the full router stack.
// ────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn output_config_propagation_through_router() {
    // End-to-end check that the `output_config.format` block from an
    // Anthropic Messages request lands in the OpenAI Chat Completions
    // upstream as `response_format`. We use the real `OpenAiCompatProvider`
    // so the conversion layer is exercised (rather than a hand-rolled
    // mock that bypasses the actual translation code path). The
    // wiremock's closure-based responder captures the upstream request
    // body so we can assert the response_format shape on the wire.
    use llmproxy::providers::openai_compat::OpenAiCompatProvider;

    let captured_body: Arc<std::sync::Mutex<Option<Value>>> = Arc::new(std::sync::Mutex::new(None));
    let captured_for_responder = captured_body.clone();

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |req: &wiremock::Request| {
            // Parse the request body so we can inspect it after the
            // proxy call returns. The captured body is asserted below.
            let parsed: Value =
                serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({"_unparseable": true}));
            *captured_for_responder.lock().unwrap() = Some(parsed);
            // OpenAI Chat Completions response shape (the real provider
            // converts this into an Anthropic envelope before returning
            // to the caller).
            ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "claude-test",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "structured answer"},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5
                }
            }))
        })
        .expect(1)
        .mount(&server)
        .await;

    // OpenAiCompatProvider appends `/chat/completions` to api_base, so
    // the api_base must end with `/v1/` for the wiremock URL to land on
    // `/v1/chat/completions` (matching the existing unit tests in
    // openai_compat.rs).
    let api_base = format!("{}/v1/", server.uri());

    // Real provider, pointing at the wiremock's chat/completions path.
    let provider = OpenAiCompatProvider::new(
        "primary".to_string(),
        api_base.clone(),
        secret_string("k"),
        HashMap::new(),
        None,
        false,
        reqwest::Client::new(),
    )
    .expect("OpenAiCompatProvider must construct against wiremock URI");

    let mut providers = HashMap::new();
    providers.insert("primary".to_string(), Arc::new(provider) as SharedProvider);
    let configs = vec![ProviderConfig::OpenaiCompat {
        auto_mode_model: None,
        name: "primary".to_string(),
        api_key: secret_string("k"),
        api_base,
        model_rewrite: HashMap::new(),
        use_proxy: false,
        provider_routing: None,
        reasoning_echo: false,

        user_agent: None,
        referer: None,
        headers: std::collections::BTreeMap::new(),
        rate_limit: None,
    }];
    let app = build_axum_app(providers, configs, vec!["primary".to_string()]);

    // Anthropic Messages body carrying an output_config.format json_schema.
    let body = json!({
        "model": "claude-test",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "respond in json"}],
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "reason": {"type": "string"}
                    },
                    "required": ["ok", "reason"]
                }
            }
        }
    });

    let resp = app.oneshot(post("/v1/messages", body)).await.unwrap();
    let (status, _headers, resp_body) = collect_bytes(resp).await;

    // 1. Proxy returns 200 OK (no crash / panic).
    assert_eq!(
        status,
        StatusCode::OK,
        "proxy must return 200 OK; got {status} with body {}",
        std::str::from_utf8(&resp_body).unwrap_or("<non-utf8>")
    );

    // 2. Upstream wiremock received the body with `response_format` set
    //    to the strictified json_schema shape that the Chat Completions
    //    path produces (wrapper, name, strict: true, schema with
    //    additionalProperties: false).
    let captured = captured_body
        .lock()
        .unwrap()
        .clone()
        .expect("wiremock must have captured the upstream request body");
    let response_format = captured
        .get("response_format")
        .unwrap_or_else(|| panic!("upstream body must include response_format, got {captured}"));
    assert_eq!(
        response_format.get("type").and_then(|v| v.as_str()),
        Some("json_schema"),
        "response_format.type must be json_schema, got {response_format}"
    );
    let inner = response_format
        .get("json_schema")
        .expect("response_format must wrap schema in json_schema");
    assert_eq!(
        inner.get("name").and_then(|v| v.as_str()),
        Some("structured_output"),
        "response_format.json_schema.name must be synthesized"
    );
    assert_eq!(
        inner.get("strict").and_then(|v| v.as_bool()),
        Some(true),
        "response_format.json_schema.strict must be true"
    );
    let schema = inner
        .get("schema")
        .expect("response_format.json_schema must include the schema");
    assert_eq!(
        schema.get("additionalProperties").and_then(|v| v.as_bool()),
        Some(false),
        "upstream schema must be strictified (additionalProperties: false)"
    );
    let required: Vec<&str> = schema
        .get("required")
        .and_then(|v| v.as_array())
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(required.contains(&"ok"));
    assert!(required.contains(&"reason"));

    // 3. Proxy response body is the Anthropic envelope from upstream.
    let resp_body_json: Value = serde_json::from_slice(&resp_body).unwrap();
    assert_eq!(resp_body_json["type"], "message");
    assert_eq!(resp_body_json["content"][0]["text"], "structured answer");
}

// ────────────────────────────────────────────────────────────────────────
// Client-facing `/v1/responses` routing — real provider implementations
// against real HTTP, exercising the cross-protocol chain.
//
// The point of these tests is the *skip* semantics: an Anthropic-only
// provider is healthy but speaks another dialect, so the chain must move
// past it without a cooldown and without spending retry budget, while a
// provider that converts (OpenAI Chat Completions) serves the request.
// ────────────────────────────────────────────────────────────────────────

fn responses_req(model: &str) -> (llmproxy::responses::ResponsesRequest, Value) {
    let raw = json!({"model": model, "input": "hello"});
    let typed = serde_json::from_value(raw.clone()).unwrap();
    (typed, raw)
}

/// Build a router whose chain is `chain` (in order), backed by real
/// providers: every name starting with `ant` is a real
/// `AnthropicProvider` (which speaks no Responses), the name `compat` is
/// a real `OpenAiCompatProvider` pointed at `server`.
fn responses_chain_router(
    chain: &[&str],
    server: &MockServer,
    cooldown: CooldownCache,
) -> Router {
    let yaml = format!(
        r#"
server:
  listen: "127.0.0.1:0"
providers:
  - name: sys
    type: systemone
    api_key: k
    api_base: "http://127.0.0.1:1"
  - name: sys2
    type: systemone
    api_key: k
    api_base: "http://127.0.0.1:1"
  - name: compat
    type: openai_compat
    api_key: k
    api_base: "{}"
models:
  - name: claude-test
    primary: "{}"
    fallback_chain: [{}]
    max_retries_per_provider: 1
    max_retries_total: 2
"#,
        server.uri(),
        chain[0],
        chain[1..]
            .iter()
            .map(|n| format!("\"{n}\""))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let cfg = Arc::new(Config::parse(&yaml).expect("test config parses"));

    let http = reqwest::Client::new();
    let mut providers: HashMap<String, SharedProvider> = HashMap::new();
    for name in chain {
        if *name == "compat" {
            providers.insert(
                name.to_string(),
                Arc::new(
                    llmproxy::providers::openai_compat::OpenAiCompatProvider::new(
                        name.to_string(),
                        server.uri(),
                        secret_string("k"),
                        HashMap::new(),
                        None,
                        false,
                        http.clone(),
                    )
                    .unwrap(),
                ),
            );
        } else {
            providers.insert(
                name.to_string(),
                Arc::new(
                    llmproxy::providers::systemone::SystemOneProvider::new(
                        name.to_string(),
                        "http://127.0.0.1:1".to_string(),
                        secret_string("k"),
                        HashMap::new(),
                        http.clone(),
                    )
                    .unwrap(),
                ),
            );
        }
    }
    Router::new(cfg, providers, cooldown)
}

fn chat_completion_body() -> Value {
    json!({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "upstream-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hi there"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
    })
}

#[tokio::test]
async fn responses_chain_skips_a_systemone_provider_and_converts_on_compat() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_body()))
        .expect(1)
        .mount(&server)
        .await;

    let router = responses_chain_router(&["sys", "compat"], &server, CooldownCache::new());
    let model_cfg = router.find_model("claude-test").unwrap();
    let (req, raw) = responses_req("claude-test");

    let (out, attempts, served_by, _ticket) = router
        .responses_complete(model_cfg, &req, &raw)
        .await
        .expect("the compat provider must serve the request");
    assert_eq!(served_by.as_deref(), Some("compat"));

    // The skip is recorded as a local skip with the protocol reason, in
    // front of the provider that served.
    assert_eq!(attempts.len(), 1, "got {attempts:?}");
    assert_eq!(attempts[0].provider(), "sys");
    assert_eq!(attempts[0].render(), "sys:protocol_skip");
    assert!(
        !attempts[0].is_upstream_failure(),
        "a protocol skip is not an upstream failure"
    );

    let llmproxy::providers::ResponsesOutput::Json(body) = out else {
        panic!("expected a JSON Responses body");
    };
    assert_eq!(body["object"], "response");
    assert_eq!(body["output"][0]["content"][0]["text"], "hi there");
}

#[tokio::test]
async fn responses_chain_with_every_provider_on_another_protocol_is_a_400() {
    let server = MockServer::start().await;
    // The compat provider must never be reached on this chain.
    let router = responses_chain_router(&["sys", "sys2"], &server, CooldownCache::new());
    let model_cfg = router.find_model("claude-test").unwrap();
    let (req, raw) = responses_req("claude-test");

    let err = match router.responses_complete(model_cfg, &req, &raw).await {
        Ok(_) => panic!("no provider speaks Responses"),
        Err(e) => e,
    };
    let ProxyError::RouterBadRequest { message, attempts } = &err else {
        panic!("expected RouterBadRequest, got {err:?}");
    };
    assert!(message.contains("sys:protocol_skip"), "got {message}");
    assert!(message.contains("sys2:protocol_skip"), "got {message}");
    assert_eq!(attempts.len(), 2);
    assert!(attempts.iter().all(|s| !s.is_upstream_failure()));
}

#[tokio::test]
async fn responses_chain_records_cooldown_and_protocol_skip_side_by_side() {
    let server = MockServer::start().await;
    let cooldown = CooldownCache::new();
    cooldown
        .mark_cooldown("compat", Duration::from_secs(60), 429, "rate limited")
        .await;
    let router = responses_chain_router(&["sys", "compat"], &server, cooldown);
    let model_cfg = router.find_model("claude-test").unwrap();
    let (req, raw) = responses_req("claude-test");

    let err = match router.responses_complete(model_cfg, &req, &raw).await {
        Ok(_) => panic!("every provider is unusable"),
        Err(e) => e,
    };
    let ProxyError::AllProvidersCoolingDown { attempts, .. } = &err else {
        panic!("expected AllProvidersCoolingDown, got {err:?}");
    };
    assert_eq!(attempts.len(), 2, "got {attempts:?}");
    assert_eq!(attempts[0].render(), "sys:protocol_skip");
    assert_eq!(attempts[1].render(), "compat:cooldown");
}

#[tokio::test]
async fn responses_stream_falls_back_across_protocols() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,",
        "\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",",
        "\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,",
        "\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
        "\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":7,\"total_tokens\":12}}\n\n",
        "data: [DONE]\n\n",
    );
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .expect(1)
        .mount(&server)
        .await;

    let router = responses_chain_router(&["sys", "compat"], &server, CooldownCache::new());
    let model_cfg = router.find_model("claude-test").unwrap();
    let (mut req, raw) = responses_req("claude-test");
    req.stream = true;

    let (served_by, out, attempts, _ticket) = router
        .responses_stream(model_cfg, &req, &raw)
        .await
        .expect("the compat provider must serve the stream");
    assert_eq!(served_by.name(), "compat");
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].render(), "sys:protocol_skip");

    let llmproxy::providers::ResponsesOutput::Stream(stream) = out else {
        panic!("expected a Responses stream");
    };
    let bytes: Vec<u8> = stream
        .fold(Vec::new(), |mut acc, item| async move {
            acc.extend_from_slice(&item.unwrap());
            acc
        })
        .await;
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains("event: response.created"), "got {text}");
    assert!(text.contains("event: response.completed"), "got {text}");
    assert!(text.contains("\"text\":\"hi\""), "got {text}");
}

// ────────────────────────────────────────────────────────────────────────
// `type: gateway` (dual-protocol providers) — chain-level semantics.
//
// The composite selects an existing provider implementation per inbound
// protocol; these tests pin what the *router* observes: a protocol skip
// on the Responses route, one cooldown/rate-limit window per provider
// name, and the §5.0 allow-list skip on the Anthropic side.
// ────────────────────────────────────────────────────────────────────────

/// Build a router from a parsed config, constructing every provider
/// through the real factory (`providers::build`).
fn router_from_yaml(yaml: &str, cooldown: CooldownCache) -> Router {
    let cfg = Arc::new(Config::parse(yaml).expect("test config parses"));
    let http = reqwest::Client::new();
    let mut providers: HashMap<String, SharedProvider> = HashMap::new();
    for p in &cfg.providers {
        providers.insert(
            p.name().to_string(),
            llmproxy::providers::build(p, http.clone(), true).expect("provider builds"),
        );
    }
    Router::new(cfg, providers, cooldown)
}

fn messages_req(model: &str) -> MessagesRequest {
    serde_json::from_value(json!({
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap()
}

#[tokio::test]
async fn anthropic_provider_with_an_allow_list_skips_an_unmapped_model_locally() {
    // §5.0: with a non-empty model_rewrite, the Anthropic passthrough
    // provider must be skipped like the other provider types — not
    // called and then rescued by the runtime `is_model_unsupported`
    // heuristic. No upstream call may fire.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&server)
        .await;

    let yaml = format!(
        r#"
providers:
  - name: ant
    type: anthropic
    api_key: k
    api_base: "{}"
    model_rewrite:
      claude-known: upstream-model
models:
  - name: claude-unknown
    primary: ant
"#,
        server.uri()
    );
    let router = router_from_yaml(&yaml, CooldownCache::new());
    let model = router.find_model("claude-unknown").unwrap();

    let err = router
        .complete(model, &messages_req("claude-unknown"))
        .await
        .err()
        .expect("no provider can serve the model");
    let ProxyError::RouterBadRequest { message, attempts } = &err else {
        panic!("expected RouterBadRequest, got {err:?}");
    };
    assert!(message.contains("can serve"), "got {message}");
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].render(), "ant:model_skip");
}

#[tokio::test]
async fn chain_skips_a_protocol_and_serves_on_the_next_provider() {
    // First provider is System One-only (protocol skip on /v1/responses);
    // the gateway serves the route through its Chat converter. The skip
    // must not cool anything down.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_body()))
        .expect(1)
        .mount(&server)
        .await;

    let yaml = format!(
        r#"
providers:
  - name: sys
    type: systemone
    api_key: k
    api_base: "http://127.0.0.1:1"
  - name: gw-chat
    type: gateway
    api_key: k
    openai_chat: "{uri}"
models:
  - name: claude-test
    primary: sys
    fallback_chain: [gw-chat]
    max_retries_per_provider: 1
    max_retries_total: 1
"#,
        uri = server.uri()
    );
    let cooldown = CooldownCache::new();
    let router = router_from_yaml(&yaml, cooldown.clone());
    let model = router.find_model("claude-test").unwrap();
    let (req, raw) = responses_req("claude-test");

    let (out, attempts, served_by, _ticket) = router
        .responses_complete(model, &req, &raw)
        .await
        .expect("the chat gateway must serve the request");
    assert_eq!(served_by.as_deref(), Some("gw-chat"));
    assert_eq!(attempts.len(), 1, "got {attempts:?}");
    assert_eq!(attempts[0].render(), "sys:protocol_skip");
    assert!(!attempts[0].is_upstream_failure());
    assert!(
        !cooldown.is_cooling_down("sys").await,
        "a protocol skip must not cool the provider down"
    );

    let llmproxy::providers::ResponsesOutput::Json(body) = out else {
        panic!("expected a JSON Responses body");
    };
    assert_eq!(body["object"], "response");
    assert_eq!(body["output"][0]["content"][0]["text"], "hi there");
}

#[tokio::test]
async fn gateway_with_only_an_anthropic_endpoint_serves_responses_by_conversion() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_ok("hi", "m")))
        .expect(1)
        .mount(&server)
        .await;
    let yaml = format!(
        r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    anthropic: "{}"
models:
  - name: claude-test
    primary: gw
"#,
        server.uri()
    );
    let cooldown = CooldownCache::new();
    let router = router_from_yaml(&yaml, cooldown.clone());
    let model = router.find_model("claude-test").unwrap();
    let (req, raw) = responses_req("claude-test");

    let (out, attempts, served_by, _ticket) = router
        .responses_complete(model, &req, &raw)
        .await
        .expect("the anthropic side converts the Responses request");
    assert_eq!(served_by.as_deref(), Some("gw"));
    assert!(attempts.is_empty(), "got {attempts:?}");
    assert!(!cooldown.is_cooling_down("gw").await);

    let llmproxy::providers::ResponsesOutput::Json(body) = out else {
        panic!("expected a JSON Responses body");
    };
    assert_eq!(body["object"], "response");
    assert_eq!(body["output"][0]["content"][0]["text"], "hi");
}

#[tokio::test]
async fn gateway_429_on_the_anthropic_endpoint_cools_the_openai_route_too() {
    // One provider name = one cooldown entry. A 429 from the
    // Anthropic endpoint must make the next /v1/responses request skip
    // the same provider (its OpenAI endpoint shares the upstream
    // account and therefore the quota).
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(429).set_body_string("slow down"))
        .expect(1)
        .mount(&server)
        .await;

    let yaml = format!(
        r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    anthropic: "{uri}"
    openai_chat: "{uri}"
models:
  - name: claude-test
    primary: gw
    max_retries_per_provider: 1
    max_retries_total: 1
"#,
        uri = server.uri()
    );
    let cooldown = CooldownCache::new();
    let router = router_from_yaml(&yaml, cooldown.clone());
    let model = router.find_model("claude-test").unwrap();

    // The Anthropic call gets a 429 → cooldown recorded for `gw`.
    let err = router
        .complete(model, &messages_req("claude-test"))
        .await
        .err()
        .expect("the upstream is rate limited");
    assert!(matches!(err, ProxyError::AllProvidersFailed { .. }), "got {err:?}");
    assert!(cooldown.is_cooling_down("gw").await);

    // The OpenAI endpoint of the same provider is now skipped.
    let (req, raw) = responses_req("claude-test");
    let err = router
        .responses_complete(model, &req, &raw)
        .await
        .err()
        .expect("the provider is cooling down");
    let ProxyError::AllProvidersCoolingDown { attempts, .. } = &err else {
        panic!("expected AllProvidersCoolingDown, got {err:?}");
    };
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].render(), "gw:cooldown");
}

#[tokio::test]
async fn gateway_rate_limit_window_is_shared_by_both_endpoints() {
    // One limiter per provider name. With rpm=1 and no waiting,
    // the first dispatch (Anthropic inbound) consumes the window and
    // the second (Responses inbound) is a local throttle skip — even
    // though it would have used the other endpoint.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_ok("hi", "m")))
        .expect(1)
        .mount(&server)
        .await;

    let yaml = format!(
        r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    anthropic: "{uri}"
    openai_chat: "{uri}"
    rate_limit:
      rpm: 1
      max_wait_ms: 0
models:
  - name: claude-test
    primary: gw
"#,
        uri = server.uri()
    );
    let router = router_from_yaml(&yaml, CooldownCache::new());
    let model = router.find_model("claude-test").unwrap();

    router
        .complete(model, &messages_req("claude-test"))
        .await
        .expect("the first request fits the window");

    let (req, raw) = responses_req("claude-test");
    let err = router
        .responses_complete(model, &req, &raw)
        .await
        .err()
        .expect("the shared window is exhausted");
    let ProxyError::AllProvidersCoolingDown { attempts, .. } = &err else {
        panic!("expected AllProvidersCoolingDown, got {err:?}");
    };
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].render(), "gw:throttled");
}
