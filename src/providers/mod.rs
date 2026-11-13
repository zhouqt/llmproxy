//! Provider abstractions.
//!
//! A Provider is the unit of fallback: when the proxy receives a request, the
//! router picks a Provider (the primary unless it's cooling down), converts
//! the Anthropic-format request into whatever format the provider expects,
//! sends it, and returns either an Anthropic-format response or an SSE stream.

pub mod anthropic;
pub mod copilot;
pub mod openai_compat;
pub mod openai_responses;

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::Stream;
use std::collections::HashMap;
use std::sync::Arc;

use crate::anthropic::MessagesRequest;
use crate::config::ProviderConfig;
use crate::error::{ProxyError, Result};
use crate::identity::OutboundIdentity;
use crate::responses::ResponsesRequest;

/// Output of a Provider call. Either a complete JSON response body or a
/// byte stream of SSE-encoded Anthropic events.
pub enum ProviderOutput {
    Json(serde_json::Value),
    Stream(Box<dyn Stream<Item = Result<Bytes>> + Send + Unpin>),
}

/// Output of a provider call on the client-facing OpenAI Responses path.
///
/// Deliberately a separate type from [`ProviderOutput`]: that type's
/// stream contract is *Anthropic* SSE bytes, and mixing the two
/// protocols in one enum would let a Responses stream leak out of a
/// Messages handler (or the other way round) without a type error.
pub enum ResponsesOutput {
    /// A complete Responses-shaped JSON body.
    Json(serde_json::Value),
    /// A byte stream of Responses-shaped SSE events.
    Stream(Box<dyn Stream<Item = Result<Bytes>> + Send + Unpin>),
}

#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;
    async fn complete(
        &self,
        req: &MessagesRequest,
        model_rewrite: &std::collections::HashMap<String, String>,
    ) -> Result<ProviderOutput>;
    async fn stream(
        &self,
        req: &MessagesRequest,
        model_rewrite: &std::collections::HashMap<String, String>,
    ) -> Result<ProviderOutput>;
    /// Serve a client-facing OpenAI Responses request
    /// (`POST /v1/responses`).
    ///
    /// `req` is the typed request — what a provider that *converts*
    /// (Chat Completions) works from — and `raw` the untouched client
    /// body, which a provider that *forwards* it (Responses-native
    /// upstreams) patches and sends verbatim. Both are handed over so a
    /// provider can pick the cheaper of the two without the router
    /// having to know the provider's protocol.
    ///
    /// The default implementation reports that this provider does not
    /// speak the Responses protocol. The router turns that into a
    /// protocol skip: the provider is healthy, it just speaks another
    /// dialect, so the chain moves on without a cooldown and without
    /// spending retry budget.
    async fn responses_complete(
        &self,
        _req: &ResponsesRequest,
        _raw: &serde_json::Value,
        _model_rewrite: &std::collections::HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        Err(ProxyError::ResponsesProtocolUnsupported)
    }
    /// Streaming counterpart of [`Provider::responses_complete`]. Same
    /// default (protocol skip).
    async fn responses_stream(
        &self,
        _req: &ResponsesRequest,
        _raw: &serde_json::Value,
        _model_rewrite: &std::collections::HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        Err(ProxyError::ResponsesProtocolUnsupported)
    }
    /// Whether this provider can serve `model` without the proxy sending an
    /// unmapped name upstream. Providers with an empty rewrite table accept
    /// any model name verbatim (they expose a model catalog of their own);
    /// providers with a non-empty rewrite table only accept names that are
    /// keys in that table. The router uses this to skip providers that
    /// would otherwise forward an unsupported model and trip a 400 from
    /// upstream — see fix-R11 in docs/TEST_ISSUES.md.
    fn can_serve_model(&self, model: &str) -> bool {
        let _ = model;
        true
    }
    /// Optionally spawn a background task (e.g. token refresh). Returns a
    /// handle the server can abort on shutdown.
    fn spawn_background(self: Arc<Self>) -> Option<tokio::task::JoinHandle<()>> {
        let _ = self;
        None
    }
    /// Returns `Some(Arc<CopilotProvider>)` only when the concrete type is
    /// the GitHub Copilot provider. The default returns `None`. Used by
    /// `main.rs` to surface the provider to admin endpoints without
    /// downcasting through the trait object.
    fn as_any_copilot(self: Arc<Self>) -> Option<Arc<copilot::CopilotProvider>> {
        let _ = self;
        None
    }
    /// PR-12: combine the provider's configured `model_rewrite` with a
    /// runtime request-time override map (runtime wins on key
    /// collision). Providers that need model rewriting override this
    /// (AnthropicProvider had a private copy pre-PR-12; Copilot used
    /// a free function with 4 call sites). The default returns the
    /// runtime map unchanged for providers that don't configure any
    /// model rewriting.
    fn merged_rewrite<'a>(
        &'a self,
        runtime: &'a HashMap<String, String>,
    ) -> HashMap<String, String> {
        let _ = self;
        runtime.clone()
    }
    /// Return a best-effort list of models served by this upstream.
    ///
    /// Providers that have an upstream model-catalog endpoint implement
    /// this by issuing a GET to that endpoint and normalising the response
    /// into a stable shape (`id`, `object:"model"`, `created`, `owned_by`,
    /// `display_name`). Providers without a catalog endpoint return `None`.
    ///
    /// Individual provider failures are logged but not propagated — the
    /// aggregator in `/v1/models` collects whatever each provider can
    /// produce and moves on.
    async fn list_models(&self) -> Option<Vec<serde_json::Value>> {
        let _ = self;
        None
    }
}

pub type SharedProvider = Arc<dyn Provider>;

/// Detect whether `api_base` points at the OpenRouter gateway.
///
/// Returns `true` when the URL's host is `openrouter.ai` or any
/// `*.openrouter.ai` subdomain (case-insensitive). On parse failure
/// or a missing host, returns `false` (so non-URL garbage is never
/// classified as OpenRouter).
///
/// Used by `AnthropicProvider` and `OpenAiCompatProvider` to gate
/// the `provider: {ignore: [...]}` injection: the field is only
/// meaningful on OpenRouter's `/v1/messages` and
/// `/v1/chat/completions` endpoints, and strict Anthropic-compat
/// backends like DeepSeek would reject an unknown top-level field.
pub(crate) fn is_openrouter_api_base(api_base: &str) -> bool {
    reqwest::Url::parse(api_base)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_lowercase()))
        .map(|host| host == "openrouter.ai" || host.ends_with(".openrouter.ai"))
        .unwrap_or(false)
}

/// Serialize the operator's `provider_routing` block into the OpenRouter
/// `provider` request object.
///
/// Returns `None` when the block is absent (or serializes to nothing), so
/// the wire body never carries an empty `provider: {}`. The block maps
/// 1:1 onto `ProviderPreferences`: no merging, no intersection, no local
/// transformation — the operator's policy is forwarded verbatim, and
/// OpenRouter applies its own ordering (plan §4).
///
/// The gating (OpenRouter host, injection point) stays with the provider:
/// this helper is pure serialization so both providers — and their tests —
/// share one implementation.
pub(crate) fn openrouter_provider_object(
    routing: Option<&crate::config::ProviderRouting>,
) -> Option<serde_json::Value> {
    let value = serde_json::to_value(routing?).ok()?;
    match &value {
        serde_json::Value::Object(map) if map.is_empty() => None,
        _ => Some(value),
    }
}

/// One-line, secret-free summary of a routing block for the startup log:
/// `sort:{"by":"throughput"},only:2,ignore:5`. Lists render as counts,
/// scalars verbatim; the API key is not part of the block and never
/// appears (plan §7.1).
pub(crate) fn routing_summary(routing: &crate::config::ProviderRouting) -> String {
    let Ok(serde_json::Value::Object(map)) = serde_json::to_value(routing) else {
        return "<unserializable>".to_string();
    };
    map.iter()
        .map(|(key, value)| match value {
            serde_json::Value::Array(items) => format!("{key}:{}", items.len()),
            serde_json::Value::Object(_) => match serde_json::to_string(value) {
                Ok(rendered) => format!("{key}:{rendered}"),
                Err(_) => format!("{key}:<unserializable>"),
            },
            serde_json::Value::String(s) => format!("{key}:{s}"),
            other => format!("{key}:{other}"),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Build a provider instance from a ProviderConfig.
///
/// `expose_upstream_details` is the value of `server.expose_upstream_details`:
/// when `false`, the `event: error` frames the SSE adapters synthesise no
/// longer carry upstream text (those frames are `Ok(bytes)`, so the server-level
/// scrub never sees them).
pub fn build(
    cfg: &ProviderConfig,
    http: reqwest::Client,
    expose_upstream_details: bool,
) -> Result<SharedProvider> {
    match cfg {
        ProviderConfig::GithubCopilot {
            name,
            vscode_version,
            account_type,
            token_store_key,
            model_rewrite,
            ..
        } => {
            let mut inner = copilot::CopilotProvider::new(
                name.clone(),
                vscode_version.clone(),
                account_type.clone(),
                token_store_key.clone(),
                model_rewrite.clone(),
                http,
            )?;
            inner.set_expose_upstream_details(expose_upstream_details);
            Ok(Arc::new(inner))
        }
        ProviderConfig::Anthropic {
            name,
            api_key,
            api_base,
            model_rewrite,
            provider_routing,
            thinking_when_absent,
            user_agent,
            referer,
            headers,
            ..
        } => {
            let mut inner = anthropic::AnthropicProvider::new(
                name.clone(),
                api_key.clone(),
                api_base.clone(),
                model_rewrite.clone(),
                provider_routing.clone(),
                *thinking_when_absent,
                http,
            )?;
            inner.set_outbound_identity(OutboundIdentity::from_parts(
                name,
                user_agent.as_deref(),
                referer.as_deref(),
                headers,
            ));
            Ok(Arc::new(inner))
        }
        ProviderConfig::OpenaiCompat {
            name,
            api_key,
            api_base,
            model_rewrite,
            provider_routing,
            reasoning_echo,
            user_agent,
            referer,
            headers,
            ..
        } => {
            let mut inner = openai_compat::OpenAiCompatProvider::new(
                name.clone(),
                api_base.clone(),
                api_key.clone(),
                model_rewrite.clone(),
                provider_routing.clone(),
                reasoning_echo.clone(),
                http,
            )?;
            inner.set_expose_upstream_details(expose_upstream_details);
            inner.set_outbound_identity(OutboundIdentity::from_parts(
                name,
                user_agent.as_deref(),
                referer.as_deref(),
                headers,
            ));
            Ok(Arc::new(inner))
        }
        ProviderConfig::OpenaiResponses {
            name,
            api_key,
            api_base,
            model_rewrite,
            user_agent,
            referer,
            headers,
            ..
        } => {
            let mut inner = openai_responses::OpenaiResponsesProvider::new(
                name.clone(),
                api_base.clone(),
                api_key.clone(),
                model_rewrite.clone(),
                http,
            )?;
            inner.set_expose_upstream_details(expose_upstream_details);
            inner.set_outbound_identity(OutboundIdentity::from_parts(
                name,
                user_agent.as_deref(),
                referer.as_deref(),
                headers,
            ));
            Ok(Arc::new(inner))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::secret_string;
    use std::collections::HashMap;

    #[test]
    fn builds_openai_compat_and_anthropic_providers() {
        let compat = build(
            &ProviderConfig::OpenaiCompat {
                name: "compat".to_string(),
                api_key: secret_string("key"),
                api_base: "https://example.test/v1".to_string(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            reqwest::Client::new(),
            true,
        )
        .unwrap();
        assert_eq!(compat.name(), "compat");
        assert!(compat.clone().spawn_background().is_none());

        let router = build(
            &ProviderConfig::Anthropic {
                name: "router".to_string(),
                api_key: secret_string("key"),
                api_base: "https://openrouter.ai/api/v1".to_string(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                thinking_when_absent: crate::config::ThinkingWhenAbsent::Omit,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            reqwest::Client::new(),
            true,
        )
        .unwrap();
        assert_eq!(router.name(), "router");
        assert!(router.clone().spawn_background().is_none());
    }

    #[test]
    fn builds_openai_responses_provider() {
        let responses = build(
            &ProviderConfig::OpenaiResponses {
                name: "responses".to_string(),
                api_key: secret_string("key"),
                api_base: "https://example.test/v1".to_string(),
                model_rewrite: HashMap::new(),
                use_proxy: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            reqwest::Client::new(),
            true,
        )
        .unwrap();
        assert_eq!(responses.name(), "responses");
    }

    #[tokio::test]
    async fn builds_copilot_without_reading_user_token_store() {
        // CopilotProvider::new reads XDG_DATA_HOME via TokenStore::new; the
        // guard serializes against the token-store tests (which unset it) and
        // restores the variable on drop, including during a panic.
        let mut env = crate::test_support::env_lock();
        let dir = tempfile::tempdir().unwrap();
        env.set_var("XDG_DATA_HOME", dir.path());

        let copilot = build(
            &ProviderConfig::GithubCopilot {
                name: "copilot".to_string(),
                vscode_version: "1.95.0".to_string(),
                account_type: "individual".to_string(),
                token_store_key: None,
                model_rewrite: HashMap::new(),
                use_proxy: false,
            rate_limit: None,
            },
            reqwest::Client::new(),
            true,
        )
        .unwrap();

        assert_eq!(copilot.name(), "copilot");
        let handle = copilot
            .clone()
            .spawn_background()
            .expect("copilot should spawn token refresh");
        handle.abort();
    }

    #[test]
    fn is_openrouter_api_base_matches_canonical_subdomains_and_case() {
        // Canonical OpenRouter host.
        assert!(is_openrouter_api_base("https://openrouter.ai/api/v1"));
        // www. subdomain.
        assert!(is_openrouter_api_base("https://www.openrouter.ai/api/v1"));
        // Generic subdomain (api.openrouter.ai etc.).
        assert!(is_openrouter_api_base("https://api.openrouter.ai/v1"));
        // Case-insensitive: scheme + host in mixed case.
        assert!(is_openrouter_api_base("HTTPS://OPENROUTER.AI/api/v1"));
        assert!(is_openrouter_api_base("Https://OpenRouter.Ai/api/v1"));

        // Negative cases: well-known Anthropic-compat / OpenAI-compat
        // backends must NOT be classified as OpenRouter — the field
        // would be rejected by strict backends like DeepSeek.
        assert!(!is_openrouter_api_base("https://api.deepseek.com/v1"));
        assert!(!is_openrouter_api_base("https://api.minimaxi.com/v1"));
        assert!(!is_openrouter_api_base("https://api.anthropic.com/v1"));
        // Host that merely contains the substring as a label prefix
        // (not as a real subdomain) — `evil-openrouter.ai.example.com`
        // ends in `.example.com`, so it must NOT match.
        assert!(!is_openrouter_api_base(
            "https://openrouter.ai.example.com/v1"
        ));
        // Unparseable / empty input is conservative `false`.
        assert!(!is_openrouter_api_base("not-a-url"));
        assert!(!is_openrouter_api_base(""));
    }

    #[test]
    fn openrouter_provider_object_omits_absent_and_empty_blocks() {
        assert!(openrouter_provider_object(None).is_none());
        assert!(
            openrouter_provider_object(Some(&crate::config::ProviderRouting::default()))
                .is_none(),
            "an all-absent block must not emit `provider: {{}}`"
        );

        let routing = crate::config::ProviderRouting {
            ignore: Some(vec!["Azure".to_string()]),
            ..Default::default()
        };
        assert_eq!(
            openrouter_provider_object(Some(&routing)),
            Some(serde_json::json!({"ignore": ["Azure"]}))
        );
    }

    #[test]
    fn routing_summary_counts_lists_and_renders_the_rest() {
        use crate::config::ProviderRouting;
        let routing = ProviderRouting {
            only: Some(vec!["DeepInfra".to_string(), "Together".to_string()]),
            ignore: Some(vec!["Azure".to_string()]),
            allow_fallbacks: Some(false),
            data_collection: Some(crate::config::DataCollection::Deny),
            ..Default::default()
        };
        // `serde_json::Map` iteration is key-sorted, so the order is
        // deterministic: allow_fallbacks < data_collection < ignore < only.
        assert_eq!(
            routing_summary(&routing),
            "allow_fallbacks:false,data_collection:deny,ignore:1,only:2"
        );
    }
}
