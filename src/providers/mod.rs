//! Provider abstractions.
//!
//! A Provider is the unit of fallback: when the proxy receives a request, the
//! router picks a Provider (the primary unless it's cooling down), converts
//! the Anthropic-format request into whatever format the provider expects,
//! sends it, and returns either an Anthropic-format response or an SSE stream.

pub mod anthropic;
pub mod copilot;
pub mod gateway;
pub mod openai_compat;
pub mod openai_responses;
pub(crate) mod sse;
pub mod systemone;

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures_util::Stream;
use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use crate::anthropic::MessagesRequest;
use crate::chat::ChatInbound;
use crate::cooldown_hints::extract_recovery_hint;
use crate::config::ProviderConfig;
use crate::error::{ProxyError, Result};
use crate::identity::OutboundIdentity;
use crate::responses::ResponsesRequest;
use std::time::SystemTime;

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

/// Output of a provider call on the client-facing OpenAI Chat Completions
/// path (`POST /v1/chat/completions`).
///
/// A third distinct type for the same reason [`ResponsesOutput`] is
/// separate from [`ProviderOutput`]: the stream contract is *Chat* SSE
/// bytes, and one shared enum would let a Chat stream leak into a
/// Messages or Responses handler without a type error.
pub enum ChatOutput {
    /// A complete Chat Completions JSON body (`chat.completion`).
    Json(serde_json::Value),
    /// A byte stream of Chat Completions SSE chunks (`chat.completion.chunk`).
    Stream(Box<dyn Stream<Item = Result<Bytes>> + Send + Unpin>),
}

/// Whether a model-rewrite table permits a client-facing model name.
///
/// An empty table means "this provider exposes its own model catalog — pass
/// the name through verbatim". A non-empty table is an explicit allow-list;
/// the proxy must not forward names that are not keys in it, because doing
/// so produces a misleading 400 from the upstream and breaks the fallback
/// chain.
pub(crate) fn model_table_allows(
    rewrite: &HashMap<String, String>,
    model: &str,
) -> bool {
    rewrite.is_empty() || rewrite.contains_key(model)
}

/// Combine the configured rewrite table with a runtime override map.
/// Runtime entries win on collision; neither input is mutated.
pub(crate) fn merge_model_rewrites(
    configured: &HashMap<String, String>,
    runtime: &HashMap<String, String>,
) -> HashMap<String, String> {
    let mut merged = configured.clone();
    merged.extend(runtime.iter().map(|(k, v)| (k.clone(), v.clone())));
    merged
}

/// Normalize an already-parsed `/models` response body into the proxy's
/// stable catalog shape.
pub(crate) fn normalize_model_list(body: &serde_json::Value) -> Option<Vec<serde_json::Value>> {
    let data = body.get("data")?.as_array()?;
    Some(
        data.iter()
            .filter_map(|entry| {
                let id = entry.get("id")?.as_str()?;
                // A present display_name that is not a string falls through
                // to `id`, not to `name`: only an absent field selects the
                // next candidate.
                let display_name = match entry.get("display_name") {
                    Some(value) => value.as_str().unwrap_or(id),
                    None => entry
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or(id),
                };
                // Upstream `owned_by` is passed through verbatim (the
                // handler fills in `owned_by` with the configured provider
                // name); no type-label fallback here.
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

/// Classify a parsed HTTP-successful Chat Completions JSON body.
///
/// A real completion wins: some aggregators attach an informational
/// `error` object beside valid `choices`. Only a body with no `choices`
/// array can be an error envelope or a contract violation. Error paths
/// return the original response text untouched.
pub(crate) fn classify_chat_completion_response(
    value: serde_json::Value,
    raw_body: String,
    headers: &reqwest::header::HeaderMap,
) -> Result<ChatOutput> {
    if value.get("choices").and_then(serde_json::Value::as_array).is_some() {
        return Ok(ChatOutput::Json(value));
    }
    if crate::openai::looks_like_error_envelope(&value) {
        return Err(upstream_error(400, raw_body, headers));
    }
    Err(upstream_error(502, raw_body, headers))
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
    /// Serve a client-facing OpenAI Chat Completions request
    /// (`POST /v1/chat/completions`).
    ///
    /// `req.raw` is the untouched client body; a provider that speaks the
    /// protocol forwards it (patched only for `model`/`stream` and its own
    /// outbound fixes) rather than translating it.
    ///
    /// The default implementation reports that this provider does not
    /// speak the Chat Completions protocol. The router turns that into a
    /// protocol skip: the provider is healthy, it just speaks another
    /// dialect, so the chain moves on without a cooldown and without
    /// spending retry budget.
    async fn chat_complete(
        &self,
        _req: &ChatInbound<'_>,
        _model_rewrite: &std::collections::HashMap<String, String>,
    ) -> Result<ChatOutput> {
        Err(ProxyError::ChatProtocolUnsupported)
    }
    /// Streaming counterpart of [`Provider::chat_complete`]. Same default
    /// (protocol skip).
    async fn chat_stream(
        &self,
        _req: &ChatInbound<'_>,
        _model_rewrite: &std::collections::HashMap<String, String>,
    ) -> Result<ChatOutput> {
        Err(ProxyError::ChatProtocolUnsupported)
    }
    /// Serve a client-facing Jev / TypeSafe System One request
    /// (`POST /v1/systemone`).
    ///
    /// `req.raw` is the untouched client body; a provider that speaks the
    /// protocol forwards it (patched only for `model` and its own outbound
    /// fixes) rather than translating it. The response is the upstream's
    /// JSON body, unmodified.
    ///
    /// The default implementation reports that this provider does not speak
    /// the System One protocol. The router turns that into a protocol skip:
    /// the provider is healthy, it just speaks another dialect, so the chain
    /// moves on without a cooldown and without spending retry budget.
    async fn systemone_complete(
        &self,
        _req: &crate::systemone::SystemOneInbound<'_>,
        _model_rewrite: &std::collections::HashMap<String, String>,
    ) -> Result<serde_json::Value> {
        Err(ProxyError::SystemOneProtocolUnsupported)
    }
    /// The provider's configured model-rewrite table.
    fn configured_model_rewrite(&self) -> &HashMap<String, String>;
    /// Whether this provider can serve `model` without the proxy sending an
    /// unmapped name upstream. An empty rewrite table accepts any model name
    /// verbatim; a non-empty table is an explicit allow-list (see
    /// [`model_table_allows`]).
    fn can_serve_model(&self, model: &str) -> bool {
        model_table_allows(self.configured_model_rewrite(), model)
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
    /// Combine the provider's configured `model_rewrite` with a runtime
    /// request-time override map (runtime wins on key collision; see
    /// [`merge_model_rewrites`]).
    fn merged_rewrite<'a>(
        &'a self,
        runtime: &'a HashMap<String, String>,
    ) -> HashMap<String, String> {
        merge_model_rewrites(self.configured_model_rewrite(), runtime)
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
/// OpenRouter applies its own ordering.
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
/// appears.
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

/// A parsed OpenRouter error envelope, used for both the provider-side
/// retry decision and the operator log line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct OpenRouterErrorSummary {
    pub provider_name: Option<String>,
    pub request_id: Option<String>,
    pub error_type: Option<String>,
    pub error_message: Option<String>,
    /// The innermost provider message, when `metadata.raw` carries one
    /// (Cloudflare's `AiError: AiError: {...} (uuid)` shape, or a plain
    /// `{"error":{"message":...}}` object).
    pub raw_error: Option<String>,
    pub raw_code: Option<i64>,
}

/// Parse an OpenRouter error envelope. Returns `None` for non-JSON bodies.
pub(crate) fn summarize_openrouter_error(body: &str) -> Option<OpenRouterErrorSummary> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let provider_name = value
        .pointer("/metadata/provider_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let request_id = value
        .get("request_id")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let error = value.get("error");
    let error_type = error
        .and_then(|e| e.get("type").or_else(|| e.get("error_type")))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let error_message = error
        .and_then(|e| e.get("message"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let (raw_error, raw_code) = value
        .pointer("/metadata/raw")
        .and_then(parse_openrouter_raw_error)
        .map(|(message, code)| (Some(message), code))
        .unwrap_or((None, None));
    Some(OpenRouterErrorSummary {
        provider_name,
        request_id,
        error_type,
        error_message,
        raw_error,
        raw_code,
    })
}

/// OpenRouter's provider-side wrapper: 400 + "Provider returned error" +
/// a `gen-` request id. Deliberately an exact message match (not a
/// substring): a user/tool payload can contain the phrase.
pub(crate) fn is_openrouter_provider_error_body(body: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return false;
    };
    let message = value
        .pointer("/error/message")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let request_id = value
        .get("request_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    message.eq_ignore_ascii_case("provider returned error") && request_id.starts_with("gen-")
}

/// The provider that rejected the request, when the envelope names one.
pub(crate) fn openrouter_provider_name(body: &str) -> Option<String> {
    summarize_openrouter_error(body)?.provider_name
}

/// Compare a configured provider slug with the provider name OpenRouter
/// reported in a provider-side error.
///
/// The two are not the same vocabulary: OpenRouter reports a **display
/// name** ("Cloudflare", "Amazon Bedrock", "Fireworks Spot") while the
/// `only` / `order` lists carry **slugs** ("cloudflare",
/// "amazon-bedrock", "fireworks-spot"), and a slug may also name a tier
/// variant of its base provider ("deepinfra/fp8/priority"). A plain
/// string comparison therefore misses the entry that has to be dropped
/// from the list, and the retry silently never happens.
///
/// The comparison is:
///
/// - case-insensitive,
/// - whitespace- and underscore-insensitive ("Amazon Bedrock" and
///   "amazon-bedrock" are the same provider),
/// - base-slug aware: a tier variant and its base name the same
///   provider ("deepinfra/fp8/priority" and "deepinfra").
///
/// Nothing beyond that matches on purpose: a bare prefix ("openai" vs
/// "openai-compatible") is a *different* provider and must not be
/// dropped from the list.
pub(crate) fn provider_name_matches(entry: &str, reported: &str) -> bool {
    let entry = normalize_provider_name(entry);
    let reported = normalize_provider_name(reported);
    if entry.is_empty() || reported.is_empty() {
        return false;
    }
    entry == reported
        || reported.starts_with(&format!("{entry}/"))
        || entry.starts_with(&format!("{reported}/"))
}

/// Lower-case a provider name and fold every run of whitespace or
/// underscores into a single dash ("Amazon Bedrock" and
/// "amazon--bedrock" both become "amazon-bedrock").
fn normalize_provider_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.trim().chars() {
        if ch.is_whitespace() || ch == '_' {
            if !out.is_empty() && !out.ends_with('-') {
                out.push('-');
            }
            continue;
        }
        if ch == '-' && out.ends_with('-') {
            continue;
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

fn parse_openrouter_raw_error(raw: &serde_json::Value) -> Option<(String, Option<i64>)> {
    let raw: serde_json::Value = match raw {
        serde_json::Value::String(s) => serde_json::from_str(s).ok()?,
        serde_json::Value::Object(_) => raw.clone(),
        _ => return None,
    };
    // Cloudflare Workers AI shape:
    // {"errors":[{"message":"AiError: AiError: {...} (uuid)","code":8007}],...}
    if let Some(message) = raw.pointer("/errors/0/message").and_then(|v| v.as_str()) {
        let wire_code = raw.pointer("/errors/0/code").and_then(|v| v.as_i64());
        let embedded = extract_embedded_json(message);
        let (inner_message, inner_code) = embedded
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            .and_then(|v| parse_openrouter_error_object(&v))
            .unwrap_or((None, None));
        return Some((
            inner_message.unwrap_or_else(|| message.to_string()),
            inner_code.or(wire_code),
        ));
    }
    let (message, code) = parse_openrouter_error_object(&raw)?;
    Some((message?, code))
}

/// `{"error":{"message":...,"code":...}}` → (message, code).
fn parse_openrouter_error_object(value: &serde_json::Value) -> Option<(Option<String>, Option<i64>)> {
    let message = value
        .pointer("/error/message")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let code = value
        .pointer("/error/code")
        .and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.parse().ok())));
    Some((message, code))
}

/// Extract the first `{` … last `}` substring (Cloudflare prepends
/// `AiError: AiError: ` and appends ` (uuid)` around an embedded JSON
/// error object).
fn extract_embedded_json(message: &str) -> Option<&str> {
    let start = message.find('{')?;
    let end = message.rfind('}')?;
    (end > start).then(|| &message[start..=end])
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
            inner.set_expose_upstream_details(expose_upstream_details);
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
        ProviderConfig::SystemOne {
            name,
            api_key,
            api_base,
            model_rewrite,
            user_agent,
            referer,
            headers,
            ..
        } => {
            let mut inner = systemone::SystemOneProvider::new(
                name.clone(),
                api_base.clone(),
                api_key.clone(),
                model_rewrite.clone(),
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
        ProviderConfig::Gateway {
            name,
            api_key,
            anthropic,
            openai,
            systemone,
            model_rewrite,
            provider_routing,
            user_agent,
            referer,
            headers,
            ..
        } => {
            // Materialise the shared identity ONCE and clone it onto both
            // sides: `OutboundIdentity::from_parts` mints a fresh session
            // id on every call, and the documented `"auto"` sentinel
            // promises one stable id per provider — two calls would hand
            // one provider two session ids.
            let identity =
                OutboundIdentity::from_parts(name, user_agent.as_deref(), referer.as_deref(), headers);

            // The endpoint key override wins over the provider-level key;
            // config validation guarantees at least one is present for
            // every configured endpoint (checked again here so a
            // programmatically built config cannot bypass it).
            let resolve_key = |endpoint_key: &Option<secrecy::SecretString>| {
                endpoint_key
                    .clone()
                    .or_else(|| api_key.clone())
                    .ok_or_else(|| {
                        ProxyError::Config(format!(
                            "provider '{name}': endpoint has no api_key and the provider-level \
                             api_key is unset"
                        ))
                    })
            };

            let anthropic_side = match anthropic {
                Some(endpoint) => {
                    let mut inner = anthropic::AnthropicProvider::new(
                        name.clone(),
                        resolve_key(&endpoint.api_key)?,
                        endpoint.api_base.clone(),
                        model_rewrite.clone(),
                        provider_routing.clone(),
                        endpoint.thinking_when_absent,
                        http.clone(),
                    )?;
                    inner.set_outbound_identity(identity.clone());
                    inner.set_expose_upstream_details(expose_upstream_details);
                    Some(inner)
                }
                None => None,
            };

            let openai_side = match openai {
                Some(endpoint) => {
                    let key = resolve_key(&endpoint.api_key)?;
                    match endpoint.api {
                        crate::config::OpenAiApi::Chat => {
                            let mut inner = openai_compat::OpenAiCompatProvider::new(
                                name.clone(),
                                endpoint.api_base.clone(),
                                key,
                                model_rewrite.clone(),
                                provider_routing.clone(),
                                endpoint.reasoning_echo,
                                http.clone(),
                            )?;
                            inner.set_expose_upstream_details(expose_upstream_details);
                            inner.set_outbound_identity(identity.clone());
                            Some(gateway::OpenAiSide::Chat(inner))
                        }
                        crate::config::OpenAiApi::Responses => {
                            // The Responses passthrough has no OpenRouter
                            // `provider` injection: the routing block is
                            // not passed, and config validation emits the
                            // one-shot warning.
                            let mut inner = openai_responses::OpenaiResponsesProvider::new(
                                name.clone(),
                                endpoint.api_base.clone(),
                                key,
                                model_rewrite.clone(),
                                http.clone(),
                            )?;
                            inner.set_expose_upstream_details(expose_upstream_details);
                            inner.set_outbound_identity(identity.clone());
                            Some(gateway::OpenAiSide::Responses(inner))
                        }
                    }
                }
                None => None,
            };

            let systemone_side = match systemone {
                Some(endpoint) => {
                    let mut inner = systemone::SystemOneProvider::new(
                        name.clone(),
                        endpoint.api_base.clone(),
                        resolve_key(&endpoint.api_key)?,
                        model_rewrite.clone(),
                        http.clone(),
                    )?;
                    inner.set_outbound_identity(identity.clone());
                    Some(inner)
                }
                None => None,
            };

            Ok(Arc::new(
                gateway::GatewayProvider::new(
                    name.clone(),
                    model_rewrite.clone(),
                    anthropic_side,
                    openai_side,
                )
                .with_systemone(systemone_side),
            ))
        }
    }
}

// ─── Shared Chat Completions passthrough helpers ──────────────────────────

/// Clone a client's raw Chat Completions body and apply the
/// protocol-layer patches every passthrough provider needs:
///
/// - `model` through the provider's merged rewrite table (the client-facing
///   name in, the upstream name out);
/// - `stream` pinned to the entry point's value;
/// - on the streaming entry point only, [`ensure_chat_include_usage`].
///
/// Everything else is the client's own bytes — passthrough means the body
/// is not reshaped by conversion, not that the provider's outbound fixes
/// are skipped. The caller then applies those fixes (OpenRouter `provider`
/// injection, Copilot's high-risk field strip) to the returned value.
pub(crate) fn chat_passthrough_body(
    raw: &serde_json::Value,
    merged_rewrite: &HashMap<String, String>,
    streaming: bool,
) -> serde_json::Value {
    let mut body = raw.clone();
    let model = raw.get("model").and_then(serde_json::Value::as_str).unwrap_or("");
    let effective = merged_rewrite
        .get(model)
        .cloned()
        .unwrap_or_else(|| model.to_string());
    body["model"] = serde_json::Value::String(effective);
    body["stream"] = serde_json::Value::Bool(streaming);
    if streaming {
        ensure_chat_include_usage(&mut body);
    }
    body
}

/// Ask the upstream for the streaming usage chunk when the client did not
/// express a preference.
///
/// Per the Chat Completions spec, `stream_options.include_usage: true`
/// adds one final chunk (`choices: []`, real `usage`) before
/// `data: [DONE]` and a `usage: null` on every other chunk. That is the
/// only way to settle `/admin/usage` and the `tpm` window for a stream.
///
/// - absent or `null` `stream_options` → insert `{"include_usage": true}`;
/// - object without `include_usage` → insert it, preserving every other
///   key (`include_obfuscation`, …);
/// - explicit `false` → respected (no injection);
/// - a malformed non-object value → left untouched for the upstream to
///   reject; overwriting it would hide a client error.
fn ensure_chat_include_usage(body: &mut serde_json::Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    match obj.get_mut("stream_options") {
        None | Some(serde_json::Value::Null) => {
            obj.insert(
                "stream_options".to_string(),
                serde_json::json!({ "include_usage": true }),
            );
        }
        Some(serde_json::Value::Object(opts)) => match opts.get("include_usage") {
            // An explicit boolean — `true` or `false` — is the client's
            // choice; only an absent or malformed value is filled in.
            Some(serde_json::Value::Bool(_)) => {}
            Some(_) => {
                opts.insert("include_usage".to_string(), serde_json::Value::Bool(true));
            }
            None => {
                opts.insert("include_usage".to_string(), serde_json::Value::Bool(true));
            }
        },
        Some(_) => {}
    }
}

// ─── Shared SSE stream wrappers ───────────────────────────────────────────

/// Pass-through SSE stream (the provider already speaks the target
/// protocol's SSE). Errors map to [`ProxyError::Http`] so the server-level
/// wrapper sees the same error type on every provider path.
pub(crate) struct PassthroughSse<S> {
    pub(crate) inner: S,
}

impl<S> Stream for PassthroughSse<S>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Unpin,
{
    type Item = Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(b))) => Poll::Ready(Some(Ok(b))),
            Poll::Ready(Some(Err(e))) => Poll::Ready(Some(Err(ProxyError::Http(e)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Extract an explicit recovery hint from an error response's headers and body.
/// Callers must capture the headers before consuming the response body.
pub(crate) fn recovery_from_response(
    headers: &reqwest::header::HeaderMap,
    body: &str,
) -> Option<crate::cooldown_hints::RecoveryHint> {
    extract_recovery_hint(headers, body, SystemTime::now())
}

/// Build an `Upstream` error and attach any explicit recovery hint found in
/// the response headers or body. The extraction is status-aware:
/// `Retry-After` headers count on every status, while rate-limit reset
/// headers and body hints only apply to quota-class statuses.
pub(crate) fn upstream_error(
    status: u16,
    body: String,
    headers: &reqwest::header::HeaderMap,
) -> ProxyError {
    let recovery = crate::cooldown_hints::extract_recovery_hint_for_status(
        status,
        headers,
        &body,
        SystemTime::now(),
    );
    ProxyError::Upstream {
        status,
        body,
        recovery,
    }
}

/// Reject a streaming call the upstream answered with
/// `application/json` instead of an SSE stream.
///
/// Some backends report an error as HTTP 200 plus a JSON body even when
/// `stream: true` (Copilot does this for unknown models; DeepSeek-style
/// gateways do it too). Forwarding that body as a stream hides the
/// failure: the client gets an empty or malformed stream while the
/// router records a success, and the chain never falls back. The
/// non-streaming twins already treat a 200 error envelope as an upstream
/// failure; this is the streaming half.
///
/// Only an explicit `application/json` content type is treated this way —
/// a backend that omits the header and really streams keeps working.
pub(crate) async fn reject_json_stream(
    resp: reqwest::Response,
) -> Result<reqwest::Response> {
    let headers = resp.headers().clone();
    let is_json = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| {
            v.trim_start()
                .to_ascii_lowercase()
                .starts_with("application/json")
        })
        .unwrap_or(false);
    if !is_json {
        return Ok(resp);
    }
    let body = resp.text().await?;
    // A spec-valid non-streamed Response always carries `"error": null`,
    // so *presence* of the key says nothing. Only a non-null error value
    // marks an error envelope; everything else is a contract-violating
    // 200 that must be recorded as a gateway failure and let the chain
    // fall back.
    let is_envelope = serde_json::from_str::<serde_json::Value>(&body)
        .map(|v| v.get("error").is_some_and(|e| !e.is_null()))
        .unwrap_or(false);
    Err(upstream_error(if is_envelope { 400 } else { 502 }, body, &headers))
}

/// Upper bound on the bytes [`PassthroughErrorScrub`] buffers while
/// waiting for an SSE block terminator. A backend that streams without
/// blank-line separators (or one unterminated giant frame) would
/// otherwise grow the buffer without limit.
const MAX_SCRUB_PENDING: usize = 1 << 20;

/// Byte-transparent wrapper over a **Responses or Chat Completions** SSE
/// stream that scrubs upstream error text when
/// `server.expose_upstream_details=false`.
///
/// The passthrough providers forward upstream bytes as `Ok(bytes)`, so the
/// server-level exposure handling (which only ever sees `Err`) cannot
/// touch an in-stream `response.failed` / `error` frame, nor a Chat
/// `data: {"error":{…}}` chunk — exactly why
/// [`crate::providers::openai_responses::ResponsesSseToAnthropic`] and
/// [`crate::conversion::responses_stream::ResponsesStreamTranslator`] take
/// the flag themselves.
///
/// Behaviour:
/// - `expose_upstream_details = true` (default): every byte is forwarded
///   untouched — no framing, no buffering beyond reqwest's chunks.
/// - `false`: complete SSE blocks are inspected; a block carrying a
///   `response.failed` / `error` type, an `event: error` line, a nested
///   `error` value of any JSON type, or the vLLM-style
///   `{"object":"error","message":…}` shape has its message/code replaced
///   with the generic wording and its `param` dropped, everything else is
///   forwarded byte-identically. `data: [DONE]` never matches and passes
///   through untouched.
pub(crate) struct PassthroughErrorScrub<S> {
    inner: S,
    expose_upstream_details: bool,
    /// Bytes carried over from the previous chunk that do not yet form a
    /// complete SSE block.
    pending: BytesMut,
    output: VecDeque<Bytes>,
    finished: bool,
}

impl<S> PassthroughErrorScrub<S>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Unpin,
{
    pub(crate) fn new(inner: S, expose_upstream_details: bool) -> Self {
        Self {
            inner,
            expose_upstream_details,
            pending: BytesMut::new(),
            output: VecDeque::new(),
            finished: false,
        }
    }

    /// Split every complete SSE block out of `pending`, holding back the
    /// trailing partial one. Clean chunks are emitted as a single copy;
    /// a chunk that mentions an error object is walked block by block so
    /// only the error frame is rewritten.
    fn process_pending(&mut self) {
        let mut consumed = 0;
        while let Some(end) = sse_block_end(&self.pending[consumed..]) {
            consumed += end;
        }
        if consumed == 0 {
            return;
        }
        let chunk = self.pending.split_to(consumed);
        // `response.failed` frames are walked even when they carry no
        // literal `"error"` key: a failed frame without an error object
        // must still be scrubbed, not forwarded with its original text.
        // `event: error` (with either spacing) is the same identity signal
        // for frames whose payload carries only `{message,code}`.
        if !contains_subslice(&chunk, b"\"error\"")
            && !contains_subslice(&chunk, b"\"response.failed\"")
            && !contains_subslice(&chunk, b"event: error")
            && !contains_subslice(&chunk, b"event:error")
            && !contains_subslice(&chunk, b"event: response.failed")
            && !contains_subslice(&chunk, b"event:response.failed")
        {
            self.output.push_back(chunk.freeze());
            return;
        }
        let mut start = 0;
        while let Some(end) = sse_block_end(&chunk[start..]) {
            let block = &chunk[start..start + end];
            self.output
                .push_back(scrub_error_block(block).unwrap_or_else(|| Bytes::copy_from_slice(block)));
            start += end;
        }
    }

    fn poll_inner(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Bytes>>> {
        loop {
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(chunk))) => {
                    if self.expose_upstream_details {
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                    self.pending.extend_from_slice(&chunk);
                    self.process_pending();
                    if self.pending.len() > MAX_SCRUB_PENDING {
                        // No terminator in sight: forward what we have
                        // verbatim rather than buffer without bound. An
                        // error frame this large is not parseable anyway.
                        let overflow = self.pending.split().freeze();
                        self.output.push_back(overflow);
                    }
                    if let Some(b) = self.output.pop_front() {
                        return Poll::Ready(Some(Ok(b)));
                    }
                }
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(ProxyError::Http(e)))),
                Poll::Ready(None) => {
                    self.finished = true;
                    if self.expose_upstream_details || self.pending.is_empty() {
                        return Poll::Ready(None);
                    }
                    // A truncated final block: forward it verbatim — we
                    // cannot rewrite what we cannot parse, and dropping it
                    // would hide the stream's tail from the client.
                    return Poll::Ready(Some(Ok(self.pending.split().freeze())));
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl<S> Stream for PassthroughErrorScrub<S>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Unpin,
{
    type Item = Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(b) = self.output.pop_front() {
            return Poll::Ready(Some(Ok(b)));
        }
        if self.finished {
            return Poll::Ready(None);
        }
        self.poll_inner(cx)
    }
}

/// Index just past the first blank-line terminator (`\n\n` or
/// `\r\n\r\n`) in `buf`.
fn sse_block_end(buf: &[u8]) -> Option<usize> {
    let mut search_from = 0;
    while let Some(rel) = memchr_of(&buf[search_from..], b'\n') {
        let abs = search_from + rel;
        if abs + 1 < buf.len() && buf[abs + 1] == b'\n' {
            return Some(abs + 2);
        }
        if abs >= 1
            && abs + 2 < buf.len()
            && buf[abs - 1] == b'\r'
            && buf[abs + 1] == b'\r'
            && buf[abs + 2] == b'\n'
        {
            return Some(abs + 3);
        }
        search_from = abs + 1;
    }
    None
}

fn memchr_of(buf: &[u8], needle: u8) -> Option<usize> {
    buf.iter().position(|b| *b == needle)
}

fn contains_subslice(hay: &[u8], needle: &[u8]) -> bool {
    needle.is_empty() || hay.windows(needle.len()).any(|w| w == needle)
}

/// Rewrite the text-bearing fields of one nested error object. `param`
/// is removed outright: it is derived from the upstream's own request
/// parsing and reveals nothing the client can use.
fn scrub_error_object(obj: &mut serde_json::Map<String, serde_json::Value>, generic: &str) {
    obj.insert(
        "message".to_string(),
        serde_json::Value::String(generic.to_string()),
    );
    obj.insert("code".to_string(), serde_json::Value::Null);
    obj.remove("param");
}

/// Rewrite one SSE block if it carries a Responses error object, or return
/// `None` when the block is clean (caller forwards it verbatim).
fn scrub_error_block(block: &[u8]) -> Option<Bytes> {
    let (terminator, body): (&[u8], &[u8]) = if block.ends_with(b"\r\n\r\n") {
        (b"\r\n\r\n", &block[..block.len() - 4])
    } else if block.ends_with(b"\n\n") {
        (b"\n\n", &block[..block.len() - 2])
    } else {
        return None;
    };

    // Join the `data:` lines and keep everything else (notably the
    // `event:` line) as-is.
    let mut data_lines: Vec<&[u8]> = Vec::new();
    let mut kept: Vec<&[u8]> = Vec::new();
    for raw_line in body.split(|b| *b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if let Some(rest) = line.strip_prefix(b"data:") {
            data_lines.push(rest.strip_prefix(b" ").unwrap_or(rest));
        } else {
            kept.push(line);
        }
    }
    if data_lines.is_empty() {
        return None;
    }
    let mut joined: Vec<u8> = Vec::new();
    for (i, line) in data_lines.iter().enumerate() {
        if i > 0 {
            joined.push(b'\n');
        }
        joined.extend_from_slice(line);
    }
    let mut payload: serde_json::Value = serde_json::from_slice(&joined).ok()?;

    // The `event:` name is fallback identity for frames whose payload
    // omits `type` — canonical error frames are often just
    // `event: error` + `data: {"error":{...}}`, and those must be
    // scrubbed too (the flag exists to hide the wording, not to hide
    // only frames that happen to repeat the type).
    let mut event_name: Option<String> = None;
    for line in &kept {
        if let Some(rest) = line.strip_prefix(b"event:") {
            let rest = rest.strip_prefix(b" ").unwrap_or(rest);
            event_name = std::str::from_utf8(rest)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
    }

    let generic = ProxyError::GENERIC_UPSTREAM_MESSAGE;
    let payload_kind = payload
        .get("type")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let kind = payload_kind.or(event_name);
    match kind.as_deref() {
        Some("response.failed") => {
            // Insert rather than require the error object: a frame
            // without one must still be scrubbed, not forwarded with its
            // original wording.
            // A frame carrying upstream text at the top level (some
            // gateways flatten the error, or attach an `error` object
            // beside the response) must lose it too.
            if let Some(obj) = payload.as_object_mut() {
                obj.remove("message");
                obj.remove("code");
                obj.remove("param");
                obj.remove("error");
            } else {
                payload = serde_json::json!({ "type": "response.failed" });
            }
            let response = payload
                .as_object_mut()?
                .entry("response")
                .or_insert_with(|| serde_json::json!({}));
            if !response.is_object() {
                *response = serde_json::json!({});
            }
            response.as_object_mut()?.insert(
                "error".to_string(),
                serde_json::json!({ "code": serde_json::Value::Null, "message": generic }),
            );
        }
        Some("error") => {
            // Anthropic-shaped frame: `{"type":"error","error":{type,
            // message}}` — the top level carries nothing else. Keep the
            // envelope's schema intact and scrub only the wording; the
            // nested `type` is a coarse class (e.g. `overloaded_error`),
            // not upstream text.
            // An Anthropic error envelope is `type:"error"` plus an
            // object `error`. Extra top-level keys (a request id, a
            // trace id) do not change the shape that must be preserved.
            let anthropic_envelope = payload.as_object().is_some_and(|o| {
                o.get("type").and_then(serde_json::Value::as_str) == Some("error")
                    && o.get("error").is_some_and(serde_json::Value::is_object)
            });
            if anthropic_envelope {
                if let Some(serde_json::Value::Object(err)) = payload.get_mut("error") {
                    err.insert(
                        "message".to_string(),
                        serde_json::Value::String(generic.to_string()),
                    );
                    err.remove("param");
                }
            } else if let Some(obj) = payload.as_object_mut() {
                obj.remove("param");
                obj.insert("code".to_string(), serde_json::Value::Null);
                obj.insert(
                    "message".to_string(),
                    serde_json::Value::String(generic.to_string()),
                );
                match obj.get_mut("error") {
                    Some(serde_json::Value::Object(err)) => scrub_error_object(err, generic),
                    // A non-object `error` (a bare string is common on
                    // Chat-compatible gateways) still carries upstream
                    // wording; replace it rather than leave it.
                    Some(err @ (serde_json::Value::String(_)
                    | serde_json::Value::Number(_)
                    | serde_json::Value::Bool(_)
                    | serde_json::Value::Array(_))) => {
                        *err = serde_json::Value::String(generic.to_string());
                    }
                    _ => {}
                }
            } else {
                payload = serde_json::json!({
                    "type": "error",
                    "code": serde_json::Value::Null,
                    "message": generic,
                });
            }
        }
        _ => {
            // No usable kind. Scrub a nested `error` whatever its JSON
            // type (object or bare string), and the vLLM-style
            // `{"object":"error","message":…}` shape. Anything else is a
            // clean block.
            let is_error_object =
                payload.get("object").and_then(serde_json::Value::as_str) == Some("error");
            let nested_scrubbed = match payload.get_mut("error") {
                Some(serde_json::Value::Object(err)) => {
                    scrub_error_object(err, generic);
                    true
                }
                Some(err @ (serde_json::Value::String(_)
                | serde_json::Value::Number(_)
                | serde_json::Value::Bool(_)
                | serde_json::Value::Array(_))) => {
                    *err = serde_json::Value::String(generic.to_string());
                    true
                }
                _ => false,
            };
            if !nested_scrubbed {
                if !is_error_object {
                    return None;
                }
                let obj = payload.as_object_mut()?;
                obj.insert(
                    "message".to_string(),
                    serde_json::Value::String(generic.to_string()),
                );
                obj.insert("code".to_string(), serde_json::Value::Null);
                obj.remove("param");
            }
        }
    }

    let mut out = Vec::with_capacity(block.len());
    for line in kept {
        out.extend_from_slice(line);
        out.push(b'\n');
    }
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(&serde_json::to_vec(&payload).ok()?);
    out.extend_from_slice(terminator);
    Some(Bytes::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::secret_string;
    use std::collections::HashMap;

    #[test]
    fn model_table_allows_accepts_any_name_only_when_empty() {
        let empty = HashMap::new();
        assert!(model_table_allows(&empty, "anything"));
        let mut table = HashMap::new();
        table.insert("claude-opus".to_string(), "upstream-opus".to_string());
        assert!(model_table_allows(&table, "claude-opus"));
        assert!(!model_table_allows(&table, "claude-opus-4"));
        assert!(!model_table_allows(&table, "CLAUDE-OPUS"));
    }

    #[test]
    fn merge_model_rewrites_prefers_runtime_without_mutating_inputs() {
        let configured = HashMap::from([
            ("a".to_string(), "configured-a".to_string()),
            ("b".to_string(), "configured-b".to_string()),
        ]);
        let runtime = HashMap::from([
            ("b".to_string(), "runtime-b".to_string()),
            ("c".to_string(), "runtime-c".to_string()),
        ]);
        let configured_before = configured.clone();
        let runtime_before = runtime.clone();
        let merged = merge_model_rewrites(&configured, &runtime);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged["a"], "configured-a");
        assert_eq!(merged["b"], "runtime-b");
        assert_eq!(merged["c"], "runtime-c");
        assert_eq!(configured, configured_before);
        assert_eq!(runtime, runtime_before);
    }

    #[test]
    fn normalize_model_list_requires_data_array_and_skips_invalid_ids() {
        assert!(normalize_model_list(&serde_json::json!({})).is_none());
        assert!(normalize_model_list(&serde_json::json!({"data": {}})).is_none());
        assert!(normalize_model_list(&serde_json::json!({"data": "x"})).is_none());
        assert_eq!(
            normalize_model_list(&serde_json::json!({"data": []})).unwrap().len(),
            0
        );

        let body = serde_json::json!({
            "data": [
                {
                    "id": "m1",
                    "display_name": "Display",
                    "created": 123,
                    "owned_by": "org",
                },
                {
                    "id": "m2",
                    "name": "Name",
                    "created": "bad",
                    "owned_by": 7,
                },
                {"id": "m3"},
                {"id": 5, "display_name": "non-string id"},
                {"display_name": "missing id"},
                "junk",
            ]
        });
        let out = normalize_model_list(&body).expect("valid data array");
        assert_eq!(out.len(), 3);
        assert_eq!(
            out[0],
            serde_json::json!({
                "id": "m1",
                "object": "model",
                "created": 123,
                "display_name": "Display",
                "upstream_owned_by": "org",
            })
        );
        assert_eq!(out[1]["id"], "m2");
        assert_eq!(out[1]["object"], "model");
        assert_eq!(out[1]["created"], 0);
        assert_eq!(out[1]["display_name"], "Name");
        assert!(out[1].get("upstream_owned_by").is_none());
        assert_eq!(out[2]["id"], "m3");
        assert_eq!(out[2]["created"], 0);
        assert_eq!(out[2]["display_name"], "m3");
        assert!(out[2].get("upstream_owned_by").is_none());
    }

    #[test]
    fn normalize_model_list_preserves_display_name_fallback_shape() {
        let body = serde_json::json!({
            "data": [
                {"id": "id1", "display_name": "D", "name": "N"},
                {"id": "id2", "name": "N"},
                {"id": "id3", "display_name": 9, "name": "N"},
                {"id": "id4", "display_name": null, "name": "N"},
                {"id": "id5"},
            ]
        });
        let out = normalize_model_list(&body).unwrap();
        let names: Vec<&str> = out
            .iter()
            .map(|entry| entry["display_name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["D", "N", "id3", "id4", "id5"]);
        assert_eq!(out[0]["object"], "model");
    }

    #[test]
    fn chat_completion_classifier_prefers_choices_over_informational_error() {
        let expected = serde_json::json!({
            "choices": [{"message": {"content": "ok"}}],
            "error": {"message": "informational"},
            "extra": 1
        });
        let value = expected.clone();
        match classify_chat_completion_response(value, "raw".into(), &reqwest::header::HeaderMap::new()) {
            Ok(ChatOutput::Json(got)) => assert_eq!(got, expected),
            _ => panic!("choices must win over an informational error object"),
        }

        let expected = serde_json::json!({"choices": []});
        let value = expected.clone();
        match classify_chat_completion_response(value, "{}".into(), &reqwest::header::HeaderMap::new()) {
            Ok(ChatOutput::Json(got)) => assert_eq!(got, expected),
            _ => panic!("an empty choices array is still a completion"),
        }
    }

    #[test]
    fn chat_completion_classifier_returns_exact_raw_envelope_and_fallback() {
        let raw = "  { \"error\" : {\"message\":\"bad\"}, \"unknown\": 7 }\n";
        let value: serde_json::Value = serde_json::from_str(raw).unwrap();
        match classify_chat_completion_response(value, raw.to_string(), &reqwest::header::HeaderMap::new()) {
            Err(ProxyError::Upstream { status, body, .. }) => {
                assert_eq!(status, 400);
                assert_eq!(body, raw);
            }
            _ => panic!("recognized error envelope must surface as upstream 400"),
        }

        let raw = "{ \"object\": \"chat.completion\", \"custom\": [1, 2] }";
        let value: serde_json::Value = serde_json::from_str(raw).unwrap();
        match classify_chat_completion_response(value, raw.to_string(), &reqwest::header::HeaderMap::new()) {
            Err(ProxyError::Upstream { status, body, .. }) => {
                assert_eq!(status, 502);
                assert_eq!(body, raw);
            }
            _ => panic!("unrecognized body without choices must surface as upstream 502"),
        }
    }

    #[test]
    fn chat_completion_classifier_rejects_non_array_choices_before_envelope() {
        let raw = r#"{"choices": {"message": "nope"}, "error": {"message": "bad"}}"#;
        let value: serde_json::Value = serde_json::from_str(raw).unwrap();
        match classify_chat_completion_response(value, raw.to_string(), &reqwest::header::HeaderMap::new()) {
            Err(ProxyError::Upstream { status, body, .. }) => {
                assert_eq!(status, 400);
                assert_eq!(body, raw);
            }
            _ => panic!("non-array choices must not count as a completion"),
        }

        let raw = r#"{"choices": "none"}"#;
        let value: serde_json::Value = serde_json::from_str(raw).unwrap();
        match classify_chat_completion_response(value, raw.to_string(), &reqwest::header::HeaderMap::new()) {
            Err(ProxyError::Upstream { status, body, .. }) => {
                assert_eq!(status, 502);
                assert_eq!(body, raw);
            }
            _ => panic!("non-array choices and no envelope must surface as 502"),
        }
    }

    #[test]
    fn scrub_keeps_an_anthropic_error_envelope_shape_intact() {
        // Anthropic frames are `{"type":"error","error":{type,message}}`.
        // The scrub must replace the wording without adding OpenAI-style
        // top-level fields that a strict client would choke on.
        // Extra top-level keys (request ids) must not push the frame
        // into the OpenAI-style rewrite either.
        let frames = [
            (
                "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"quota exhausted for account foo\"}}\n\n",
                None,
            ),
            (
                "event: error\ndata: {\"type\":\"error\",\"request_id\":\"req_1\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"quota exhausted for account foo\"}}\n\n",
                Some("req_1"),
            ),
        ];
        for (frame, request_id) in frames {
            let block = frame.as_bytes();
            let out = scrub_error_block(block).expect("an error frame must be scrubbed");
            let text = std::str::from_utf8(&out).unwrap();
            assert!(text.contains("event: error"), "got {text}");
            let data = text
                .lines()
                .find_map(|l| l.strip_prefix("data: "))
                .expect("data line");
            let v: serde_json::Value = serde_json::from_str(data).unwrap();
            assert_eq!(v["type"], "error");
            assert_eq!(v["error"]["type"], "overloaded_error");
            assert_eq!(
                v["error"]["message"],
                crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE
            );
            match request_id {
                Some(id) => assert_eq!(v["request_id"], id, "extra keys must survive"),
                None => assert!(v.get("request_id").is_none()),
            }
            assert!(v.get("message").is_none(), "no top-level message: {v}");
            assert!(v.get("code").is_none(), "no top-level code: {v}");
            assert!(
                !text.contains("account foo"),
                "upstream wording leaked: {text}"
            );
        }
    }

    #[tokio::test]
    async fn scrub_rewrites_a_failed_frame_that_has_no_error_object() {
        // Fail closed: a malformed failed frame must still be scrubbed,
        // not forwarded with its upstream wording.
        let failed: &[u8] = b"event: response.failed\ndata: {\"type\":\"response.failed\",\"message\":\"secret upstream text\"}\n\n";
        let out = collect_scrubbed(false, vec![failed]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret upstream text"), "{text}");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
        assert!(text.contains("response.failed"));
    }

    #[tokio::test]
    async fn scrub_rewrites_a_canonical_error_frame_identified_by_its_event_line() {
        // The canonical frame is `event: error` + `data: {"error":{...}}`;
        // the payload has no top-level `type`. It must still be scrubbed
        // — including the nested message/code and the `param` path.
        let frame: &[u8] = b"event: error\ndata: {\"error\":{\"message\":\"secret upstream text\",\"code\":\"quota_exhausted\",\"param\":\"input[3]\"}}\n\n";
        let out = collect_scrubbed(false, vec![frame]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret upstream text"), "{text}");
        assert!(!text.contains("quota_exhausted"), "{text}");
        assert!(!text.contains("input[3]"), "{text}");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
        assert!(text.starts_with("event: error\n"), "{text}");
    }

    #[tokio::test]
    async fn scrub_rewrites_a_failed_frame_that_also_carries_a_top_level_error() {
        // Some gateways attach the error object beside the failed frame;
        // scrubbing only `response.error` would leave the top-level copy
        // of the upstream wording in place.
        let frame: &[u8] = b"event: response.failed\ndata: {\"type\":\"response.failed\",\"error\":{\"message\":\"secret upstream text\"}}\n\n";
        let out = collect_scrubbed(false, vec![frame]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret upstream text"), "{text}");
        assert!(!text.contains("\"error\":{\"message\""), "{text}");
    }

    #[tokio::test]
    async fn scrub_bounds_an_unterminated_buffer() {
        // No blank-line terminator ever arrives: once the buffer passes
        // the cap its bytes are forwarded instead of growing forever.
        let big = vec![b'x'; MAX_SCRUB_PENDING + 1];
        let stream = PassthroughErrorScrub::new(
            futures_util::stream::iter(vec![Ok::<_, reqwest::Error>(Bytes::from(big.clone()))]),
            false,
        );
        let out: Vec<Bytes> = stream.map(|b| b.unwrap()).collect().await;
        assert_eq!(out.concat(), big);
    }

    #[tokio::test]
    async fn a_json_body_on_a_stream_call_is_an_upstream_error() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/envelope"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                r#"{"error":{"message":"no such model"}}"#,
                "application/json",
            ))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/other-json"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(r#"{"object":"response"}"#, "application/json"),
            )
            .mount(&server)
            .await;
        // A spec-valid non-streamed Response: `error` is *present and
        // null*. It is still a contract violation on a streaming call,
        // but it must not be mistaken for an error envelope.
        Mock::given(method("POST"))
            .and(path("/valid-response"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                r#"{"id":"resp_1","object":"response","error":null,"model":"m"}"#,
                "application/json",
            ))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/sse"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("data: {}\n\n", "text/event-stream"),
            )
            .mount(&server)
            .await;

        let client = reqwest::Client::new();
        let send = |path: &'static str| {
            client
                .post(format!("{}{path}", server.uri()))
                .send()
        };

        match reject_json_stream(send("/envelope").await.expect("send")).await {
            Err(ProxyError::Upstream { status, body, .. }) => {
                assert_eq!(status, 400);
                assert!(body.contains("no such model"));
            }
            Ok(_) => panic!("a 200 error envelope must not pass as a stream"),
            Err(other) => panic!("unexpected error: {other}"),
        }

        match reject_json_stream(send("/other-json").await.expect("send")).await {
            Err(ProxyError::Upstream { status, .. }) => assert_eq!(status, 502),
            Ok(_) => panic!("JSON is not an SSE stream"),
            Err(other) => panic!("unexpected error: {other}"),
        }

        match reject_json_stream(send("/valid-response").await.expect("send")).await {
            Err(ProxyError::Upstream { status, .. }) => {
                assert_eq!(
                    status, 502,
                    "a non-streamed Response is a gateway failure, not a 400 error envelope"
                );
            }
            Ok(_) => panic!("JSON is not an SSE stream"),
            Err(other) => panic!("unexpected error: {other}"),
        }

        assert!(
            reject_json_stream(send("/sse").await.expect("send"))
                .await
                .is_ok(),
            "a real SSE body must pass through untouched"
        );
    }

    #[test]
    fn upstream_error_attaches_header_and_body_recovery_hints() {
        use crate::cooldown_hints::RecoverySource;
        use crate::expect_variant;

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "120".parse().unwrap());
        expect_variant!(
            upstream_error(429, "slow down".into(), &headers),
            ProxyError::Upstream {
                status,
                recovery: Some(hint),
                ..
            } => {
                assert_eq!(status, 429);
                assert_eq!(hint.delay, std::time::Duration::from_secs(120));
                assert_eq!(hint.source, RecoverySource::Header);
            }
        );

        let empty = reqwest::header::HeaderMap::new();
        expect_variant!(
            upstream_error(429, r#"{"error":{"resets_in_seconds":45}}"#.into(), &empty),
            ProxyError::Upstream {
                recovery: Some(hint),
                ..
            } => {
                assert_eq!(hint.delay, std::time::Duration::from_secs(45));
                assert_eq!(hint.source, RecoverySource::Body);
            }
        );

        expect_variant!(
            upstream_error(503, "try later".into(), &empty),
            ProxyError::Upstream { recovery: None, .. } => {}
        );

        // A 503 carrying routine rate-limit telemetry must not turn into
        // a long bench, while a standard Retry-After on 503 still counts.
        let mut rate_headers = reqwest::header::HeaderMap::new();
        rate_headers.insert("x-ratelimit-reset", "3600".parse().unwrap());
        expect_variant!(
            upstream_error(503, "overloaded".into(), &rate_headers),
            ProxyError::Upstream { recovery: None, .. } => {}
        );
        expect_variant!(
            upstream_error(503, r#"{"error":{"resets_in_seconds":45}}"#.into(), &empty),
            ProxyError::Upstream { recovery: None, .. } => {}
        );
        let mut retry_headers = reqwest::header::HeaderMap::new();
        retry_headers.insert("retry-after", "30".parse().unwrap());
        expect_variant!(
            upstream_error(503, "overloaded".into(), &retry_headers),
            ProxyError::Upstream {
                recovery: Some(hint),
                ..
            } => {
                assert_eq!(hint.delay, std::time::Duration::from_secs(30));
            }
        );
    }

    #[tokio::test]
    async fn reject_json_stream_attaches_recovery_hint_from_headers() {
        use crate::cooldown_hints::RecoverySource;
        use crate::expect_variant;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/hinted"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("retry-after", "75")
                    .set_body_raw(
                        r#"{"error":{"message":"rate limited"}}"#,
                        "application/json",
                    ),
            )
            .mount(&server)
            .await;

        let resp = reqwest::Client::new()
            .post(format!("{}/hinted", server.uri()))
            .send()
            .await
            .unwrap();
        let err = reject_json_stream(resp)
            .await
            .expect_err("a JSON body on a streaming call is an error");
        expect_variant!(
            err,
            ProxyError::Upstream {
                status,
                recovery: Some(hint),
                ..
            } => {
                assert_eq!(status, 400);
                assert_eq!(hint.delay, std::time::Duration::from_secs(75));
                assert_eq!(hint.source, RecoverySource::Header);
            }
        );
    }

    #[test]
    fn builds_openai_compat_and_anthropic_providers() {
        let compat = build(
            &ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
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
                auto_mode_model: None,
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
                auto_mode_model: None,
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
                auto_mode_model: None,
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

    // ── PassthroughErrorScrub ──────────────────────────────────

    use futures_util::StreamExt;

    fn chunks(items: Vec<&'static [u8]>) -> impl Stream<Item = reqwest::Result<Bytes>> + Unpin {
        futures_util::stream::iter(
            items
                .into_iter()
                .map(|b| Ok::<_, reqwest::Error>(Bytes::from_static(b)))
                .collect::<Vec<_>>(),
        )
    }

    async fn collect_scrubbed(
        expose: bool,
        items: Vec<&'static [u8]>,
    ) -> Vec<u8> {
        let stream = PassthroughErrorScrub::new(chunks(items), expose);
        let out: Vec<Bytes> = stream.map(|b| b.unwrap()).collect().await;
        out.concat()
    }

    #[tokio::test]
    async fn scrub_forwards_bytes_untouched_when_upstream_details_are_exposed() {
        // Default deployment: no framing, no rewriting — the exact chunks
        // come out, in order, even when the bytes contain error text.
        let a: &[u8] = b"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"secret upstream text\"}}}\n\n";
        let b: &[u8] = b"event: response.completed\ndata: {\"type\":\"response.completed\"}\n\n";
        let stream = PassthroughErrorScrub::new(chunks(vec![a, b]), true);
        let out: Vec<Bytes> = stream.map(|c| c.unwrap()).collect().await;
        assert_eq!(out.len(), 2, "expose=true must forward chunk-for-chunk");
        assert_eq!(&out[0][..], a);
        assert_eq!(&out[1][..], b);
    }

    #[tokio::test]
    async fn scrub_rewrites_only_the_failed_frame_when_details_are_hidden() {
        let failed: &[u8] = b"event: response.failed\ndata: {\"type\":\"response.failed\",\"sequence_number\":2,\"response\":{\"error\":{\"code\":\"upstream_code\",\"message\":\"secret upstream text\"}}}\n\n";
        let completed: &[u8] = b"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":3}\n\n";
        let out = collect_scrubbed(false, vec![failed, completed]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(
            !text.contains("secret upstream text"),
            "upstream text must not reach the client: {text}"
        );
        assert!(!text.contains("upstream_code"), "upstream code must be dropped");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
        // The event name and sequence number survive.
        assert!(text.contains("event: response.failed"));
        assert!(text.contains("\"sequence_number\":2"));
        // The clean frame is byte-identical.
        assert!(
            text.ends_with(std::str::from_utf8(completed).unwrap()),
            "clean frames must pass through unchanged: {text}"
        );
    }

    #[tokio::test]
    async fn scrub_rewrites_a_bare_error_frame_when_details_are_hidden() {
        let err: &[u8] = b"event: error\ndata: {\"type\":\"error\",\"code\":\"boom\",\"message\":\"secret upstream text\",\"param\":null}\n\n";
        let out = collect_scrubbed(false, vec![err]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret upstream text"));
        assert!(!text.contains("boom"));
        // `param` points at the upstream's own request shape and is
        // dropped rather than nulled (both top-level and nested).
        assert!(!text.contains("\"param\""), "the param path is dropped");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
    }

    #[tokio::test]
    async fn scrub_rewrites_a_string_valued_error() {
        // Some Chat-compatible gateways send `error` as a bare string
        // rather than an object. The upstream wording must still be
        // replaced.
        let frame: &[u8] = b"data: {\"error\":\"secret upstream text\"}\n\n";
        let out = collect_scrubbed(false, vec![frame]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret upstream text"), "{text}");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
    }

    #[tokio::test]
    async fn scrub_rewrites_an_event_error_frame_without_a_nested_error_object() {
        // `event: error` + a flat `{message,code}` payload: the event
        // line is the only identity signal, so the fast-path gate must
        // recognise it.
        let frame: &[u8] = b"event: error\ndata: {\"message\":\"secret upstream text\",\"code\":401}\n\n";
        let out = collect_scrubbed(false, vec![frame]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret upstream text"), "{text}");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
    }

    #[tokio::test]
    async fn scrub_rewrites_a_vllm_style_error_object() {
        // `{"object":"error","message":…}` carries no `error` key at all.
        let frame: &[u8] = b"data: {\"object\":\"error\",\"message\":\"secret upstream text\",\"code\":401,\"param\":\"x\"}\n\n";
        let out = collect_scrubbed(false, vec![frame]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret upstream text"), "{text}");
        assert!(!text.contains("\"param\""), "{text}");
        assert!(text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE));
    }

    #[tokio::test]
    async fn scrub_buffers_a_frame_split_across_chunks() {
        let a: &[u8] = b"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"sec";
        let b: &[u8] = b"ret text\"}}}\n\n";
        let out = collect_scrubbed(false, vec![a, b]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret text"));
        assert!(text.contains("response.failed"));
    }

    #[tokio::test]
    async fn scrub_forwards_an_unterminated_tail_verbatim() {
        // A truncated stream must not lose its final bytes.
        let complete: &[u8] = b"event: response.created\ndata: {\"type\":\"response.created\"}\n\n";
        let tail: &[u8] = b"event: response.output_text.delta\ndata: {\"type\":\"resp";
        let out = collect_scrubbed(false, vec![complete, tail]).await;
        let expected = [complete, tail].concat();
        assert_eq!(out, expected);
    }

    #[tokio::test]
    async fn scrub_handles_crlf_framing() {
        let failed: &[u8] = b"event: response.failed\r\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"secret\"}}}\r\n\r\n";
        let out = collect_scrubbed(false, vec![failed]).await;
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("secret"));
        assert!(text.ends_with("\r\n\r\n"), "terminator style is preserved");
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

    // ── chat_passthrough_body ─────────────────────────────────────────

    #[test]
    fn chat_passthrough_body_rewrites_model_and_pins_stream() {
        let raw = serde_json::json!({
            "model": "client-name",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
        });
        let merged = HashMap::from([("client-name".to_string(), "upstream-name".to_string())]);

        let body = chat_passthrough_body(&raw, &merged, true);
        assert_eq!(body["model"], "upstream-name");
        assert_eq!(body["stream"], true);

        let body = chat_passthrough_body(&raw, &merged, false);
        assert_eq!(body["stream"], false);
        // Non-streaming never gets a `stream_options` block.
        assert!(body.get("stream_options").is_none());
    }

    #[test]
    fn chat_passthrough_body_preserves_unmodelled_fields() {
        let raw = serde_json::json!({
            "model": "m",
            "messages": [],
            "vendor_extension": {"keep": [1, 2, 3]},
            "n": 3,
        });
        let body = chat_passthrough_body(&raw, &HashMap::new(), false);
        assert_eq!(body["vendor_extension"]["keep"], serde_json::json!([1, 2, 3]));
        assert_eq!(body["n"], 3);
    }

    #[test]
    fn chat_passthrough_body_injects_include_usage_when_absent() {
        let raw = serde_json::json!({"model": "m", "messages": []});
        let body = chat_passthrough_body(&raw, &HashMap::new(), true);
        assert_eq!(body["stream_options"], serde_json::json!({"include_usage": true}));
    }

    #[test]
    fn chat_passthrough_body_adds_include_usage_preserving_other_options() {
        let raw = serde_json::json!({
            "model": "m",
            "messages": [],
            "stream_options": {"include_obfuscation": false},
        });
        let body = chat_passthrough_body(&raw, &HashMap::new(), true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["stream_options"]["include_obfuscation"], false);
    }

    #[test]
    fn chat_passthrough_body_respects_an_explicit_false() {
        let raw = serde_json::json!({
            "model": "m",
            "messages": [],
            "stream_options": {"include_usage": false},
        });
        let body = chat_passthrough_body(&raw, &HashMap::new(), true);
        assert_eq!(body["stream_options"]["include_usage"], false);
    }

    #[test]
    fn chat_passthrough_body_treats_a_null_include_usage_as_absent() {
        let raw = serde_json::json!({
            "model": "m",
            "messages": [],
            "stream_options": {"include_usage": null},
        });
        let body = chat_passthrough_body(&raw, &HashMap::new(), true);
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn chat_passthrough_body_leaves_a_malformed_stream_options_untouched() {
        // Overwriting the malformed value would hide a client error the
        // upstream should report.
        let raw = serde_json::json!({
            "model": "m",
            "messages": [],
            "stream_options": "not-an-object",
        });
        let body = chat_passthrough_body(&raw, &HashMap::new(), true);
        assert_eq!(body["stream_options"], "not-an-object");
    }

    #[test]
    fn chat_passthrough_body_replaces_null_stream_options() {
        let raw = serde_json::json!({
            "model": "m",
            "messages": [],
            "stream_options": null,
        });
        let body = chat_passthrough_body(&raw, &HashMap::new(), true);
        assert_eq!(body["stream_options"], serde_json::json!({"include_usage": true}));
    }

    #[test]
    fn summarizes_the_cloudflare_provider_error() {
        let raw = r#"{"errors":[{"message":"AiError: AiError: {\"error\":{\"message\":\"cannot pickle 'pydantic_core._pydantic_core.ValidatorIterator' object\",\"type\":\"BadRequestError\",\"param\":null,\"code\":400}} (e0662d2c-01ee-40b6-be34-931d67a5cee1)","code":8007}],"success":false,"result":{},"messages":[]}"#;
        let body = serde_json::json!({
            "error": {
                "error_type": "invalid_request",
                "message": "Provider returned error",
                "type": "invalid_request_error"
            },
            "metadata": {"is_byok": false, "provider_name": "Cloudflare", "raw": raw},
            "request_id": "gen-1796815136-mG4SccsXwAJESnL5vj8W",
            "type": "error"
        })
        .to_string();

        assert!(is_openrouter_provider_error_body(&body));
        assert_eq!(openrouter_provider_name(&body).as_deref(), Some("Cloudflare"));

        let summary = summarize_openrouter_error(&body).expect("summary");
        assert_eq!(summary.provider_name.as_deref(), Some("Cloudflare"));
        assert_eq!(
            summary.request_id.as_deref(),
            Some("gen-1796815136-mG4SccsXwAJESnL5vj8W")
        );
        assert_eq!(summary.error_type.as_deref(), Some("invalid_request_error"));
        assert_eq!(
            summary.raw_error.as_deref(),
            Some("cannot pickle 'pydantic_core._pydantic_core.ValidatorIterator' object")
        );
        assert_eq!(summary.raw_code, Some(400));
    }

    #[test]
    fn provider_error_body_requires_the_exact_message_and_gen_id() {
        let request_id = "gen-1796815136-mG4SccsXwAJESnL5vj8W";
        let envelope = |message: &str, request_id: &str| {
            serde_json::json!({
                "error": {"message": message},
                "request_id": request_id
            })
            .to_string()
        };
        assert!(is_openrouter_provider_error_body(&envelope(
            "Provider returned error",
            request_id
        )));
        assert!(!is_openrouter_provider_error_body(&envelope(
            "Provider returned error",
            "req-123"
        )));
        assert!(!is_openrouter_provider_error_body(&envelope(
            "Invalid Anthropic Messages API request",
            request_id
        )));
        assert!(!is_openrouter_provider_error_body(&envelope(
            "something else Provider returned error",
            request_id
        )));
        assert!(!is_openrouter_provider_error_body("not json"));
    }

    #[test]
    fn provider_names_match_across_case_space_and_base_slug() {
        // Case-insensitive: OpenRouter's display name vs the config slug.
        assert!(provider_name_matches("Cloudflare", "cloudflare"));
        assert!(provider_name_matches("cloudflare", "CLOUDFLARE"));
        // Display name with spaces vs the dashed slug.
        assert!(provider_name_matches("amazon-bedrock", "Amazon Bedrock"));
        assert!(provider_name_matches("fireworks-spot", "Fireworks Spot"));
        assert!(provider_name_matches("fireworks_ai", "Fireworks AI"));
        // Base slug vs tier variant, in both directions.
        assert!(provider_name_matches("deepinfra", "deepinfra/fp8/priority"));
        assert!(provider_name_matches("deepinfra/fp8/priority", "DeepInfra"));
        // A different provider.
        assert!(!provider_name_matches("DeepInfra", "Cloudflare"));
        // A prefix is a *different* provider: dropping it would remove a
        // candidate that was never tried.
        assert!(!provider_name_matches("openai", "openai-compatible"));
        // Empty values never match.
        assert!(!provider_name_matches("", "Cloudflare"));
        assert!(!provider_name_matches("Cloudflare", ""));
        assert!(!provider_name_matches("   ", "Cloudflare"));
    }

    #[test]
    fn summarizes_a_plain_raw_error_object() {
        let body = serde_json::json!({
            "error": {"message": "Provider returned error"},
            "metadata": {
                "provider_name": "DeepInfra",
                "raw": {"error": {"message": "context exhausted", "code": 429}}
            },
            "request_id": "gen-1"
        })
        .to_string();
        let summary = summarize_openrouter_error(&body).expect("summary");
        assert_eq!(summary.provider_name.as_deref(), Some("DeepInfra"));
        assert_eq!(summary.raw_error.as_deref(), Some("context exhausted"));
        assert_eq!(summary.raw_code, Some(429));
    }
}
