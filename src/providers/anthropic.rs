//! Generic native-Anthropic-Messages provider.
//!
//! Sends the Anthropic request body verbatim to `{api_base}/messages`
//! with the `anthropic-version: 2023-06-01` header and streams the
//! response unchanged (or returns the JSON response verbatim for the
//! non-streaming path). No request/response translation occurs.
//!
//! Used for OpenRouter's native `/v1/messages` endpoint and any other
//! gateway that exposes the Anthropic Messages API without conversion.
//! For OpenAI Chat Completions-style upstreams use the `openai_compat`
//! provider type instead.

use std::collections::HashMap;

use async_trait::async_trait;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{json, Value};

use crate::anthropic::{ContentBlock, MessageContent, MessagesRequest, MessagesResponse};
use crate::chat::ChatInbound;
use crate::config::{ProviderRouting, ThinkingWhenAbsent};
use crate::conversion::{
    anthropic_to_chat_response, chat_response_to_value, chat_to_anthropic_request,
    chat_to_responses_response, responses_to_anthropic_request,
};
use crate::error::{ProxyError, Result};
use crate::identity::OutboundIdentity;
use crate::providers::sse::AnthropicSseDriver;
use crate::providers::translation::AnthropicToClientPipeline;
use crate::providers::{ChatOutput, PassthroughSse, Provider, ProviderOutput, ResponsesOutput};
use crate::responses::ResponsesRequest;

/// Value of the `x-app` header the real Claude Code client sends to
/// Anthropic-format gateways (verified by pointing a mock server at the
/// CLI: `x-app: cli` on every `/v1/messages` request). `anthropic-version`
/// is sent alongside. Note the real client does NOT send an
/// `anthropic-client-platform` header — an earlier incorrect assumption
/// (the `cP()` mapping exists in the binary but never reaches the wire);
/// providers classify by the `claude-cli/...` User-Agent alone.
const X_APP: &str = "cli";

pub struct AnthropicProvider {
    name: String,
    api_key: SecretString,
    api_base: String,
    model_rewrite: HashMap<String, String>,
    /// OpenRouter provider routing (`provider_routing:` in the config):
    /// the `provider` request object — allow/deny lists, ranking and the
    /// hard filters. Injected verbatim when `is_openrouter == true`;
    /// ignored (startup warning already logged) on other backends.
    routing: Option<ProviderRouting>,
    /// The cached result of the `api_base` host check: `true` if and only if the host is
    /// `openrouter.ai` (case-insensitive; subdomains such as `www.openrouter.ai` are allowed).
    /// Computed once in `new()` so that it is not re-parsed on every request.
    is_openrouter: bool,
    /// What to inject when the outbound request omits `thinking` (and,
    /// in `EffortLow` mode, `output_config` too). Default is `Disabled`
    /// (the feature is on by default); an explicit `omit` keeps the
    /// outbound wire byte-identical to the pre-feature behavior;
    /// `effort_low` sends no `thinking` and injects
    /// `output_config:{effort:"low"}` for upstreams that force thinking
    /// on at their default effort but honor the effort knob (MiniMax
    /// M3.1-Flash). See the same-named field in config.
    thinking_when_absent: ThinkingWhenAbsent,
    /// This provider's outbound identity (User-Agent override, referer,
    /// custom headers). Set by `providers::build` from the provider's
    /// config block; the default is the empty identity, i.e. the global
    /// User-Agent applies and nothing else is sent.
    identity: OutboundIdentity,
    http: reqwest::Client,
    /// `server.expose_upstream_details`. The Messages route's HTTP
    /// errors are genericised by the server, but an `event: error`
    /// frame inside a 200 SSE body is `Ok(bytes)` and never reaches
    /// that code — so the passthrough stream must be scrubbed here.
    expose_upstream_details: bool,
}

#[cfg(test)]
struct AnthropicProviderTestInit {
    name: String,
    api_key: SecretString,
    api_base: String,
    model_rewrite: HashMap<String, String>,
    routing: Option<ProviderRouting>,
    force_openrouter: bool,
    thinking_when_absent: ThinkingWhenAbsent,
    http: reqwest::Client,
}

struct RollbackAttempt<'a> {
    client_model: &'a str,
    attempt: u32,
    max_attempts: u32,
    status_code: u16,
    rejection_text: &'a str,
}

/// Which field `apply_thinking_when_absent` wrote into the outbound
/// body, if any. The 400 rollback is armed on this value so it removes
/// exactly the field the proxy injected — and nothing else. In
/// particular, `EffortLow` never sends `thinking`, so its rollback must
/// remove `output_config` only (and vice versa).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InjectedParam {
    None,
    ThinkingDisabled,
    EffortLow,
}

/// What to do after a provider-side 400 on an OpenRouter-backed request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenRouterOnlyRetry {
    /// The failed provider was removed from `only`; retry the same body.
    Retry,
    /// `only` is now empty (or the last candidate was removed); surface
    /// `ProxyError::OpenRouterProvidersExhausted` to the router.
    Exhausted,
    /// No safe removal (no config `only`, no provider name, or the name
    /// did not match any entry); surface the original 400.
    NoRetry,
}

impl AnthropicProvider {
    pub fn new(
        name: String,
        api_key: SecretString,
        api_base: String,
        model_rewrite: HashMap<String, String>,
        routing: Option<ProviderRouting>,
        thinking_when_absent: ThinkingWhenAbsent,
        http: reqwest::Client,
    ) -> Result<Self> {
        let api_base = api_base.trim_end_matches('/').to_string();
        // Detect whether api_base points at OpenRouter. The detection
        // itself lives in `providers::is_openrouter_api_base` so the
        // Anthropic and OpenAI-compat providers share one canonical
        // implementation; the per-provider struct field just caches
        // the result to avoid re-parsing on every request.
        let is_openrouter = crate::providers::is_openrouter_api_base(&api_base);

        // Warn once at startup instead of on every request. Misconfigured for a strict
        // backend such as DeepSeek or Minimax, the request body stays clean (no `provider` field is injected).
        if !is_openrouter && routing.is_some() {
            tracing::warn!(
                provider = %name,
                api_base = %api_base,
                "provider_routing configured but api_base is not openrouter.ai; \
                 the block will be ignored (strict Anthropic-compat backends like \
                 DeepSeek may reject unknown top-level fields)"
            );
        }
        // One INFO line naming the effective policy (key names and
        // counts only — never the API key, never a config dump).
        if is_openrouter {
            if let Some(routing) = &routing {
                tracing::info!(
                    provider = %name,
                    openrouter_routing = %crate::providers::routing_summary(routing),
                    "OpenRouter provider routing enabled"
                );
            }
        }

        // Attribution for the wire change lives at debug level: the feature
        // is on by default, so an info line per provider is startup noise.
        match thinking_when_absent {
            ThinkingWhenAbsent::Omit => {}
            ThinkingWhenAbsent::Disabled => tracing::debug!(
                provider = %name,
                "thinking_when_absent=disabled (inject when client sends none)"
            ),
            ThinkingWhenAbsent::EffortLow => tracing::debug!(
                provider = %name,
                "thinking_when_absent=effort_low (inject output_config:{{effort:low}} \
                 when client sends neither thinking nor output_config)"
            ),
        }

        Ok(Self {
            name,
            api_key,
            api_base,
            model_rewrite,
            routing,
            is_openrouter,
            thinking_when_absent,
            identity: OutboundIdentity::default(),
            http,
            expose_upstream_details: true,
        })
    }

    /// Sets `server.expose_upstream_details` (`providers::build`).
    pub fn set_expose_upstream_details(&mut self, expose: bool) {
        self.expose_upstream_details = expose;
    }

    /// Test-only constructor that bypasses the `is_openrouter` host
    /// detection so wire-level tests can assert both the ON and OFF
    /// paths of the gate without depending on `openrouter.ai` DNS or
    /// constructing a real HTTP server at that hostname. The override
    /// mirrors the production semantics: when `force_openrouter` is
    /// `true`, the gate permits injection regardless of `api_base`;
    /// when `false`, the gate suppresses injection.
    #[cfg(test)]
    fn new_for_test(init: AnthropicProviderTestInit) -> Result<Self> {
        let AnthropicProviderTestInit {
            name,
            api_key,
            api_base,
            model_rewrite,
            routing,
            force_openrouter,
            thinking_when_absent,
            http,
        } = init;
        let api_base = api_base.trim_end_matches('/').to_string();
        Ok(Self {
            name,
            api_key,
            api_base,
            model_rewrite,
            routing,
            is_openrouter: force_openrouter,
            thinking_when_absent,
            identity: OutboundIdentity::default(),
            http,
            expose_upstream_details: true,
        })
    }

    /// Sets this provider's outbound identity (see `providers::build`).
    pub fn set_outbound_identity(&mut self, identity: OutboundIdentity) {
        self.identity = identity;
    }

    /// Apply the configured `thinking_when_absent` mode to the outbound
    /// body and report what was injected.
    ///
    /// - `Omit`: nothing, ever.
    /// - `Disabled`: inject `{"thinking": {"type": "disabled"}}` when the
    ///   request carries no `thinking` field (or an explicit `null`).
    /// - `EffortLow`: leave `thinking` alone (never send it) and inject
    ///   `{"output_config": {"effort": "low"}}` only when BOTH
    ///   `thinking` and `output_config` are absent (or null) — the shape
    ///   of Claude Code's classifier requests. A client that sent either
    ///   field is passed through untouched.
    ///
    /// The trigger is strictly *absence*, never `kind != "enabled"`:
    /// Claude Code's main request sends `thinking: {"type": "adaptive"}`
    /// (plus `output_config: {"effort": "high"}`), and rewriting that to
    /// `disabled` — or overwriting the effort — would change the primary
    /// model's behavior, not normalize a default. Explicit `enabled` /
    /// `adaptive` / `disabled` all pass through untouched.
    ///
    /// Returns what was injected, so callers can arm the matching 400
    /// fallback only for requests this method altered.
    fn apply_thinking_when_absent(&self, body: &mut Value) -> InjectedParam {
        match self.thinking_when_absent {
            ThinkingWhenAbsent::Omit => InjectedParam::None,
            ThinkingWhenAbsent::Disabled => {
                if !body.get("thinking").map_or(true, Value::is_null) {
                    return InjectedParam::None;
                }
                body["thinking"] = json!({ "type": "disabled" });
                tracing::debug!(
                    provider = %self.name,
                    "injected thinking:{{type:disabled}} (request had none)"
                );
                InjectedParam::ThinkingDisabled
            }
            ThinkingWhenAbsent::EffortLow => {
                // Both fields must be absent: a client that sends either
                // one has made an explicit choice this mode must not
                // override.
                if !body.get("thinking").map_or(true, Value::is_null) {
                    return InjectedParam::None;
                }
                if !body.get("output_config").map_or(true, Value::is_null) {
                    return InjectedParam::None;
                }
                body["output_config"] = json!({ "effort": "low" });
                tracing::debug!(
                    provider = %self.name,
                    "injected output_config:{{effort:low}} (request had neither \
                     thinking nor output_config)"
                );
                InjectedParam::EffortLow
            }
        }
    }

    /// Roll back a field this proxy injected after a 400 rejection and
    /// return whether the caller should retry. The guard and the
    /// field-specific matcher are intentionally narrow: a client-sent
    /// field is never removed, and each arm removes only the field it
    /// added.
    fn try_rollback_injected_param(
        &self,
        injected: InjectedParam,
        body: &mut Value,
        attempt: RollbackAttempt<'_>,
    ) -> bool {
        let RollbackAttempt {
            client_model,
            attempt,
            max_attempts,
            status_code,
            rejection_text,
        } = attempt;
        if attempt >= max_attempts || status_code != 400 {
            return false;
        }
        match injected {
            InjectedParam::ThinkingDisabled if has_thinking_param_error(rejection_text) => {
                tracing::debug!(
                    provider = %self.name,
                    client_model = %client_model,
                    attempt = attempt,
                    "upstream rejected injected thinking:{{type:disabled}}; \
                     dropping it and retrying once. NOTE: the retry runs at \
                     the upstream's DEFAULT reasoning setting, so this \
                     request gets no latency benefit."
                );
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("thinking");
                }
                true
            }
            InjectedParam::EffortLow if has_effort_param_error(rejection_text) => {
                // WARN, unlike the `disabled` rollback above: every
                // observed MiniMax build accepts `effort:low`, so this
                // arm firing means the upstream schema drifted — a
                // signal an operator needs to see.
                tracing::warn!(
                    provider = %self.name,
                    client_model = %client_model,
                    attempt = attempt,
                    "upstream rejected injected output_config:{{effort:low}}; \
                     dropping it and retrying once. NOTE: the retry runs \
                     at the upstream's DEFAULT effort setting, so this \
                     request gets no latency benefit."
                );
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("output_config");
                }
                true
            }
            _ => false,
        }
    }

    fn messages_url(&self) -> String {
        // api_base defaults to e.g. https://openrouter.ai/api/v1.
        // Strip the trailing /v1 and POST to /v1/messages.
        let stripped = self.api_base.trim_end_matches("/v1");
        format!("{}/v1/messages", stripped)
    }

    fn models_url(&self) -> String {
        let stripped = self.api_base.trim_end_matches("/v1");
        format!("{}/v1/models", stripped)
    }

    /// Inject the OpenRouter `provider` routing object into the Anthropic
    /// request body, when a `provider_routing` block is configured and
    /// `api_base` points at OpenRouter.
    ///
    /// The block is serialized verbatim by
    /// [`crate::providers::openrouter_provider_object`] — no merging, no
    /// intersection, no local transformation. A client-supplied
    /// `provider` object (legal on OpenRouter's `/messages`) is
    /// **replaced** by the config one: the config is the operator's
    /// policy and wins.
    ///
    /// The injection must happen before the retry loop, because
    /// `strip_thinking_blocks()` never touches the top-level `provider`
    /// key, so retry bodies keep carrying it (the correct semantic — the
    /// routing policy applies to every attempt).
    fn inject_provider_routing(&self, body: &mut Value) {
        if !self.is_openrouter {
            return;
        }
        let Some(provider) = crate::providers::openrouter_provider_object(self.routing.as_ref())
        else {
            return;
        };
        if let Some(obj) = body.as_object_mut() {
            obj.insert("provider".to_string(), provider);
        }
    }

    /// On an OpenRouter provider-side 400, remove the failed provider
    /// from the serialized `provider.only` list and decide whether to
    /// retry.
    ///
    /// Only the provider lists are touched — every other routing field
    /// (`sort`, `zdr`, `allow_fallbacks`, `preferred_min_throughput`,
    /// `max_price`, `data_collection`, ...) stays byte-identical. The
    /// loop is bounded by the `only` list itself: each successful removal
    /// lets the caller retry once; an empty list means exhaustion.
    ///
    /// The failed provider is matched against the configured slugs with
    /// `providers::provider_name_matches` (case-, space- and
    /// base-slug-aware), because OpenRouter reports a display name
    /// ("Amazon Bedrock") where the config carries a slug
    /// ("amazon-bedrock"). The sibling `order` list gets the same
    /// treatment: it is the explicit candidate order, and leaving the
    /// failed provider in it would send the retry straight back to the
    /// endpoint that just failed.
    fn retry_openrouter_only(&self, body: &mut Value, error_body: &str) -> OpenRouterOnlyRetry {
        if !self.is_openrouter {
            return OpenRouterOnlyRetry::NoRetry;
        }
        let Some(routing) = self.routing.as_ref() else {
            return OpenRouterOnlyRetry::NoRetry;
        };
        let has_only = routing
            .only
            .as_ref()
            .map(|only| !only.is_empty())
            .unwrap_or(false);
        if !has_only {
            return OpenRouterOnlyRetry::NoRetry;
        }
        let Some(provider_name) = crate::providers::openrouter_provider_name(error_body) else {
            return OpenRouterOnlyRetry::NoRetry;
        };
        let Some(provider) = body.get_mut("provider").and_then(|p| p.as_object_mut()) else {
            return OpenRouterOnlyRetry::NoRetry;
        };
        let removed = {
            let Some(only) = provider.get_mut("only").and_then(|v| v.as_array_mut()) else {
                return OpenRouterOnlyRetry::NoRetry;
            };
            let before = only.len();
            only.retain(|entry| {
                entry
                    .as_str()
                    .map(|s| !crate::providers::provider_name_matches(s, &provider_name))
                    .unwrap_or(true)
            });
            before - only.len()
        };
        if removed == 0 {
            return OpenRouterOnlyRetry::NoRetry;
        }
        if let Some(order) = provider.get_mut("order").and_then(|v| v.as_array_mut()) {
            order.retain(|entry| {
                entry
                    .as_str()
                    .map(|s| !crate::providers::provider_name_matches(s, &provider_name))
                    .unwrap_or(true)
            });
        }
        let empty = provider
            .get("only")
            .and_then(|v| v.as_array())
            .map(|only| only.is_empty())
            .unwrap_or(false);
        if empty {
            OpenRouterOnlyRetry::Exhausted
        } else {
            OpenRouterOnlyRetry::Retry
        }
    }

    /// One structured WARN per provider-side error: names the OpenRouter
    /// provider, the generation id, and the innermost provider message
    /// (Cloudflare's pydantic pickle error in the 2026-12-09 incident).
    fn log_openrouter_error(&self, status: u16, body: &str) {
        let Some(summary) = crate::providers::summarize_openrouter_error(body) else {
            return;
        };
        let upstream_error = summary
            .raw_error
            .as_deref()
            .or(summary.error_message.as_deref())
            .unwrap_or("");
        tracing::warn!(
            provider = %self.name,
            status,
            upstream_provider = summary.provider_name.as_deref().unwrap_or(""),
            request_id = summary.request_id.as_deref().unwrap_or(""),
            upstream_error_type = summary.error_type.as_deref().unwrap_or(""),
            upstream_error_code = summary.raw_code.unwrap_or(0),
            upstream_error = upstream_error,
            "OpenRouter provider-side error"
        );
    }

    /// Build a friendly Anthropic-shaped error body when an upstream rejects
    /// the request because it doesn't support thinking/reasoning mode. The
    /// proxy does NOT silently strip thinking and retry — the user has
    /// explicitly requested thinking, and any fallback in the chain must
    /// also support it. Surface the mismatch as an actionable error so the
    /// operator knows to reconfigure the fallback chain rather than seeing
    /// silently degraded responses.
    ///
    /// `client_model` is the model name the proxy received from the client
    /// (the incoming request's `model` field); `upstream_model` is the
    /// model name that was actually sent upstream after the provider's
    /// `model_rewrite` map was applied. Reporting the upstream model lets
    /// the operator see exactly which catalog entry the upstream rejected,
    /// which is what they need to look up in their upstream dashboard.
    fn thinking_not_supported_error(
        &self,
        client_model: &str,
        upstream_model: &str,
        upstream_body: &str,
    ) -> ProxyError {
        // Truncate upstream body for the human-readable message so the
        // envelope stays compact; the full body is preserved in
        // `upstream_body` for debugging.
        let snippet: String = upstream_body.chars().take(200).collect();
        let friendly = json!({
            "type": "error",
            "error": {
                "type": "thinking_not_supported",
                "message": format!(
                    "Provider '{}' does not support thinking/reasoning mode for model '{}'. \
                     The primary model in this fallback chain uses thinking; \
                     all fallbacks must support it too. \
                     Reconfigure the fallback chain in config.yaml: either \
                     remove this provider from chains whose primary uses \
                     thinking, or replace it with a thinking-capable provider \
                     (or a model variant that supports thinking on this upstream). \
                     Upstream response: {}",
                    self.name, upstream_model, snippet
                ),
                "provider": self.name,
                "client_model": client_model,
                "upstream_model": upstream_model,
                "upstream_body": upstream_body,
            }
        });
        ProxyError::ThinkingNotSupported {
            body: friendly.to_string(),
        }
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn configured_model_rewrite(&self) -> &HashMap<String, String> {
        &self.model_rewrite
    }

    async fn list_models(&self) -> Option<Vec<serde_json::Value>> {
        let url = self.models_url();
        let req = self
            .http
            .get(&url)
            .header("x-api-key", self.api_key.expose_secret())
            .header("anthropic-version", "2023-06-01")
            .header("x-app", X_APP)
            .header("accept", "application/json");
        let resp = self.identity.apply(req).send().await.ok()?;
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
                    let created = entry.get("created").and_then(|v| v.as_i64()).unwrap_or(0);
                    // Upstream ownership is passed through verbatim; the
                    // handler fills in `owned_by` with the configured
                    // provider name (see list_models_handler).
                    let mut out = serde_json::json!({
                        "id": id,
                        "object": "model",
                        "created": created,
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
        let mut body = build_body(req, &merged, false)?;
        // Inject `provider: {ignore: [...]}` for OpenRouter upstreams.
        // Must happen BEFORE the retry loop so the field survives any
        // strip-think-and-retry passes — those only operate on the
        // `messages` array and the top-level `thinking` key.
        self.inject_provider_routing(&mut body);
        // Same constraint: arm the 400 fallback before the loop. Tracks
        // whether — and what — *this* provider injected, so the rollback
        // below never strips a field the client actually sent.
        let injected = self.apply_thinking_when_absent(&mut body);
        let url = self.messages_url();
        let api_key = self.api_key.clone();

        let mut attempt: u32 = 0;
        let max_attempts: u32 = 2;
        // The provider-removal retry has its own budget (it is bounded by
        // the `only` list). It must not spend the one retry the
        // thinking-strip / injection-rollback paths below are allowed, so
        // a response that continues a removal retry does not advance the
        // ordinary counter.
        let mut removal_continuation = false;
        loop {
            let rb = self
                .http
                .post(&url)
                .bearer_auth(api_key.expose_secret())
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .header("x-app", X_APP)
                .json(&body);
            let resp = self
                .identity
                .apply_with_session(rb, req.client_session.as_deref())
                .send()
                .await?;
            let status = resp.status();
            let headers = resp.headers().clone();
            let text = resp.text().await?;
            if !removal_continuation {
                attempt += 1;
            }
            removal_continuation = false;

            // OpenRouter's provider-side error: the provider it routed to
            // rejected the request. Drop that provider from the outbound
            // `only` list and retry with the remaining candidates. Only
            // an OpenRouter endpoint produces this envelope, so the check
            // is scoped to one — another backend that happens to answer
            // with the same words keeps the normal 400 handling.
            if self.is_openrouter
                && (status.is_success() || status.as_u16() == 400)
                && crate::providers::is_openrouter_provider_error_body(&text)
            {
                // The log names the status the upstream actually
                // answered: a provider-side error can arrive as a 400 or
                // as a 200 carrying the error envelope.
                let log_status = status.as_u16();
                self.log_openrouter_error(log_status, &text);
                match self.retry_openrouter_only(&mut body, &text) {
                    OpenRouterOnlyRetry::Retry => {
                        removal_continuation = true;
                        continue;
                    }
                    OpenRouterOnlyRetry::Exhausted => {
                        let recovery =
                            crate::providers::recovery_from_response(&headers, &text);
                        return Err(ProxyError::OpenRouterProvidersExhausted {
                            status: 400,
                            body: text,
                            recovery,
                        });
                    }
                    // No safe removal: surface the provider error; the
                    // router's provider-error rule advances the chain
                    // without a cooldown.
                    OpenRouterOnlyRetry::NoRetry => {
                        return Err(ProxyError::OpenRouterProviderError {
                            status: 400,
                            body: text,
                        });
                    }
                }
            }
            if status.is_success() {
                let val: Value = serde_json::from_str(&text)?;
                // A 200 carrying an error envelope is an upstream
                // failure, not a message. Without this check the
                // envelope travels to the client as if it were a
                // `MessagesResponse` (and the typed parse downstream
                // turns it into a 500). Same rule as the
                // `openai_compat` twin.
                if crate::openai::looks_like_error_envelope(&val) {
                    return Err(crate::providers::upstream_error(400, text, &headers));
                }
                return Ok(ProviderOutput::Json(val));
            }

            // Decide whether to strip thinking blocks and retry.
            let status_code = status.as_u16();
            let is_thinking_400 = status_code == 400 && has_thinking_error(&text);

            if is_thinking_400 && attempt < max_attempts && should_strip_and_retry(req, &text) {
                tracing::warn!(
                    provider = %self.name,
                    client_model = %req.model,
                    attempt = attempt,
                    "stripping thinking blocks from request and retrying once (upstream rejected cross-model thinking signature)"
                );
                // Mutate the OUTGOING body in place:
                //   - drop content blocks of type {thinking, redacted_thinking}
                //     from every assistant/user message;
                //   - skip entire messages whose content array becomes empty;
                //   - remove the top-level thinking param.
                strip_thinking_blocks(&mut body);
                continue;
            }

            // 400 fallback for OUR OWN injection. Guarded on "we
            // injected it" so a client-sent field is never silently
            // dropped.
            if self.try_rollback_injected_param(
                injected,
                &mut body,
                RollbackAttempt {
                    client_model: &req.model,
                    attempt,
                    max_attempts,
                    status_code,
                    rejection_text: &text,
                },
            ) {
                continue;
            }

            tracing::warn!(
                status = status_code,
                provider = %self.name,
                client_model = %req.model,
                attempt = attempt,
                "thinking-strip retry exhausted, surfacing raw upstream error"
            );
            // No retry path applies: surface the raw upstream body verbatim.
            // In particular a thinking-400 with nothing to strip (no
            // assistant-thinking block in the request history) passes
            // through untouched — the friendly `thinking_not_supported`
            // envelope is only produced on the streaming path.
            return Err(crate::providers::upstream_error(
                status_code,
                text,
                &headers,
            ));
        }
    }

    async fn stream(
        &self,
        req: &MessagesRequest,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ProviderOutput> {
        let url = self.messages_url();
        let api_key = self.api_key.clone();
        let merged = self.merged_rewrite(model_rewrite);
        let mut body = build_body(req, &merged, true)?;
        self.inject_provider_routing(&mut body);
        let injected = self.apply_thinking_when_absent(&mut body);

        // A 400 arrives before any SSE byte flows, so retrying here does
        // NOT violate the "no retry once streaming starts" contract
        // (see the comment at the end of this function). Only the
        // injection rollback uses that freedom — the strip-and-retry path
        // stays disabled on the streaming side by design.
        let mut attempt: u32 = 0;
        let max_attempts: u32 = 2;
        // The provider-removal retry has its own budget (bounded by the
        // `only` list) and must not spend the one retry the injection
        // rollback below is allowed.
        let mut removal_continuation = false;
        loop {
            let rb = self
                .http
                .post(&url)
                .bearer_auth(api_key.expose_secret())
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .header("x-app", X_APP)
                .header("accept", "text/event-stream")
                .json(&body);
            let resp = self
                .identity
                .apply_with_session(rb, req.client_session.as_deref())
                .send()
                .await?;
            let status = resp.status();
            let headers = resp.headers().clone();
            if status.is_success() {
                // Some backends answer `stream: true` with HTTP 200 plus
                // an `application/json` error body. Forwarding those
                // bytes as SSE hides the failure: the client gets a
                // non-SSE payload while the router records a success and
                // never falls back. Make it an upstream error instead.
                // `reject_json_stream` returns the response untouched for
                // a real SSE body.
                match crate::providers::reject_json_stream(resp).await {
                    Ok(resp) => {
                        let stream = resp.bytes_stream();
                        if self.expose_upstream_details {
                            return Ok(ProviderOutput::Stream(Box::new(PassthroughSse {
                                inner: stream,
                            })));
                        }
                        // The `event: error` frames inside a 200 SSE body are
                        // `Ok(bytes)` and never reach the server's error
                        // rendering, so `expose_upstream_details=false` must
                        // be applied here (same treatment the Responses/Chat
                        // passthroughs get).
                        return Ok(ProviderOutput::Stream(Box::new(
                            crate::providers::PassthroughErrorScrub::new(stream, false),
                        )));
                    }
                    Err(ProxyError::Upstream {
                        status: 400,
                        body: upstream_body,
                        recovery,
                    }) if self.is_openrouter
                        && crate::providers::is_openrouter_provider_error_body(&upstream_body) =>
                    {
                        // The upstream answered 200 with an error envelope:
                        // the log names the status it really sent.
                        self.log_openrouter_error(status.as_u16(), &upstream_body);
                        match self.retry_openrouter_only(&mut body, &upstream_body) {
                            OpenRouterOnlyRetry::Retry => {
                                removal_continuation = true;
                                continue;
                            }
                            OpenRouterOnlyRetry::Exhausted => {
                                return Err(ProxyError::OpenRouterProvidersExhausted {
                                    status: 400,
                                    body: upstream_body,
                                    recovery,
                                });
                            }
                            OpenRouterOnlyRetry::NoRetry => {
                                return Err(ProxyError::OpenRouterProviderError {
                                    status: 400,
                                    body: upstream_body,
                                });
                            }
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
            let text = resp.text().await?;
            if !removal_continuation {
                attempt += 1;
            }
            removal_continuation = false;

            // Provider-side OpenRouter errors are retried before the
            // thinking/injection handling: the 400 is pre-SSE, so this is
            // safe, and the same body may succeed on another endpoint.
            if self.is_openrouter
                && status.as_u16() == 400
                && crate::providers::is_openrouter_provider_error_body(&text)
            {
                self.log_openrouter_error(status.as_u16(), &text);
                match self.retry_openrouter_only(&mut body, &text) {
                    OpenRouterOnlyRetry::Retry => {
                        removal_continuation = true;
                        continue;
                    }
                    OpenRouterOnlyRetry::Exhausted => {
                        let recovery =
                            crate::providers::recovery_from_response(&headers, &text);
                        return Err(ProxyError::OpenRouterProvidersExhausted {
                            status: 400,
                            body: text,
                            recovery,
                        });
                    }
                    OpenRouterOnlyRetry::NoRetry => {
                        return Err(ProxyError::OpenRouterProviderError {
                            status: 400,
                            body: text,
                        });
                    }
                }
            }

            // 400 fallback for OUR OWN injection — see
            // `try_rollback_injected_param`. Guarded on "we injected it"
            // so a client-sent field is never silently dropped.
            if self.try_rollback_injected_param(
                injected,
                &mut body,
                RollbackAttempt {
                    client_model: &req.model,
                    attempt,
                    max_attempts,
                    status_code: status.as_u16(),
                    rejection_text: &text,
                },
            ) {
                continue;
            }

            // Streaming keeps the original friendly-error path on purpose:
            // once the SSE byte stream starts flowing, retrying would
            // double-emit content to the client. See Router::stream comment
            // at router.rs:303-307 for the system-wide "no retry once
            // streaming" contract. The AnthropicProvider::stream path
            // therefore DOES NOT apply strip-and-retry; a thinking-style
            // 400 still surfaces as `thinking_not_supported` here.
            if status.as_u16() == 400 && has_thinking_error(&text) {
                return Err(self.thinking_not_supported_error(
                    &req.model,
                    &merged
                        .get(&req.model)
                        .cloned()
                        .unwrap_or_else(|| req.model.clone()),
                    &text,
                ));
            }
            return Err(crate::providers::upstream_error(
                status.as_u16(),
                text,
                &headers,
            ));
        }
    }
    async fn responses_complete(
        &self,
        req: &ResponsesRequest,
        _raw: &Value,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        let messages_req = responses_to_anthropic_request(req)?;
        let out = self.complete(&messages_req, model_rewrite).await?;
        let value = match out {
            ProviderOutput::Json(value) => value,
            ProviderOutput::Stream(_) => {
                return Err(malformed_upstream(
                    "Responses completion",
                    "provider returned a stream",
                ));
            }
        };
        let resp: MessagesResponse = serde_json::from_value(value)
            .map_err(|e| malformed_upstream("Anthropic Messages response", e))?;
        let chat = anthropic_to_chat_response(&resp);
        let responses = chat_to_responses_response(&chat, &resp.model);
        Ok(ResponsesOutput::Json(serde_json::to_value(responses?)?))
    }

    async fn responses_stream(
        &self,
        req: &ResponsesRequest,
        _raw: &Value,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ResponsesOutput> {
        let messages_req = responses_to_anthropic_request(req)?;
        let stream = match self.stream(&messages_req, model_rewrite).await? {
            ProviderOutput::Stream(stream) => stream,
            ProviderOutput::Json(_) => {
                return Err(malformed_upstream(
                    "Responses stream",
                    "provider returned JSON on a streaming call",
                ));
            }
        };
        Ok(ResponsesOutput::Stream(Box::new(AnthropicSseDriver::new(
            stream,
            AnthropicToClientPipeline::responses(req.model.clone()),
        ))))
    }

    async fn chat_complete(
        &self,
        req: &ChatInbound<'_>,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ChatOutput> {
        let body = req.decode()?;
        let messages_req = chat_to_anthropic_request(&body, req.client_session.clone())?;
        let out = self.complete(&messages_req, model_rewrite).await?;
        let value = match out {
            ProviderOutput::Json(value) => value,
            ProviderOutput::Stream(_) => {
                return Err(malformed_upstream(
                    "Chat completion",
                    "provider returned a stream",
                ));
            }
        };
        let resp: MessagesResponse = serde_json::from_value(value)
            .map_err(|e| malformed_upstream("Anthropic Messages response", e))?;
        let mut chat = anthropic_to_chat_response(&resp);
        chat.model = body.model.clone();
        Ok(ChatOutput::Json(chat_response_to_value(&chat)))
    }

    async fn chat_stream(
        &self,
        req: &ChatInbound<'_>,
        model_rewrite: &HashMap<String, String>,
    ) -> Result<ChatOutput> {
        let body = req.decode()?;
        let messages_req = chat_to_anthropic_request(&body, req.client_session.clone())?;
        let stream = match self.stream(&messages_req, model_rewrite).await? {
            ProviderOutput::Stream(stream) => stream,
            ProviderOutput::Json(_) => {
                return Err(malformed_upstream(
                    "Chat stream",
                    "provider returned JSON on a streaming call",
                ));
            }
        };
        Ok(ChatOutput::Stream(Box::new(AnthropicSseDriver::new(
            stream,
            AnthropicToClientPipeline::chat(body.model.clone()),
        ))))
    }
}

fn malformed_upstream(what: &str, detail: impl std::fmt::Display) -> ProxyError {
    ProxyError::Upstream {
        status: 502,
        body: format!("malformed {what} from upstream: {detail}"),
        recovery: None,
    }
}

/// Check if the upstream response body indicates thinking-mode is not supported.
/// Some Anthropic-compatible endpoints return a 400 with a message like:
///   `The content[].thinking in the thinking mode must be passed back to the API.`
fn has_thinking_error(body: &str) -> bool {
    body.contains("content[].thinking") && body.contains("must be passed back")
}

/// Detect a 400 that blames the top-level `thinking` *parameter* itself,
/// as opposed to `has_thinking_error`'s cross-model signature problem.
///
/// This is the signal that a third-party Anthropic-compat backend rejects
/// the `thinking` field outright — the risk `thinking_when_absent`
/// introduces. Real Anthropic never does this (`disabled` is a
/// first-class variant per `ThinkingConfigParam`), so this shape only
/// shows up on compat layers with a stricter schema than the spec.
///
/// Deliberately narrow. A 400 whose body merely mentions "thinking" is
/// NOT enough — that would swallow genuine config errors, and the
/// retry-after-rollback runs at the upstream's *default* reasoning
/// setting, i.e. it silently forfeits the feature's entire benefit.
/// Requires both a reference to the parameter and a rejection verb /
/// unknown-field framing.
fn has_thinking_param_error(body: &str) -> bool {
    // Case-insensitive: OpenAI-style errors say "Invalid value"/"Unknown
    // parameter", DeepSeek-style lowercase it, and some compat layers
    // title-case the field name.
    let lower = body.to_ascii_lowercase();
    // The word "thinking" alone is a safe name test because a rejection
    // verb is independently required. The canonical cross-model error
    // ("The content[].thinking in the thinking mode must be passed back
    // to the API") contains "thinking" but no rejection verb, so it
    // never arms this fallback — and the strip-retry branch above is
    // checked first anyway.
    lower.contains("thinking") && has_rejection_verb(&lower)
}

/// Detect a 400 that blames the injected `output_config.effort` knob (or
/// the whole `output_config` object). This is the `effort_low` analogue
/// of `has_thinking_param_error`: the fallback removes the injected
/// field once and retries.
///
/// Deliberately narrow for the same reason: a 400 is only ours if it
/// names the parameter AND carries a rejection verb. MiniMax's
/// thinking-disabled rejection ("...requires adaptive thinking;
/// thinking.type=\"disabled\" (including reasoning.effort=none) is not
/// allowed (2013)") mentions `reasoning.effort` and `invalid params` —
/// it must NOT arm this fallback, and it cannot: `effort_low` never
/// sends `thinking`, so such an error can only be triggered by a
/// client-sent field, for which no rollback is armed.
///
/// Shared with the auto mode classifier, which pins the effort on its
/// own outbound body and strips it on a matching 400.
pub(crate) fn has_effort_param_error(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    (lower.contains("effort") || lower.contains("output_config")) && has_rejection_verb(&lower)
}

/// Shared rejection-verb / unknown-field table for the injected-parameter
/// 400 matchers. Kept in one place so the `thinking` and `output_config`
/// fallbacks cannot drift apart.
fn has_rejection_verb(lower: &str) -> bool {
    lower.contains("not supported")
        || lower.contains("unsupported")
        || lower.contains("unknown")
        || lower.contains("unexpected")
        || lower.contains("unrecognized")
        || lower.contains("invalid")
        || lower.contains("not permitted")
        // pydantic's `extra inputs are not permitted` is covered above,
        // but keep the bare phrase in case the name framing differs.
        || lower.contains("extra inputs")
}

/// Decide whether a 400 with a thinking-style body should trigger the
/// strip-and-retry path. The body alone cannot disambiguate "real
/// protocol violation" from "the upstream's compat layer dislikes the
/// cross-model signature"; the request context decides.
///
/// Both conditions must hold:
///   (a) upstream body matches the canonical thinking-error substring
///       pair (delegated to `has_thinking_error`), AND
///   (b) the incoming request already contains an assistant message
///       whose `content` includes a `Thinking` or `RedactedThinking`
///       block (i.e. there is something concrete to strip) — the gate
///       deliberately covers the same block types `strip_thinking_blocks`
///       removes, so a history that only carries a redacted_thinking
///       block is stripped and retried rather than passed through as a
///       400.
fn should_strip_and_retry(req: &MessagesRequest, body: &str) -> bool {
    if !has_thinking_error(body) {
        return false;
    }
    req.messages.iter().any(|m| {
        m.role == "assistant"
            && matches!(
                &m.content,
                MessageContent::Blocks(bs) if bs.iter().any(|b| matches!(
                    b,
                    ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. }
                ))
            )
    })
}

/// Strip thinking-related content from the outgoing `body` JSON value
/// in place. After this call:
///   - every Thinking / RedactedThinking block has been dropped;
///   - if a message's `content` array is now empty (or contained only
///     thinking blocks), the message itself is removed;
///   - the top-level `thinking` key is removed entirely (litellm's
///     `data.pop("thinking")` semantics), whether or not it existed.
fn strip_thinking_blocks(body: &mut Value) {
    if let Some(messages) = body.get_mut("messages").and_then(|v| v.as_array_mut()) {
        messages.retain_mut(|msg| {
            if let Some(blocks) = msg.get_mut("content").and_then(|c| c.as_array_mut()) {
                blocks.retain(|b| {
                    !matches!(
                        b.get("type").and_then(|t| t.as_str()),
                        Some("thinking") | Some("redacted_thinking")
                    )
                });
                !blocks.is_empty() // keep only if there's still content
            } else {
                true
            }
        });
    }
    // Remove the top-level `thinking` param entirely (litellm's
    // `data.pop("thinking")` semantics) rather than nulling it — DeepSeek
    // is a strict validator and a spurious `"thinking": null` on a request
    // that never enabled thinking could itself be rejected.
    if let Some(obj) = body.as_object_mut() {
        obj.remove("thinking");
    }
}

fn build_body(
    req: &MessagesRequest,
    merged_rewrite: &HashMap<String, String>,
    stream: bool,
) -> Result<Value> {
    if let Some(t) = req.temperature {
        if !(0.0..=1.0).contains(&t) {
            return Err(ProxyError::RequestNotConvertible {
                detail: format!("temperature {t} is outside Anthropic Messages' 0..=1 range"),
            });
        }
    }
    let mut body = serde_json::to_value(req)?;
    let model = merged_rewrite
        .get(&req.model)
        .cloned()
        .unwrap_or_else(|| req.model.clone());
    body["model"] = json!(model);
    body["stream"] = json!(stream);
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        DataCollection, LatencyCutoffs, MaxPrice, Partition, PercentileMap, Quantization,
        SortConfig, SortKey, SortPreference, ThroughputCutoffs,
    };
    use crate::expect_variant;
    use crate::secrets::secret_string;
    use crate::test_support::JsonFieldAbsent;
    use bytes::Bytes;
    use futures_util::{Stream, StreamExt};
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn request(stream: bool) -> MessagesRequest {
        serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 32,
            "stream": stream,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap()
    }

    fn empty_rewrite() -> HashMap<String, String> {
        HashMap::new()
    }

    /// Supply a `provider_routing` block from the two legacy lists
    /// (ignore, allow) that the old wire tests were written against.
    /// `None` when both are empty — no block, no `provider` key.
    fn routing(ignore: &[&str], only: &[&str]) -> Option<ProviderRouting> {
        if ignore.is_empty() && only.is_empty() {
            return None;
        }
        Some(ProviderRouting {
            ignore: (!ignore.is_empty()).then(|| ignore.iter().map(|s| s.to_string()).collect()),
            only: (!only.is_empty()).then(|| only.iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        })
    }

    #[test]
    fn has_thinking_error_matches_anthropic_error_message() {
        assert!(has_thinking_error(
            r#"{"error":{"message":"The `content[].thinking` in the thinking mode must be passed back to the API."}}"#
        ));
        // DeepSeek's Anthropic-compatible endpoint emits the identical
        // literal when it rejects a cross-model signature.
        assert!(has_thinking_error(
            r#"{"error":{"message":"The `content[].thinking` in the thinking mode must be passed back to the API."}}"#
        ));
        // Non-thinking errors must NOT match.
        assert!(!has_thinking_error(
            r#"{"error":{"message":"model not found"}}"#
        ));
        assert!(!has_thinking_error("rate limited"));
        assert!(!has_thinking_error(""));
    }

    #[tokio::test]
    async fn complete_passes_through_every_field_unmodified() {
        // Regression guard: every documented request field — thinking
        // blocks with signatures, cache_control on text/tools/images,
        // redacted_thinking blocks, server tool blocks, document blocks,
        // top-level output_config/service_tier/container/inference_geo/
        // user_profile_id — must reach upstream byte-identical except
        // for `model` (which `build_body` rewrites) and `stream`.
        //
        // wiremock's `body_partial_json` matcher asserts the body is a
        // superset of the expected JSON, so any field dropped by the
        // proxy would cause the mock to NOT match.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("authorization", "Bearer router-key"))
            .and(header("anthropic-version", "2023-06-01"))
            .and(header("x-app", "cli"))
            .and(body_partial_json(json!({
                "model": "rewritten-model",
                "stream": false,
                "max_tokens": 1024,
                "system": [
                    {"type": "text", "text": "you are claude",
                     "cache_control": {"type": "ephemeral", "ttl": "5m"}}
                ],
                "temperature": 0.5,
                "top_p": 1.0,
                "top_k": 40,
                "stop_sequences": ["STOP"],
                "tools": [
                    {"name": "get_weather", "description": "weather",
                     "input_schema": {"type": "object"}}
                ],
                "tool_choice": {"type": "tool", "name": "get_weather"},
                "metadata": {"user_id": "u-1"},
                "thinking": {"type": "enabled", "budget_tokens": 4000, "display": "summarized"},
                "cache_control": {"type": "ephemeral", "ttl": "5m"},
                "container": "container_x",
                "inference_geo": "us",
                "service_tier": "auto",
                "output_config": {"effort": "high"},
                "user_profile_id": "profile-1",
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": "hello",
                         "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                        {"type": "image",
                         "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                         "cache_control": {"type": "ephemeral"}}
                    ]},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "thinking…", "signature": "sig-1"},
                        {"type": "redacted_thinking", "data": "encrypted-blob"},
                        {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1},
                         "cache_control": {"type": "ephemeral"}}
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ok",
                         "is_error": false}
                    ]}
                ],
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_upstream",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "world"}],
                "model": "rewritten-model",
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 3,
                    "cache_creation_input_tokens": null,
                    "cache_read_input_tokens": null
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-model".to_string(), "rewritten-model".to_string());
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("router-key"),
            format!("{}/", server.uri()),
            rewrite,
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        // Build a fully-populated request that exercises every field
        // path through serde → build_body → wiremock.
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 1024,
            "system": [
                {"type": "text", "text": "you are claude",
                 "cache_control": {"type": "ephemeral", "ttl": "5m"}}
            ],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "hello",
                     "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                    {"type": "image",
                     "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                     "cache_control": {"type": "ephemeral"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "thinking…", "signature": "sig-1"},
                    {"type": "redacted_thinking", "data": "encrypted-blob"},
                    {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1},
                     "cache_control": {"type": "ephemeral"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok",
                     "is_error": false}
                ]}
            ],
            "temperature": 0.5,
            "top_p": 1.0,
            "top_k": 40,
            "stop_sequences": ["STOP"],
            "stream": false,
            "tools": [
                {"name": "get_weather", "description": "weather",
                 "input_schema": {"type": "object"}}
            ],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "metadata": {"user_id": "u-1"},
            "thinking": {"type": "enabled", "budget_tokens": 4000, "display": "summarized"},
            "cache_control": {"type": "ephemeral", "ttl": "5m"},
            "container": "container_x",
            "inference_geo": "us",
            "service_tier": "auto",
            "output_config": {"effort": "high"},
            "user_profile_id": "profile-1"
        }))
        .unwrap();

        let output = provider.complete(&req, &empty_rewrite()).await.unwrap();
        expect_variant!(output, ProviderOutput::Json(body) => {
            // upstream body forwarded verbatim — no transformation.
            assert_eq!(body["id"], "msg_upstream");
            assert_eq!(body["content"][0]["text"], "world");
        });
    }

    #[tokio::test]
    async fn complete_passes_through_web_search_20250305_hosted_tool() {
        // Regression guard: a request whose only tool is a hosted
        // Anthropic server tool (web_search_20250305) must reach the
        // upstream without being 400'd by the extractor.
        //
        // Before the Tool struct fix, input_schema was required and
        // the hosted tool had none -> serde "missing field" -> AppJson
        // returned 400.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("authorization", "Bearer router-key"))
            .and(header("anthropic-version", "2023-06-01"))
            .and(body_partial_json(json!({
                "model": "claude-model",
                "stream": false,
                "max_tokens": 1024,
                "tools": [
                    {"type": "web_search_20250305", "name": "web_search", "max_uses": 8}
                ],
                "messages": [{"role": "user", "content": "hello"}],
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_ws",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "claude-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("router-key"),
            format!("{}/", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}]
        }))
        .unwrap();

        let output = provider.complete(&req, &empty_rewrite()).await.unwrap();
        expect_variant!(output, ProviderOutput::Json(body) => {
            assert_eq!(body["id"], "msg_ws");
            assert_eq!(body["content"][0]["text"], "ok");
        });
    }

    #[tokio::test]
    async fn complete_preserves_thinking_signature_in_response() {
        // Regression guard for the original bug: Anthropic-format
        // responses must include `signature` on thinking blocks so the
        // client can echo them back next turn without the upstream
        // returning "content[].thinking in the thinking mode must be
        // passed back to the API".
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_x",
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "reasoning",
                     "signature": "sig-should-survive"},
                    {"type": "text", "text": "answer"}
                ],
                "model": "rewritten-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 2}
            })))
            .mount(&server)
            .await;
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-model".to_string(), "rewritten-model".to_string());
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("router-key"),
            format!("{}/", server.uri()),
            rewrite,
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();
        let output = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Json(body) => {
            let thinking = body["content"].as_array().unwrap().iter()
                .find(|b| b["type"] == "thinking")
                .expect("thinking block");
            assert_eq!(thinking["signature"], "sig-should-survive",
                "thinking.signature must roundtrip from upstream response to client");
        });
    }

    #[test]
    fn build_body_rewrites_model_and_sets_stream_flag() {
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-model".to_string(), "upstream-model".to_string());

        let body = build_body(&request(false), &rewrite, true).unwrap();

        assert_eq!(body["model"], "upstream-model");
        assert_eq!(body["stream"], true);
        assert_eq!(body["messages"][0]["content"], "hello");
    }

    #[tokio::test]
    async fn chat_complete_echoes_requested_model() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "hi"}],
                "model": "upstream-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("router-key"),
            format!("{}/", server.uri()),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();
        let raw = json!({
            "model": "requested-model",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let out = provider.chat_complete(&req, &HashMap::new()).await.unwrap();
        expect_variant!(out, ChatOutput::Json(v) => {
            assert_eq!(v["model"], "requested-model");
        });
    }

    #[test]
    fn build_body_falls_back_to_original_model_when_unmapped() {
        let body = build_body(&request(false), &empty_rewrite(), false).unwrap();

        assert_eq!(body["model"], "claude-model");
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn build_body_rejects_temperature_outside_anthropic_range() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 32,
            "temperature": 1.5,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let err = build_body(&req, &empty_rewrite(), false).unwrap_err();
        assert!(
            matches!(
                &err,
                ProxyError::RequestNotConvertible { detail }
                    if detail.contains("temperature 1.5 is outside Anthropic Messages' 0..=1 range")
            ),
            "unexpected error: {err}"
        );

        for temperature in [0.0, 1.0] {
            let mut req = req.clone();
            req.temperature = Some(temperature);
            assert!(build_body(&req, &empty_rewrite(), false).is_ok());
        }
    }

    fn provider_with_rewrite(rewrite: HashMap<String, String>) -> AnthropicProvider {
        AnthropicProvider::new(
            "p".to_string(),
            secret_string("k"),
            "https://example.test/v1".to_string(),
            rewrite,
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap()
    }

    #[test]
    fn can_serve_model_accepts_anything_when_rewrite_is_empty() {
        // An empty model_rewrite means "pass names through verbatim" —
        // the provider exposes its own catalog.
        let p = provider_with_rewrite(HashMap::new());
        assert!(p.can_serve_model("any-random-name"));
        assert!(p.can_serve_model("claude-sonnet-4.5"));
        assert!(p.can_serve_model(""));
    }

    #[test]
    fn can_serve_model_matches_keys_when_rewrite_is_non_empty() {
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-haiku-4.6".to_string(), "glm-5".to_string());
        rewrite.insert("claude-sonnet-4.6".to_string(), "glm-5".to_string());
        let p = provider_with_rewrite(rewrite);

        // Mapped names are accepted.
        assert!(p.can_serve_model("claude-haiku-4.6"));
        assert!(p.can_serve_model("claude-sonnet-4.6"));

        // Unmapped names are rejected — forwarding one would surface as a
        // misleading 400 upstream and break the fallback chain.
        assert!(!p.can_serve_model("claude-sonnet-4.5"));
        assert!(!p.can_serve_model("gpt-4o"));
        assert!(!p.can_serve_model(""));
    }

    #[test]
    fn merged_rewrite_combines_provider_and_runtime_maps() {
        // Constructor rewrite table takes effect even when runtime map
        // names a different model — both layers compose.
        let mut configured = HashMap::new();
        configured.insert("claude-model".to_string(), "configured-model".to_string());

        let provider = AnthropicProvider::new(
            "r".to_string(),
            secret_string("k"),
            "https://example.test/v1".to_string(),
            configured,
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let mut runtime = HashMap::new();
        runtime.insert("claude-model".to_string(), "runtime-model".to_string());

        let merged = provider.merged_rewrite(&runtime);
        // Runtime overrides the configured entry.
        assert_eq!(merged.get("claude-model").unwrap(), "runtime-model");
    }

    #[tokio::test]
    async fn complete_forwards_request_and_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/v1/messages"))
            .and(header("authorization", "Bearer router-key"))
            .and(header("anthropic-version", "2023-06-01"))
            .and(header("x-app", "cli"))
            .and(body_partial_json(json!({
                "model": "rewritten-model",
                "stream": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_upstream",
                "type": "message",
                "content": [{"type": "text", "text": "world"}]
            })))
            .expect(1)
            .mount(&server)
            .await;
        let mut rewrite = HashMap::new();
        rewrite.insert("claude-model".to_string(), "rewritten-model".to_string());
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("router-key"),
            format!("{}/api/v1/", server.uri()),
            rewrite,
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let output = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();

        assert_eq!(provider.name(), "router");
        expect_variant!(output, ProviderOutput::Json(body) => {
            assert_eq!(body["id"], "msg_upstream");
            assert_eq!(body["content"][0]["text"], "world");
        });
    }

    #[tokio::test]
    async fn stream_passes_sse_through() {
        let server = MockServer::start().await;
        let sse = "event: message_start\ndata: {\"type\":\"message_start\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("accept", "text/event-stream"))
            .and(header("x-app", "cli"))
            .and(body_partial_json(json!({"stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let output = provider
            .stream(&request(true), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut output) => {
            let mut bytes = Vec::new();
            while let Some(item) = output.next().await {
                bytes.extend_from_slice(&item.unwrap());
            }
            assert_eq!(String::from_utf8(bytes).unwrap(), sse);
        });
    }

    #[tokio::test]
    async fn stream_rejects_a_200_json_error_envelope() {
        // DeepSeek-style gateways answer stream:true with HTTP 200 plus
        // an application/json error body. Forwarding it as SSE hides the
        // failure: the client gets a non-SSE payload while the router
        // records a success and never falls back.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(json!({
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "quota exceeded"}
                    })),
            )
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .stream(&request(true), &empty_rewrite())
            .await
            .err()
            .expect("a JSON 200 must not be forwarded as SSE");
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
    }

    #[tokio::test]
    async fn complete_rejects_a_200_error_envelope() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "quota exceeded"}
                })),
            )
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .err()
            .expect("an error envelope is not a message");
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
    }

    #[tokio::test]
    async fn stream_scrubs_in_band_error_frames_when_details_are_hidden() {
        // An `event: error` frame inside a 200 SSE body never reaches
        // the server's error rendering; with details hidden the
        // passthrough stream itself must hide the upstream wording.
        let server = MockServer::start().await;
        let sse = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"quota exhausted for account foo\"}}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&server)
            .await;
        let mut provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();
        provider.set_expose_upstream_details(false);

        let output = provider
            .stream(&request(true), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut output) => {
            let mut bytes = Vec::new();
            while let Some(item) = output.next().await {
                bytes.extend_from_slice(&item.unwrap());
            }
            let text = String::from_utf8(bytes).unwrap();
            assert!(text.contains("event: error"), "got {text}");
            assert!(
                !text.contains("quota exhausted for account foo"),
                "upstream wording leaked: {text}"
            );
            assert!(
                text.contains(crate::error::ProxyError::GENERIC_UPSTREAM_MESSAGE),
                "generic wording missing: {text}"
            );
            // The Anthropic envelope shape is preserved.
            assert!(text.contains("overloaded_error"), "type must survive: {text}");
        });
    }

    #[tokio::test]
    async fn stream_keeps_in_band_error_frames_when_details_are_exposed() {
        let server = MockServer::start().await;
        let sse = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"quota exhausted for account foo\"}}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let output = provider
            .stream(&request(true), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut output) => {
            let mut bytes = Vec::new();
            while let Some(item) = output.next().await {
                bytes.extend_from_slice(&item.unwrap());
            }
            assert!(String::from_utf8(bytes).unwrap().contains("quota exhausted for account foo"));
        });
    }

    #[tokio::test]
    async fn preserve_upstream_errors_on_complete_and_stream() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(429).set_body_string("limited"))
            .expect(2)
            .mount(&server)
            .await;
        let provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let complete = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .err()
            .expect("complete should fail");
        let stream = provider
            .stream(&request(true), &empty_rewrite())
            .await
            .err()
            .expect("stream should fail");

        assert!(matches!(
            complete,
            ProxyError::Upstream { status: 429, ref body, .. } if body == "limited"
        ));
        assert!(matches!(
            stream,
            ProxyError::Upstream { status: 429, ref body, .. } if body == "limited"
        ));
    }

    #[tokio::test]
    async fn passthrough_sse_surfaces_inner_errors() {
        let err = reqwest::Client::new()
            .get("http://127.0.0.1:1")
            .timeout(std::time::Duration::from_millis(50))
            .send()
            .await
            .expect_err("connect to closed port must fail");
        use futures_util::stream;
        let inner = stream::iter(vec![Err::<Bytes, _>(err)]);
        let mut sse = PassthroughSse { inner };
        let item = sse.next().await.expect("one item");
        assert!(matches!(item, Err(ProxyError::Http(_))));
    }

    #[tokio::test]
    async fn passthrough_sse_returns_none_when_inner_ends() {
        use futures_util::stream;
        let mut sse = PassthroughSse {
            inner: stream::empty::<reqwest::Result<Bytes>>(),
        };
        assert!(sse.next().await.is_none());
    }

    #[tokio::test]
    async fn passthrough_sse_propagates_pending_from_inner() {
        use futures_util::stream;
        let mut sse = PassthroughSse {
            inner: stream::pending::<reqwest::Result<Bytes>>(),
        };
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);
        let poll = std::pin::Pin::new(&mut sse).poll_next(&mut cx);
        assert!(
            matches!(poll, std::task::Poll::Pending),
            "PassthroughSse should propagate Poll::Pending"
        );
    }

    /// Build a request with thinking enabled, mimicking a client that asks
    /// for extended reasoning. The fallback chain problem only manifests
    /// when the upstream can't honour this request.
    fn thinking_request(stream: bool) -> MessagesRequest {
        serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 64,
            "stream": stream,
            "thinking": {"type": "enabled", "budget_tokens": 2000},
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap()
    }

    /// Build a multi-turn request whose history carries an assistant
    /// thinking block (with a signature). This is the scenario that
    /// triggers strip-and-retry on a thinking 400: the upstream's compat
    /// layer dislikes the cross-model signature and there is concrete
    /// content to strip.
    fn thinking_history_request(stream: bool) -> MessagesRequest {
        serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 64,
            "stream": stream,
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

    #[test]
    fn should_strip_and_retry_matches_thinking_and_redacted_thinking() {
        // The strip gate must cover exactly the block types
        // `strip_thinking_blocks` removes (Thinking + RedactedThinking).
        // A history carrying only a redacted_thinking block must be
        // stripped and retried rather than passed through as a 400.
        let thinking_400 = r#"{"error":{"message":"The `content[].thinking` in the thinking mode must be passed back to the API."}}"#;

        // Assistant history carries a Thinking block -> gate fires.
        let req_with_thinking: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "let me think", "signature": "sig-1"}
                ]}
            ]
        }))
        .unwrap();
        assert!(should_strip_and_retry(&req_with_thinking, thinking_400));

        // Assistant history carries a RedactedThinking block -> gate fires.
        let req_with_redacted: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": [
                    {"type": "redacted_thinking", "data": "encrypted-blob"}
                ]}
            ]
        }))
        .unwrap();
        assert!(should_strip_and_retry(&req_with_redacted, thinking_400));

        // Only a USER message carries a thinking block -> nothing to strip.
        let req_user_thinking: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": [
                    {"type": "thinking", "thinking": "let me think", "signature": "sig-1"}
                ]}
            ]
        }))
        .unwrap();
        assert!(!should_strip_and_retry(&req_user_thinking, thinking_400));

        // Assistant message is plain text -> nothing to strip.
        let req_plain: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "plain text answer"}
            ]
        }))
        .unwrap();
        assert!(!should_strip_and_retry(&req_plain, thinking_400));
    }

    #[test]
    fn strip_thinking_blocks_removes_thinking_and_keeps_text() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "let me think", "signature": "sig-1"},
                    {"type": "text", "text": "answer"}
                ]}
            ]
        });
        strip_thinking_blocks(&mut body);
        let messages = body["messages"].as_array().unwrap();
        // 2 messages survive — the assistant message is kept, not dropped.
        assert_eq!(messages.len(), 2);
        // user message untouched.
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "hi");
        // assistant message keeps exactly one block: the text block.
        let assistant_blocks = messages[1]["content"].as_array().unwrap();
        assert_eq!(assistant_blocks.len(), 1);
        assert_eq!(assistant_blocks[0]["type"], "text");
        assert_eq!(assistant_blocks[0]["text"], "answer");
        // the thinking block is gone from the whole body, not relabelled.
        assert!(!body.to_string().contains("thinking"));
    }

    #[test]
    fn strip_thinking_blocks_removes_redacted_thinking() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "redacted_thinking", "data": "encrypted-blob"},
                    {"type": "text", "text": "answer"}
                ]}
            ]
        });
        strip_thinking_blocks(&mut body);
        let assistant_blocks = body["messages"][1]["content"].as_array().unwrap();
        // only the text block survives.
        assert_eq!(assistant_blocks.len(), 1);
        assert_eq!(assistant_blocks[0]["type"], "text");
        assert_eq!(assistant_blocks[0]["text"], "answer");
        // the redacted_thinking block is gone, not relabelled.
        for b in assistant_blocks {
            assert_ne!(b["type"], "redacted_thinking");
        }
        assert!(!body.to_string().contains("redacted_thinking"));
    }

    #[test]
    fn strip_thinking_blocks_deletes_message_that_becomes_empty() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "let me think", "signature": "sig-1"}
                ]},
                {"role": "user", "content": "continue"}
            ]
        });
        strip_thinking_blocks(&mut body);
        let messages = body["messages"].as_array().unwrap();
        // the assistant message had ONLY a thinking block, so it is dropped
        // entirely rather than left as an empty-content message.
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "first");
        // remaining messages keep their original relative order.
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"], "continue");
    }

    #[test]
    fn strip_thinking_blocks_removes_top_level_thinking_key() {
        let mut body = json!({
            "thinking": {"type": "enabled", "budget_tokens": 2000},
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(body.as_object().unwrap().contains_key("thinking"));
        strip_thinking_blocks(&mut body);
        // key removed ENTIRELY, not nulled — `get` would be Some(null) if
        // the code only set it to null, so the contains_key check is the
        // distinguishing assertion.
        assert!(!body.as_object().unwrap().contains_key("thinking"));
        assert!(body.get("thinking").is_none());
        // messages survive untouched.
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn strip_thinking_blocks_handles_missing_messages_key() {
        let mut body = json!({
            "thinking": {"type": "enabled", "budget_tokens": 2000}
        });
        strip_thinking_blocks(&mut body);
        // no messages key -> nothing to iterate, must not panic, and the
        // top-level thinking key is still removed.
        assert!(!body.as_object().unwrap().contains_key("thinking"));
        assert!(body.get("messages").is_none());
    }

    #[test]
    fn strip_thinking_blocks_handles_string_content() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "plain text answer"}
            ]
        });
        strip_thinking_blocks(&mut body);
        let messages = body["messages"].as_array().unwrap();
        // string content is not a block array: left untouched, message kept.
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[1]["content"], "plain text answer");
    }

    #[test]
    fn strip_thinking_blocks_handles_empty_object() {
        let mut body = json!({});
        strip_thinking_blocks(&mut body);
        assert!(body.as_object().unwrap().is_empty());
    }

    #[tokio::test]
    async fn complete_thinking_error_strips_and_retries_with_thinking_history() {
        // Multi-turn scenario: the client echoes its previous thinking
        // block (with signature) back in history. DeepSeek's Anthropic
        // compat layer rejects the cross-model signature with the same
        // literal thinking 400. The proxy must strip the thinking blocks
        // from the outgoing body and retry once; the second attempt
        // succeeds. wiremock expect(2) pins the retry to exactly one.
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let counter_clone = counter.clone();
        let server = MockServer::start().await;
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
                    ResponseTemplate::new(200).set_body_json(json!({
                        "id": "msg_retried",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "model": "claude-model",
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 1, "output_tokens": 1}
                    }))
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "deepseek".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let output = provider
            .complete(&thinking_history_request(false), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Json(body) => {
            assert_eq!(body["id"], "msg_retried");
        });
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 2);

        // The retried request body must be stripped of all thinking and
        // redacted_thinking blocks across every message — and it must
        // NOT drop non-thinking content: all 3 messages survive and the
        // assistant message (index 1) keeps its text block. These pinned
        // assertions make a "strip everything / strip nothing" false
        // green impossible.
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
    async fn complete_thinking_error_does_not_strip_when_no_thinking_history() {
        // A request whose history contains no assistant thinking block has
        // nothing to strip, so the strip-and-retry gate does not fire and
        // the upstream is hit exactly once (wiremock expect(1)). The
        // upstream's canonical thinking 400 is passed through VERBATIM as
        // `Upstream { status: 400 }` — the complete() path no longer
        // translates it into the friendly `thinking_not_supported`
        // envelope; that friendly path survives only on stream().
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "The `content[].thinking` in the thinking mode must be passed back to the API."}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "no-history".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .err()
            .expect("should fail");
        let (status, body) = match err {
            ProxyError::Upstream { status, body, .. } => (status, body),
            other => panic!("expected Upstream, got: {other:?}"),
        };
        assert_eq!(status, 400);
        // Raw upstream body, untouched: the original thinking literal is
        // present and none of the friendly-envelope fields are.
        let parsed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            parsed["error"]["message"],
            "The `content[].thinking` in the thinking mode must be passed back to the API."
        );
        assert_ne!(parsed["error"]["type"], "thinking_not_supported");
        assert!(
            parsed["error"].get("provider").is_none(),
            "raw passthrough must not carry the friendly provider field: {body}"
        );
        assert!(
            parsed["error"].get("client_model").is_none(),
            "raw passthrough must not carry the friendly client_model field: {body}"
        );
        assert!(
            parsed["error"].get("upstream_model").is_none(),
            "raw passthrough must not carry the friendly upstream_model field: {body}"
        );
        // No strip-and-retry fired: the upstream was called exactly once
        // (enforced by wiremock expect(1)).
    }

    #[tokio::test]
    async fn complete_unrelated_400_with_thinking_history_does_not_strip() {
        // The strip-and-retry decision needs BOTH gates: the upstream body
        // must be a thinking error AND the history must carry an assistant
        // thinking block. Here the history DOES carry one
        // (`thinking_history_request`) but the 400 body is an unrelated
        // "model not found" error. The body gate (`has_thinking_error`)
        // must reject it on its own: no strip, no retry, exactly one
        // upstream hit, raw body passthrough.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "model not found"}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "unrelated-400".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .complete(&thinking_history_request(false), &empty_rewrite())
            .await
            .err()
            .expect("should fail");
        let (status, body) = match err {
            ProxyError::Upstream { status, body, .. } => (status, body),
            other => panic!("expected Upstream, got: {other:?}"),
        };
        assert_eq!(status, 400);
        // Raw upstream body, verbatim — no friendly envelope fields.
        let parsed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(parsed["error"]["message"], "model not found");
        assert_ne!(parsed["error"]["type"], "thinking_not_supported");
        // wiremock expect(1) pins: no strip-and-retry fired despite the
        // thinking history being present.
    }

    #[tokio::test]
    async fn complete_thinking_error_strip_removes_top_level_thinking_param() {
        // The top-level `thinking` param (enabled + budget) must be removed
        // from the retried request (litellm's `data.pop("thinking")`
        // semantics), in addition to the message blocks being stripped —
        // otherwise the upstream still sees a thinking-mode request it
        // rejects. The assertion checks the key is ABSENT rather than null:
        // nulling would still be caught by `is_null()` only vacuously, and
        // a spurious `"thinking": null` could itself be rejected by a
        // strict validator like DeepSeek.
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let counter_clone = counter.clone();
        let server = MockServer::start().await;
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
                    ResponseTemplate::new(200).set_body_json(json!({
                        "id": "msg_ok2",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "model": "claude-model",
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 1, "output_tokens": 1}
                    }))
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "deepseek".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let _out = provider
            .complete(&thinking_history_request(false), &empty_rewrite())
            .await
            .expect("strip then 200 must succeed");

        let sent = captured
            .lock()
            .unwrap()
            .clone()
            .expect("second body captured");
        assert!(
            sent.as_object().unwrap().get("thinking").is_none(),
            "top-level thinking must be removed, not nulled"
        );
    }

    #[tokio::test]
    async fn complete_thinking_error_strips_only_once_when_second_attempt_still_fails() {
        // Both attempts return the thinking 400. The proxy must strip and
        // retry exactly once (wiremock expect(2)) and then surface the
        // SECOND upstream body verbatim — not the first, not a friendly
        // envelope — because we've already applied our one remedy.
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let counter_clone = counter.clone();
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let server = MockServer::start().await;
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
                    ResponseTemplate::new(400).set_body_json(json!({
                        "error": {"message": "The `content[].thinking` in the thinking mode must be passed back to the API.", "attempt": 2}
                    }))
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "deepseek".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .complete(&thinking_history_request(false), &empty_rewrite())
            .await
            .err()
            .expect("second 400 must surface as Err");
        let (status, body) = match err {
            ProxyError::Upstream { status, body, .. } => (status, body),
            other => panic!("expected Upstream, got: {other:?}"),
        };
        assert_eq!(status, 400);
        let parsed: Value = serde_json::from_str(&body).unwrap_or_else(|_| json!({}));
        assert_eq!(
            parsed["error"]["attempt"], 2,
            "must surface the SECOND attempt's raw body, got: {body}"
        );
        // The retried request was actually stripped before being re-sent.
        // Assert the top-level thinking param is REMOVED (not nulled) and
        // that stripping only dropped thinking blocks — all 3 messages
        // survive and the assistant message (index 1) keeps its text.
        let sent = captured
            .lock()
            .unwrap()
            .clone()
            .expect("second body captured");
        assert!(
            sent.as_object().unwrap().get("thinking").is_none(),
            "top-level thinking must be removed, not nulled"
        );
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
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stream_does_not_apply_strip_and_retry_on_thinking_error() {
        // Duality of the complete() strip-and-retry: even when the request
        // carries an assistant-thinking history block (the exact scenario
        // complete() would strip and retry), the streaming path must NOT
        // retry — wiremock expect(1) pins the single request. Once the
        // SSE byte stream starts flowing, retrying would double-emit
        // content to the client (see router.rs:303-307 contract), so a
        // thinking-style 400 still surfaces as the friendly
        // `thinking_not_supported` envelope here.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "The `content[].thinking` in the thinking mode must be passed back to the API."}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "minimax".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .stream(&thinking_history_request(true), &empty_rewrite())
            .await
            .err()
            .expect("thinking-mismatch must surface as Err");
        match err {
            ProxyError::ThinkingNotSupported { body } => {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(parsed["error"]["type"], "thinking_not_supported");
                assert_eq!(parsed["error"]["provider"], "minimax");
                assert_eq!(parsed["error"]["client_model"], "claude-model");
                assert_eq!(parsed["error"]["upstream_model"], "claude-model");
            }
            other => panic!("expected ThinkingNotSupported error, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn complete_passes_through_unrelated_400_not_thinking() {
        // A 400 that does NOT mention thinking must surface to the caller
        // unchanged — the friendly-error path must not fire for unrelated
        // request-shape errors.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "model not found"}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "no-retry".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .complete(&thinking_request(false), &empty_rewrite())
            .await
            .err()
            .expect("should fail");

        assert!(matches!(
            err,
            ProxyError::Upstream { status: 400, ref body, .. } if body.contains("model not found")
        ));
    }

    #[tokio::test]
    async fn stream_returns_friendly_error_on_thinking_mismatch() {
        // Streaming keeps the friendly envelope on a thinking 400 (unlike
        // complete(), which passes the raw body through when there is no
        // assistant-thinking history to strip). See the stream() comment
        // about the "no retry once streaming" contract.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "The `content[].thinking` in the thinking mode must be passed back to the API."}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut rewrite = HashMap::new();
        rewrite.insert("claude-model".to_string(), "rewritten-claude".to_string());
        let provider = AnthropicProvider::new(
            "minimax".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            rewrite,
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .stream(&thinking_request(true), &empty_rewrite())
            .await
            .err()
            .expect("thinking-mismatch must surface as Err");

        match err {
            ProxyError::ThinkingNotSupported { body } => {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(parsed["error"]["type"], "thinking_not_supported");
                assert_eq!(parsed["error"]["provider"], "minimax");
                assert_eq!(parsed["error"]["client_model"], "claude-model");
                assert_eq!(parsed["error"]["upstream_model"], "rewritten-claude");
                let message = parsed["error"]["message"].as_str().unwrap();
                assert!(message.contains("minimax"));
                assert!(message.contains("rewritten-claude"));
            }
            other => panic!("expected ThinkingNotSupported error, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn thinking_mismatch_does_not_retry_when_thinking_absent() {
        // Even when the incoming request has no thinking field, an
        // Anthropic-shaped 400 from the upstream is treated as a config
        // mismatch only when the body explicitly mentions thinking.
        // A bare 400 with a different shape passes through.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_string("plain text error"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "p".to_string(),
            secret_string("key"),
            format!("{}/v1", server.uri()),
            empty_rewrite(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let err = provider
            .complete(&thinking_request(false), &empty_rewrite())
            .await
            .err()
            .expect("should fail");
        assert!(matches!(
            err,
            ProxyError::Upstream { status: 400, ref body, .. } if body == "plain text error"
        ));
    }

    #[tokio::test]
    async fn list_models_returns_normalized_entries_on_success() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("x-api-key", "test-key"))
            .and(header("x-app", "cli"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": [
                    {"id": "model-a", "display_name": "Model A", "created": 1000},
                    {"id": "model-b", "name": "Model B", "created": 2000},
                    {"id": "model-c"}
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "test".to_string(),
            secret_string("test-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let models = provider.list_models().await;
        let models = models.expect("expected Some(_)");
        assert_eq!(models.len(), 3);

        assert_eq!(models[0]["id"], "model-a");
        assert_eq!(models[0]["display_name"], "Model A");
        // owned_by is filled in by the handler layer, not here.
        assert!(models[0].get("owned_by").is_none());
        assert_eq!(models[0]["created"], 1000);

        assert_eq!(models[1]["id"], "model-b");
        assert_eq!(models[1]["display_name"], "Model B");
        assert!(models[1].get("owned_by").is_none());

        assert_eq!(models[2]["id"], "model-c");
        assert_eq!(models[2]["display_name"], "model-c");
        assert!(models[2].get("owned_by").is_none());
    }

    #[tokio::test]
    async fn list_models_passes_through_upstream_owned_by() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("x-api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": [
                    {"id": "model-a", "display_name": "Model A", "owned_by": "org1", "created": 1000}
                ]
            })))
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "test".to_string(),
            secret_string("test-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        let models = provider.list_models().await.expect("expected Some(_)");
        assert_eq!(models[0]["upstream_owned_by"], "org1");
    }

    #[tokio::test]
    async fn list_models_returns_none_on_non_success_status() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(401))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "test".to_string(),
            secret_string("test-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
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
        let provider = AnthropicProvider::new(
            "test".to_string(),
            secret_string("test-key"),
            "http://127.0.0.1:1".to_string(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        assert!(provider.list_models().await.is_none());
    }

    #[tokio::test]
    async fn list_models_returns_none_on_malformed_json() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "test".to_string(),
            secret_string("test-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        assert!(provider.list_models().await.is_none());
    }

    #[tokio::test]
    async fn list_models_returns_none_when_data_field_is_missing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(
            "test".to_string(),
            secret_string("test-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();

        assert!(provider.list_models().await.is_none());
    }

    // ─── J group: provider_ignore (OpenRouter /v1/messages routing) ───────
    //
    // Mirrors the OpenAI-compat provider_ignore group (src/providers/
    // openai_compat.rs "I group"): the field lives on the Anthropic
    // variant too because the user's OpenRouter config uses
    // `type: anthropic` to talk to OpenRouter's `/v1/messages` endpoint.
    // The same host-based gate (is_openrouter=true) decides whether the
    // `provider: {ignore: [...]}` block is injected. The host-detection
    // expression is shared with OpenAiCompatProvider via
    // `providers::is_openrouter_api_base` (see
    // src/providers/mod.rs `is_openrouter_api_base_matches_canonical_subdomains_and_case`).
    // Other tests use `new_for_test` to pin both branches of the gate
    // without depending on a real DNS lookup of `openrouter.ai`.

    /// `provider_ignore` + `is_openrouter=true` → wire body carries
    /// `provider: {ignore: [...]}`. Mirrors the exact shape OpenRouter's
    /// `/v1/messages` endpoint accepts for client-side provider routing.
    #[tokio::test]
    async fn complete_injects_provider_ignore_for_openrouter() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "provider": {"ignore": ["Inceptron"]}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "rewritten-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&["Inceptron"], &[]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();
    }

    /// `provider_ignore` + `is_openrouter=false` (non-OpenRouter, e.g.
    /// DeepSeek or Minimax via the `anthropic` provider type) → wire
    /// body must NOT carry `provider`. Strict Anthropic-compat backends
    /// reject unknown top-level fields with 400; the gate must keep
    /// the wire clean.
    #[tokio::test]
    async fn complete_omits_provider_field_on_non_openrouter_api_base() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("provider"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "claude-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "deepseek".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&["Inceptron"], &[]),
            force_openrouter: false,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();
    }

    /// Empty `provider_ignore` + `is_openrouter=true` → wire body must
    /// NOT carry a `provider` key (field-omission-is-correctness — no
    /// empty objects or null pollution).
    #[tokio::test]
    async fn complete_omits_provider_field_when_ignore_list_empty() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("provider"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "claude-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: None,
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();
    }

    /// `provider_ignore` must survive the strip-and-retry loop: when
    /// the upstream first 400s on cross-model thinking-signature
    /// wording and then 200s, the second attempt's body must still
    /// carry `provider: {ignore: [...]}`. (`strip_thinking_blocks()`
    /// operates only on `messages` and top-level `thinking`, never on
    /// `provider`, so the field survives untouched.)
    #[tokio::test]
    async fn complete_provider_ignore_survives_thinking_strip_retry() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let counter_clone = counter.clone();
        let server = MockServer::start().await;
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
                    ResponseTemplate::new(200).set_body_json(json!({
                        "id": "msg_ok2",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "model": "claude-model",
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 1, "output_tokens": 1}
                    }))
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/v1", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&["Inceptron", "Azure"], &[]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&thinking_history_request(false), &empty_rewrite())
            .await
            .unwrap();
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 2);

        let sent = captured
            .lock()
            .unwrap()
            .clone()
            .expect("second body captured");
        assert_eq!(
            sent["provider"],
            json!({"ignore": ["Inceptron", "Azure"]}),
            "provider.ignore must be present on the second (stripped) attempt"
        );
    }

    /// `provider_ignore` must also be injected on the streaming path.
    /// The streaming send happens before the first byte reaches the
    /// client, so the gate behaviour must match `complete()`.
    #[tokio::test]
    async fn stream_injects_provider_ignore_for_openrouter() {
        let server = MockServer::start().await;
        let sse = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\"}\n\n",
            "event: ping\ndata: {\"type\":\"ping\"}\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "provider": {"ignore": ["Inceptron"]}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: server.uri(),
            model_rewrite: HashMap::new(),
            routing: routing(&["Inceptron"], &[]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let output = provider
            .stream(&request(true), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            while let Some(_) = stream.next().await {}
        });
    }

    /// The `is_openrouter` flag must be `true` for `https://openrouter.ai`
    /// and any `*.openrouter.ai` subdomain (case-insensitive). Pinning
    /// this gate avoids accidental regressions where the production
    /// host detection drifts and silently disables the field.
    ///
    /// The detection itself is unit-tested exhaustively in
    /// `src/providers/mod.rs` (see
    /// `is_openrouter_api_base_matches_canonical_subdomains_and_case`).
    /// This test pins the integration: the production `new()` with a
    /// canonical OpenRouter URL must cache `is_openrouter = true`, so a
    /// subsequent `inject_provider_routing` actually injects.
    #[test]
    fn openrouter_host_detection_covers_subdomains_and_case() {
        let p = AnthropicProvider::new(
            "p".to_string(),
            secret_string("k"),
            "https://openrouter.ai/api/v1".to_string(),
            HashMap::new(),
            routing(&["Azure"], &[]),
            ThinkingWhenAbsent::Omit,
            reqwest::Client::new(),
        )
        .unwrap();
        assert_eq!(p.name(), "p");
        // The flag is private; the strongest public-surface check is
        // that `inject_provider_routing` actually mutates the body when
        // the production constructor detected an OpenRouter api_base.
        let mut body = json!({"model": "m", "messages": []});
        p.inject_provider_routing(&mut body);
        assert_eq!(body["provider"], json!({"ignore": ["Azure"]}));
    }

    // ─── K group: provider_allow (OpenRouter /v1/messages allowlist) ───────
    //
    // `provider_allow` is the allowlist half of the same `provider` object
    // `provider_ignore` writes (OpenRouter's wire field is `only`). Both
    // lists are forwarded verbatim into ONE `provider` key; the proxy
    // never computes their intersection locally.

    /// `provider_allow` + `is_openrouter=true` → wire body carries
    /// `provider: {only: [...]}`.
    #[tokio::test]
    async fn complete_injects_provider_only_for_openrouter() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "provider": {"only": ["DeepInfra"]}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "rewritten-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&[], &["DeepInfra"]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();
    }

    /// Both lists non-empty → a SINGLE `provider` object carrying both
    /// `only` and `ignore`. Captures the body rather than using
    /// `body_partial_json`, because subset matching cannot prove that the
    /// two sub-fields landed in the same object.
    #[tokio::test]
    async fn complete_injects_provider_only_and_ignore_together_for_openrouter() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() =
                    Some(serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({})));
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": "claude-model",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&["Azure"], &["DeepInfra", "Together"]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();

        let sent = captured.lock().unwrap().clone().expect("body captured");
        assert_eq!(
            sent["provider"],
            json!({
                "only": ["DeepInfra", "Together"],
                "ignore": ["Azure"]
            }),
            "both sub-fields must share one `provider` object"
        );
    }

    /// A routing block exercising every key, including explicit `false`
    /// values and string `max_price` entries.
    fn full_routing() -> ProviderRouting {
        ProviderRouting {
            only: Some(vec!["DeepInfra".to_string()]),
            ignore: Some(vec!["Azure".to_string()]),
            sort: Some(SortPreference::Config(SortConfig {
                by: Some(SortKey::Throughput),
                partition: Some(Partition::Model),
            })),
            order: Some(vec!["DeepInfra".to_string()]),
            allow_fallbacks: Some(false),
            require_parameters: Some(false),
            data_collection: Some(DataCollection::Deny),
            zdr: Some(true),
            enforce_distillable_text: Some(false),
            quantizations: Some(vec![Quantization::Fp8, Quantization::Int8]),
            max_price: Some(MaxPrice {
                prompt: Some("0.50".to_string()),
                completion: Some("1.5".to_string()),
                ..Default::default()
            }),
            preferred_min_throughput: Some(ThroughputCutoffs::Number(50.0)),
            preferred_max_latency: Some(LatencyCutoffs::Percentiles(PercentileMap {
                p90: Some(2.0),
                p99: Some(4.5),
                ..Default::default()
            })),
        }
    }

    /// Every `provider_routing` key must reach the wire inside ONE
    /// `provider` object, verbatim: `max_price` values stay strings,
    /// explicit `false` values survive serialization (field-omission is
    /// correctness in this repo — a vanished `allow_fallbacks: false`
    /// changes the upstream's behaviour), and `sort` keeps the object
    /// form.
    #[tokio::test]
    async fn complete_forwards_the_full_provider_routing_block() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() =
                    Some(serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({})));
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": "claude-model",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: Some(full_routing()),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();

        let sent = captured.lock().unwrap().clone().expect("body captured");
        assert_eq!(
            sent["provider"],
            json!({
                "only": ["DeepInfra"],
                "ignore": ["Azure"],
                "sort": {"by": "throughput", "partition": "model"},
                "order": ["DeepInfra"],
                "allow_fallbacks": false,
                "require_parameters": false,
                "data_collection": "deny",
                "zdr": true,
                "enforce_distillable_text": false,
                "quantizations": ["fp8", "int8"],
                "max_price": {"prompt": "0.50", "completion": "1.5"},
                "preferred_min_throughput": 50.0,
                "preferred_max_latency": {"p90": 2.0, "p99": 4.5}
            })
        );
    }

    /// OpenRouter's `/messages` accepts a client-supplied `provider`
    /// object; the config block must REPLACE it wholesale — no merging,
    /// no intersection, nothing of the client's policy may leak through.
    #[tokio::test]
    async fn a_client_supplied_provider_object_is_replaced_by_the_config_block() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() =
                    Some(serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({})));
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": "claude-model",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&["Azure"], &["DeepInfra"]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        // `provider` is not a typed field, so it lands in `extra`.
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 32,
            "stream": false,
            "messages": [{"role": "user", "content": "hello"}],
            "provider": {"only": ["ClientChoice"], "sort": "latency"}
        }))
        .unwrap();

        let _ = provider.complete(&req, &empty_rewrite()).await.unwrap();

        let sent = captured.lock().unwrap().clone().expect("body captured");
        assert_eq!(
            sent["provider"],
            json!({"only": ["DeepInfra"], "ignore": ["Azure"]}),
            "the config block must win outright: {sent}"
        );
    }

    /// `thinking_when_absent` and `provider_routing` write different
    /// top-level keys and must coexist in the same outbound body.
    #[tokio::test]
    async fn thinking_when_absent_and_provider_routing_coexist() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() =
                    Some(serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({})));
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": "claude-model",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&["Azure"], &[]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Disabled,
            http: reqwest::Client::new(),
        })
        .unwrap();

        // The request carries no `thinking` key, so the provider injects
        // `{"type":"disabled"}` — independently of the routing block.
        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();

        let sent = captured.lock().unwrap().clone().expect("body captured");
        assert_eq!(sent["thinking"], json!({"type": "disabled"}), "{sent}");
        assert_eq!(sent["provider"], json!({"ignore": ["Azure"]}), "{sent}");
    }

    /// A multi-entry `provider_allow` must reach the wire as a multi-entry
    /// `only` array, in config order, with nothing dropped.
    ///
    /// This uses EXACT array equality rather than `body_partial_json`,
    /// because subset matching treats `["DeepInfra"]` as satisfied by
    /// `["DeepInfra", "DigitalOcean", ...]` — a truncation bug that
    /// silently keeps only the first entry would still pass a
    /// single-element assertion.
    #[tokio::test]
    async fn complete_forwards_every_allow_list_entry_in_order() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() =
                    Some(serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({})));
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": "claude-model",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let allow = vec![
            "DeepInfra".to_string(),
            "DigitalOcean".to_string(),
            "CoreWeave".to_string(),
            "Phala".to_string(),
        ];
        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: Some(ProviderRouting {
                only: Some(allow.clone()),
                ..Default::default()
            }),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();

        let sent = captured.lock().unwrap().clone().expect("body captured");
        assert_eq!(
            sent["provider"]["only"],
            json!(["DeepInfra", "DigitalOcean", "CoreWeave", "Phala"]),
            "every provider_allow entry must be forwarded, in order — \
             a list that collapsed to its first entry would still satisfy \
             any subset/prefix assertion"
        );
    }

    /// Empty `provider_allow` + non-empty `provider_ignore` → the wire
    /// carries `provider: {ignore: [...]}` with NO `only` key.
    ///
    /// This is the must-not-regress path: ignore-only is the default shape
    /// for every existing user, so the extended helper must not start
    /// emitting a half-populated object when the allowlist is empty.
    /// `body_partial_json` alone cannot prove absence of `only` (subset
    /// matching tolerates the extra key), hence the body capture.
    #[tokio::test]
    async fn complete_empty_allow_still_injects_ignore() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                *captured_for_responder.lock().unwrap() =
                    Some(serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({})));
                ResponseTemplate::new(200).set_body_json(json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": "claude-model",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&["Inceptron"], &[]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();

        let sent = captured.lock().unwrap().clone().expect("body captured");
        assert_eq!(sent["provider"], json!({"ignore": ["Inceptron"]}));
        assert!(
            sent["provider"].get("only").is_none(),
            "empty provider_allow must not emit a `only` key, got: {}",
            sent["provider"]
        );
    }

    /// Both lists empty + `is_openrouter=true` → no `provider` key at all.
    /// Field-omission-is-correctness: never emit `"provider": {}`.
    #[tokio::test]
    async fn complete_omits_provider_field_when_allow_list_empty() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("provider"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "claude-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: None,
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();
    }

    /// Non-empty `provider_allow` + `is_openrouter=false` → no `provider`
    /// key. Extends the existing ignore-only non-OpenRouter coverage to
    /// the allowlist half: a strict Anthropic-compat backend would 400 on
    /// the unknown top-level field.
    #[tokio::test]
    async fn complete_omits_provider_field_when_allow_set_on_non_openrouter() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("provider"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "claude-model",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "deepseek".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&[], &["DeepInfra"]),
            force_openrouter: false,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&request(false), &empty_rewrite())
            .await
            .unwrap();
    }

    /// `provider_allow` must survive the strip-and-retry loop, exactly as
    /// `provider_ignore` does — `strip_thinking_blocks()` never touches the
    /// top-level `provider` key, so the allowlist still constrains the
    /// second attempt.
    #[tokio::test]
    async fn complete_provider_only_survives_thinking_strip_retry() {
        let captured: std::sync::Arc<std::sync::Mutex<Option<Value>>> =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured.clone();
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let counter_clone = counter.clone();
        let server = MockServer::start().await;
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
                    ResponseTemplate::new(200).set_body_json(json!({
                        "id": "msg_ok2",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "model": "claude-model",
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 1, "output_tokens": 1}
                    }))
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/v1", server.uri()),
            model_rewrite: HashMap::new(),
            routing: routing(&[], &["DeepInfra", "Together"]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let _ = provider
            .complete(&thinking_history_request(false), &empty_rewrite())
            .await
            .unwrap();
        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 2);

        let sent = captured
            .lock()
            .unwrap()
            .clone()
            .expect("second body captured");
        assert_eq!(
            sent["provider"],
            json!({"only": ["DeepInfra", "Together"]}),
            "provider.only must be present on the second (stripped) attempt"
        );
    }

    /// `provider_allow` must also be injected on the streaming path. The
    /// POST happens before the first byte reaches the client, so the gate
    /// behaviour must match `complete()`.
    #[tokio::test]
    async fn stream_injects_provider_only_for_openrouter() {
        let server = MockServer::start().await;
        let sse = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\"}\n\n",
            "event: ping\ndata: {\"type\":\"ping\"}\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "provider": {"only": ["DeepInfra"]}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "openrouter_ds".to_string(),
            api_key: secret_string("k"),
            api_base: server.uri(),
            model_rewrite: HashMap::new(),
            routing: routing(&[], &["DeepInfra"]),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();

        let output = provider
            .stream(&request(true), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            while let Some(_) = stream.next().await {}
        });
    }
    // ── thinking_when_absent: inject `disabled` when the request has
    //    no `thinking` field ────────────────────────────────────────
    //
    // Trigger is strictly ABSENCE (or explicit null). Claude Code's
    // main request sends `thinking: {"type":"adaptive"}` — rewriting
    // that to `disabled` would switch off the primary model's
    // reasoning, which is a semantic change, not a default
    // normalization. Explicit enabled/adaptive/disabled all pass
    // through untouched.

    /// Helper: build a request whose top-level `thinking` is whatever
    /// `raw` says (including `null` and "absent").
    fn request_with_thinking(raw: Option<serde_json::Value>) -> MessagesRequest {
        let mut v = json!({
            "model": "claude-model",
            "max_tokens": 32,
            "stream": false,
            "messages": [{"role": "user", "content": "hello"}]
        });
        match raw {
            Some(t) => v["thinking"] = t,
            None => {}
        }
        serde_json::from_value(v).unwrap()
    }

    /// Helper for the `effort_low` mode: each argument is `None`
    /// (field absent), `Some(Value::Null)` (explicit null) or a real
    /// value.
    fn request_with_thinking_and_output_config(
        thinking: Option<serde_json::Value>,
        output_config: Option<serde_json::Value>,
    ) -> MessagesRequest {
        let mut v = json!({
            "model": "claude-model",
            "max_tokens": 32,
            "stream": false,
            "messages": [{"role": "user", "content": "hello"}]
        });
        if let Some(t) = thinking {
            v["thinking"] = t;
        }
        if let Some(o) = output_config {
            v["output_config"] = o;
        }
        serde_json::from_value(v).unwrap()
    }

    fn provider_with_thinking_setting(
        server: &MockServer,
        setting: ThinkingWhenAbsent,
    ) -> AnthropicProvider {
        AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "qwen".to_string(),
            api_key: secret_string("k"),
            api_base: format!("{}/", server.uri()),
            model_rewrite: HashMap::new(),
            routing: None,
            force_openrouter: false,
            thinking_when_absent: setting,
            http: reqwest::Client::new(),
        })
        .unwrap()
    }

    fn ok_message_body() -> serde_json::Value {
        json!({
            "id": "msg_ok",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "model": "claude-model",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })
    }

    #[tokio::test]
    async fn complete_injects_thinking_disabled_when_absent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "disabled"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let out = provider
            .complete(&request_with_thinking(None), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(out, ProviderOutput::Json(v) => {
            assert_eq!(v["content"][0]["text"], "ok");
        });
    }

    /// An explicit `null` deserializes into `Option::is_none()` — the
    /// same absence condition. Must be covered by the same injection.
    #[tokio::test]
    async fn complete_injects_thinking_disabled_when_null() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "disabled"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let _ = provider
            .complete(&request_with_thinking(Some(Value::Null)), &empty_rewrite())
            .await
            .unwrap();
    }

    /// `adaptive` is what Claude Code actually sends for its main
    /// request. It must reach upstream UNCHANGED — rewriting it to
    /// `disabled` would turn off the primary model's reasoning.
    #[tokio::test]
    async fn complete_preserves_adaptive_thinking_verbatim() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "adaptive", "display": "omitted"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let _ = provider
            .complete(
                &request_with_thinking(Some(json!({"type": "adaptive", "display": "omitted"}))),
                &empty_rewrite(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn complete_preserves_enabled_thinking_verbatim() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "enabled", "budget_tokens": 4000}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let _ = provider
            .complete(
                &request_with_thinking(Some(json!({"type": "enabled", "budget_tokens": 4000}))),
                &empty_rewrite(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn complete_preserves_client_disabled_thinking_verbatim() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "disabled"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let _ = provider
            .complete(
                &request_with_thinking(Some(json!({"type": "disabled"}))),
                &empty_rewrite(),
            )
            .await
            .unwrap();
    }

    /// Explicit `omit` must leave the wire byte-identical to the
    /// pre-feature behavior — the `thinking` key must be ABSENT, not
    /// null, not disabled.
    #[tokio::test]
    async fn complete_omits_thinking_field_when_switch_is_off() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Omit);
        let _ = provider
            .complete(&request_with_thinking(None), &empty_rewrite())
            .await
            .unwrap();
    }

    /// Streaming path gets the same injection.
    #[tokio::test]
    async fn stream_injects_thinking_disabled_when_absent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "disabled"}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("event: message_start\ndata: {}\n\n", "text/event-stream"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let mut req = request_with_thinking(None);
        req.stream = true;
        let output = provider.stream(&req, &empty_rewrite()).await.unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            while let Some(_) = stream.next().await {}
        });
    }

    /// Streaming + switch off → `thinking` absent.
    #[tokio::test]
    async fn stream_omits_thinking_field_when_switch_is_off() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("event: message_start\ndata: {}\n\n", "text/event-stream"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Omit);
        let mut req = request_with_thinking(None);
        req.stream = true;
        let output = provider.stream(&req, &empty_rewrite()).await.unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            while let Some(_) = stream.next().await {}
        });
    }

    // ── thinking_when_absent: `effort_low` mode ─────────────────────
    //
    // MiniMax M3.1-Flash forces thinking on and 400s on
    // `thinking:{type:disabled}`, but honors `output_config.effort`
    // (default: max). This mode never sends `thinking` and injects
    // `output_config:{effort:"low"}` — only when the client sent
    // neither field.

    /// Both fields absent → inject `output_config:{effort:"low"}` and
    /// send NO `thinking` field (the upstream rejects it outright).
    #[tokio::test]
    async fn complete_injects_low_effort_when_absent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "output_config": {"effort": "low"}
            })))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let out = provider
            .complete(
                &request_with_thinking_and_output_config(None, None),
                &empty_rewrite(),
            )
            .await
            .unwrap();
        expect_variant!(out, ProviderOutput::Json(v) => {
            assert_eq!(v["content"][0]["text"], "ok");
        });
    }

    /// Explicit `null` for both fields is the same absence condition.
    #[tokio::test]
    async fn complete_injects_low_effort_when_both_null() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "output_config": {"effort": "low"}
            })))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let _ = provider
            .complete(
                &request_with_thinking_and_output_config(Some(Value::Null), Some(Value::Null)),
                &empty_rewrite(),
            )
            .await
            .unwrap();
    }

    /// A client-sent `output_config` is an explicit choice: never
    /// overwrite it, and do not inject `thinking` either.
    #[tokio::test]
    async fn complete_preserves_client_output_config_in_effort_mode() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "output_config": {"effort": "high"}
            })))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let _ = provider
            .complete(
                &request_with_thinking_and_output_config(None, Some(json!({"effort": "high"}))),
                &empty_rewrite(),
            )
            .await
            .unwrap();
    }

    /// A client-sent `thinking` (Claude Code's main request) blocks the
    /// effort injection too: `effort_low` is a normalization for
    /// requests that express no preference, not an override.
    #[tokio::test]
    async fn complete_preserves_thinking_in_effort_mode() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "adaptive"}
            })))
            .and(JsonFieldAbsent("output_config"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let _ = provider
            .complete(
                &request_with_thinking_and_output_config(Some(json!({"type": "adaptive"})), None),
                &empty_rewrite(),
            )
            .await
            .unwrap();
    }

    /// Streaming path gets the same injection.
    #[tokio::test]
    async fn stream_injects_low_effort_when_absent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "output_config": {"effort": "low"}
            })))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("event: message_start\ndata: {}\n\n", "text/event-stream"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let mut req = request_with_thinking_and_output_config(None, None);
        req.stream = true;
        let output = provider.stream(&req, &empty_rewrite()).await.unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            while let Some(_) = stream.next().await {}
        });
    }

    /// Explicit `omit` stays byte-identical to the pre-feature wire:
    /// neither `thinking` nor `output_config` may appear.
    #[tokio::test]
    async fn complete_omits_everything_when_switch_off() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("thinking"))
            .and(JsonFieldAbsent("output_config"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Omit);
        let _ = provider
            .complete(
                &request_with_thinking_and_output_config(None, None),
                &empty_rewrite(),
            )
            .await
            .unwrap();
    }

    // ── 400 fallback for the injected field ─────────────────────────
    //
    // An unknown third-party backend could reject `thinking` outright.
    // When WE injected it, drop it and retry once. When the CLIENT
    // sent it, never drop it — that would silently change the
    // client's request.

    /// 400 that blames the `thinking` parameter → retry once without
    /// the field, succeed.
    #[tokio::test]
    async fn complete_retries_without_injected_thinking_after_400() {
        let server = MockServer::start().await;
        // First call: body carries the injected field → 400.
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "disabled"}
            })))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "thinking: extra inputs are not permitted"}
            })))
            .expect(1)
            .mount(&server)
            .await;
        // Second call: field must be gone.
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let out = provider
            .complete(&request_with_thinking(None), &empty_rewrite())
            .await
            .unwrap();
        expect_variant!(out, ProviderOutput::Json(v) => {
            assert_eq!(v["id"], "msg_ok");
        });
    }

    /// A 400 that does NOT blame the `thinking` parameter must NOT
    /// trigger the rollback — the raw upstream error has to surface so
    /// genuine config errors aren't hidden.
    #[tokio::test]
    async fn complete_surfaces_unrelated_400_without_retry() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "max_tokens is too large: 999999"}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let err = match provider
            .complete(&request_with_thinking(None), &empty_rewrite())
            .await
        {
            Ok(_) => panic!("expected the upstream 400 to surface"),
            Err(e) => e,
        };
        expect_variant!(err, ProxyError::Upstream { status, body, .. } => {
            assert_eq!(status, 400);
            assert!(body.contains("max_tokens is too large"));
        });
    }

    /// When the CLIENT sent `thinking`, a 400 must never trigger the
    /// rollback path — the proxy must not silently drop a field the
    /// client asked for. (Here the client sent `adaptive`, the upstream
    /// blames the `thinking` param: still no retry.)
    #[tokio::test]
    async fn complete_does_not_strip_client_sent_thinking_on_400() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "adaptive"}
            })))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "thinking: unsupported value"}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let err = match provider
            .complete(
                &request_with_thinking(Some(json!({"type": "adaptive"}))),
                &empty_rewrite(),
            )
            .await
        {
            Ok(_) => panic!("expected the upstream 400 to surface"),
            Err(e) => e,
        };
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
    }

    /// Streaming: a 400 arrives before any SSE byte flows, so the
    /// rollback-and-retry is safe here (it does not violate the
    /// "no retry once streaming starts" contract).
    #[tokio::test]
    async fn stream_retries_without_injected_thinking_after_400() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": {"type": "disabled"}
            })))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "thinking: extra inputs are not permitted"}
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("event: message_start\ndata: {}\n\n", "text/event-stream"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::Disabled);
        let mut req = request_with_thinking(None);
        req.stream = true;
        let output = provider.stream(&req, &empty_rewrite()).await.unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            while let Some(_) = stream.next().await {}
        });
    }

    /// 400 that blames the injected `output_config.effort` → retry once
    /// without the field, succeed. Expected never to fire against
    /// MiniMax today; it exists so an upstream schema drift does not
    /// leak a 400 to the client.
    #[tokio::test]
    async fn complete_retries_without_injected_effort_after_400() {
        let server = MockServer::start().await;
        // First call: body carries the injected field → 400.
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "output_config": {"effort": "low"}
            })))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "output_config.effort is not supported"}
            })))
            .expect(1)
            .mount(&server)
            .await;
        // Second call: field must be gone (and no thinking appeared).
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("output_config"))
            .and(JsonFieldAbsent("thinking"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_message_body()))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let out = provider
            .complete(
                &request_with_thinking_and_output_config(None, None),
                &empty_rewrite(),
            )
            .await
            .unwrap();
        expect_variant!(out, ProviderOutput::Json(v) => {
            assert_eq!(v["id"], "msg_ok");
        });
    }

    /// When the CLIENT sent `output_config`, a 400 must never trigger
    /// the rollback — the proxy must not silently drop a field the
    /// client asked for.
    #[tokio::test]
    async fn complete_does_not_strip_client_effort_on_400() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "output_config": {"effort": "high"}
            })))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "output_config.effort: unsupported value"}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let err = match provider
            .complete(
                &request_with_thinking_and_output_config(None, Some(json!({"effort": "high"}))),
                &empty_rewrite(),
            )
            .await
        {
            Ok(_) => panic!("expected the upstream 400 to surface"),
            Err(e) => e,
        };
        expect_variant!(err, ProxyError::Upstream { status, body, .. } => {
            assert_eq!(status, 400);
            assert!(body.contains("unsupported value"));
        });
    }

    /// Streaming: same rollback for the injected effort field (a 400
    /// arrives before any SSE byte flows).
    #[tokio::test]
    async fn stream_retries_without_injected_effort_after_400() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "output_config": {"effort": "low"}
            })))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {"message": "Unknown parameter: output_config"}
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(JsonFieldAbsent("output_config"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("event: message_start\ndata: {}\n\n", "text/event-stream"),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = provider_with_thinking_setting(&server, ThinkingWhenAbsent::EffortLow);
        let mut req = request_with_thinking_and_output_config(None, None);
        req.stream = true;
        let output = provider.stream(&req, &empty_rewrite()).await.unwrap();
        expect_variant!(output, ProviderOutput::Stream(mut stream) => {
            while let Some(_) = stream.next().await {}
        });
    }

    fn rollback_provider() -> AnthropicProvider {
        AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "qwen".to_string(),
            api_key: secret_string("k"),
            api_base: "http://127.0.0.1:1".to_string(),
            model_rewrite: HashMap::new(),
            routing: None,
            force_openrouter: false,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap()
    }

    #[test]
    fn rollback_rejects_none_injection_even_on_matching_text() {
        let p = rollback_provider();
        let mut body = json!({"thinking": {"type": "disabled"}});
        let original = body.clone();
        assert!(!p.try_rollback_injected_param(
            InjectedParam::None,
            &mut body,
            RollbackAttempt {
                client_model: "m",
                attempt: 0,
                max_attempts: 1,
                status_code: 400,
                rejection_text: r#"{"error":{"message":"thinking: extra inputs are not permitted"}}"#,
            },
        ));
        assert_eq!(body, original);
    }

    #[test]
    fn rollback_thinking_disabled_removes_only_injected_key() {
        let p = rollback_provider();
        let mut body = json!({
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
            "custom": {"keep": true},
            "messages": [{"role": "user", "content": "hi"}],
        });
        assert!(p.try_rollback_injected_param(
            InjectedParam::ThinkingDisabled,
            &mut body,
            RollbackAttempt {
                client_model: "m",
                attempt: 0,
                max_attempts: 1,
                status_code: 400,
                rejection_text: r#"{"error":{"message":"thinking.type is not supported"}}"#,
            },
        ));
        assert!(body.get("thinking").is_none());
        assert_eq!(body["output_config"], json!({"effort": "high"}));
        assert_eq!(body["custom"], json!({"keep": true}));
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);

        let mut untouched = json!({"thinking": {"type": "disabled"}});
        assert!(!p.try_rollback_injected_param(
            InjectedParam::ThinkingDisabled,
            &mut untouched,
            RollbackAttempt {
                client_model: "m",
                attempt: 0,
                max_attempts: 1,
                status_code: 400,
                rejection_text: r#"{"error":{"message":"output_config is not supported"}}"#,
            },
        ));
        assert_eq!(untouched["thinking"], json!({"type": "disabled"}));
    }

    #[test]
    fn rollback_effort_low_removes_only_injected_key() {
        let p = rollback_provider();
        let mut body = json!({
            "output_config": {"effort": "low"},
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "custom": "keep",
        });
        assert!(p.try_rollback_injected_param(
            InjectedParam::EffortLow,
            &mut body,
            RollbackAttempt {
                client_model: "m",
                attempt: 0,
                max_attempts: 1,
                status_code: 400,
                rejection_text: r#"{"error":{"message":"Unknown parameter: output_config"}}"#,
            },
        ));
        assert!(body.get("output_config").is_none());
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 1024})
        );
        assert_eq!(body["custom"], json!("keep"));

        let mut untouched = json!({"output_config": {"effort": "low"}});
        assert!(!p.try_rollback_injected_param(
            InjectedParam::EffortLow,
            &mut untouched,
            RollbackAttempt {
                client_model: "m",
                attempt: 0,
                max_attempts: 1,
                status_code: 400,
                rejection_text: r#"{"error":{"message":"thinking: extra inputs are not permitted"}}"#,
            },
        ));
        assert_eq!(untouched["output_config"], json!({"effort": "low"}));
    }

    #[test]
    fn rollback_guards_and_non_object_body_preserve_retry_gate() {
        let p = rollback_provider();
        let text = r#"{"error":{"message":"thinking: extra inputs are not permitted"}}"#;
        let mut body = json!({"thinking": {"type": "disabled"}});
        assert!(!p.try_rollback_injected_param(
            InjectedParam::ThinkingDisabled,
            &mut body,
            RollbackAttempt {
                client_model: "m",
                attempt: 1,
                max_attempts: 1,
                status_code: 400,
                rejection_text: text,
            },
        ));
        assert!(!p.try_rollback_injected_param(
            InjectedParam::ThinkingDisabled,
            &mut body,
            RollbackAttempt {
                client_model: "m",
                attempt: 2,
                max_attempts: 1,
                status_code: 400,
                rejection_text: text,
            },
        ));
        assert!(!p.try_rollback_injected_param(
            InjectedParam::ThinkingDisabled,
            &mut body,
            RollbackAttempt {
                client_model: "m",
                attempt: 0,
                max_attempts: 1,
                status_code: 429,
                rejection_text: text,
            },
        ));
        assert!(!p.try_rollback_injected_param(
            InjectedParam::ThinkingDisabled,
            &mut body,
            RollbackAttempt {
                client_model: "m",
                attempt: 0,
                max_attempts: 1,
                status_code: 500,
                rejection_text: text,
            },
        ));
        assert_eq!(body["thinking"], json!({"type": "disabled"}));

        let mut non_object = json!([1, 2, 3]);
        let original = non_object.clone();
        assert!(p.try_rollback_injected_param(
            InjectedParam::ThinkingDisabled,
            &mut non_object,
            RollbackAttempt {
                client_model: "m",
                attempt: 1,
                max_attempts: 2,
                status_code: 400,
                rejection_text: text,
            },
        ));
        assert_eq!(non_object, original);
    }

    /// Unit-level guard for the effort-parameter 400 matcher.
    #[test]
    fn has_effort_param_error_requires_parameter_and_rejection() {
        // Real rejections.
        assert!(has_effort_param_error(
            r#"{"error":{"message":"output_config.effort is not supported"}}"#
        ));
        assert!(has_effort_param_error(
            r#"{"error":{"message":"Unknown parameter: 'output_config'"}}"#
        ));
        assert!(has_effort_param_error(
            r#"{"error":{"message":"Invalid value for effort: low"}}"#
        ));
        // Mentions effort/output_config but has no rejection verb.
        assert!(!has_effort_param_error(
            r#"{"error":{"message":"effort low not available, retry later"}}"#
        ));
        // A rejection verb but neither parameter name.
        assert!(!has_effort_param_error(
            r#"{"error":{"message":"max_tokens: extra inputs are not permitted"}}"#
        ));
        // Empty body.
        assert!(!has_effort_param_error(""));
    }

    /// Unit-level guard for the 400 matcher. The word "thinking" alone is
    /// not enough — a rejection verb must also be present — but the two
    /// tests together must cover the common upstream phrasings.
    #[test]
    fn has_thinking_param_error_requires_parameter_and_rejection() {
        // Real rejections.
        assert!(has_thinking_param_error(
            r#"{"error":{"message":"thinking: extra inputs are not permitted"}}"#
        ));
        assert!(has_thinking_param_error(
            r#"{"error":{"message":"Unknown parameter: 'thinking'"}}"#
        ));
        assert!(has_thinking_param_error(
            r#"{"error":{"message":"thinking.type is not supported"}}"#
        ));
        // Phrasings without quotes/colon around the name.
        assert!(has_thinking_param_error(
            r#"{"error":{"message":"thinking is not supported for this model"}}"#
        ));
        assert!(has_thinking_param_error(
            r#"{"error":{"message":"Invalid field: thinking"}}"#
        ));
        // Mentions thinking but is not about the parameter.
        assert!(!has_thinking_param_error(
            r#"{"error":{"message":"model not found"}}"#
        ));
        // The canonical cross-model error mentions thinking but has no
        // rejection verb — it must NOT arm this fallback.
        assert!(!has_thinking_param_error(
            r#"{"error":{"message":"The `content[].thinking` in the thinking mode must be passed back to the API."}}"#
        ));
        // Rejection but not about the thinking parameter.
        assert!(!has_thinking_param_error(
            r#"{"error":{"message":"max_tokens: extra inputs are not permitted"}}"#
        ));
        // Empty body.
        assert!(!has_thinking_param_error(""));
    }

    fn cloudflare_provider_error() -> Value {
        json!({
            "error": {
                "error_type": "invalid_request",
                "message": "Provider returned error",
                "type": "invalid_request_error"
            },
            "metadata": {
                "is_byok": false,
                "provider_name": "Cloudflare",
                "raw": "{\"errors\":[{\"message\":\"AiError: AiError: {\\\"error\\\":{\\\"message\\\":\\\"cannot pickle 'pydantic_core._pydantic_core.ValidatorIterator' object\\\",\\\"type\\\":\\\"BadRequestError\\\",\\\"param\\\":null,\\\"code\\\":400}} (uuid)\",\"code\":8007}],\"success\":false,\"result\":{},\"messages\":[]}"
            },
            "request_id": "gen-test-1",
            "type": "error"
        })
    }

    fn only_routing() -> ProviderRouting {
        ProviderRouting {
            only: Some(vec!["Cloudflare".to_string(), "DeepInfra".to_string()]),
            sort: Some(SortPreference::Name(SortKey::Throughput)),
            zdr: Some(true),
            allow_fallbacks: Some(true),
            preferred_min_throughput: Some(ThroughputCutoffs::Number(42.0)),
            ..Default::default()
        }
    }

    fn openrouter_provider(server: &MockServer, routing: ProviderRouting) -> AnthropicProvider {
        AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "or_ds".to_string(),
            api_key: secret_string("test-key"),
            api_base: format!("{}/v1", server.uri()),
            model_rewrite: HashMap::new(),
            routing: Some(routing),
            force_openrouter: true,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap()
    }

    fn provider_error_for(name: &str) -> Value {
        let mut body = cloudflare_provider_error();
        body["metadata"]["provider_name"] = json!(name);
        body
    }

    #[tokio::test]
    async fn complete_retries_without_the_failed_openrouter_provider() {
        let server = MockServer::start().await;
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_for_mock = bodies.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let mut seen = bodies_for_mock.lock().unwrap();
                seen.push(body);
                if seen.len() == 1 {
                    // Lower-case slug: removal must be case-insensitive.
                    ResponseTemplate::new(400)
                        .set_body_json(provider_error_for("cloudflare"))
                } else {
                    ResponseTemplate::new(200).set_body_json(ok_message_body())
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = openrouter_provider(&server, only_routing());
        let out = provider
            .complete(&request(false), &HashMap::new())
            .await
            .expect("retry should succeed");
        assert!(matches!(out, ProviderOutput::Json(_)));

        let seen = bodies.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(
            seen[0]["provider"]["only"],
            json!(["Cloudflare", "DeepInfra"])
        );
        assert_eq!(seen[1]["provider"]["only"], json!(["DeepInfra"]));
        assert_eq!(seen[1]["provider"]["sort"], json!("throughput"));
        assert_eq!(seen[1]["provider"]["zdr"], json!(true));
        assert_eq!(seen[1]["provider"]["allow_fallbacks"], json!(true));
        assert_eq!(
            seen[1]["provider"]["preferred_min_throughput"],
            json!(42.0)
        );
    }

    #[tokio::test]
    async fn complete_exhausts_the_openrouter_only_list() {
        let server = MockServer::start().await;
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let calls_for_mock = calls.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                calls_for_mock.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let name = body["provider"]["only"][0]
                    .as_str()
                    .unwrap_or("Cloudflare")
                    .to_string();
                ResponseTemplate::new(400).set_body_json(provider_error_for(&name))
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = openrouter_provider(&server, only_routing());
        let err = match provider.complete(&request(false), &HashMap::new()).await {
            Ok(_) => panic!("expected exhaustion"),
            Err(err) => err,
        };
        expect_variant!(err, ProxyError::OpenRouterProvidersExhausted { status, body, .. } => {
            assert_eq!(status, 400);
            assert!(body.contains("Provider returned error"));
        });
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn complete_does_not_retry_when_the_provider_name_is_not_in_only() {
        let server = MockServer::start().await;
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let calls_for_mock = calls.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |_req: &wiremock::Request| {
                calls_for_mock.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                ResponseTemplate::new(400).set_body_json(provider_error_for("Other"))
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = openrouter_provider(&server, only_routing());
        let err = match provider.complete(&request(false), &HashMap::new()).await {
            Ok(_) => panic!("expected a 400"),
            Err(err) => err,
        };
        expect_variant!(err, ProxyError::OpenRouterProviderError { status, body } => {
            assert_eq!(status, 400);
            assert!(body.contains("Provider returned error"));
        });
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn complete_retries_a_200_openrouter_error_envelope() {
        let server = MockServer::start().await;
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_for_mock = bodies.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let mut seen = bodies_for_mock.lock().unwrap();
                seen.push(body);
                if seen.len() == 1 {
                    ResponseTemplate::new(200).set_body_json(cloudflare_provider_error())
                } else {
                    ResponseTemplate::new(200).set_body_json(ok_message_body())
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = openrouter_provider(&server, only_routing());
        let out = provider
            .complete(&request(false), &HashMap::new())
            .await
            .expect("200 envelope retry should succeed");
        assert!(matches!(out, ProviderOutput::Json(_)));

        let seen = bodies.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1]["provider"]["only"], json!(["DeepInfra"]));
    }

    #[tokio::test]
    async fn stream_retries_before_the_first_sse_byte() {
        let server = MockServer::start().await;
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_for_mock = bodies.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let mut seen = bodies_for_mock.lock().unwrap();
                seen.push(body);
                if seen.len() == 1 {
                    ResponseTemplate::new(400).set_body_json(cloudflare_provider_error())
                } else {
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_string("event: message_stop\ndata: {}\n\n")
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let provider = openrouter_provider(&server, only_routing());
        let out = provider
            .stream(&request(true), &HashMap::new())
            .await
            .expect("retry should start the stream");
        assert!(matches!(out, ProviderOutput::Stream(_)));

        let seen = bodies.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1]["provider"]["only"], json!(["DeepInfra"]));
    }

    /// OpenRouter reports a **display name** ("Amazon Bedrock") where the
    /// config carries a **slug** ("amazon-bedrock"). A plain string
    /// comparison misses the entry, the removal silently does nothing and
    /// the retry never happens.
    #[tokio::test]
    async fn complete_removes_the_failed_provider_across_display_names_and_slugs() {
        let server = MockServer::start().await;
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_for_mock = bodies.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let mut seen = bodies_for_mock.lock().unwrap();
                seen.push(body);
                if seen.len() == 1 {
                    ResponseTemplate::new(400).set_body_json(provider_error_for("Amazon Bedrock"))
                } else {
                    ResponseTemplate::new(200).set_body_json(ok_message_body())
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let routing = ProviderRouting {
            only: Some(vec!["amazon-bedrock".to_string(), "DeepInfra".to_string()]),
            ..Default::default()
        };
        let provider = openrouter_provider(&server, routing);
        provider
            .complete(&request(false), &HashMap::new())
            .await
            .expect("retry should succeed");

        let seen = bodies.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1]["provider"]["only"], json!(["DeepInfra"]));
    }

    /// A tier variant of the failing provider ("deepinfra/fp8/priority")
    /// names the same provider as its base ("deepinfra") and has to go
    /// with it.
    #[tokio::test]
    async fn complete_removes_the_base_slug_of_a_failed_tier_variant() {
        let server = MockServer::start().await;
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_for_mock = bodies.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let mut seen = bodies_for_mock.lock().unwrap();
                seen.push(body);
                if seen.len() == 1 {
                    ResponseTemplate::new(400).set_body_json(provider_error_for("DeepInfra"))
                } else {
                    ResponseTemplate::new(200).set_body_json(ok_message_body())
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let routing = ProviderRouting {
            only: Some(vec![
                "deepinfra/fp8/priority".to_string(),
                "Phala".to_string(),
            ]),
            ..Default::default()
        };
        let provider = openrouter_provider(&server, routing);
        provider
            .complete(&request(false), &HashMap::new())
            .await
            .expect("retry should succeed");

        let seen = bodies.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1]["provider"]["only"], json!(["Phala"]));
    }

    /// `order` is the explicit candidate order. Leaving the failed
    /// provider in it would send the retry straight back to the endpoint
    /// that just failed.
    #[tokio::test]
    async fn complete_removes_the_failed_provider_from_the_order_list() {
        let server = MockServer::start().await;
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_for_mock = bodies.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let mut seen = bodies_for_mock.lock().unwrap();
                seen.push(body);
                if seen.len() == 1 {
                    ResponseTemplate::new(400).set_body_json(cloudflare_provider_error())
                } else {
                    ResponseTemplate::new(200).set_body_json(ok_message_body())
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let routing = ProviderRouting {
            only: Some(vec!["Cloudflare".to_string(), "DeepInfra".to_string()]),
            order: Some(vec!["Cloudflare".to_string(), "DeepInfra".to_string()]),
            ..Default::default()
        };
        let provider = openrouter_provider(&server, routing);
        provider
            .complete(&request(false), &HashMap::new())
            .await
            .expect("retry should succeed");

        let seen = bodies.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1]["provider"]["only"], json!(["DeepInfra"]));
        assert_eq!(seen[1]["provider"]["order"], json!(["DeepInfra"]));
    }

    /// The provider-removal retry has its own budget and must not spend
    /// the one retry the thinking-strip path is allowed: an OpenRouter
    /// provider error followed by a cross-model thinking 400 still has to
    /// strip and retry.
    #[tokio::test]
    async fn complete_keeps_the_thinking_retry_after_an_openrouter_removal() {
        let server = MockServer::start().await;
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_for_mock = bodies.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                let mut seen = bodies_for_mock.lock().unwrap();
                seen.push(body);
                match seen.len() {
                    1 => ResponseTemplate::new(400).set_body_json(cloudflare_provider_error()),
                    2 => ResponseTemplate::new(400).set_body_json(json!({
                        "error": {
                            "message": "The `content[].thinking` in the thinking mode must be passed back to the API."
                        }
                    })),
                    _ => ResponseTemplate::new(200).set_body_json(ok_message_body()),
                }
            })
            .expect(3)
            .mount(&server)
            .await;

        let req_with_thinking: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-model",
            "max_tokens": 64,
            "stream": false,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "sig"}
                ]}
            ]
        }))
        .unwrap();

        let provider = openrouter_provider(&server, only_routing());
        let out = provider
            .complete(&req_with_thinking, &HashMap::new())
            .await
            .expect("the thinking retry must survive the removal retry");
        assert!(matches!(out, ProviderOutput::Json(_)));

        let seen = bodies.lock().unwrap();
        assert_eq!(seen.len(), 3);
        // The removal happened on the first retry...
        assert_eq!(seen[1]["provider"]["only"], json!(["DeepInfra"]));
        // ...and the thinking blocks were stripped on the second one.
        let messages = seen[2]["messages"].as_array().unwrap();
        assert!(
            messages
                .iter()
                .all(|m| m["content"].as_array().map(|c| c.is_empty()).unwrap_or(true)),
            "the thinking block must be gone: {messages:?}"
        );
    }

    /// Only an OpenRouter endpoint produces the provider-side envelope.
    /// Another backend that answers with the same words keeps the ordinary
    /// 400 handling — the router must not treat it as an OpenRouter
    /// provider error.
    #[tokio::test]
    async fn complete_does_not_treat_a_non_openrouter_400_as_a_provider_error() {
        let server = MockServer::start().await;
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let calls_for_mock = calls.clone();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |_req: &wiremock::Request| {
                calls_for_mock.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                ResponseTemplate::new(400).set_body_json(cloudflare_provider_error())
            })
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new_for_test(AnthropicProviderTestInit {
            name: "plain".to_string(),
            api_key: secret_string("test-key"),
            api_base: format!("{}/v1", server.uri()),
            model_rewrite: HashMap::new(),
            routing: Some(only_routing()),
            force_openrouter: false,
            thinking_when_absent: ThinkingWhenAbsent::Omit,
            http: reqwest::Client::new(),
        })
        .unwrap();
        let err = match provider.complete(&request(false), &HashMap::new()).await {
            Ok(_) => panic!("expected a 400"),
            Err(err) => err,
        };
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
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
    use wiremock::matchers::{header, header_exists, method, path};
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

    fn provider(server: &MockServer, identity: OutboundIdentity) -> AnthropicProvider {
        let mut provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("router-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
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

    fn ok_body() -> serde_json::Value {
        json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "world"}],
            "model": "claude-model",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })
    }

    #[tokio::test]
    async fn the_user_agent_override_reaches_the_wire() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(HeaderVerbatim("user-agent", "omp/18.14.0"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(1)
            .mount(&server)
            .await;

        let identity =
            OutboundIdentity::from_parts("router", Some("omp/18.14.0"), None, &Default::default());
        let provider = provider(&server, identity);
        let output = provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();
        expect_variant!(output, ProviderOutput::Json(_) => {});
    }

    #[tokio::test]
    async fn the_client_session_sentinel_reaches_the_wire_per_conversation() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(HeaderVerbatim("x-opencode-session", "conv-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(1)
            .mount(&server)
            .await;

        let identity = OutboundIdentity::from_parts(
            "router",
            None,
            None,
            &[("x-opencode-session".to_string(), "client-session".to_string())]
                .into_iter()
                .collect(),
        );
        let provider = provider(&server, identity);
        let mut req = request();
        req.client_session = Some("conv-1".to_string());
        let output = provider.complete(&req, &HashMap::new()).await.unwrap();
        expect_variant!(output, ProviderOutput::Json(_) => {});
    }

    #[tokio::test]
    async fn without_an_override_the_global_user_agent_reaches_the_wire() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(HeaderVerbatim("user-agent", "global/1.0"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(1)
            .mount(&server)
            .await;

        // The client carries the global default; the provider adds nothing.
        let client =
            crate::proxy_client::build_client(&crate::config::ProxyConfig::default(), "global/1.0")
                .unwrap();
        let mut provider = AnthropicProvider::new(
            "router".to_string(),
            secret_string("router-key"),
            server.uri(),
            HashMap::new(),
            None,
            ThinkingWhenAbsent::Omit,
            client,
        )
        .unwrap();
        provider.set_outbound_identity(OutboundIdentity::default());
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
            .and(path("/v1/messages"))
            .and(header("http-referer", "https://omp.sh/"))
            .and(header("x-title", "omp"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(1)
            .mount(&server)
            .await;

        let identity = OutboundIdentity::from_parts(
            "router",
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
            .and(path("/v1/messages"))
            .and(HeaderAbsent("http-referer"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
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

    #[tokio::test]
    async fn the_per_request_id_differs_between_outbound_requests() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header_exists("x-client-request-id"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(2)
            .mount(&server)
            .await;

        let identity = OutboundIdentity::from_parts(
            "router",
            None,
            None,
            &headers(&[("x-client-request-id", "auto-request")]),
        );
        let provider = provider(&server, identity);
        provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();
        provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();

        let requests = server.received_requests().await.unwrap();
        let first = requests[0].headers.get("x-client-request-id").unwrap();
        let second = requests[1].headers.get("x-client-request-id").unwrap();
        assert_ne!(
            first, second,
            "auto-request must produce a fresh id per request"
        );
    }

    #[tokio::test]
    async fn the_stable_id_is_the_same_across_requests() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header_exists("x-session"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(2)
            .mount(&server)
            .await;

        let identity =
            OutboundIdentity::from_parts("router", None, None, &headers(&[("x-session", "auto")]));
        let provider = provider(&server, identity);
        provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();
        provider
            .complete(&request(), &HashMap::new())
            .await
            .unwrap();

        let requests = server.received_requests().await.unwrap();
        let first = requests[0].headers.get("x-session").unwrap();
        let second = requests[1].headers.get("x-session").unwrap();
        assert_eq!(first, second, "auto must produce one id per provider");
    }
}
