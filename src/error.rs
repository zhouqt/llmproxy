use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
// Anonymous import: the `Error` name is taken by `thiserror::Error`, but
// the trait is needed for `reqwest::Error::source()` in
// `transport_failure_message`.
use std::error::Error as _;
use thiserror::Error;

use crate::conversion::util::SchemaError;
use crate::cooldown_hints::RecoveryHint;
use crate::router::RouteStep;

#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("provider not found: {0}")]
    ProviderNotFound(String),

    #[error("no provider available for model {model} (cooling down or locally throttled)")]
    AllProvidersCoolingDown {
        model: String,
        /// Every step taken before giving up — each entry is a
        /// `RouteStep::LocalSkip` (cooldown, model_rewrite miss, or
        /// local rate-limit throttle; no upstream call fired for this
        /// chain entry) or an upstream `Failed`.
        /// Populated by `Router::complete`/`stream` at the terminal arm
        /// so the `fail_reason=` log field, the `/admin/usage` row and
        /// the response header can all be derived from it. A chain of
        /// length > 0 always pushes at least one step before reaching
        /// this arm; an empty chain leaves this field empty and the
        /// terminal label defaults to `cooldown`.
        attempts: Vec<RouteStep>,
        /// `Retry-After` hint (seconds) for the caller. `None` means
        /// every candidate provider was skipped locally — cooldown,
        /// rate-limit throttle, model_rewrite miss, or an unknown name
        /// — but no further information is available (e.g. the chain
        /// has no known providers); `Some(0)` is reserved for "retry
        /// immediately" and is not currently produced.
        retry_after_secs: Option<u64>,
    },

    /// Every candidate provider either failed an upstream call or was
    /// skipped locally; `attempts` records the upstream attempts that
    /// actually fired (used to populate the `x-llmproxy-failed-providers`
    /// header), and `last` is the most recent upstream error so the
    /// caller can see the real cause instead of a generic
    /// "no provider available" message.
    #[error("all providers failed for model {model}: last error: {last}")]
    AllProvidersFailed {
        model: String,
        attempts: Vec<RouteStep>,
        #[source]
        last: Box<ProxyError>,
    },

    #[error("upstream error: status={status}, body={body}")]
    Upstream {
        status: u16,
        body: String,
        /// Explicit upstream recovery time parsed from the response
        /// headers/body; consumed by the router when it records a
        /// cooldown. Never rendered to the client.
        recovery: Option<RecoveryHint>,
    },

    /// An actionable, proxy-authored error: the client's conversation
    /// carries an assistant thinking block, but the chosen upstream
    /// model cannot accept one (a cross-model thinking-signature
    /// mismatch on a streaming request, where retrying is not possible).
    ///
    /// Rendered like `Upstream` — `body` is a ready-made Anthropic error
    /// envelope — but deliberately **outside** the cooldown and
    /// model-unsupported classification: the provider answered, and the
    /// answer is "reconfigure the fallback chain", not "try the next
    /// provider". Routing this as `Upstream { status: 400, .. }` made
    /// `is_model_unsupported` match the `thinking_not_supported` marker
    /// in the envelope, cool the provider down for 60 s and fail over,
    /// so the client never saw the guidance.
    #[error("thinking is not supported by the upstream for this model")]
    ThinkingNotSupported { body: String },

    /// Every candidate inside one OpenRouter provider was rejected with a
    /// provider-side error and the provider-internal `only` list is now
    /// exhausted. The router benches the provider (the model's normal
    /// `cooldown_seconds`) and advances to the next chain entry; the
    /// carried status/body are the last upstream error, kept for logs and
    /// for `expose_upstream_details`.
    #[error("OpenRouter providers exhausted after provider-side errors: status={status}, body={body}")]
    OpenRouterProvidersExhausted {
        status: u16,
        body: String,
        recovery: Option<RecoveryHint>,
    },

    /// OpenRouter's wrapper for "the provider it routed to returned an
    /// error", with **no** provider left to drop from the `only` list
    /// (or no `only` list at all).
    ///
    /// A dedicated variant, not a plain `Upstream { status: 400 }`: only
    /// an OpenRouter endpoint produces this envelope, and the router
    /// must be able to tell it apart from an ordinary 400 without
    /// matching on the body shape — another backend that happens to
    /// answer with the same words keeps the normal 400 handling (a
    /// client error that surfaces, or a model-unsupported error that
    /// benches the provider).
    ///
    /// It is not cooldownable: the OpenRouter endpoint itself is
    /// healthy, only the provider behind it failed. The router records
    /// the attempt and advances to the next chain entry.
    #[error("OpenRouter provider error: status={status}, body={body}")]
    OpenRouterProviderError { status: u16, body: String },

    /// Explicitly marks an error whose message is upstream text.
    ///
    /// `Other` carries both purely client-side errors (e.g. "copilot bootstrap
    /// already in progress") and errors that carry an upstream hint (a Copilot
    /// token refresh failure, a GitHub device-flow response body); collapsing
    /// the two would cost usability. So every error that really does carry
    /// upstream text uses this variant, which `without_upstream_details()` /
    /// `client_message(false)` genericise; a client-side `Other` stays readable.
    ///
    /// Unlike `Upstream` it takes no part in the cooldown decision and carries
    /// no status meaning: it says what the upstream *said*, not what it answered.
    #[error("{message}")]
    UpstreamText { message: String },

    #[error("authentication failed")]
    Unauthorized,

    #[error("bad request: {0}")]
    BadRequest(String),

    /// The inbound request body exceeded the configured limit
    /// (`server.max_request_bytes`).
    ///
    /// This is a client-side problem, not an upstream one: the request
    /// was rejected before it was ever forwarded, so it must not be
    /// genericised by `without_upstream_details()` and must not take
    /// part in the cooldown decision.
    ///
    /// The status is 413 (Payload Too Large), not 400: the body was
    /// well-formed, it was simply too big. Before this variant existed
    /// the extractor mapped *every* rejection to 400, which flattened
    /// axum's native 413 into a generic "bad request" and hid the
    /// real cause from the client.
    #[error("request body too large{}", limit_bytes.map(|l| format!(": limit is {l} bytes")).unwrap_or_default())]
    PayloadTooLarge { limit_bytes: Option<usize> },

    /// Router-side all-unmappable terminal: every chain entry was
    /// excluded by `model_rewrite`, so no upstream call could fire.
    /// Carries `attempts` so the header/log/UsageRecord paths can
    /// share the same shape as `AllProvidersFailed`.
    #[error("{message}")]
    RouterBadRequest {
        message: String,
        attempts: Vec<RouteStep>,
    },

    /// A schema that cannot be strictified for OpenAI strict mode
    /// (external URI `$ref`, circular `$ref`) is a client-side request
    /// problem — surface it as a 400 rather than forwarding a schema the
    /// upstream will reject.
    #[error(transparent)]
    Schema(#[from] SchemaError),

    /// The provider does not implement the OpenAI Responses protocol
    /// (it only speaks Anthropic Messages). The provider trait's default
    /// `responses_complete`/`responses_stream` return this so every
    /// provider that does not override them is skipped automatically.
    ///
    /// This never reaches a client on its own: the router turns it into a
    /// `LocalSkip` (protocol skip), moves to the next provider in the
    /// chain, and records no cooldown — the provider is healthy, it just
    /// speaks a different protocol.
    #[error("provider does not support the OpenAI Responses protocol")]
    ResponsesProtocolUnsupported,

    /// The provider does not implement the OpenAI Chat Completions
    /// protocol (it speaks Anthropic Messages, or only the Responses
    /// API). The provider trait's default `chat_complete`/`chat_stream`
    /// return this so every provider that does not override them is
    /// skipped automatically.
    ///
    /// This never reaches a client on its own: the router turns it into a
    /// `LocalSkip` (protocol skip), moves to the next provider in the
    /// chain, and records no cooldown — the provider is healthy, it just
    /// speaks a different protocol.
    #[error("provider does not support the OpenAI Chat Completions protocol")]
    ChatProtocolUnsupported,

    /// The provider does not implement the Jev / TypeSafe System One
    /// protocol (it speaks one of the LLM dialects). The provider trait's
    /// default `systemone_complete` returns this so every provider that
    /// does not override it is skipped automatically.
    ///
    /// This never reaches a client on its own: the router turns it into a
    /// `LocalSkip` (protocol skip), moves to the next provider in the
    /// chain, and records no cooldown — the provider is healthy, it just
    /// speaks a different protocol.
    #[error("provider does not support the Jev System One protocol")]
    SystemOneProtocolUnsupported,

    /// Local validation failure of a System One request, rendered in the
    /// upstream's 422 shape (`{"detail":[{loc,msg,type}]}`).
    ///
    /// The official API distinguishes 400 (request-rule violations) from
    /// 422 (body validation), and its SDKs map the two to different
    /// exception classes. `ProxyError::BadRequest` is always 400, so schema
    /// failures on this route need a variant whose `status_code()` is 422.
    #[error("request validation failed")]
    SystemOneValidation { detail: Vec<serde_json::Value> },

    /// The inbound request cannot be expressed in the target provider's
    /// protocol (e.g. an OpenAI Responses request carrying
    /// `previous_response_id` or an input item the Chat Completions
    /// conversion cannot represent).
    ///
    /// A skip, not a failure: the router moves to the next provider,
    /// records no cooldown and spends no retry budget — the provider did
    /// nothing wrong. The `detail` names the unsupported piece (never
    /// any credential material).
    #[error("request cannot be converted to the provider's protocol: {detail}")]
    RequestNotConvertible { detail: String },

    #[error("internal error: {0}")]
    Internal(String),

    /// A transport failure: the upstream never answered (DNS, refused
    /// connection, TLS, timeout). The `Display` walks reqwest's source
    /// chain down to the real fault (`upstream transport failure to
    /// api.example.com: Connection refused (os error 111)`) instead of
    /// reqwest's own reason-free "error sending request for url (…)" —
    /// see [`transport_failure_message`]. The endpoint host IS part of
    /// the message (the operator reads the domain from the log and the
    /// client's error), but the path, query and userinfo are not; the
    /// log path redacts URLs down to `scheme://host` for the same
    /// reason. `without_upstream_details()` genericises the variant as
    /// before.
    #[error("{}", transport_failure_message(.0))]
    Http(#[from] reqwest::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Yaml(#[from] serde_saphyr::Error),

    /// Any other error: the catch-all.
    ///
    /// Note: **do not** put an error that carries upstream text in here -- an
    /// error that says what the upstream said uses `UpstreamText`, so it is
    /// genericised when `expose_upstream_details=false`. What is left in `Other`
    /// is purely client-side / proxy-side text (local file-path errors, ...).
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// reqwest's `Display` for a failed send prints only "error sending
/// request for url (…)" — the actual fault (DNS failure, refused
/// connection, TLS, timeout) lives in the error's `source()` chain,
/// which `Display` never shows. Walk to the innermost source so the
/// cooldown warn, the attempt log and the client's 502 name the fault
/// instead of a reason-free sentence, and name the endpoint host so the
/// line says WHERE the request died. The path, the query string and any
/// userinfo are deliberately left out — `summarize_for_log` applies the
/// same rule to URLs that do appear in logged bodies.
pub(crate) fn transport_failure_message(e: &reqwest::Error) -> String {
    let mut cause = e.to_string();
    let mut source = e.source();
    while let Some(err) = source {
        cause = err.to_string();
        source = err.source();
    }
    match e.url().and_then(url_host_hint) {
        Some(host) => format!("upstream transport failure to {host}: {cause}"),
        None => format!("upstream transport failure: {cause}"),
    }
}

/// `host[:port]` for a URL, with the port only when it is explicit (a
/// default `:443` adds noise, not information). `None` for URLs without
/// a host, which callers render host-less.
fn url_host_hint(u: &reqwest::Url) -> Option<String> {
    let host = u.host_str()?;
    Some(match u.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_string(),
    })
}

impl ProxyError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            ProxyError::Unauthorized => StatusCode::UNAUTHORIZED,
            ProxyError::BadRequest(_) => StatusCode::BAD_REQUEST,
            ProxyError::SystemOneValidation { .. } => StatusCode::UNPROCESSABLE_ENTITY,
            ProxyError::PayloadTooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            ProxyError::RouterBadRequest { .. } => StatusCode::BAD_REQUEST,
            ProxyError::ProviderNotFound(_) => StatusCode::NOT_FOUND,
            ProxyError::AllProvidersCoolingDown { .. } => StatusCode::SERVICE_UNAVAILABLE,
            ProxyError::AllProvidersFailed { .. } => StatusCode::BAD_GATEWAY,
            ProxyError::Upstream { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY)
            }
            // The proxy authored this one; its envelope is always 400.
            ProxyError::ThinkingNotSupported { .. } => StatusCode::BAD_REQUEST,
            // Every OpenRouter endpoint rejected the request; this is a
            // gateway failure, not the client's 400. The carried status is
            // the last upstream status and is kept for logs.
            ProxyError::OpenRouterProvidersExhausted { .. } => StatusCode::BAD_GATEWAY,
            // The upstream's own status (400 for the provider-side
            // envelope): the client is not to blame, but the failure is
            // the upstream's, not the proxy's.
            ProxyError::OpenRouterProviderError { status, .. } => {
                StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY)
            }
            // 500 like `Other` / `Internal`: the error says what the upstream
            // said, not what status it answered with.
            ProxyError::UpstreamText { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            // The upstream never answered (DNS, refused connection,
            // TLS, timeout): a gateway failure, not a proxy fault.
            ProxyError::Http(_) => StatusCode::BAD_GATEWAY,
            ProxyError::Schema(_) => StatusCode::BAD_REQUEST,
            // Defensive only: the router consumes this as a protocol skip
            // before any response is built.
            ProxyError::RequestNotConvertible { .. } => StatusCode::BAD_REQUEST,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn is_cooldownable(&self) -> bool {
        match self {
            ProxyError::Upstream { status, .. } => {
                matches!(*status, 401 | 402 | 404 | 408 | 429) || *status >= 500
            }
            // `UpstreamText` carries no status and takes no part in cooldown.
            _ => false,
        }
    }

    /// Per-provider failure records for the `x-llmproxy-failed-providers`
    /// header. Returns `None` for errors that didn't actually go through
    /// the router (e.g. malformed JSON, bad request shape).
    pub fn failed_providers_header(&self) -> Option<String> {
        match self {
            ProxyError::AllProvidersFailed { attempts, .. } => {
                Some(format_attempts_header(attempts))
            }
            _ => None,
        }
    }

    /// The generic body a client sees when the deployment does not
    /// expose upstream details.
    ///
    /// Shaped like an Anthropic error object so the client parses it
    /// with the same code path it uses for every other error.
    pub const GENERIC_UPSTREAM_BODY: &'static str =
        r#"{"type":"error","error":{"type":"upstream_error","message":"upstream request failed"}}"#;

    /// The generic message used in an in-stream `event: error` when the
    /// deployment does not expose upstream details.
    pub const GENERIC_UPSTREAM_MESSAGE: &'static str = "upstream request failed";

    /// Strip the upstream body from this error.
    ///
    /// Used when `server.expose_upstream_details` is `false`: the
    /// client gets the status code and a generic message, but not the
    /// upstream's own error text (which can carry account, quota and
    /// backend details). The logs and the `/admin/usage` rows keep the
    /// full detail — they are read by the operator, not by the client.
    ///
    /// `AllProvidersFailed` collapses into the plain upstream error, so
    /// the `x-llmproxy-failed-providers` header (which names the
    /// failing backends) disappears with it.
    ///
    /// `UpstreamText` is the marker for "this really does carry upstream text"
    /// (see its definition); `Http` (whose Display names the transport fault)
    /// and `Internal` (which may hold upstream response parsing details) are
    /// genericised too. A client-side `Other` (e.g. "copilot bootstrap already
    /// in progress") stays as it is: it is about the client/proxy, not the upstream.
    pub fn without_upstream_details(self) -> Self {
        match self {
            ProxyError::Upstream { status, .. } => ProxyError::Upstream {
                status,
                body: Self::GENERIC_UPSTREAM_BODY.to_string(),
                recovery: None,
            },
            ProxyError::OpenRouterProvidersExhausted { status, .. } => {
                ProxyError::OpenRouterProvidersExhausted {
                    status,
                    body: Self::GENERIC_UPSTREAM_BODY.to_string(),
                    recovery: None,
                }
            }
            ProxyError::OpenRouterProviderError { status, .. } => {
                ProxyError::OpenRouterProviderError {
                    status,
                    body: Self::GENERIC_UPSTREAM_BODY.to_string(),
                }
            }
            ProxyError::AllProvidersFailed { last, .. } => {
                // Keep the status the client would have seen today (the
                // last upstream error's status), drop everything else.
                let status = last.status_code().as_u16();
                ProxyError::Upstream {
                    status,
                    body: Self::GENERIC_UPSTREAM_BODY.to_string(),
                    recovery: None,
                }
            }
            // Carries upstream text: replace it with the generic wording.
            ProxyError::UpstreamText { .. } => ProxyError::UpstreamText {
                message: Self::GENERIC_UPSTREAM_MESSAGE.to_string(),
            },
            // Carries transport detail (the walked root cause); the
            // generic wording replaces it wholesale.
            ProxyError::Http(_) => ProxyError::UpstreamText {
                message: Self::GENERIC_UPSTREAM_MESSAGE.to_string(),
            },
            // Proxy-authored, but the friendly message embeds a snippet
            // of the upstream body; keep the variant (and its 400) and
            // drop the text.
            ProxyError::ThinkingNotSupported { .. } => ProxyError::ThinkingNotSupported {
                body: r#"{"type":"error","error":{"type":"thinking_not_supported","message":"thinking is not supported by the upstream for this model"}}"#
                    .to_string(),
            },
            // An internal error may hold upstream response parsing details.
            ProxyError::Internal(_) => ProxyError::UpstreamText {
                message: Self::GENERIC_UPSTREAM_MESSAGE.to_string(),
            },
            other => other,
        }
    }

    /// The message a client may see for this error.
    ///
    /// With upstream details exposed this is the error's own `Display`
    /// (which embeds the upstream body for upstream errors); without
    /// them it is the generic wording.
    pub fn client_message(&self, expose_upstream_details: bool) -> String {
        if expose_upstream_details {
            return self.to_string();
        }
        match self {
            // Only the variants that carry upstream text (or the upstream URL) are
            // replaced; errors about the request shape are backend-agnostic and readable.
            ProxyError::Upstream { .. }
            | ProxyError::OpenRouterProvidersExhausted { .. }
            | ProxyError::OpenRouterProviderError { .. }
            | ProxyError::AllProvidersFailed { .. }
            | ProxyError::UpstreamText { .. }
            | ProxyError::Http(_)
            | ProxyError::Internal(_)
            | ProxyError::ThinkingNotSupported { .. } => {
                Self::GENERIC_UPSTREAM_MESSAGE.to_string()
            }
            other => other.to_string(),
        }
    }
}

fn format_attempts_header(attempts: &[RouteStep]) -> String {
    crate::router::format_attempts_header(attempts, None).unwrap_or_default()
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> Response {
        let status = self.status_code();

        if let ProxyError::AllProvidersFailed { attempts, last, .. } = self {
            // Defer to the wrapped upstream error for status & body, but
            // tack the per-provider failure summary onto the response so
            // operators can see which providers actually returned errors
            // (the upstream body only shows the *last* attempt's status).
            let mut resp = last.into_response();
            if !attempts.is_empty() {
                if let Ok(v) = format_attempts_header(&attempts).parse() {
                    resp.headers_mut().insert("x-llmproxy-failed-providers", v);
                }
            }
            return resp;
        }

        if let ProxyError::Upstream { body, .. } | ProxyError::ThinkingNotSupported { body } = &self
        {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) {
                return (status, Json(parsed)).into_response();
            }
            return (status, body.clone()).into_response();
        }

        if let ProxyError::OpenRouterProvidersExhausted { body, .. }
        | ProxyError::OpenRouterProviderError { body, .. } = &self
        {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) {
                return (status, Json(parsed)).into_response();
            }
            return (status, body.clone()).into_response();
        }

        let body = json!({
            "type": "error",
            "error": {
                "type": status.canonical_reason().unwrap_or("error"),
                "message": self.to_string(),
            }
        });

        // Surface `Retry-After` for the all-cooldown case so clients can
        // back off instead of retrying into another cooldown window. The
        // header value is the soonest-expiring cooldown remaining (in
        // whole seconds, rounded up); we deliberately don't include it
        // for the "no known providers" sub-case (retry_after_secs = None)
        // because there's nothing meaningful to wait for.
        let mut resp = (status, Json(body)).into_response();
        if let ProxyError::AllProvidersCoolingDown {
            retry_after_secs: Some(secs),
            ..
        } = &self
        {
            if let Ok(v) = secs.to_string().parse() {
                resp.headers_mut().insert("retry-after", v);
            }
        }
        resp
    }
}

pub type Result<T> = std::result::Result<T, ProxyError>;

/// An error rendered in the OpenAI error envelope.
///
/// The client-facing `/v1/responses` route speaks OpenAI, not Anthropic:
/// a client that parses errors with the OpenAI SDK expects
/// `{"error":{"message","type","code","param"}}` and nothing else. The
/// Anthropic-shaped body `ProxyError::into_response` produces would
/// break that parser, so the route renders through this type instead.
///
/// `expose` mirrors `server.expose_upstream_details`. With `false`, the
/// upstream's own wording never reaches the client — not even the
/// upstream body, which on this route is whatever the *upstream*
/// returned (a Responses body for a Responses upstream, a Chat body for
/// a Chat upstream). The operator keeps the full detail in the logs and
/// in `/admin/usage`.
#[derive(Debug)]
pub struct OpenAiError {
    pub err: ProxyError,
    pub expose: bool,
}

impl OpenAiError {
    pub fn new(err: ProxyError, expose: bool) -> Self {
        Self { err, expose }
    }
}

/// The OpenAI error envelope for a message/kind/code triple.
///
/// Shared by the error renderer and the auth middleware, which builds
/// its own 401/429 envelopes for the `/v1/responses` route.
pub fn openai_error_envelope(message: &str, kind: &str, code: Option<&str>) -> serde_json::Value {
    json!({
        "error": {
            "message": message,
            "type": kind,
            "code": code,
            "param": null,
        }
    })
}

/// The OpenAI status code for an error.
///
/// Same as [`ProxyError::status_code`] except for the two variants that
/// carry upstream text without a status of their own: on the Responses
/// route they are gateway failures (502), not proxy failures (500).
fn openai_status(err: &ProxyError) -> StatusCode {
    match err {
        ProxyError::UpstreamText { .. } | ProxyError::Http(_) => StatusCode::BAD_GATEWAY,
        other => other.status_code(),
    }
}

/// The OpenAI `type` / `code` pair for an error.
fn openai_error_kind(err: &ProxyError) -> (&'static str, serde_json::Value) {
    match err {
        ProxyError::Unauthorized => ("invalid_request_error", json!("invalid_api_key")),
        ProxyError::PayloadTooLarge { .. } => {
            ("invalid_request_error", json!("request_too_large"))
        }
        ProxyError::BadRequest(_)
        | ProxyError::RouterBadRequest { .. }
        | ProxyError::RequestNotConvertible { .. }
        | ProxyError::Schema(_) => ("invalid_request_error", serde_json::Value::Null),
        ProxyError::AllProvidersCoolingDown { .. } => {
            ("server_error", json!("service_unavailable"))
        }
        ProxyError::AllProvidersFailed { .. }
        | ProxyError::Upstream { .. }
        | ProxyError::OpenRouterProvidersExhausted { .. }
        | ProxyError::OpenRouterProviderError { .. }
        | ProxyError::UpstreamText { .. }
        | ProxyError::Http(_) => ("api_error", serde_json::Value::Null),
        _ => ("server_error", serde_json::Value::Null),
    }
}

/// Build the OpenAI error envelope for a mid-stream failure frame.
///
/// Reuses the same kind/code classification and exposure rule as the HTTP
/// renderer, so a synthetic `data: {"error":…}` chunk and an
/// `OpenAiError` response describe the same failure the same way.
pub(crate) fn openai_stream_error_envelope(
    err: &ProxyError,
    expose: bool,
) -> serde_json::Value {
    let (kind, code) = openai_error_kind(err);
    openai_error_envelope(&err.client_message(expose), kind, code.as_str())
}

impl IntoResponse for OpenAiError {
    fn into_response(self) -> Response {
        // The failed-providers header names the backends that actually
        // failed; the body of an `AllProvidersFailed` is the wrapped
        // error's.
        if let ProxyError::AllProvidersFailed { attempts, last, .. } = self.err {
            let mut resp = OpenAiError {
                err: *last,
                expose: self.expose,
            }
            .into_response();
            // The header names the backends that failed — deployment
            // topology. It exists only when the deployment chose to
            // expose upstream details (this route must not
            // reuse the Anthropic-shaped `without_upstream_details`,
            // which would also rewrite an `Internal` 500 into a 502).
            if self.expose && !attempts.is_empty() {
                if let Ok(v) = format_attempts_header(&attempts).parse() {
                    resp.headers_mut().insert("x-llmproxy-failed-providers", v);
                }
            }
            return resp;
        }

        // With upstream details exposed, the upstream body is passed
        // through verbatim — it is the upstream's own error shape and
        // the operator asked for it.
        if let ProxyError::Upstream { body, .. } = &self.err {
            if self.expose {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) {
                    return (openai_status(&self.err), Json(parsed)).into_response();
                }
                let envelope = openai_error_envelope(body, "api_error", None);
                return (openai_status(&self.err), Json(envelope)).into_response();
            }
        }

        let (kind, code) = openai_error_kind(&self.err);
        let message = self.err.client_message(self.expose);
        let envelope = openai_error_envelope(&message, kind, code.as_str());
        (openai_status(&self.err), Json(envelope)).into_response()
    }
}

/// An error rendered in the System One envelope.
///
/// The client-facing `/v1/systemone` route speaks the TypeSafe dialect:
/// request-rule failures are `{"detail": <string|object>}` and body
/// validation failures are `{"detail": [{"loc","msg","type"}]}`. The
/// Anthropic-shaped body `ProxyError::into_response` produces would break
/// SDK clients, so the route renders through this type instead.
///
/// `expose` mirrors `server.expose_upstream_details`; with `false`, the
/// upstream's own wording never reaches the client. The operator keeps the
/// full detail in the logs and in `/admin/usage`.
#[derive(Debug)]
pub struct SystemOneError {
    pub err: ProxyError,
    pub expose: bool,
}

impl SystemOneError {
    pub fn new(err: ProxyError, expose: bool) -> Self {
        Self { err, expose }
    }
}

/// The System One status code for an error: the same mapping as the OpenAI
/// routes, where the two variants that carry upstream text without a status
/// of their own are gateway failures (502), not proxy failures (500).
fn systemone_status(err: &ProxyError) -> StatusCode {
    match err {
        ProxyError::UpstreamText { .. } | ProxyError::Http(_) => StatusCode::BAD_GATEWAY,
        other => other.status_code(),
    }
}

impl IntoResponse for SystemOneError {
    fn into_response(self) -> Response {
        if let ProxyError::AllProvidersFailed { attempts, last, .. } = self.err {
            let mut resp = SystemOneError {
                err: *last,
                expose: self.expose,
            }
            .into_response();
            // Same gating as the OpenAI route: the header names deployment
            // topology, so it exists only when details are exposed.
            if self.expose && !attempts.is_empty() {
                if let Ok(v) = format_attempts_header(&attempts).parse() {
                    resp.headers_mut().insert("x-llmproxy-failed-providers", v);
                }
            }
            return resp;
        }

        // Local schema failures keep the upstream's 422 array shape
        // (loc/msg/type), so SDK clients classify them like the upstream's
        // own validation errors.
        if let ProxyError::SystemOneValidation { detail } = &self.err {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({ "detail": detail })),
            )
                .into_response();
        }

        // With upstream details exposed, the upstream body is passed
        // through verbatim — it is the upstream's own error shape.
        if let ProxyError::Upstream { body, .. } = &self.err {
            if self.expose {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) {
                    return (systemone_status(&self.err), Json(parsed)).into_response();
                }
                return (
                    systemone_status(&self.err),
                    Json(json!({ "detail": body })),
                )
                    .into_response();
            }
        }

        let message = self.err.client_message(self.expose);
        (
            systemone_status(&self.err),
            Json(json!({ "detail": message })),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_code_per_variant() {
        assert_eq!(
            ProxyError::Unauthorized.status_code(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            ProxyError::BadRequest("x".into()).status_code(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            ProxyError::PayloadTooLarge {
                limit_bytes: Some(32 * 1024 * 1024)
            }
            .status_code(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert_eq!(
            ProxyError::SystemOneValidation {
                detail: vec![json!({"loc": ["body"], "msg": "x", "type": "missing"})]
            }
            .status_code(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            ProxyError::SystemOneProtocolUnsupported.status_code(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            ProxyError::ProviderNotFound("x".into()).status_code(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            ProxyError::AllProvidersCoolingDown {
                model: "x".into(),
                attempts: vec![],
                retry_after_secs: None,
            }
            .status_code(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            ProxyError::Internal("x".into()).status_code(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            ProxyError::Config("x".into()).status_code(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        // An un-strictifiable schema (external/circular $ref) is a
        // client request problem → 400.
        assert_eq!(
            ProxyError::Schema(crate::conversion::util::SchemaError {
                message: "strictify_schema: external $ref at $ not supported".into(),
            })
            .status_code(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            ProxyError::Upstream {
                status: 503,
                body: "x".into(),
                recovery: None,
            }
            .status_code(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn cooldownable_status_codes() {
        fn check(status: u16, expected: bool) {
            let actual = ProxyError::Upstream {
                status,
                body: "x".into(),
                recovery: None,
            }
            .is_cooldownable();
            assert_eq!(
                actual, expected,
                "status {status} expected cooldownable={expected}"
            );
        }
        for s in [401u16, 402, 404, 408, 429, 500, 502, 503, 504] {
            check(s, true);
        }
        for s in [400u16, 403, 409] {
            check(s, false);
        }
        // Non-Upstream errors are never cooldownable.
        assert!(!ProxyError::Internal("x".into()).is_cooldownable());
        assert!(!ProxyError::BadRequest("x".into()).is_cooldownable());
        assert!(!ProxyError::Unauthorized.is_cooldownable());
    }

    #[test]
    fn upstream_json_body_passes_through() {
        let body = serde_json::json!({"error": {"type": "rate_limit", "message": "slow down"}});
        let err = ProxyError::Upstream {
            status: 429,
            body: body.to_string(),
            recovery: None,
        };
        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            resp.headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or(""),
            "application/json"
        );
    }

    #[test]
    fn upstream_plain_body_passes_through() {
        let err = ProxyError::Upstream {
            status: 502,
            body: "not json".into(),
            recovery: None,
        };
        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn invalid_upstream_status_falls_back_to_502() {
        // Zero cannot be represented as an HTTP status code.
        let err = ProxyError::Upstream {
            status: 0,
            body: "x".into(),
            recovery: None,
        };
        // We don't crash — fall back to BAD_GATEWAY.
        assert_eq!(err.status_code(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn all_providers_failed_status_is_bad_gateway() {
        let err = ProxyError::AllProvidersFailed {
            model: "m".into(),
            attempts: vec![RouteStep::Failed {
                provider: "primary".into(),
                status: 503,
                body: "x".into(),
            }],
            last: Box::new(ProxyError::Upstream {
                status: 503,
                body: "down".into(),
                recovery: None,
            }),
        };
        assert_eq!(err.status_code(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn all_providers_failed_failed_providers_header_is_comma_separated() {
        let err = ProxyError::AllProvidersFailed {
            model: "m".into(),
            attempts: vec![
                RouteStep::Failed {
                    provider: "primary".into(),
                    status: 429,
                    body: "x".into(),
                },
                RouteStep::Failed {
                    provider: "backup".into(),
                    status: 503,
                    body: "y".into(),
                },
            ],
            last: Box::new(ProxyError::Upstream {
                status: 503,
                body: "down".into(),
                recovery: None,
            }),
        };
        assert_eq!(
            err.failed_providers_header().as_deref(),
            Some("primary:429,backup:503")
        );
    }

    #[test]
    fn all_providers_cooling_down_with_retry_after_sets_header() {
        let err = ProxyError::AllProvidersCoolingDown {
            model: "m".into(),
            attempts: vec![],
            retry_after_secs: Some(7),
        };
        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers()["retry-after"], "7");
    }

    #[test]
    fn all_providers_cooling_down_without_retry_after_omits_header() {
        let err = ProxyError::AllProvidersCoolingDown {
            model: "m".into(),
            attempts: vec![],
            retry_after_secs: None,
        };
        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            resp.headers().get("retry-after").is_none(),
            "retry-after must be absent when we have no cooldown info"
        );
    }

    #[test]
    fn all_providers_failed_into_response_sets_failed_providers_header() {
        // The HTTP response must carry both the upstream body (so the
        // caller sees the *last* provider's real error) and the
        // per-provider failure summary as a header — without the
        // header, operators only see one provider's status and can't
        // tell that the chain was exhausted.
        let err = ProxyError::AllProvidersFailed {
            model: "m".into(),
            attempts: vec![
                RouteStep::Failed {
                    provider: "primary".into(),
                    status: 500,
                    body: "primary down".into(),
                },
                RouteStep::Failed {
                    provider: "backup".into(),
                    status: 502,
                    body: "backup down".into(),
                },
            ],
            last: Box::new(ProxyError::Upstream {
                status: 502,
                body: "backup down".into(),
                recovery: None,
            }),
        };
        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            resp.headers()["x-llmproxy-failed-providers"],
            "primary:500,backup:502"
        );
    }

    #[tokio::test]
    async fn without_upstream_details_replaces_the_upstream_body() {
        let err = ProxyError::Upstream {
            status: 429,
            body: "{\"quota\": \"exhausted for account foo\"}".into(),
            recovery: None,
        }
        .without_upstream_details();

        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let bytes = http_body_util::BodyExt::collect(resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        let body = String::from_utf8_lossy(&bytes);
        assert!(!body.contains("exhausted for account"), "{body}");
        assert!(body.contains("upstream request failed"), "{body}");
    }

    #[test]
    fn without_upstream_details_drops_the_failed_providers_header() {
        let err = ProxyError::AllProvidersFailed {
            model: "m".into(),
            attempts: vec![RouteStep::Failed {
                provider: "primary".into(),
                status: 500,
                body: "primary down".into(),
            }],
            last: Box::new(ProxyError::Upstream {
                status: 500,
                body: "primary down".into(),
                recovery: None,
            }),
        }
        .without_upstream_details();

        let resp = err.into_response();
        assert!(
            resp.headers().get("x-llmproxy-failed-providers").is_none(),
            "the topology header must not survive the sanitization"
        );
    }

    #[test]
    fn client_message_hides_only_the_upstream_variants() {
        let upstream = ProxyError::Upstream {
            status: 500,
            body: "upstream said no".into(),
            recovery: None,
        };
        assert_eq!(
            upstream.client_message(true),
            upstream.to_string(),
            "with details exposed the message is the error's own Display"
        );
        assert_eq!(
            upstream.client_message(false),
            ProxyError::GENERIC_UPSTREAM_MESSAGE
        );

        // A client-side error says nothing about the backend, so it
        // stays informative.
        let bad = ProxyError::BadRequest("model 'x' is not configured".into());
        assert_eq!(bad.client_message(false), bad.to_string());
    }

    /// An oversize body is a client-side problem: it never reached a
    /// backend, so hiding "upstream details" must not hide it.
    #[test]
    fn payload_too_large_stays_readable_when_upstream_details_are_hidden() {
        let err = ProxyError::PayloadTooLarge {
            limit_bytes: Some(1024),
        };
        assert!(err.client_message(false).contains("request body too large"));
        assert!(err.client_message(true).contains("request body too large"));
        // And the limit is named when we know it.
        assert!(err.client_message(false).contains("1024"));
        // A body-limit error must never be treated as a provider
        // failure: it did not reach one.
        assert!(!err.is_cooldownable());
    }

    /// An error carrying upstream text (`UpstreamText`) becomes the generic
    /// wording when the switch is off; `Http` (Display names the transport
    /// fault) and `Internal` are genericised as well; a client-side `Other`
    /// stays readable.
    #[test]
    fn client_message_hides_upstream_carrying_variants() {
        let text = ProxyError::UpstreamText {
            message: "copilot /models returned 503: quota exhausted".into(),
        };
        assert_eq!(
            text.client_message(false),
            ProxyError::GENERIC_UPSTREAM_MESSAGE,
            "upstream text must be replaced by the generic wording"
        );
        assert!(
            text.client_message(true).contains("quota exhausted"),
            "verbatim when the switch is on"
        );

        let internal = ProxyError::Internal("failed to parse provider response: x".into());
        assert_eq!(
            internal.client_message(false),
            ProxyError::GENERIC_UPSTREAM_MESSAGE
        );

        // A client-side Other holds no upstream information and stays readable.
        let client_side =
            ProxyError::Other(anyhow::anyhow!("copilot bootstrap already in progress"));
        assert!(client_side
            .client_message(false)
            .contains("bootstrap already in progress"));
    }

    /// `without_upstream_details()` genericises the variants that carry
    /// upstream text while keeping the status semantics.
    #[tokio::test]
    async fn without_upstream_details_sanitizes_upstream_carrying_variants() {
        let text = ProxyError::UpstreamText {
            message: "copilot /models returned 503: quota exhausted".into(),
        }
        .without_upstream_details();
        assert_eq!(text.status_code(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!text.to_string().contains("quota exhausted"), "{text}");

        // A failed send's Display holds the upstream URL.
        let http_err = reqwest::Client::new()
            .get("http://127.0.0.1:1/models")
            .timeout(std::time::Duration::from_millis(50))
            .send()
            .await
            .expect_err("connecting to a closed port must fail");
        assert!(
            http_err.to_string().contains("127.0.0.1"),
            "precondition: a reqwest error's Display holds a URL, got: {http_err}"
        );
        let sanitized = ProxyError::Http(http_err).without_upstream_details();
        assert!(!sanitized.to_string().contains("127.0.0.1"), "{sanitized}");

        // A client-side Other is unaffected.
        let client_side =
            ProxyError::Other(anyhow::anyhow!("copilot bootstrap already in progress"));
        assert!(client_side
            .without_upstream_details()
            .to_string()
            .contains("bootstrap already in progress"));
    }

    /// The transport cause is walked out of reqwest's source chain: a
    /// refused connection renders with the real io fault and the endpoint
    /// host, while reqwest's reason-free sentence and the URL's path do
    /// not survive.
    #[tokio::test]
    async fn http_display_names_the_transport_cause() {
        let http_err = reqwest::Client::new()
            .get("http://127.0.0.1:1/models")
            .timeout(std::time::Duration::from_millis(50))
            .send()
            .await
            .expect_err("connecting to a closed port must fail");
        let rendered = ProxyError::Http(http_err).to_string();
        assert!(
            rendered.starts_with("upstream transport failure"),
            "{rendered}"
        );
        assert!(rendered.contains("Connection refused"), "{rendered}");
        assert!(
            rendered.contains("127.0.0.1:1"),
            "endpoint host in the message: {rendered}"
        );
        assert!(!rendered.contains("/models"), "no path: {rendered}");
        assert!(
            !rendered.contains("error sending request"),
            "no reason-free reqwest sentence: {rendered}"
        );
    }

    /// A connect timeout — the shape the SOCKS-proxy outage produces —
    /// renders with the timed-out root cause and the endpoint host
    /// instead of an empty reason.
    #[tokio::test]
    async fn http_display_names_the_timeout_cause() {
        // 192.0.2.1 is TEST-NET-1 (RFC 5737): never routed, so the
        // connect phase hangs until the timeout fires.
        let http_err = reqwest::Client::new()
            .get("http://192.0.2.1:9/models")
            .timeout(std::time::Duration::from_millis(200))
            .send()
            .await
            .expect_err("TEST-NET-1 must be unreachable");
        let rendered = ProxyError::Http(http_err).to_string();
        assert!(
            rendered.contains("upstream transport failure"),
            "{rendered}"
        );
        assert!(
            rendered.contains("timed out") || rendered.contains("timeout"),
            "{rendered}"
        );
        assert!(
            rendered.contains("192.0.2.1:9"),
            "endpoint host in the message: {rendered}"
        );
        assert!(!rendered.contains("/models"), "no path: {rendered}");
    }

    /// Non-`AllProvidersFailed` errors must not produce the failed-providers
    /// header. The `_ => None` arm of `failed_providers_header()` is the
    /// gate; without this test it stays uncovered.
    #[test]
    fn failed_providers_header_is_none_for_non_all_failed_variants() {
        let err = ProxyError::Upstream {
            status: 502,
            body: "bad gateway".into(),
            recovery: None,
        };
        assert!(err.failed_providers_header().is_none());

        let err = ProxyError::BadRequest("nope".into());
        assert!(err.failed_providers_header().is_none());

        let err = ProxyError::ProviderNotFound("m".into());
        assert!(err.failed_providers_header().is_none());
    }

    #[test]
    fn openrouter_providers_exhausted_is_a_gateway_failure() {
        let err = ProxyError::OpenRouterProvidersExhausted {
            status: 400,
            body: r#"{"error":{"message":"Provider returned error"}}"#.into(),
            recovery: None,
        };
        assert_eq!(err.status_code(), StatusCode::BAD_GATEWAY);
        assert!(!err.is_cooldownable());
        assert_eq!(
            err.client_message(false),
            ProxyError::GENERIC_UPSTREAM_MESSAGE
        );
        match err.without_upstream_details() {
            ProxyError::OpenRouterProvidersExhausted { status, body, .. } => {
                assert_eq!(status, 400);
                assert_eq!(body, ProxyError::GENERIC_UPSTREAM_BODY);
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn openrouter_providers_exhausted_renders_502_without_upstream_details() {
        let err = ProxyError::OpenRouterProvidersExhausted {
            status: 400,
            body: r#"{"metadata":{"raw":"secret upstream detail"}}"#.into(),
            recovery: None,
        };
        let resp = axum::response::IntoResponse::into_response(
            err.without_upstream_details(),
        );
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn openrouter_provider_error_keeps_the_upstream_status_and_is_not_cooldownable() {
        let err = ProxyError::OpenRouterProviderError {
            status: 400,
            body: r#"{"error":{"message":"Provider returned error"}}"#.into(),
        };
        assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);
        assert!(!err.is_cooldownable());
        assert_eq!(
            err.client_message(false),
            ProxyError::GENERIC_UPSTREAM_MESSAGE
        );
        match err.without_upstream_details() {
            ProxyError::OpenRouterProviderError { status, body } => {
                assert_eq!(status, 400);
                assert_eq!(body, ProxyError::GENERIC_UPSTREAM_BODY);
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn openrouter_provider_error_renders_the_upstream_body() {
        let err = ProxyError::OpenRouterProviderError {
            status: 400,
            body: r#"{"error":{"message":"Provider returned error"}}"#.into(),
        };
        let resp = axum::response::IntoResponse::into_response(err);
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }
}
