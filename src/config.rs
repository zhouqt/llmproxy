use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::error::{ProxyError, Result};
use crate::oauth::token_crypto::parse_key;
use crate::secrets::{deserialize_secrets_config, SecretsConfig};
use crate::usage::DEFAULT_USAGE_CAPACITY;

/// Placeholder written instead of a credential whenever a config is
/// serialized. `secrecy` deliberately does not implement `Serialize`
/// for `SecretString` (it would be an exfiltration channel), so the
/// redaction has to happen here — a serialized config is meant for
/// inspection, never for reuse.
///
/// Since secrecy 0.10 the reason is stricter, not looser: `Serialize`
/// is only implemented for `SecretBox<T>` where `T` opts in via the
/// crate's `SerializableSecret` marker trait. `str` is a foreign type
/// and cannot implement that marker, so `SecretString` stays
/// non-serializable by construction.
const REDACTED: &str = "[REDACTED]";

/// Serialize a credential as [`REDACTED`].
fn serialize_redacted_secret<S: serde::Serializer>(
    _secret: &SecretString,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(REDACTED)
}

/// Serialize an optional credential: `null` stays `null`, a value
/// becomes [`REDACTED`].
fn serialize_redacted_secret_option<S: serde::Serializer>(
    secret: &Option<SecretString>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    match secret {
        Some(_) => serializer.serialize_str(REDACTED),
        None => serializer.serialize_none(),
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub proxy: ProxyConfig,
    /// The **default** User-Agent presented to upstream LLM providers on
    /// outbound requests (all providers sharing the client pools in
    /// `proxy_client.rs`). Defaults to simulating the Claude Code
    /// client identity (`claude-cli/<ver> (...)` — see
    /// `default_user_agent`) so gateways classify the proxy's traffic
    /// as coming from Claude Code instead of an unknown client.
    /// Copilot is unaffected — it overrides this header per-request with
    /// `GitHubCopilotChat/<version>`. A top-level setting because it
    /// describes the client identity, not the `proxy:` outbound HTTP
    /// proxy.
    ///
    /// A provider may override it for itself with its own `user_agent:`
    /// field (see `ProviderConfig`); an unset or illegal value falls back
    /// to the built-in default rather than failing startup.
    #[serde(default = "default_user_agent")]
    pub user_agent: String,
    #[serde(default)]
    pub providers: Vec<ProviderConfig>,
    #[serde(default)]
    pub models: Vec<ModelConfig>,
    /// Capacity of the in-memory ring buffer that backs `/admin/usage`.
    /// When the buffer is full, the oldest record is evicted (FIFO).
    /// **Set to `0` to disable the feature entirely** (`UsageStats::new`
    /// treats `0` as a no-op store — no allocation, `record` is a no-op,
    /// `snapshot` returns empty). Any positive value is hard-clamped at
    /// `usage::MAX_USAGE_CAPACITY` (one million rows) so a
    /// misconfiguration can't pre-allocate gigabytes. Default:
    /// `usage::DEFAULT_USAGE_CAPACITY` (100_000).
    #[serde(default = "default_usage_capacity")]
    pub usage_capacity: usize,
    /// Server-side auto mode review emulation.
    ///
    /// Claude Code's auto mode asks the *upstream* to review every tool
    /// call before it runs (the request carries a `safeguards` array and
    /// the answer comes back inline as `safeguard_results`). Third-party
    /// Anthropic-compatible endpoints do not implement that review, so
    /// the proxy can produce the verdict itself: it runs the tool call
    /// through a safety classifier and answers the client in the same
    /// shape the upstream would have.
    ///
    /// Off by default. When it is on, the outbound `safeguards` field is
    /// stripped (the upstream must not see it — a backend that *does*
    /// implement the review would answer twice) and the proxy answers
    /// in its place.
    ///
    /// Which model does the classifying is a **per-provider** choice
    /// (`ProviderConfig::auto_mode_model`): a small model per provider
    /// keeps the review cheap and keeps the main conversation on the
    /// big model.
    #[serde(default)]
    pub auto_mode_review: AutoModeReviewConfig,
    /// Upper bound (seconds) for the exponential cooldown backoff used
    /// when an upstream error carries no explicit recovery time. Defaults
    /// to 4 hours. Explicit recovery hints from response headers or error
    /// bodies are used as given and are not truncated to this cap. Must
    /// be greater than 0.
    #[serde(default = "default_cooldown_max_backoff_seconds")]
    pub cooldown_max_backoff_seconds: u64,
    /// Where `${VAR}` placeholders resolve from.
    ///
    /// Absent (the default) means "process environment only" — the
    /// pre-existing behavior, unchanged. `provider: file` adds a
    /// `.env`-format file as the **highest-priority** source, which is
    /// how the container deployment feeds the proxy keys that its
    /// entrypoint unsealed from a TPM sealed object.
    #[serde(default, deserialize_with = "deserialize_secrets_config")]
    pub secrets: SecretsConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            proxy: ProxyConfig::default(),
            user_agent: default_user_agent(),
            providers: Vec::new(),
            models: Vec::new(),
            usage_capacity: default_usage_capacity(),
            auto_mode_review: AutoModeReviewConfig::default(),
            cooldown_max_backoff_seconds: default_cooldown_max_backoff_seconds(),
            secrets: SecretsConfig::default(),
        }
    }
}

fn default_usage_capacity() -> usize {
    DEFAULT_USAGE_CAPACITY
}

pub fn default_cooldown_max_backoff_seconds() -> u64 {
    14_400
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    #[serde(default = "default_listen")]
    pub listen: String,
    #[serde(default)]
    #[serde(serialize_with = "serialize_redacted_secret_option")]
    pub api_key: Option<SecretString>,
    /// Whether upstream details are exposed to clients.
    ///
    /// `true` (the default) keeps today's behaviour byte for byte: the
    /// upstream error body is passed through to the client, the
    /// `x-llmproxy-failed-providers` header names the backends that
    /// failed, and an in-stream `event: error` embeds the upstream
    /// text. That is a debugging convenience, and it is also a
    /// disclosure surface: anyone holding the shared bearer token can
    /// read the backend topology and the upstream accounts' quota and
    /// auth details.
    ///
    /// `false` replaces all of that with generic wording. The operator
    /// still gets the full detail in the logs and in `/admin/usage` —
    /// only the *client* stops seeing it.
    ///
    /// "All of that" includes the error frames the SSE adapters
    /// synthesise themselves (`OpenAiSseToAnthropic`'s error-envelope
    /// branch, `ResponsesStreamTranslator`'s `response.failed` /
    /// `error` frames) and the error variants that merely *carry*
    /// upstream text without being `ProxyError::Upstream`
    /// (`UpstreamText`, `Http`, `Internal`). Errors that are purely
    /// client-side (`ProxyError::Other`) keep their own wording: they
    /// describe the request, not the backend.
    #[serde(default = "default_expose_upstream_details")]
    pub expose_upstream_details: bool,

    /// Maximum accepted inbound request body, in bytes.
    ///
    /// axum's `DefaultBodyLimit` defaults to 2 MiB, and every extractor
    /// built on `Bytes` (which includes `Json`) honours it. A long
    /// Claude Code session — large context, base64 images — exceeds that
    /// and is then rejected *before* it ever reaches a provider, so the
    /// proxy silently becomes the component that decides the session has
    /// grown too large. This limit is sized for a large session while
    /// still bounding how much a single request can make the proxy
    /// buffer.
    ///
    /// `0` is **not** "unlimited" and is refused by `Config::validate`:
    /// axum has no numeric unlimited mode, and `DefaultBodyLimit::max(0)`
    /// rejects every body that carries data. The only truly unlimited
    /// mode is `DefaultBodyLimit::disable()`, which this proxy does not
    /// offer — it would turn the proxy into an unbounded-memory target
    /// for anyone holding the bearer token.
    #[serde(default = "default_max_request_bytes")]
    pub max_request_bytes: usize,
}

fn default_listen() -> String {
    "127.0.0.1:8080".to_string()
}

/// Upstream details are exposed unless the operator says otherwise:
/// the switch exists to *reduce* what a client can see, so it must
/// not silently change the current behaviour when it is absent.
fn default_expose_upstream_details() -> bool {
    true
}

/// 32 MiB — large enough for a long Claude Code session, small enough to
/// bound what one request can make the proxy buffer.
pub fn default_max_request_bytes() -> usize {
    32 * 1024 * 1024
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: default_listen(),
            api_key: None,
            expose_upstream_details: default_expose_upstream_details(),
            max_request_bytes: default_max_request_bytes(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProxyConfig {
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

/// Outbound User-Agent default. Mirrors what the real Claude Code
/// client reports when driven as an external agent — the `claude-cli/`
/// format the binary emits for agent-sdk / vscode integrations
/// (`claude-cli/${VERSION} (external, ${CLAUDE_CODE_ENTRYPOINT}, ...)`,
/// extracted from its embedded JS). Providers classify by this
/// exact string; the bare `claude-code/<ver>` CLI format is NOT
/// recognized (observed on OpenRouter). The value tracks the operator's
/// actual Claude Code identity and is overridable via the top-level
/// `user_agent` config.
pub fn default_user_agent() -> String {
    "claude-cli/2.1.224 (external, claude-vscode, agent-sdk/0.3.224)".to_string()
}

/// What to do when an outbound Anthropic request carries no `thinking`
/// field. See `ProviderConfig::Anthropic::thinking_when_absent`.
///
/// Deliberately an enum rather than a bool: each variant names the exact
/// wire change it makes, and an operator opting out needs the config line
/// to name that change. `disabled` is the default — the feature exists
/// precisely because omission lets compat backends reason by default —
/// and `omit` is the explicit opt-out that keeps the outbound wire
/// byte-identical to the pre-feature behavior. `effort_low` covers the
/// third case: backends that force thinking on (rejecting
/// `thinking:{"type":"disabled"}`) but expose an effort knob.
///
/// OpenAI-family upstreams need a different vocabulary entirely
/// (`reasoning_effort:"none"` vs. `thinking:{type:"disabled"}`, and
/// `none` is rejected outright by o-series / gpt-5 / Kimi K3). That
/// separate enum is deferred for `openai_compat` / `openai_responses` —
/// do not widen this one to cover them; the legal value sets differ
/// per provider type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingWhenAbsent {
    /// Leave the request body untouched. Opt-out for operators who need
    /// the outbound wire to stay byte-identical to the pre-feature
    /// behavior.
    Omit,
    /// Inject `{"thinking": {"type": "disabled"}}`. Default: the feature
    /// is on for every anthropic provider unless explicitly disabled.
    /// Only the *absence* (or explicit null) of `thinking` triggers it;
    /// client-sent `enabled`/`adaptive`/`disabled` pass through.
    #[default]
    Disabled,
    /// Send no `thinking` field at all; instead inject
    /// `{"output_config": {"effort": "low"}}` when the request carries
    /// neither `thinking` nor `output_config` (or both are explicit
    /// null). For upstreams that force thinking on at their default
    /// effort — typically `max` — and reject
    /// `thinking:{"type":"disabled"}` outright, but honor
    /// `output_config.effort` (e.g. MiniMax M3.1-Flash, which 400s on
    /// `disabled` while accepting `low`/`medium`/`high`/`xhigh`/`max`).
    /// Client-sent `thinking` or `output_config` passes through
    /// untouched — the trigger is the absence of both.
    EffortLow,
}

/// Client-side rate limiting for one provider (the `rate_limit:` block on
/// a provider). The proxy paces its own outbound requests so the upstream
/// never sees a limit-violating request — the point is to avoid the
/// 429 → cooldown → fallback cascade entirely, not to react to it.
///
/// Industry limits come in three locally-modelable shapes, so three
/// independent knobs are offered (any combination, each optional):
///
/// - `rpm` / `tpm` — per-minute quotas (MiniMax Token Plan: paid tier
///   200 requests / 10,000,000 input+output tokens per minute; Aliyun
///   Bailian per-model quotas; OpenRouter free-model 20 RPM). Both are
///   enforced over a rolling 60-second window, which is strictly
///   stronger than any fixed-minute window an upstream may use.
/// - `max_concurrency` — cap on in-flight upstream requests (Zhipu
///   GLM and DeepSeek publish concurrency, not RPM/TPM; a request
///   counts as concurrent from dispatch until its response completes).
///
/// Token estimates are reconciled with the upstream-reported usage
/// after each response, so estimation drift self-corrects. Unset
/// (the default) = no pacing, byte-identical dispatch behavior.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimitConfig {
    /// Maximum upstream requests in any rolling 60-second window.
    /// `None` = no request-count limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpm: Option<u32>,
    /// Maximum input+output tokens in any rolling 60-second window.
    /// The request is charged with an estimate (string-leaf heuristic
    /// plus a `max_tokens` reserve) *before* dispatch, then the
    /// estimate is replaced by the upstream-reported usage after the
    /// response. `None` = no token limit.
    ///
    /// The pre-dispatch charge includes the `max_tokens` reserve (the
    /// output size is unknowable before dispatch and the upstream
    /// counts input+output), so the budget must hold
    /// `typical input + max_tokens` per concurrent request. A `tpm`
    /// below a single request's estimate skips that request outright
    /// — the proxy logs `rate_limit.tpm is below the estimated request
    /// size` once per minute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpm: Option<u64>,
    /// Maximum concurrent in-flight upstream requests. A request
    /// holds its slot from dispatch until its response completes
    /// (for streams: until the stream terminates, including a client
    /// disconnect). `None` = no concurrency limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_concurrency: Option<u32>,
    /// Longest a request may wait at the gate before the router gives
    /// up on this provider for that request and moves to the next
    /// chain entry (a local skip — no cooldown is recorded, the
    /// provider is not penalized). Default 2000 ms; `0` disables
    /// waiting entirely (never wait, always skip). Capped at
    /// `MAX_WAIT_MS_CEILING`: waiting longer than one window slide can
    /// never buy more capacity, and larger values overflow the
    /// monotonic clock arithmetic inside the gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wait_ms: Option<u64>,
}

/// Sanity ceiling for `rate_limit.max_wait_ms`. The windows are 60 s:
/// a wait beyond one slide can never help (the whole window cycles),
/// so anything past a few minutes is an operator typo rather than a
/// tuning choice — and values near `u64::MAX` ms would panic inside
/// `ProviderLimiter::acquire` on `now + max_wait` clock overflow.
pub const MAX_WAIT_MS_CEILING: u64 = 600_000; // 10 minutes

impl RateLimitConfig {
    /// Effective wait cap: the configured `max_wait_ms` or the 2 s
    /// default.
    pub fn max_wait(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.max_wait_ms.unwrap_or(2000))
    }

    /// Whether at least one limit knob is set. A block with none of
    /// `rpm`/`tpm`/`max_concurrency` is a configuration mistake —
    /// `Config::validate` rejects it.
    fn has_a_limit(&self) -> bool {
        self.rpm.is_some() || self.tpm.is_some() || self.max_concurrency.is_some()
    }
}

/// Server-side auto mode review (the `auto_mode_review:` block).
///
/// Claude Code's auto mode does not decide locally whether a tool call is
/// dangerous: it asks the upstream to review the call and reads the
/// verdict back inline. The proxy can take that role for backends that
/// do not implement it — it runs the call through a safety classifier
/// and answers the client in the same shape the upstream would have.
///
/// The block holds only the knobs that are genuinely global. Which model
/// does the classifying is **per provider** (`ProviderConfig::
/// auto_mode_model`): the cheap model that judges the tool call is not
/// necessarily the model the operator trusts for the conversation, and a
/// multi-provider deployment wants a different judge per backend.
/// How one response's pending tool calls are classified.
///
/// `Batched` (default): one classifier call lists every proposed call
/// under a request-local id and returns one JSON verdict per id.
/// `PerAction`: the client's own two-stage protocol, one classifier run
/// per call with the action under review as the transcript's last entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoModeReviewMode {
    /// One classifier call for the whole response.
    #[default]
    Batched,
    /// One two-stage classifier run per tool call.
    PerAction,
}

impl AutoModeReviewMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Batched => "batched",
            Self::PerAction => "per_action",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AutoModeReviewConfig {
    /// Whether the proxy produces the review verdict itself.
    ///
    /// Off by default. When it is off, the request is forwarded exactly
    /// as the client sent it (including the `safeguards` field), and the
    /// upstream's own verdict — or its absence — is what the client sees.
    #[serde(default)]
    pub enabled: bool,
    /// How the pending tool calls of one response are classified.
    ///
    /// `batched` (default) sends every proposed call in a single
    /// classifier request and reads one JSON verdict per request-local
    /// id back; `per_action` keeps the client's two-stage protocol (one
    /// run per call, stage 1 pre-filter then stage 2, up to four calls in
    /// flight concurrently). Both modes are fail-safe identically: any
    /// failure is `unavailable`, never a synthesized allow.
    #[serde(default)]
    pub mode: AutoModeReviewMode,
    /// Budget for the whole review of one response, in milliseconds.
    ///
    /// The whole review runs against this one deadline. In `batched`
    /// mode that is a single classifier call; in `per_action` mode up to
    /// four actions run concurrently, with each action's stage 1
    /// finishing before its own stage 2 starts. Actions unfinished or
    /// unstarted when the budget is spent become `unavailable`. A spent
    /// budget is a **fail-safe**: the verdicts come back `unavailable`,
    /// and the client falls back to its own local classifier. The value
    /// must be positive and at most 600000 (10 minutes).
    #[serde(default = "default_auto_mode_timeout_ms")]
    pub timeout_ms: u64,
    /// How many tool calls of one request are reviewed at most.
    ///
    /// In `batched` mode the count bounds the proposed-call list of the
    /// single classifier request; in `per_action` mode every reviewed
    /// call gets its own two-stage classifier run (up to four in flight
    /// concurrently). Calls beyond the limit are answered `unavailable`
    /// (the client falls back to its local classifier), never silently
    /// approved.
    #[serde(default = "default_auto_mode_max_verdicts")]
    pub max_verdicts: usize,
    /// Upper bound on the transcript handed to the classifier, in bytes.
    ///
    /// The transcript is the conversation so far, and it grows with the
    /// session. The classifier only needs the recent tail, so the proxy
    /// truncates it to this many bytes (oldest first) before sending it.
    /// Default: 32 KiB.
    #[serde(default = "default_auto_mode_transcript_max_bytes")]
    pub transcript_max_bytes: usize,
}

/// Upper bound for `auto_mode_review.timeout_ms`. The review deadline
/// is computed as `Instant::now() + timeout`, and a value large enough
/// to overflow that addition would panic the request task; ten minutes
/// is far beyond any useful review budget.
pub(crate) const AUTO_MODE_REVIEW_MAX_TIMEOUT_MS: u64 = 600_000;

fn default_auto_mode_timeout_ms() -> u64 {
    8_000
}

fn default_auto_mode_max_verdicts() -> usize {
    16
}

fn default_auto_mode_transcript_max_bytes() -> usize {
    32_768
}

impl Default for AutoModeReviewConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: AutoModeReviewMode::default(),
            timeout_ms: default_auto_mode_timeout_ms(),
            max_verdicts: default_auto_mode_max_verdicts(),
            transcript_max_bytes: default_auto_mode_transcript_max_bytes(),
        }
    }
}

/// OpenRouter provider-routing for one provider (the `provider_routing:`
/// block). The block is serialized 1:1 into the upstream `provider`
/// request field (`#/components/schemas/ProviderPreferences`) and only
/// takes effect when the provider's `api_base` points at OpenRouter —
/// other backends ignore it with a startup warning, because strict
/// Anthropic-/OpenAI-compatible backends answer 400 on unknown
/// top-level fields.
///
/// Design notes:
///
/// - Every key is optional and independent. Absence is what keeps the
///   outbound body byte-identical to a config without the block; an
///   explicit `false` (`allow_fallbacks`, `zdr`, ...) is meaningful and
///   is therefore emitted.
/// - `only` / `ignore` absorb the former top-level `provider_allow` /
///   `provider_ignore` fields using OpenRouter's own keywords.
/// - The hard filters (`max_price`, `zdr`, `data_collection`,
///   `quantizations`, `require_parameters`) can leave zero eligible
///   endpoints; OpenRouter then answers 503, which the router cools
///   down. The router warns about that case when a provider carries a
///   routing block (§6.1).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ProviderRouting {
    /// Provider slugs routing is restricted to (OpenRouter's `only`).
    /// A hard ceiling; merged upstream with account-wide dashboard
    /// settings. Absent = no restriction; an empty list is a config
    /// error (it can only mean "no filter", which is spelled by
    /// omitting the key).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
    /// Provider slugs to exclude (OpenRouter's `ignore`). Absent = no
    /// exclusions; empty is a config error, as for `only`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignore: Option<Vec<String>>,
    /// Ranking strategy: `price` | `throughput` | `latency` | `exacto`,
    /// or `{by: <same>, partition: model|none}`. When set, OpenRouter
    /// performs no load balancing across the ranked endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sort: Option<SortPreference>,
    /// Explicit provider order. Takes precedence over `sort` upstream
    /// (which is then ignored), so configuring both is rejected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<Vec<String>>,
    /// `false` → use only the primary/`order` provider and return its
    /// upstream error instead of falling back to another endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    /// Only route to endpoints that declare support for every parameter
    /// in the request. Can shrink the candidate set drastically for our
    /// tool-heavy bodies; off unless an experiment needs it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    /// `allow` | `deny` — whether endpoints that store or train on
    /// prompts may be used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<DataCollection>,
    /// Restrict routing to Zero Data Retention endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    /// Restrict routing to models that allow text distillation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enforce_distillable_text: Option<bool>,
    /// Allow-list of quantization levels. Empty is a config error (it
    /// can only mean "matches nothing").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantizations: Option<Vec<Quantization>>,
    /// Per-unit price ceiling. Values are **strings** on the wire and
    /// are forwarded exactly as the operator wrote them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_price: Option<MaxPrice>,
    /// Soft preference: endpoints below the threshold are deprioritized,
    /// not excluded. Scalar = p50; or `{p50,p75,p90,p99}` (all must be
    /// met to be preferred).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_min_throughput: Option<ThroughputCutoffs>,
    /// Soft preference, same shape as `preferred_min_throughput`, in
    /// **seconds**.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_max_latency: Option<LatencyCutoffs>,
}

impl ProviderRouting {
    /// `true` when no key is set — `provider_routing: {}` is a config
    /// error (same rule as an empty `rate_limit: {}`).
    pub fn is_empty(&self) -> bool {
        self.only.is_none()
            && self.ignore.is_none()
            && self.sort.is_none()
            && self.order.is_none()
            && self.allow_fallbacks.is_none()
            && self.require_parameters.is_none()
            && self.data_collection.is_none()
            && self.zdr.is_none()
            && self.enforce_distillable_text.is_none()
            && self.quantizations.is_none()
            && self.max_price.is_none()
            && self.preferred_min_throughput.is_none()
            && self.preferred_max_latency.is_none()
    }
}

/// OpenRouter `sort`: either one of the named strategies or the object
/// form `{by, partition}`.
///
/// `untagged` is used only here (never on the wire types' config path);
/// the config tests pin that a typo still produces an actionable
/// message — if serde-saphyr cannot do that through `untagged`, this
/// type is replaced by the raw value plus validation.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum SortPreference {
    Name(SortKey),
    Config(SortConfig),
}

/// Object form of `sort`. A named struct, not an inline enum variant:
/// `deny_unknown_fields` is a serde *container* attribute and cannot be
/// applied to a variant, so `partiton:` would otherwise be accepted
/// silently.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct SortConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<SortKey>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<Partition>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SortKey {
    Price,
    Throughput,
    Latency,
    /// OpenRouter-defined strategy listed alongside the other three;
    /// its exact semantics are not in the spec.
    Exacto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    /// Group endpoints by model before sorting (default upstream).
    Model,
    /// Sort all endpoints together, which may promote a fallback model
    /// ahead of the requested one — documented as unsupported for us
    /// (the echoed `model` would disagree with what the client asked).
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DataCollection {
    Allow,
    Deny,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantization {
    Int4,
    Int8,
    Fp4,
    Mxfp4,
    Nvfp4,
    Fp6,
    Fp8,
    Mxfp8,
    Fp16,
    Bf16,
    Fp32,
    Unknown,
}

/// Per-unit price ceiling, **USD**; `prompt`/`completion` are USD per
/// million tokens, the other keys are per image / audio unit / request.
/// Values are strings on the wire and are forwarded verbatim.
///
/// `deny_unknown_fields`: the upstream schema tolerates junk keys, but a
/// config typo like `completiont:` would then silently drop the output
/// ceiling — an overspend with no 503 and no warning.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct MaxPrice {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<String>,
}

impl MaxPrice {
    pub fn is_empty(&self) -> bool {
        self.prompt.is_none()
            && self.completion.is_none()
            && self.image.is_none()
            && self.audio.is_none()
            && self.request.is_none()
    }

    fn values(&self) -> impl Iterator<Item = (&'static str, &String)> {
        [
            ("prompt", self.prompt.as_ref()),
            ("completion", self.completion.as_ref()),
            ("image", self.image.as_ref()),
            ("audio", self.audio.as_ref()),
            ("request", self.request.as_ref()),
        ]
        .into_iter()
        .filter_map(|(k, v)| v.map(|v| (k, v)))
    }
}

/// Scalar (p50) or per-percentile throughput thresholds, tokens/second.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ThroughputCutoffs {
    Number(f64),
    Percentiles(PercentileMap),
}

/// Scalar (p50) or per-percentile latency thresholds, **seconds**.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum LatencyCutoffs {
    Number(f64),
    Percentiles(PercentileMap),
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct PercentileMap {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p50: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p75: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p90: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p99: Option<f64>,
}

impl PercentileMap {
    pub fn is_empty(&self) -> bool {
        self.p50.is_none() && self.p75.is_none() && self.p90.is_none() && self.p99.is_none()
    }

    fn values(&self) -> impl Iterator<Item = (&'static str, f64)> {
        [
            ("p50", self.p50),
            ("p75", self.p75),
            ("p90", self.p90),
            ("p99", self.p99),
        ]
        .into_iter()
        .filter_map(|(k, v)| v.map(|v| (k, v)))
    }
}

/// Shared validation of a `preferred_*` cutoff: positive and finite,
/// whether scalar or percentile map.
fn validate_cutoffs(name: &str, field: &str, value: Option<f64>) -> Result<()> {
    if let Some(v) = value {
        if !v.is_finite() || v <= 0.0 {
            return Err(ProxyError::Config(format!(
                "provider '{name}': provider_routing.{field} must be a positive, finite number (got {v})"
            )));
        }
    }
    Ok(())
}

/// Startup validation of one provider's `provider_routing` block.
///
/// Everything here is a local-shape rule; satisfiability (a filter
/// combination no endpoint can meet, a ceiling below the cheapest
/// endpoint) is deliberately not checked — that depends on OpenRouter's
/// live catalogue and surfaces as the router's 503 warning.
fn validate_provider_routing(name: &str, routing: &ProviderRouting) -> Result<()> {
    if routing.is_empty() {
        return Err(ProxyError::Config(format!(
            "provider '{name}': provider_routing block carries no setting; \
             remove the block or configure at least one key"
        )));
    }
    if routing.sort.is_some() && routing.order.is_some() {
        return Err(ProxyError::Config(format!(
            "provider '{name}': provider_routing.sort and provider_routing.order cannot be \
             combined (OpenRouter ignores sort when order is set)"
        )));
    }
    if let Some(SortPreference::Config(cfg)) = &routing.sort {
        if cfg.by.is_none() {
            return Err(ProxyError::Config(format!(
                "provider '{name}': provider_routing.sort.by is required in the object form \
                 (use `sort: <strategy>` or `sort: {{by: <strategy>}}`)"
            )));
        }
    }
    for (field, list) in [
        ("only", routing.only.as_ref()),
        ("ignore", routing.ignore.as_ref()),
        ("order", routing.order.as_ref()),
    ] {
        let Some(list) = list else { continue };
        if list.is_empty() {
            return Err(ProxyError::Config(format!(
                "provider '{name}': provider_routing.{field} is empty; \
                 an empty list cannot mean anything — omit the key instead"
            )));
        }
        let mut seen = std::collections::HashSet::new();
        for slug in list {
            if slug.trim().is_empty() {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': provider_routing.{field} contains an empty slug"
                )));
            }
            if !seen.insert(slug.as_str()) {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': provider_routing.{field} lists '{slug}' more than once"
                )));
            }
        }
    }
    if let Some(q) = &routing.quantizations {
        if q.is_empty() {
            return Err(ProxyError::Config(format!(
                "provider '{name}': provider_routing.quantizations is empty; \
                 an empty allow-list matches no endpoint"
            )));
        }
    }
    if let Some(price) = &routing.max_price {
        if price.is_empty() {
            return Err(ProxyError::Config(format!(
                "provider '{name}': provider_routing.max_price carries no key"
            )));
        }
        for (key, raw) in price.values() {
            let parsed: f64 = raw.parse().map_err(|_| {
                ProxyError::Config(format!(
                    "provider '{name}': provider_routing.max_price.{key} must be a decimal \
                     number of USD (got '{raw}')"
                ))
            })?;
            if !parsed.is_finite() || parsed < 0.0 {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': provider_routing.max_price.{key} must be a finite, \
                     non-negative number (got '{raw}')"
                )));
            }
        }
    }
    for (field, cutoffs) in [
        (
            "preferred_min_throughput",
            routing.preferred_min_throughput.as_ref().map(Cutoffs::from_throughput),
        ),
        (
            "preferred_max_latency",
            routing.preferred_max_latency.as_ref().map(Cutoffs::from_latency),
        ),
    ] {
        let Some(cutoffs) = cutoffs else { continue };
        match cutoffs {
            Cutoffs::Number(v) => validate_cutoffs(name, field, Some(v))?,
            Cutoffs::Percentiles(map) => {
                if map.is_empty() {
                    return Err(ProxyError::Config(format!(
                        "provider '{name}': provider_routing.{field} has no percentile set"
                    )));
                }
                for (key, v) in map.values() {
                    validate_cutoffs(name, &format!("{field}.{key}"), Some(v))?;
                }
            }
        }
    }
    Ok(())
}

/// Borrowing view over the two cutoff types, which differ only in unit.
enum Cutoffs<'a> {
    Number(f64),
    Percentiles(&'a PercentileMap),
}

impl<'a> Cutoffs<'a> {
    fn from_throughput(c: &'a ThroughputCutoffs) -> Self {
        match c {
            ThroughputCutoffs::Number(v) => Cutoffs::Number(*v),
            ThroughputCutoffs::Percentiles(m) => Cutoffs::Percentiles(m),
        }
    }

    fn from_latency(c: &'a LatencyCutoffs) -> Self {
        match c {
            LatencyCutoffs::Number(v) => Cutoffs::Number(*v),
            LatencyCutoffs::Percentiles(m) => Cutoffs::Percentiles(m),
        }
    }
}

// serde's `deny_unknown_fields` cannot be combined with `#[serde(flatten)]`,
// so shared fields are macro-spliced into flat variants to keep typo rejection.
macro_rules! provider_config {
    (
        variants = { $($variant:ident),+ $(,)? };
        model_rewrite = { $($model_rewrite:tt)* };
        auto_mode_model = { $($auto_mode_model:tt)* };
        use_proxy = { $($use_proxy:tt)* };
        provider_routing = { $($provider_routing:tt)* };
        identity = { $($identity:tt)* };
        rate_limit = { $($rate_limit:tt)* };
    ) => {
        #[derive(Debug, Clone, Deserialize, Serialize)]
        #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
        pub enum ProviderConfig {
            GithubCopilot {
                name: String,
                #[serde(default = "default_vscode_version")]
                vscode_version: String,
                #[serde(default = "default_account_type")]
                account_type: String,
                /// Key used to encrypt the on-disk Copilot token store
                /// (`github_token.json`) at rest.
                ///
                /// The store holds a live GitHub OAuth token and a live Copilot
                /// API token. It lives in the `llmproxy-data` volume, which is
                /// usually on an unencrypted host disk — so a TPM-sealed `.env`
                /// protecting the provider keys while the token store sits in
                /// the clear next to it is only half a story. With this key set,
                /// the store is sealed with AES-256-GCM and the disk only ever
                /// holds ciphertext.
                ///
                /// Format: **64 hex characters = 32 bytes** (generate one with
                /// `openssl rand -hex 32`). Deliver it the same way as the
                /// other secrets — `${LLMPROXY_TOKEN_STORE_KEY}` resolved from
                /// the sealed `.env` through the `secrets.provider: file`
                /// overlay.
                ///
                /// Unset (the default) → the store is written as plaintext
                /// JSON, exactly as before this feature existed. A store
                /// written in plaintext is still readable after the key is
                /// added — the next save rewrites it encrypted.
                #[serde(default, serialize_with = "serialize_redacted_secret_option")]
                token_store_key: Option<SecretString>,
                $($model_rewrite)*
                $($auto_mode_model)*
                $($use_proxy)*
                $($rate_limit)*
            },
            /// Native Anthropic Messages passthrough provider. Sends the
            /// Anthropic request body verbatim to `{api_base}/messages` and
            /// streams the response unchanged. Used for OpenRouter's native
            /// `/v1/messages` endpoint and any other gateway that speaks
            /// Anthropic Messages without translation.
            Anthropic {
                name: String,
                #[serde(serialize_with = "serialize_redacted_secret")]
                api_key: SecretString,
                #[serde(default = "default_api_base_anthropic")]
                api_base: String,
                $($model_rewrite)*
                $($auto_mode_model)*
                $($use_proxy)*
                $($provider_routing)*
                /// Inject `{"thinking": {"type": "disabled"}}` into the request
                /// body when the outbound request has **no** `thinking` field
                /// (or an explicit `null`). This suppresses third-party
                /// Anthropic-compatible backends that read an omitted `thinking`
                /// as "reasoning ON by default". Typical case: Claude Code Auto
                /// Mode's non-streaming classifier request — it carries neither
                /// `thinking` nor `output_config`, so the upstream used to spend
                /// a whole thinking pass on it.
                ///
                /// The trigger is strictly *field absence or null*: an explicit
                /// client-sent `enabled` / `adaptive` / `disabled` always passes
                /// through untouched. Note that Claude Code's main request sends
                /// `adaptive` (not `enabled`) — rewriting that to `disabled`
                /// would switch off the main model's reasoning.
                ///
                /// Default is `disabled` (the feature is on without any
                /// per-provider configuration). Set `omit` explicitly when the
                /// outbound wire must stay byte-identical to the pre-feature
                /// behavior. On the real Anthropic API `disabled` is a
                /// first-class variant equivalent to omitting the field, so the
                /// injection is a no-op there; the benefit comes entirely from
                /// compat backends.
                ///
                /// Harmless on the real Anthropic API, but an **unknown**
                /// third-party backend could still 400 on the field, so
                /// `AnthropicProvider` has a fallback: if the upstream 400s and
                /// the body blames the `thinking` parameter, the field is
                /// removed and the request is retried once.
                #[serde(default)]
                thinking_when_absent: ThinkingWhenAbsent,
                $($identity)*
                $($rate_limit)*
            },
            #[serde(rename = "openai_compat")]
            OpenaiCompat {
                name: String,
                #[serde(serialize_with = "serialize_redacted_secret")]
                api_key: SecretString,
                api_base: String,
                $($model_rewrite)*
                $($auto_mode_model)*
                $($use_proxy)*
                $($provider_routing)*
                $($identity)*
                /// When `true`, every historical assistant message that lacks `reasoning_content`
                /// in a thinking request (a cross-model thinking turn, a redacted_thinking
                /// or a plain-text turn) is sent with `reasoning_content: ""`, so that
                /// DeepSeek-V4-like upstreams accept it in thinking mode instead of answering
                /// 400. Default `false` (upstreams that follow the OpenAI spec strictly may
                /// reject this non-standard field; other providers keep the wire bytes unchanged).
                #[serde(default)]
                reasoning_echo: bool,
                $($rate_limit)*
            },
            /// OpenAI Responses API passthrough provider. Sends an
            /// Anthropic-converted request to `{api_base}/responses` and
            /// translates the response back. Use for upstreams that expose
            /// `/v1/responses` (OpenAI GPT-5.x, direct OpenAI reverse proxies,
            /// etc.). For Chat-Completions-style backends use
            /// `openai_compat` instead.
            #[serde(rename = "openai_responses")]
            OpenaiResponses {
                name: String,
                #[serde(serialize_with = "serialize_redacted_secret")]
                api_key: SecretString,
                api_base: String,
                $($model_rewrite)*
                $($auto_mode_model)*
                $($use_proxy)*
                $($identity)*
                $($rate_limit)*
            },
            /// Jev / TypeSafe System One passthrough provider. Sends the client's
            /// System One body to `{api_base}/systemone` (patching only `model`)
            /// and returns the upstream JSON unmodified. The protocol has no
            /// streaming mode.
            ///
            /// The `serde` tag is `systemone` (not the snake_case of `SystemOne`,
            /// which would be `system_one`): the protocol name is one word, like
            /// `openai_compat`.
            #[serde(rename = "systemone")]
            SystemOne {
                name: String,
                #[serde(serialize_with = "serialize_redacted_secret")]
                api_key: SecretString,
                /// Base URL including `/v1`; requests go to `{api_base}/systemone`
                /// and `{api_base}/models`. Defaults to the official API.
                #[serde(default = "default_api_base_systemone")]
                api_base: String,
                $($model_rewrite)*
                $($use_proxy)*
                $($identity)*
                $($rate_limit)*
            },
            /// Dual-protocol provider: one entry may carry both an
            /// Anthropic-Messages endpoint and an OpenAI endpoint for the same
            /// upstream account. Each inbound request is served by the endpoint
            /// that speaks its protocol natively — `/v1/messages` through
            /// `anthropic:`, `/v1/responses` through `openai:` — and conversion
            /// happens only when the matching endpoint is absent (`/v1/messages`
            /// with no `anthropic:` block uses the OpenAI side's converter;
            /// `/v1/responses` with no `openai:` block is a protocol skip). The
            /// existing provider types remain single-endpoint gateways and keep
            /// working unchanged.
            ///
            /// One provider name = one cooldown entry and one rate-limit window
            /// for both endpoints, because both belong to one upstream account.
            /// `model_rewrite` is shared by both endpoints.
            #[serde(rename = "gateway")]
            Gateway {
                name: String,
                /// Default credential for both endpoints (`x-api-key` on the
                /// Anthropic side, `Authorization: Bearer` on the OpenAI side —
                /// the wrappers already differ). Optional so a configuration
                /// whose endpoints each carry an override needs no dummy
                /// provider-level key; every configured endpoint must resolve to
                /// *some* key.
                #[serde(default, serialize_with = "serialize_redacted_secret_option")]
                api_key: Option<SecretString>,
                /// Anthropic-Messages endpoint. Absent ⇒ `/v1/messages` is
                /// served by the OpenAI side's converter.
                #[serde(default, skip_serializing_if = "Option::is_none")]
                anthropic: Option<AnthropicEndpoint>,
                /// OpenAI endpoint. Absent ⇒ `/v1/responses` is a protocol skip.
                #[serde(default, skip_serializing_if = "Option::is_none")]
                openai: Option<OpenAiEndpoint>,
                /// System One endpoint. Absent ⇒ `/v1/systemone` is a protocol
                /// skip. Strictly additive: it does not satisfy the "at least one
                /// of `anthropic:` / `openai:`" rule, because `/v1/messages` has
                /// no protocol-skip fallback and a systemone-only gateway would
                /// answer it with an internal 500.
                #[serde(default, skip_serializing_if = "Option::is_none")]
                systemone: Option<SystemOneEndpoint>,
                $($model_rewrite)*
                $($auto_mode_model)*
                $($provider_routing)*
                $($use_proxy)*
                $($identity)*
                $($rate_limit)*
            },
        }

        impl ProviderConfig {
            pub fn name(&self) -> &str {
                match self {
                    $(
                        ProviderConfig::$variant { name, .. } => name.as_str(),
                    )+
                }
            }

            pub fn use_proxy(&self) -> bool {
                match self {
                    $(
                        ProviderConfig::$variant { use_proxy, .. } => *use_proxy,
                    )+
                }
            }

            pub fn model_rewrite(&self) -> &HashMap<String, String> {
                match self {
                    $(
                        ProviderConfig::$variant { model_rewrite, .. } => model_rewrite,
                    )+
                }
            }

            pub fn rate_limit(&self) -> Option<&RateLimitConfig> {
                match self {
                    $(
                        ProviderConfig::$variant { rate_limit, .. } => rate_limit.as_ref(),
                    )+
                }
            }
        }
    };
}

provider_config! {
    variants = {
        GithubCopilot, Anthropic, OpenaiCompat, OpenaiResponses, SystemOne, Gateway,
    };

    model_rewrite = {
        #[serde(default)]
        model_rewrite: HashMap<String, String>,
    };
    auto_mode_model = {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        auto_mode_model: Option<String>,
    };
    use_proxy = {
        #[serde(default)]
        use_proxy: bool,
    };
    provider_routing = {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_routing: Option<ProviderRouting>,
    };
    identity = {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        user_agent: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        referer: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        headers: BTreeMap<String, String>,
    };
    rate_limit = {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rate_limit: Option<RateLimitConfig>,
    };
}

/// Which OpenAI dialect an `openai:` endpoint block speaks.
///
/// Required (no default): the two choices differ in fidelity — `Responses`
/// is a native passthrough on the `/v1/responses` route while `Chat` is
/// converted — so the operator states it rather than inheriting a lossy
/// guess. A wrong choice surfaces as an upstream 400/404, never as a
/// silent degradation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApi {
    Chat,
    Responses,
}

macro_rules! gateway_endpoints {
    (
        shared = { $($shared:tt)* };
    ) => {
        /// The Anthropic-Messages endpoint of a `gateway` provider.
        #[derive(Debug, Clone, Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        pub struct AnthropicEndpoint {
            $($shared)*
            /// Same meaning as on `type: anthropic` — see [`ThinkingWhenAbsent`].
            #[serde(default)]
            pub thinking_when_absent: ThinkingWhenAbsent,
        }

        /// The OpenAI endpoint of a `gateway` provider. Speaks either Chat
        /// Completions or the Responses API, per `api`.
        #[derive(Debug, Clone, Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        pub struct OpenAiEndpoint {
            $($shared)*
            /// Which OpenAI dialect `api_base` speaks (required).
            pub api: OpenAiApi,
            /// Chat-only knob (same meaning as on `type: openai_compat`),
            /// rejected together with `api: responses`.
            #[serde(default)]
            pub reasoning_echo: bool,
        }

        /// The System One endpoint of a `gateway` provider.
        #[derive(Debug, Clone, Deserialize, Serialize)]
        #[serde(deny_unknown_fields)]
        pub struct SystemOneEndpoint {
            $($shared)*
        }
    };
}

gateway_endpoints! {
    shared = {
        /// Base URL; required and non-empty (a gateway must state its
        /// addresses — the `anthropic` type's OpenRouter default is not
        /// inherited). Requests go to `{api_base}/messages` on the Anthropic
        /// endpoint, `{api_base}/chat/completions` or `{api_base}/responses`
        /// on the OpenAI endpoint according to `api`, and
        /// `{api_base}/systemone` (including `/v1`) on the System One endpoint.
        pub api_base: String,
        /// Overrides the provider-level `api_key` for this endpoint (some
        /// gateways issue one key per protocol). Absent ⇒ the provider key
        /// is used.
        #[serde(default, serialize_with = "serialize_redacted_secret_option")]
        pub api_key: Option<SecretString>,
    };
}

fn default_vscode_version() -> String {
    "1.95.0".to_string()
}

fn default_account_type() -> String {
    "individual".to_string()
}

fn default_api_base_anthropic() -> String {
    "https://openrouter.ai/api/v1".to_string()
}

fn default_api_base_systemone() -> String {
    "https://api.typesafe.ai/v1".to_string()
}

impl ProviderConfig {
    /// Stable machine-readable type label for this provider — the same
    /// string the serde `type` tag deserializes into, so the status
    /// endpoint and any consumer can identify provider kind without
    /// re-deriving it from the enum.
    pub fn type_label(&self) -> &'static str {
        match self {
            ProviderConfig::GithubCopilot { .. } => "github_copilot",
            ProviderConfig::Anthropic { .. } => "anthropic",
            ProviderConfig::OpenaiCompat { .. } => "openai_compat",
            ProviderConfig::OpenaiResponses { .. } => "openai_responses",
            ProviderConfig::SystemOne { .. } => "systemone",
            ProviderConfig::Gateway { .. } => "gateway",
        }
    }

    /// The provider's upstream base URL, when it has one. `github_copilot`
    /// derives its endpoints internally, so it has none.
    pub fn api_base(&self) -> Option<&str> {
        match self {
            ProviderConfig::GithubCopilot { .. } => None,
            ProviderConfig::Anthropic { api_base, .. }
            | ProviderConfig::OpenaiCompat { api_base, .. }
            | ProviderConfig::OpenaiResponses { api_base, .. } => Some(api_base),
            ProviderConfig::SystemOne { api_base, .. } => Some(api_base),
            // A gateway has up to two bases. Its only consumer today is
            // the router's 503-routing warning, which cannot tell which
            // endpoint served the request; report the Anthropic base
            // first and the OpenAI base when there is no Anthropic side.
            ProviderConfig::Gateway {
                anthropic, openai, ..
            } => anthropic
                .as_ref()
                .map(|ep| ep.api_base.as_str())
                .or_else(|| openai.as_ref().map(|ep| ep.api_base.as_str())),
        }
    }

    /// The provider's optional OpenRouter routing block
    /// (`provider_routing:`). `None` on the variants that do not accept
    /// one (`github_copilot`, `openai_responses`, `systemone`) and when
    /// the key is absent.
    pub fn provider_routing(&self) -> Option<&ProviderRouting> {
        match self {
            ProviderConfig::GithubCopilot { .. } | ProviderConfig::OpenaiResponses { .. } => None,
            ProviderConfig::SystemOne { .. } => None,
            ProviderConfig::Anthropic {
                provider_routing, ..
            }
            | ProviderConfig::OpenaiCompat {
                provider_routing, ..
            } => provider_routing.as_ref(),
            ProviderConfig::Gateway {
                provider_routing, ..
            } => provider_routing.as_ref(),
        }
    }

    /// The provider's optional auto mode classifier model
    /// (`auto_mode_model:`). `None` when absent — the provider then never
    /// classifies, and the classifier chain skips it locally.
    ///
    /// Only the variants that can serve `/v1/messages` have the key: a
    /// `systemone` provider speaks the System One protocol and can never
    /// run the classifier.
    pub fn auto_mode_model(&self) -> Option<&str> {
        match self {
            ProviderConfig::GithubCopilot { auto_mode_model, .. }
            | ProviderConfig::Anthropic { auto_mode_model, .. }
            | ProviderConfig::OpenaiCompat { auto_mode_model, .. }
            | ProviderConfig::OpenaiResponses { auto_mode_model, .. } => auto_mode_model.as_deref(),
            ProviderConfig::SystemOne { .. } => None,
            ProviderConfig::Gateway { auto_mode_model, .. } => auto_mode_model.as_deref(),
        }
    }

    /// The provider's reasoning-posture policy, when the provider serves
    /// a request in the **Anthropic** dialect; `None` when it speaks
    /// only the OpenAI dialect.
    ///
    /// The Anthropic dialect has one policy (`thinking_when_absent:`)
    /// and one vocabulary (`thinking` / `output_config.effort`); the
    /// OpenAI dialect has neither — its reasoning knob is
    /// `reasoning_effort`, and the legal values differ per upstream
    /// (`none` is rejected by o-series / gpt-5 / Kimi K3). A gateway
    /// that has an `anthropic:` side answers `/v1/messages` requests
    /// there, so its anthropic-side policy is the one that applies.
    ///
    /// Callers that author their own outbound body (the auto mode
    /// classifier) use this to decide whether the provider already owns
    /// the request's reasoning posture or whether they have to pin one.
    pub fn thinking_policy(&self) -> Option<ThinkingWhenAbsent> {
        match self {
            ProviderConfig::Anthropic {
                thinking_when_absent,
                ..
            } => Some(*thinking_when_absent),
            ProviderConfig::Gateway { anthropic, .. } => {
                anthropic.as_ref().map(|ep| ep.thinking_when_absent)
            }
            ProviderConfig::GithubCopilot { .. }
            | ProviderConfig::OpenaiCompat { .. }
            | ProviderConfig::OpenaiResponses { .. }
            | ProviderConfig::SystemOne { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub name: String,
    pub primary: String,
    #[serde(default)]
    pub fallback_chain: Vec<String>,
    #[serde(default = "default_cooldown_seconds")]
    pub cooldown_seconds: u64,
    #[serde(default = "default_max_retries")]
    pub max_retries_per_provider: u32,
    #[serde(default = "default_max_retries")]
    pub max_retries_total: u32,
}

fn default_cooldown_seconds() -> u64 {
    300
}

fn default_max_retries() -> u32 {
    2
}

impl ModelConfig {
    pub fn chain(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.primary.as_str()).chain(self.fallback_chain.iter().map(String::as_str))
    }
}

fn validate_gateway_anthropic_endpoint(
    name: &str,
    has_provider_key: bool,
    ep: &AnthropicEndpoint,
) -> Result<()> {
    if ep.api_base.trim().is_empty() {
        return Err(ProxyError::Config(format!(
            "provider '{name}': anthropic.api_base must not be empty"
        )));
    }
    if ep.api_key.is_none() && !has_provider_key {
        return Err(ProxyError::Config(format!(
            "provider '{name}': anthropic endpoint has no credential; set \
             anthropic.api_key or the provider-level api_key"
        )));
    }
    Ok(())
}

fn validate_gateway_openai_endpoint(
    name: &str,
    has_provider_key: bool,
    has_provider_routing: bool,
    ep: &OpenAiEndpoint,
) -> Result<()> {
    if ep.api_base.trim().is_empty() {
        return Err(ProxyError::Config(format!(
            "provider '{name}': openai.api_base must not be empty"
        )));
    }
    if ep.api_key.is_none() && !has_provider_key {
        return Err(ProxyError::Config(format!(
            "provider '{name}': openai endpoint has no credential; set \
             openai.api_key or the provider-level api_key"
        )));
    }
    if ep.reasoning_echo && matches!(ep.api, OpenAiApi::Responses) {
        return Err(ProxyError::Config(format!(
            "provider '{name}': openai.reasoning_echo has no meaning with \
             api: responses; remove it or use api: chat"
        )));
    }
    if has_provider_routing && matches!(ep.api, OpenAiApi::Responses) {
        tracing::warn!(
            provider = %name,
            "provider_routing is ignored on the gateway's openai endpoint \
             (api: responses does not inject the OpenRouter provider object); \
             the block still applies to the anthropic endpoint when its base \
             is openrouter.ai"
        );
    }
    Ok(())
}

fn validate_gateway_systemone_endpoint(
    name: &str,
    has_provider_key: bool,
    ep: &SystemOneEndpoint,
) -> Result<()> {
    if ep.api_base.trim().is_empty() {
        return Err(ProxyError::Config(format!(
            "provider '{name}': systemone.api_base must not be empty"
        )));
    }
    if ep.api_key.is_none() && !has_provider_key {
        return Err(ProxyError::Config(format!(
            "provider '{name}': systemone endpoint has no credential; set \
             systemone.api_key or the provider-level api_key"
        )));
    }
    Ok(())
}

impl Config {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| ProxyError::Config(format!("read {}: {e}", path.as_ref().display())))?;
        Self::parse(&raw)
    }

    /// Parse a config from YAML text.
    ///
    /// Two phases, because the `secrets:` block decides *where* the
    /// `${VAR}` values come from and the values decide the rest of the
    /// config:
    ///
    /// 1. pick the `secrets:` block out of the raw text and load the
    ///    overlay (an empty map unless `provider: file`);
    /// 2. expand `${VAR}` against **overlay first, process environment
    ///    second**, then deserialize and validate.
    ///
    /// With no `secrets:` block the overlay is empty and the second
    /// step behaves exactly as it did before the overlay existed.
    pub fn parse(raw: &str) -> Result<Self> {
        let overlay = load_secrets_overlay(raw)?;
        let expanded = expand_env_vars_with_overlay(raw, &overlay);
        let cfg: Config = serde_saphyr::from_str_with_options(&expanded, yaml_options())?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_server()?;
        self.validate_copilot_token_store_keys()?;
        self.validate_copilot_account_types()?;
        self.validate_provider_names()?;
        self.validate_rate_limits()?;
        self.validate_provider_routings()?;
        self.validate_auto_mode_models()?;
        self.validate_auto_mode_review()?;
        self.validate_gateways()?;
        self.validate_systemone_providers()?;
        self.validate_models()
    }

    fn validate_server(&self) -> Result<()> {
        if let Some(key) = &self.server.api_key {
            // An api_key that expanded to "" is not "no auth configured":
            // refuse an empty token instead of accepting any bare Bearer.
            if key.expose_secret().is_empty() {
                return Err(ProxyError::Config(
                    "server.api_key is empty after ${VAR} expansion; remove the field to disable auth, or point the variable at a value"
                        .into(),
                ));
            }
        } else {
            // No api_key deliberately disables authentication; warn loudly
            // because the proxy runs containerized and cannot see whether
            // the host publishes the port.
            tracing::warn!(
                "authentication is DISABLED (no server.api_key); any client that can reach the port can use every configured provider key"
            );
        }
        // A zero body limit rejects every non-empty body rather than
        // meaning "unlimited".
        if self.server.max_request_bytes == 0 {
            return Err(ProxyError::Config(
                "server.max_request_bytes must be greater than 0 (0 is not 'unlimited' -- \
                 axum rejects every non-empty body under a zero limit)"
                    .into(),
            ));
        }
        if self.cooldown_max_backoff_seconds == 0 {
            return Err(ProxyError::Config(
                "cooldown_max_backoff_seconds must be greater than 0".into(),
            ));
        }
        if self.providers.is_empty() {
            return Err(ProxyError::Config("at least one provider required".into()));
        }
        if self.models.is_empty() {
            return Err(ProxyError::Config("at least one model required".into()));
        }
        Ok(())
    }

    fn validate_copilot_token_store_keys(&self) -> Result<()> {
        for p in &self.providers {
            let ProviderConfig::GithubCopilot {
                name,
                token_store_key,
                ..
            } = p
            else {
                continue;
            };
            let Some(key) = token_store_key else {
                continue;
            };
            let raw = key.expose_secret();
            if raw.is_empty() {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': token_store_key is empty after ${{VAR}} expansion; \
                     remove the field to keep the token store in plaintext, or point the \
                     variable at a 64-hex-character value"
                )));
            }
            parse_key(raw)
                .map_err(|msg| ProxyError::Config(format!("provider '{name}': {msg}")))?;
        }
        Ok(())
    }

    fn validate_copilot_account_types(&self) -> Result<()> {
        // `account_type` is interpolated into the token-host URL, so pin it
        // to the three hostnames GitHub operates.
        for p in &self.providers {
            let ProviderConfig::GithubCopilot {
                name, account_type, ..
            } = p
            else {
                continue;
            };
            if !matches!(
                account_type.as_str(),
                "individual" | "business" | "enterprise"
            ) {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': account_type must be one of \
                     individual|business|enterprise (got '{account_type}')"
                )));
            }
        }
        Ok(())
    }

    fn validate_provider_names(&self) -> Result<()> {
        // Names flow into HTTP response headers and log lines, so require a
        // header-safe ASCII set.
        for p in &self.providers {
            let name = p.name();
            let ok = !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
            if !ok {
                return Err(ProxyError::Config(format!(
                    "provider name '{name}' must be non-empty and contain only ASCII \
                     letters, digits, '.', '_' or '-'"
                )));
            }
        }
        Ok(())
    }

    fn validate_rate_limits(&self) -> Result<()> {
        // A zero rpm/tpm/concurrency would reject every request, so zero is
        // never "unlimited".
        for p in &self.providers {
            let Some(rl) = p.rate_limit() else {
                continue;
            };
            let name = p.name();
            if rl.rpm == Some(0) {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': rate_limit.rpm must be at least 1 (0 would reject every request)"
                )));
            }
            if rl.tpm == Some(0) {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': rate_limit.tpm must be at least 1 (0 would reject every request)"
                )));
            }
            if rl.max_concurrency == Some(0) {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': rate_limit.max_concurrency must be at least 1 (0 would reject every request)"
                )));
            }
            if let Some(wait) = rl.max_wait_ms.filter(|wait| *wait > MAX_WAIT_MS_CEILING) {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': rate_limit.max_wait_ms must be at most {MAX_WAIT_MS_CEILING} (got {wait}); \
                     waiting past one window slide can never buy more capacity"
                )));
            }
            if !rl.has_a_limit() {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': rate_limit block carries no limit; \
                     set at least one of rpm, tpm or max_concurrency"
                )));
            }
        }
        Ok(())
    }

    fn validate_provider_routings(&self) -> Result<()> {
        // An empty provider_routing block is rejected like an empty
        // rate_limit block; reachability stays an OpenRouter-side question.
        for p in &self.providers {
            let Some(routing) = p.provider_routing() else {
                continue;
            };
            validate_provider_routing(p.name(), routing)?;
        }
        Ok(())
    }

    fn validate_auto_mode_models(&self) -> Result<()> {
        // The classifier model goes upstream verbatim; an empty value can
        // only fail at review time.
        for p in &self.providers {
            let Some(model) = p.auto_mode_model() else {
                continue;
            };
            if model.trim().is_empty() {
                return Err(ProxyError::Config(format!(
                    "provider '{}': auto_mode_model must not be empty; remove the field to \
                     stop this provider from serving the auto mode classifier",
                    p.name()
                )));
            }
        }
        Ok(())
    }

    fn validate_auto_mode_review(&self) -> Result<()> {
        // A zero budget is not "off": it makes every review unavailable.
        if !self.auto_mode_review.enabled {
            return Ok(());
        }
        if self.auto_mode_review.timeout_ms == 0 {
            return Err(ProxyError::Config(
                "auto_mode_review.timeout_ms must be greater than 0 (a zero budget makes \
                 every verdict unavailable; use enabled: false to turn the review off)"
                    .into(),
            ));
        }
        if self.auto_mode_review.timeout_ms > AUTO_MODE_REVIEW_MAX_TIMEOUT_MS {
            return Err(ProxyError::Config(format!(
                "auto_mode_review.timeout_ms must be at most {AUTO_MODE_REVIEW_MAX_TIMEOUT_MS} \
                 (a larger value overflows the review deadline)"
            )));
        }
        if self.auto_mode_review.max_verdicts == 0 {
            return Err(ProxyError::Config(
                "auto_mode_review.max_verdicts must be greater than 0 (a zero budget makes \
                 every verdict unavailable; use enabled: false to turn the review off)"
                    .into(),
            ));
        }
        if self.auto_mode_review.transcript_max_bytes == 0 {
            return Err(ProxyError::Config(
                "auto_mode_review.transcript_max_bytes must be greater than 0 (a zero budget \
                 sends the classifier an empty transcript; use enabled: false to turn the \
                 review off)"
                    .into(),
            ));
        }
        if !self
            .providers
            .iter()
            .any(|p| p.auto_mode_model().is_some())
        {
            tracing::warn!(
                "auto_mode_review is enabled but no provider sets auto_mode_model; every \
                 review will answer 'unavailable' and the client will fall back to its \
                 local classifier"
            );
        }
        Ok(())
    }

    fn validate_gateways(&self) -> Result<()> {
        // A gateway needs at least one endpoint; each endpoint needs a base
        // URL and a credential. Empty ${VAR} expansions stay accepted here.
        for p in &self.providers {
            let ProviderConfig::Gateway {
                name,
                api_key,
                anthropic,
                openai,
                systemone,
                provider_routing,
                ..
            } = p
            else {
                continue;
            };
            if anthropic.is_none() && openai.is_none() {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': gateway requires at least one of 'anthropic:' or 'openai:'"
                )));
            }
            let has_provider_key = api_key.is_some();
            if let Some(ep) = anthropic {
                validate_gateway_anthropic_endpoint(name, api_key.is_some(), ep)?;
            }
            if let Some(ep) = openai {
                validate_gateway_openai_endpoint(
                    name,
                    has_provider_key,
                    provider_routing.is_some(),
                    ep,
                )?;
            }
            if let Some(ep) = systemone {
                validate_gateway_systemone_endpoint(name, has_provider_key, ep)?;
            }
        }
        Ok(())
    }

    fn validate_systemone_providers(&self) -> Result<()> {
        // A standalone systemone provider derives its URL from api_base; an
        // explicitly empty value can never work.
        for p in &self.providers {
            let ProviderConfig::SystemOne { name, api_base, .. } = p else {
                continue;
            };
            if api_base.trim().is_empty() {
                return Err(ProxyError::Config(format!(
                    "provider '{name}': api_base must not be empty (remove the field to use \
                     the default https://api.typesafe.ai/v1)"
                )));
            }
        }
        Ok(())
    }

    fn validate_models(&self) -> Result<()> {
        let provider_names: std::collections::HashSet<&str> =
            self.providers.iter().map(|p| p.name()).collect();
        for m in &self.models {
            if !provider_names.contains(m.primary.as_str()) {
                return Err(ProxyError::Config(format!(
                    "model '{}' primary '{}' not in providers list",
                    m.name, m.primary
                )));
            }
            for fb in &m.fallback_chain {
                if !provider_names.contains(fb.as_str()) {
                    return Err(ProxyError::Config(format!(
                        "model '{}' fallback '{}' not in providers list",
                        m.name, fb
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn find_model(&self, name: &str) -> Option<&ModelConfig> {
        self.models.iter().find(|m| m.name == name)
    }

    pub fn find_provider(&self, name: &str) -> Option<&ProviderConfig> {
        self.providers.iter().find(|p| p.name() == name)
    }
}

/// Load the `${VAR}` overlay described by the config's `secrets:`
/// block.
///
/// Returns an empty map unless `secrets.provider` is `file` — the
/// common case, where the process environment remains the only source
/// and the expansion behavior is exactly what it always was.
fn load_secrets_overlay(raw: &str) -> Result<HashMap<String, String>> {
    let secrets_cfg = extract_secrets_config(raw)?;
    if !secrets_cfg.provider.uses_file() {
        return Ok(HashMap::new());
    }
    let Some(path) = secrets_cfg.file_path() else {
        return Err(ProxyError::Config(
            "secrets.provider is 'file' but secrets.file.path is not set".into(),
        ));
    };
    // The path itself may carry a `${VAR}` reference, resolved from
    // the process environment only: the overlay cannot describe where
    // the overlay lives.
    let path = expand_env_vars(path);
    secrets_cfg.read_overlay(Path::new(&path))
}

/// Parser options shared by every YAML entry point.
///
/// Each field pins a behavior that `serde-saphyr` does not default to
/// but that this config format relies on:
///
/// - `LastWins` reproduces `serde_yaml`'s handling of duplicate keys in
///   a mapping (the later value wins). `config.example.yaml` promises
///   exactly that for `model_rewrite`; `serde-saphyr` errors instead.
/// - `AsOrdinary` keeps YAML merge keys (`<<`) as ordinary keys, as
///   `serde_yaml` did. The default (`Merge`) expands them, which would
///   silently let one mapping inject fields into another.
/// - `with_snippet = false` keeps source lines out of error messages. A
///   parse error next to an `api_key:` line must never echo the secret
///   into the startup log.
fn yaml_options() -> serde_saphyr::Options {
    let mut options = serde_saphyr::Options::default();
    options.duplicate_keys = serde_saphyr::DuplicateKeyPolicy::LastWins;
    options.merge_keys = serde_saphyr::MergeKeyPolicy::AsOrdinary;
    options.with_snippet = false;
    options
}

/// Pick the `secrets:` block out of the raw config text.
///
/// Deliberately lenient about everything *except* the block itself:
/// the raw text is parsed into a generic YAML value so that a
/// type error elsewhere in the config (say `max_retries: ${N}` where
/// `N` is not set) is still reported by the real parse in
/// `Config::parse`, with the message the operator expects. Only the
/// `secrets:` block is type-checked here.
fn extract_secrets_config(raw: &str) -> Result<SecretsConfig> {
    // A YAML syntax error is reported verbatim by the main parse; this
    // phase must not turn it into a different error. Parsing into
    // `serde_json::Value` (serde-saphyr has no generic YAML value) also
    // means a file with non-string mapping keys lands here; the main
    // parse still rejects it loudly.
    let Ok(value) = serde_saphyr::from_str_with_options::<serde_json::Value>(raw, yaml_options())
    else {
        return Ok(SecretsConfig::default());
    };
    let Some(block) = value.get("secrets") else {
        return Ok(SecretsConfig::default());
    };
    if block.is_null() {
        return Ok(SecretsConfig::default());
    }
    serde_json::from_value::<SecretsConfig>(block.clone())
        .map_err(|e| ProxyError::Config(format!("secrets: {e}")))
}

/// Expand ${VAR} / $VAR references in a string using process environment.
///
/// Supports bash-style `${VAR:-default}` for fallback values: when VAR is
/// unset or empty, the literal `default` is emitted (no `env var ... not set`
/// warning is logged). `default` may be wrapped in matching single or double
/// quotes (`${VAR:-"hello world"}`, `${VAR:-'hello world'}`); the wrapping
/// characters are stripped. Unmatched quotes are kept verbatim.
fn expand_env_vars(input: &str) -> String {
    expand_env_vars_with_overlay(input, &HashMap::new())
}

/// Expand ${VAR} / $VAR references in a string.
///
/// Resolution order is **overlay first, process environment second**,
/// then the `${VAR:-default}` fallback, then empty. The overlay wins
/// because it is the current source of truth: an environment variable
/// left over from the previous deployment must never silently
/// override a key that the secret file just supplied.
///
/// The `${VAR:-default}` rules are the ones documented on
/// [`expand_env_vars`], which is this function with an empty overlay.
fn expand_env_vars_with_overlay(input: &str, overlay: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'{' {
                if let Some(end) = input[i + 2..].find('}') {
                    let inner = &input[i + 2..i + 2 + end];
                    // Bash-style ${VAR:-default} falls back when VAR is
                    // unset OR empty; ${VAR-default} only when unset.
                    // We support the colon-prefixed form because that is
                    // what template literals and .env style configs reach
                    // for.
                    let (var_name, default) = match inner.split_once(":-") {
                        Some((v, d)) => (v, Some(strip_outer_quotes(d))),
                        None => (inner, None),
                    };

                    match lookup_var(var_name, overlay) {
                        Some(val) if !val.is_empty() => {
                            out.push_str(&val);
                        }
                        Some(_) => {
                            // Set but empty. Treat as unset for the
                            // purposes of `:-`. With no default, the
                            // original code emitted empty silently.
                            if let Some(d) = default {
                                out.push_str(d);
                            }
                        }
                        None => match default {
                            Some(d) => out.push_str(d),
                            None => {
                                tracing::warn!("env var {} not set", var_name);
                            }
                        },
                    }
                    i += 3 + end;
                    continue;
                }
            } else if bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_' {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                {
                    end += 1;
                }
                let var = &input[start..end];
                match lookup_var(var, overlay) {
                    Some(val) => {
                        out.push_str(&val);
                    }
                    None => {
                        tracing::warn!("env var {} not set", var);
                    }
                }
                i = end;
                continue;
            }
        }
        let ch = input[i..].chars().next().expect("valid UTF-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Resolve `name` for expansion, overlay first.
///
/// Returns `None` when the name is set nowhere; `Some(value)` when it
/// is — possibly the empty string, which the `${VAR:-default}` form
/// treats as "unset" exactly like an empty environment variable does.
///
/// The source is logged, never the value: an operator needs to know
/// *where* a key came from, and the key itself is the secret.
fn lookup_var(name: &str, overlay: &HashMap<String, String>) -> Option<String> {
    if let Some(val) = overlay.get(name) {
        tracing::info!(
            var = name,
            source = "file",
            "secret resolved from secrets file"
        );
        return Some(val.clone());
    }
    match std::env::var(name) {
        Ok(val) => {
            tracing::debug!(
                var = name,
                source = "env",
                "secret resolved from environment"
            );
            Some(val)
        }
        Err(_) => None,
    }
}

/// Strip matching outer single or double quotes from `s`. Unmatched
/// quotes are preserved verbatim. Intended for the `default` half of
/// `${VAR:-default}` so users can write `${VAR:-"hello world"}` and
/// get `hello world`, mirroring shell behaviour.
fn strip_outer_quotes(s: &str) -> &str {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 {
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return &trimmed[1..trimmed.len() - 1];
        }
    }
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expect_variant;
    use crate::secrets::{secret_string, SecretsProvider};
    use crate::test_support;

    #[test]
    fn rate_limit_parses_on_every_provider_type() {
        // The knob is declared once in `provider_config!` and spliced into
        // every variant; every provider type must parse it and expose it
        // identically through the accessor and serialization.
        let blocks = [
            r#"
providers:
  - name: p
    type: github_copilot
    rate_limit:
      rpm: 190
      tpm: 9500000
      max_concurrency: 8
      max_wait_ms: 1500
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    rate_limit:
      rpm: 190
      tpm: 9500000
      max_concurrency: 8
      max_wait_ms: 1500
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: openai_compat
    api_key: sk-test
    api_base: https://x.example/v1
    rate_limit:
      rpm: 190
      tpm: 9500000
      max_concurrency: 8
      max_wait_ms: 1500
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: openai_responses
    api_key: sk-test
    api_base: https://x.example/v1
    rate_limit:
      rpm: 190
      tpm: 9500000
      max_concurrency: 8
      max_wait_ms: 1500
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: systemone
    api_key: sk-test
    rate_limit:
      rpm: 190
      tpm: 9500000
      max_concurrency: 8
      max_wait_ms: 1500
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: gateway
    api_key: sk-test
    anthropic:
      api_base: https://x.example/anthropic
    rate_limit:
      rpm: 190
      tpm: 9500000
      max_concurrency: 8
      max_wait_ms: 1500
models:
  - name: gpt-4
    primary: p
"#,
        ];
        for raw in blocks {
            let cfg = Config::parse(raw).unwrap_or_else(|e| panic!("parse failed: {e}"));
            let provider = &cfg.providers[0];
            let rl = provider.rate_limit().expect("rate_limit present");
            assert_eq!(rl.rpm, Some(190), "rpm on {}", provider.type_label());
            assert_eq!(rl.tpm, Some(9_500_000), "tpm");
            assert_eq!(rl.max_concurrency, Some(8), "max_concurrency");
            assert_eq!(rl.max_wait_ms, Some(1500), "max_wait_ms");
            assert_eq!(rl.max_wait(), std::time::Duration::from_millis(1500));
            let value = serde_json::to_value(provider).unwrap();
            assert_eq!(
                value["rate_limit"]["rpm"], 190,
                "serialized rpm on {}",
                provider.type_label()
            );
            assert_eq!(value["rate_limit"]["tpm"], 9_500_000, "serialized tpm");
            assert_eq!(
                value["rate_limit"]["max_concurrency"], 8,
                "serialized max_concurrency"
            );
            assert_eq!(
                value["rate_limit"]["max_wait_ms"], 1500,
                "serialized max_wait_ms"
            );
        }
    }

    #[test]
    fn rate_limit_accessor_reads_every_variant() {
        // The shared accessor must also work for the variants with
        // different required-field shapes: copilot (no base/key),
        // openai_compat, openai_responses.
        let raws = [
            ("github_copilot", "", 190u32),
            ("openai_compat", "    api_key: sk-test\n    api_base: https://x.example/v1\n", 20u32),
            ("openai_responses", "    api_key: sk-test\n    api_base: https://x.example/v1\n", 20u32),
        ];
        for (kind, extra, rpm) in raws {
            let raw = format!(
                r#"
providers:
  - name: p
    type: {kind}
{extra}    rate_limit:
      rpm: {rpm}
models:
  - name: gpt-4
    primary: p
"#
            );
            let cfg = Config::parse(&raw).unwrap_or_else(|e| panic!("parse failed: {e}"));
            let rl = cfg.providers[0].rate_limit().expect("rate_limit present");
            assert_eq!(rl.rpm, Some(rpm), "variant {kind}");
        }
    }

    #[test]
    fn rate_limit_block_without_any_limit_is_rejected() {
        // A block with none of rpm/tpm/max_concurrency does nothing but
        // cost a lock per request — refuse it instead of silently
        // accepting a no-op.
        let raw = r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    rate_limit: {}
models:
  - name: gpt-4
    primary: p
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            format!("{err}").contains("set at least one of rpm, tpm or max_concurrency"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rate_limit_zero_values_are_rejected() {
        // 0 is not "unlimited" — a zero knob would reject every request
        // to the provider.
        for (field, yaml) in [
            ("rpm", "      rpm: 0\n"),
            ("tpm", "      tpm: 0\n"),
            ("max_concurrency", "      max_concurrency: 0\n"),
        ] {
            let raw = format!(
                r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    rate_limit:
{yaml}models:
  - name: gpt-4
    primary: p
"#
            );
            let err = Config::parse(&raw).unwrap_err();
            assert!(
                format!("{err}").contains(&format!("rate_limit.{field} must be at least 1")),
                "field {field}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn rate_limit_absurd_max_wait_is_rejected() {
        // `Instant::now() + max_wait` panics on clock overflow, and a
        // wait past one window slide can never buy more capacity — both
        // make an absurd value an operator typo, not a tuning choice.
        let raw = r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    rate_limit:
      rpm: 1
      max_wait_ms: 99999999999999999
models:
  - name: gpt-4
    primary: p
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            format!("{err}").contains("rate_limit.max_wait_ms must be at most"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rate_limit_max_wait_at_the_ceiling_is_accepted() {
        // The boundary itself is fine — the ceiling rejects absurd
        // values, not the whole upper range.
        let raw = format!(
            r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    rate_limit:
      rpm: 1
      max_wait_ms: {MAX_WAIT_MS_CEILING}
models:
  - name: gpt-4
    primary: p
"#
        );
        let cfg = Config::parse(&raw).expect("ceiling value parses");
        expect_variant!(&cfg.providers[0], ProviderConfig::Anthropic { rate_limit, .. } => {
            let rl = rate_limit.as_ref().expect("rate_limit present");
            assert_eq!(rl.max_wait_ms, Some(MAX_WAIT_MS_CEILING));
        });
    }

    #[test]
    fn rate_limit_unknown_subfield_is_a_parse_error() {
        // `deny_unknown_fields` must extend into the rate_limit block:
        // a typo'd knob (`rps`) must not silently vanish.
        let raw = r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    rate_limit:
      rps: 5
models:
  - name: gpt-4
    primary: p
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(format!("{err}").contains("rps"), "unexpected error: {err}");
    }

    #[test]
    fn rate_limit_max_wait_defaults_to_2000ms() {
        let rl = RateLimitConfig {
            rpm: Some(1),
            tpm: None,
            max_concurrency: None,
            max_wait_ms: None,
        };
        assert_eq!(rl.max_wait(), std::time::Duration::from_millis(2000));
        let rl = RateLimitConfig {
            max_wait_ms: Some(0),
            ..rl
        };
        assert_eq!(rl.max_wait(), std::time::Duration::ZERO);
    }

    #[test]
    fn auto_mode_review_block_parses_with_its_defaults() {
        // The block is off by default and every knob has a default, so a
        // config that never mentions auto mode parses exactly as before.
        let raw = r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
models:
  - name: gpt-4
    primary: p
"#;
        let cfg = Config::parse(raw).expect("parses");
        assert!(!cfg.auto_mode_review.enabled);
        assert_eq!(cfg.auto_mode_review.mode, AutoModeReviewMode::Batched);
        assert_eq!(cfg.auto_mode_review.timeout_ms, 8_000);
        assert_eq!(cfg.auto_mode_review.max_verdicts, 16);
        assert_eq!(cfg.auto_mode_review.transcript_max_bytes, 32_768);
    }

    #[test]
    fn auto_mode_review_block_reads_explicit_values() {
        let raw = r#"
auto_mode_review:
  enabled: true
  mode: per_action
  timeout_ms: 3000
  max_verdicts: 4
  transcript_max_bytes: 1024
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    auto_mode_model: claude-haiku-5-5
models:
  - name: gpt-4
    primary: p
"#;
        let cfg = Config::parse(raw).expect("parses");
        assert!(cfg.auto_mode_review.enabled);
        assert_eq!(cfg.auto_mode_review.mode, AutoModeReviewMode::PerAction);
        assert_eq!(cfg.auto_mode_review.timeout_ms, 3_000);
        assert_eq!(cfg.auto_mode_review.max_verdicts, 4);
        assert_eq!(cfg.auto_mode_review.transcript_max_bytes, 1_024);
        assert_eq!(
            cfg.providers[0].auto_mode_model(),
            Some("claude-haiku-5-5")
        );
    }

    #[test]
    fn auto_mode_review_mode_batched_parses_and_unknown_value_is_rejected() {
        let raw = r#"
auto_mode_review:
  enabled: true
  mode: batched
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    auto_mode_model: claude-haiku-5-5
models:
  - name: gpt-4
    primary: p
"#;
        let cfg = Config::parse(raw).expect("parses");
        assert_eq!(cfg.auto_mode_review.mode, AutoModeReviewMode::Batched);

        // A typo'd mode must refuse to start rather than silently fall
        // back to either dispatch shape.
        let raw = raw.replace("mode: batched", "mode: batch");
        let err = Config::parse(&raw).unwrap_err();
        assert!(format!("{err}").contains("batch"), "unexpected error: {err}");
    }

    #[test]
    fn auto_mode_review_unknown_subfield_is_a_parse_error() {
        // `deny_unknown_fields` must extend into the block: a typo'd
        // knob must not silently vanish.
        let raw = r#"
auto_mode_review:
  enabled: true
  timeout: 3000
providers:
  - name: p
    type: anthropic
    api_key: sk-test
models:
  - name: gpt-4
    primary: p
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(format!("{err}").contains("timeout"), "unexpected error: {err}");
    }

    #[test]
    fn auto_mode_model_parses_on_every_provider_that_can_classify() {
        // The knob is declared once and spliced into the five variants
        // that can classify (all except `systemone`), so every classifying
        // type must accept and expose it.
        let blocks = [
            r#"
providers:
  - name: p
    type: github_copilot
    auto_mode_model: claude-haiku-5-5
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    auto_mode_model: claude-haiku-5-5
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: openai_compat
    api_key: sk-test
    api_base: https://x.example/v1
    auto_mode_model: smol-4-8
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: openai_responses
    api_key: sk-test
    api_base: https://x.example/v1
    auto_mode_model: smol-4-8
models:
  - name: gpt-4
    primary: p
"#,
            r#"
providers:
  - name: p
    type: gateway
    api_key: sk-test
    openai:
      api_base: https://x.example/v1
      api: chat
    auto_mode_model: smol-4-8
models:
  - name: gpt-4
    primary: p
"#,
        ];
        for raw in blocks {
            let cfg = Config::parse(raw).unwrap_or_else(|e| panic!("parse failed: {e}"));
            assert!(
                cfg.providers[0].auto_mode_model().is_some(),
                "auto_mode_model missing on {}",
                cfg.providers[0].type_label()
            );
        }
    }

    #[test]
    fn auto_mode_model_is_absent_by_default() {
        // A provider without the key never classifies — the classifier
        // chain skips it locally.
        let raw = r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
models:
  - name: gpt-4
    primary: p
"#;
        let cfg = Config::parse(raw).expect("parses");
        assert_eq!(cfg.providers[0].auto_mode_model(), None);
    }

    #[test]
    fn empty_auto_mode_model_is_rejected() {
        // The value goes out verbatim as the upstream model id; an empty
        // one would be sent as the model name.
        let raw = r#"
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    auto_mode_model: ""
models:
  - name: gpt-4
    primary: p
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            format!("{err}").contains("auto_mode_model must not be empty"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn auto_mode_timeout_above_the_ceiling_is_rejected() {
        let raw = format!(
            r#"
auto_mode_review:
  enabled: true
  timeout_ms: {}
providers:
  - name: p
    type: anthropic
    api_key: sk-test
    auto_mode_model: claude-haiku-5-5
models:
  - name: gpt-4
    primary: p
"#,
            AUTO_MODE_REVIEW_MAX_TIMEOUT_MS + 1
        );
        let err = Config::parse(&raw).unwrap_err();
        assert!(
            format!("{err}").contains("timeout_ms must be at most"),
            "unexpected error: {err}"
        );
        let ok = raw.replace(&(AUTO_MODE_REVIEW_MAX_TIMEOUT_MS + 1).to_string(),
                             &AUTO_MODE_REVIEW_MAX_TIMEOUT_MS.to_string());
        let cfg = Config::parse(&ok).expect("ceiling is accepted");
        assert_eq!(cfg.auto_mode_review.timeout_ms, AUTO_MODE_REVIEW_MAX_TIMEOUT_MS);
    }

    #[test]
    fn zero_auto_mode_budgets_are_rejected() {
        // A zero budget is not "off": it makes every verdict
        // `unavailable`. `enabled: false` is how the review is turned off.
        for (block, needle) in [
            ("  timeout_ms: 0\n", "timeout_ms must be greater than 0"),
            ("  max_verdicts: 0\n", "max_verdicts must be greater than 0"),
            (
                "  transcript_max_bytes: 0\n",
                "transcript_max_bytes must be greater than 0",
            ),
        ] {
            let raw = format!(
                r#"
auto_mode_review:
  enabled: true
{block}providers:
  - name: p
    type: anthropic
    api_key: sk-test
    auto_mode_model: claude-haiku-5-5
models:
  - name: gpt-4
    primary: p
"#
            );
            let err = Config::parse(&raw).unwrap_err();
            assert!(
                format!("{err}").contains(needle),
                "unexpected error for {block}: {err}"
            );
        }
    }

    #[test]
    fn env_var_expansion() {
        let mut env = test_support::env_lock();
        env.set_var("LLMPROXY_TEST_VAR", "hello");
        let expanded = expand_env_vars("key=${LLMPROXY_TEST_VAR}-end");
        assert_eq!(expanded, "key=hello-end");
    }

    #[test]
    fn missing_env_var_expands_to_empty() {
        let mut env = test_support::env_lock();
        env.remove_var("LLMPROXY_DEFINITELY_NOT_SET");
        let expanded = expand_env_vars("foo=${LLMPROXY_DEFINITELY_NOT_SET}bar");
        assert_eq!(expanded, "foo=bar");
    }

    #[test]
    fn config_parses_minimal() {
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(cfg.providers.len(), 1);
        assert_eq!(cfg.models.len(), 1);
        assert_eq!(cfg.server.listen, "127.0.0.1:8080");
    }

    #[test]
    fn max_request_bytes_defaults_to_32_mib_and_can_be_overridden() {
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(cfg.server.max_request_bytes, default_max_request_bytes());
        assert_eq!(cfg.server.max_request_bytes, 32 * 1024 * 1024);

        let raw = r#"
server:
  max_request_bytes: 1048576
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(cfg.server.max_request_bytes, 1_048_576);
    }

    #[test]
    fn cooldown_max_backoff_defaults_to_14400_and_can_be_overridden() {
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(
            cfg.cooldown_max_backoff_seconds,
            default_cooldown_max_backoff_seconds()
        );
        assert_eq!(cfg.cooldown_max_backoff_seconds, 14_400);

        let raw = r#"
cooldown_max_backoff_seconds: 600
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(cfg.cooldown_max_backoff_seconds, 600);
    }

    #[test]
    fn validation_rejects_a_zero_cooldown_backoff_cap() {
        let raw = r#"
cooldown_max_backoff_seconds: 0
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            format!("{err}").contains("cooldown_max_backoff_seconds"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validation_rejects_a_zero_body_limit() {
        // 0 is NOT "unlimited" in axum: `DefaultBodyLimit::max(0)` wraps
        // the body in `Limited::new(body, 0)`, which rejects every body
        // that carries data. Wiring it through would brick the proxy,
        // so the configuration is refused at startup instead.
        let raw = r#"
server:
  max_request_bytes: 0
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            format!("{err}").contains("max_request_bytes"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn upstream_details_are_exposed_unless_the_config_says_otherwise() {
        // The switch exists to *reduce* what a client can
        // see, so its default must keep today's behaviour.
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert!(cfg.server.expose_upstream_details);

        let raw = r#"
server:
  expose_upstream_details: false
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert!(!cfg.server.expose_upstream_details);
    }

    #[test]
    fn config_rejects_a_provider_name_that_is_not_header_safe() {
        // A provider name lands in the
        // `x-llmproxy-failed-providers` header, so it must be a legal
        // header value.
        let raw = r#"
providers:
  - name: "bad name"
    type: github_copilot
models:
  - name: gpt-4
    primary: "bad name"
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            format!("{err}").contains("must be non-empty and contain only ASCII"),
            "{err}"
        );
    }

    #[test]
    fn config_rejects_unknown_provider() {
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: openrouter
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(format!("{err}").contains("not in providers"));
    }

    #[test]
    fn config_rejects_unknown_copilot_account_type() {
        // `account_type` is interpolated into the token host
        // (`https://api.{account_type}.githubcopilot.com`); a typo must
        // fail validation — naming the provider — instead of pointing
        // the GitHub token at an unintended subdomain.
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
    account_type: indivdual
models:
  - name: gpt-4
    primary: copilot
"#;
        let err = Config::parse(raw).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("account_type must be one of"), "{msg}");
        assert!(msg.contains("indivdual"), "{msg}");
        assert!(msg.contains("'copilot'"), "{msg}");
    }

    #[test]
    fn config_accepts_all_documented_copilot_account_types() {
        for account_type in ["individual", "business", "enterprise"] {
            let raw = format!(
                r#"
providers:
  - name: copilot
    type: github_copilot
    account_type: {account_type}
models:
  - name: gpt-4
    primary: copilot
"#
            );
            let cfg = Config::parse(&raw).unwrap();
            let ProviderConfig::GithubCopilot {
                account_type: got, ..
            } = cfg.find_provider("copilot").unwrap()
            else {
                panic!("expected a github_copilot provider");
            };
            assert_eq!(got, account_type);
        }

        // Absent field → the documented default (`individual`) is
        // unaffected by the whitelist.
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        let ProviderConfig::GithubCopilot { account_type, .. } =
            cfg.find_provider("copilot").unwrap()
        else {
            panic!("expected a github_copilot provider");
        };
        assert_eq!(account_type, "individual");
    }

    #[test]
    fn user_agent_defaults_to_claude_code() {
        // The whole point of the identity simulation: with no config
        // override, outbound requests must present the Claude Code UA so
        // providers don't label the proxy "Unknown". Both the manual
        // Default impl and the serde default for an absent `user_agent:`
        // key must yield it.
        assert_eq!(
            Config::default().user_agent,
            "claude-cli/2.1.224 (external, claude-vscode, agent-sdk/0.3.224)"
        );

        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(
            cfg.user_agent,
            "claude-cli/2.1.224 (external, claude-vscode, agent-sdk/0.3.224)"
        );
    }

    #[test]
    fn user_agent_parses_from_config() {
        let raw = r#"
user_agent: "custom-agent/9.9"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(cfg.user_agent, "custom-agent/9.9");
    }

    #[test]
    fn user_agent_rejects_unknown_fields() {
        // deny_unknown_fields is on Config; a typo'd key must surface as
        // a YAML error rather than being silently ignored.
        let raw = r#"
user_agentt: "typo"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(matches!(err, ProxyError::Yaml(_)), "got: {err:?}");
    }

    #[test]
    fn env_expansion_supports_unbraced_names_and_unicode() {
        let mut env = test_support::env_lock();
        env.set_var("LLMPROXY_UNBRACED_VAR", "值");

        let expanded = expand_env_vars("前缀-$LLMPROXY_UNBRACED_VAR-后缀");

        assert_eq!(expanded, "前缀-值-后缀");
        assert_eq!(
            expand_env_vars("literal-$9-${UNCLOSED"),
            "literal-$9-${UNCLOSED"
        );
    }

    #[test]
    fn env_expansion_bash_default_unset_var_uses_default() {
        let mut env = test_support::env_lock();
        env.remove_var("LLMPROXY_DEFINITELY_NOT_SET");
        let expanded = expand_env_vars("key=${LLMPROXY_DEFINITELY_NOT_SET:-fallback}-end");
        assert_eq!(expanded, "key=fallback-end");
    }

    #[test]
    fn env_expansion_bash_default_set_var_wins_over_default() {
        let mut env = test_support::env_lock();
        env.set_var("LLMPROXY_BASH_DEFAULT_SET", "actual");
        let expanded = expand_env_vars("key=${LLMPROXY_BASH_DEFAULT_SET:-fallback}");
        assert_eq!(expanded, "key=actual");
    }

    #[test]
    fn env_expansion_bash_default_empty_var_uses_default() {
        // Bash `:-` treats empty as null. Match that behaviour.
        let mut env = test_support::env_lock();
        env.set_var("LLMPROXY_BASH_DEFAULT_EMPTY", "");
        let expanded = expand_env_vars("key=${LLMPROXY_BASH_DEFAULT_EMPTY:-fallback}");
        assert_eq!(expanded, "key=fallback");
    }

    #[test]
    fn env_expansion_bash_default_strips_double_quotes() {
        let mut env = test_support::env_lock();
        env.remove_var("LLMPROXY_BASH_DEFAULT_QUOTED");
        let expanded = expand_env_vars("k=${LLMPROXY_BASH_DEFAULT_QUOTED:-\"hello world\"}-e");
        assert_eq!(expanded, "k=hello world-e");
    }

    #[test]
    fn env_expansion_bash_default_strips_single_quotes() {
        let mut env = test_support::env_lock();
        env.remove_var("LLMPROXY_BASH_DEFAULT_SQUOTED");
        let expanded = expand_env_vars("k=${LLMPROXY_BASH_DEFAULT_SQUOTED:-'hello world'}-e");
        assert_eq!(expanded, "k=hello world-e");
    }

    #[test]
    fn env_expansion_bash_default_unmatched_quote_passes_through() {
        let mut env = test_support::env_lock();
        env.remove_var("LLMPROXY_BASH_DEFAULT_UNMATCHED");
        // Bare brace without quotes — default is literal.
        let expanded = expand_env_vars("k=${LLMPROXY_BASH_DEFAULT_UNMATCHED:-hello}");
        assert_eq!(expanded, "k=hello");
    }

    #[test]
    fn env_expansion_bash_default_empty_default_substitutes_empty() {
        let mut env = test_support::env_lock();
        env.remove_var("LLMPROXY_BASH_DEFAULT_EMPTY_D");
        let expanded = expand_env_vars("k=${LLMPROXY_BASH_DEFAULT_EMPTY_D:-}-e");
        assert_eq!(expanded, "k=-e");
    }

    #[test]
    fn env_expansion_reaches_shared_provider_and_endpoint_fields() {
        let mut env = test_support::env_lock();
        env.set_var("LLMPROXY_P2_UPSTREAM_MODEL", "upstream-model");
        env.set_var("LLMPROXY_P2_AUTO_MODE_MODEL", "auto-model");
        env.set_var("LLMPROXY_P2_USE_PROXY", "true");
        env.set_var("LLMPROXY_P2_RPM", "7");
        env.set_var("LLMPROXY_P2_ROUTE_ONLY", "DeepInfra");
        env.set_var("LLMPROXY_P2_USER_AGENT", "omp/18.14.0");
        env.set_var("LLMPROXY_P2_REFERER", "https://omp.sh/");
        env.set_var("LLMPROXY_P2_HEADER", "omp");
        env.set_var("LLMPROXY_P2_GATEWAY_KEY", "gateway-key");
        env.set_var("LLMPROXY_P2_ANTHROPIC_BASE", "https://example.test/anthropic");
        env.set_var("LLMPROXY_P2_ANTHROPIC_KEY", "anthropic-key");
        env.set_var("LLMPROXY_P2_OPENAI_BASE", "https://example.test/openai");
        env.set_var("LLMPROXY_P2_OPENAI_KEY", "openai-key");
        env.set_var("LLMPROXY_P2_SYSTEMONE_BASE", "https://example.test/systemone/v1");
        env.set_var("LLMPROXY_P2_SYSTEMONE_KEY", "systemone-key");

        let raw = r#"
providers:
  - name: router
    type: anthropic
    api_key: sk-test
    api_base: "https://openrouter.ai/api/v1"
    model_rewrite:
      "claude-x": "${LLMPROXY_P2_UPSTREAM_MODEL}"
    auto_mode_model: "${LLMPROXY_P2_AUTO_MODE_MODEL}"
    use_proxy: ${LLMPROXY_P2_USE_PROXY}
    rate_limit:
      rpm: ${LLMPROXY_P2_RPM}
    provider_routing:
      only: ["${LLMPROXY_P2_ROUTE_ONLY}"]
    user_agent: "${LLMPROXY_P2_USER_AGENT}"
    referer: "${LLMPROXY_P2_REFERER}"
    headers:
      X-Title: "${LLMPROXY_P2_HEADER}"
  - name: gw
    type: gateway
    api_key: "${LLMPROXY_P2_GATEWAY_KEY}"
    anthropic:
      api_base: "${LLMPROXY_P2_ANTHROPIC_BASE}"
      api_key: "${LLMPROXY_P2_ANTHROPIC_KEY}"
    openai:
      api_base: "${LLMPROXY_P2_OPENAI_BASE}"
      api_key: "${LLMPROXY_P2_OPENAI_KEY}"
      api: chat
    systemone:
      api_base: "${LLMPROXY_P2_SYSTEMONE_BASE}"
      api_key: "${LLMPROXY_P2_SYSTEMONE_KEY}"
    model_rewrite:
      judge: "${LLMPROXY_P2_UPSTREAM_MODEL}"
    rate_limit:
      rpm: ${LLMPROXY_P2_RPM}
models:
  - name: m
    primary: router
"#;
        let cfg = Config::parse(raw).unwrap();
        drop(env);

        assert_eq!(cfg.providers.len(), 2);
        let router = &cfg.providers[0];
        assert_eq!(router.name(), "router");
        assert_eq!(
            router.model_rewrite().get("claude-x").map(String::as_str),
            Some("upstream-model")
        );
        assert_eq!(router.auto_mode_model(), Some("auto-model"));
        assert!(router.use_proxy());
        assert_eq!(router.rate_limit().and_then(|rl| rl.rpm), Some(7));
        let routing = router.provider_routing().expect("provider_routing present");
        assert_eq!(
            routing.only.as_deref(),
            Some(["DeepInfra".to_string()].as_slice())
        );
        expect_variant!(router, ProviderConfig::Anthropic {
            user_agent,
            referer,
            headers,
            ..
        } => {
            assert_eq!(user_agent.as_deref(), Some("omp/18.14.0"));
            assert_eq!(referer.as_deref(), Some("https://omp.sh/"));
            assert_eq!(headers.get("X-Title").map(String::as_str), Some("omp"));
        });
        let router_value = serde_json::to_value(router).unwrap();
        assert_eq!(router_value["model_rewrite"]["claude-x"], "upstream-model");
        assert_eq!(router_value["auto_mode_model"], "auto-model");
        assert_eq!(router_value["use_proxy"], true);
        assert_eq!(router_value["rate_limit"]["rpm"], 7);
        assert_eq!(router_value["provider_routing"]["only"][0], "DeepInfra");
        assert_eq!(router_value["user_agent"], "omp/18.14.0");
        assert_eq!(router_value["referer"], "https://omp.sh/");
        assert_eq!(router_value["headers"]["X-Title"], "omp");

        let gateway = &cfg.providers[1];
        assert_eq!(gateway.name(), "gw");
        assert_eq!(
            gateway.model_rewrite().get("judge").map(String::as_str),
            Some("upstream-model")
        );
        assert_eq!(gateway.rate_limit().and_then(|rl| rl.rpm), Some(7));
        expect_variant!(gateway, ProviderConfig::Gateway {
            api_key,
            anthropic,
            openai,
            systemone,
            ..
        } => {
            assert_eq!(
                api_key.as_ref().expect("gateway key").expose_secret(),
                "gateway-key"
            );
            let anthropic = anthropic.as_ref().expect("anthropic endpoint");
            assert_eq!(anthropic.api_base, "https://example.test/anthropic");
            assert_eq!(
                anthropic.api_key.as_ref().expect("anthropic key").expose_secret(),
                "anthropic-key"
            );
            let openai = openai.as_ref().expect("openai endpoint");
            assert_eq!(openai.api_base, "https://example.test/openai");
            assert_eq!(
                openai.api_key.as_ref().expect("openai key").expose_secret(),
                "openai-key"
            );
            let systemone = systemone.as_ref().expect("systemone endpoint");
            assert_eq!(systemone.api_base, "https://example.test/systemone/v1");
            assert_eq!(
                systemone.api_key.as_ref().expect("systemone key").expose_secret(),
                "systemone-key"
            );
        });
        let gateway_value = serde_json::to_value(gateway).unwrap();
        assert_eq!(gateway_value["api_key"], "[REDACTED]");
        assert_eq!(
            gateway_value["anthropic"]["api_base"],
            "https://example.test/anthropic"
        );
        assert_eq!(gateway_value["anthropic"]["api_key"], "[REDACTED]");
        assert_eq!(
            gateway_value["openai"]["api_base"],
            "https://example.test/openai"
        );
        assert_eq!(gateway_value["openai"]["api_key"], "[REDACTED]");
        assert_eq!(
            gateway_value["systemone"]["api_base"],
            "https://example.test/systemone/v1"
        );
        assert_eq!(gateway_value["systemone"]["api_key"], "[REDACTED]");
        assert_eq!(gateway_value["model_rewrite"]["judge"], "upstream-model");
        assert_eq!(gateway_value["rate_limit"]["rpm"], 7);
    }

    #[test]
    fn validation_requires_providers_and_models() {
        let no_providers = Config::default().validate().unwrap_err();
        assert!(no_providers.to_string().contains("at least one provider"));

        let no_models = Config {
            providers: vec![ProviderConfig::GithubCopilot {
                auto_mode_model: None,
                name: "copilot".to_string(),
                vscode_version: default_vscode_version(),
                account_type: default_account_type(),
                token_store_key: None,
                model_rewrite: HashMap::new(),
                use_proxy: false,
            rate_limit: None,
            }],
            ..Config::default()
        }
        .validate()
        .unwrap_err();
        assert!(no_models.to_string().contains("at least one model"));
    }

    #[test]
    fn validation_rejects_an_api_key_that_expanded_to_empty() {
        let mut env = test_support::env_lock();
        env.remove_var("LLMPROXY_TEST_UNSET_SERVER_KEY");
        let raw = r#"
server:
  api_key: "${LLMPROXY_TEST_UNSET_SERVER_KEY}"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: model
    primary: copilot
"#;

        let error = Config::parse(raw).unwrap_err();

        assert!(
            error.to_string().contains("server.api_key is empty"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn validation_accepts_an_absent_api_key() {
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: model
    primary: copilot
"#;

        let cfg = Config::parse(raw).unwrap();

        assert!(cfg.server.api_key.is_none());
    }

    /// The Copilot token-store key: present-and-well-formed or absent.
    /// An empty value is a missing secret, not "no key".
    mod token_store_key_validation {
        use super::*;

        const VALID_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        fn config_with_key(value: &str) -> Config {
            Config {
                providers: vec![ProviderConfig::GithubCopilot {
                    auto_mode_model: None,
                    name: "copilot".to_string(),
                    vscode_version: default_vscode_version(),
                    account_type: default_account_type(),
                    token_store_key: Some(secret_string(value)),
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                rate_limit: None,
                }],
                models: vec![ModelConfig {
                    name: "model".to_string(),
                    primary: "copilot".to_string(),
                    fallback_chain: Vec::new(),
                    cooldown_seconds: 300,
                    max_retries_per_provider: 2,
                    max_retries_total: 2,
                }],
                ..Config::default()
            }
        }

        #[test]
        fn an_absent_key_is_fine() {
            let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: model
    primary: copilot
"#;
            let cfg = Config::parse(raw).unwrap();
            assert!(cfg.server.api_key.is_none());
            match &cfg.providers[0] {
                ProviderConfig::GithubCopilot {
                    token_store_key, ..
                } => {
                    assert!(token_store_key.is_none());
                }
                other => panic!("expected a copilot provider, got {other:?}"),
            }
        }

        #[test]
        fn a_64_hex_char_key_is_accepted() {
            config_with_key(VALID_KEY).validate().unwrap();
        }

        #[test]
        fn an_empty_key_is_rejected() {
            let err = config_with_key("").validate().unwrap_err();
            assert!(
                err.to_string().contains("token_store_key is empty"),
                "unexpected error: {err}"
            );
        }

        #[test]
        fn a_63_char_key_is_rejected() {
            let err = config_with_key(&VALID_KEY[..63]).validate().unwrap_err();
            assert!(
                err.to_string().contains("must be 64 characters long"),
                "unexpected error: {err}"
            );
        }

        #[test]
        fn a_non_hex_key_is_rejected() {
            let err = config_with_key(&"z".repeat(64)).validate().unwrap_err();
            assert!(
                err.to_string().contains("must be hexadecimal"),
                "unexpected error: {err}"
            );
        }

        #[test]
        fn the_key_is_redacted_when_the_config_is_serialized() {
            let cfg = config_with_key(VALID_KEY);
            let dumped = serde_saphyr::to_string(&cfg).expect("config serializes");
            assert!(!dumped.contains(VALID_KEY), "{dumped}");
            assert!(dumped.contains("[REDACTED]"), "{dumped}");
        }
    }

    #[test]
    fn validation_warns_loudly_when_auth_is_disabled() {
        // A missing api_key is a supported configuration, but it must not
        // be silent: the proxy then serves every provider key to whoever
        // can reach the port.
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
models:
  - name: model
    primary: copilot
"#;

        let writer = crate::tracing_capture::CaptureWriter::new();
        let (_, captured) = crate::tracing_capture::capture_tracing(&writer, || {
            Config::parse(raw).expect("config without api_key is valid");
        });

        assert!(
            captured.contains("authentication is DISABLED"),
            "captured = {captured:?}"
        );
    }

    #[test]
    fn validation_rejects_unknown_fallback() {
        let config = Config {
            providers: vec![ProviderConfig::GithubCopilot {
                auto_mode_model: None,
                name: "copilot".to_string(),
                vscode_version: default_vscode_version(),
                account_type: default_account_type(),
                token_store_key: None,
                model_rewrite: HashMap::new(),
                use_proxy: false,
            rate_limit: None,
            }],
            models: vec![ModelConfig {
                name: "model".to_string(),
                primary: "copilot".to_string(),
                fallback_chain: vec!["missing".to_string()],
                cooldown_seconds: 300,
                max_retries_per_provider: 2,
                max_retries_total: 2,
            }],
            ..Config::default()
        };

        let error = config.validate().unwrap_err();

        assert!(error.to_string().contains("fallback 'missing'"));
    }

    #[test]
    fn provider_defaults_names_lookup_and_chain_work() {
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
  - name: router
    type: anthropic
    api_key: key
  - name: compat
    type: openai_compat
    api_key: key
    api_base: https://example.test/v1
models:
  - name: model
    primary: copilot
    fallback_chain: [router, compat]
"#;

        let config = Config::parse(raw).unwrap();

        assert_eq!(config.providers[0].name(), "copilot");
        assert_eq!(config.providers[1].name(), "router");
        assert_eq!(config.providers[2].name(), "compat");
        match (&config.providers[0], &config.providers[1]) {
            (
                ProviderConfig::GithubCopilot {
                    vscode_version,
                    account_type,
                    ..
                },
                ProviderConfig::Anthropic { api_base, .. },
            ) => {
                assert_eq!(vscode_version, "1.95.0");
                assert_eq!(account_type, "individual");
                assert_eq!(api_base, "https://openrouter.ai/api/v1");
            }
            _ => panic!("expected [copilot, anthropic] providers"),
        }
        assert!(config.find_provider("router").is_some());
        assert!(config.find_provider("missing").is_none());
        assert!(config.find_model("model").is_some());
        assert!(config.find_model("missing").is_none());
        assert_eq!(
            config.models[0].chain().collect::<Vec<_>>(),
            vec!["copilot", "router", "compat"]
        );
    }

    #[test]
    fn type_label_matches_serde_tag_for_every_variant() {
        // `type_label()` must return exactly the serde `type` tag string
        // used when serializing each variant, so consumers (e.g. the
        // /admin/status endpoint) can key on a stable label without
        // re-deriving the tag.
        let cases: Vec<(ProviderConfig, &str)> = vec![
            (
                ProviderConfig::GithubCopilot {
                    auto_mode_model: None,
                    name: "copilot".into(),
                    vscode_version: default_vscode_version(),
                    account_type: default_account_type(),
                    token_store_key: None,
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                rate_limit: None,
                },
                "github_copilot",
            ),
            (
                ProviderConfig::Anthropic {
                    auto_mode_model: None,
                    name: "router".into(),
                    api_key: secret_string("k"),
                    api_base: "https://example.test/v1".into(),
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                    provider_routing: None,
                    thinking_when_absent: ThinkingWhenAbsent::Omit,

                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: None,
                },
                "anthropic",
            ),
            (
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "compat".into(),
                    api_key: secret_string("k"),
                    api_base: "https://example.test/v1".into(),
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                    provider_routing: None,
                    reasoning_echo: false,

                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: None,
                },
                "openai_compat",
            ),
            (
                ProviderConfig::OpenaiResponses {
                    auto_mode_model: None,
                    name: "responses".into(),
                    api_key: secret_string("k"),
                    api_base: "https://example.test/v1".into(),
                    model_rewrite: HashMap::new(),
                    use_proxy: false,

                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: None,
                },
                "openai_responses",
            ),
            (
                ProviderConfig::SystemOne {
                    name: "typesafe".into(),
                    api_key: secret_string("k"),
                    api_base: default_api_base_systemone(),
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: None,
                },
                "systemone",
            ),
            (
                ProviderConfig::Gateway {
                    auto_mode_model: None,
                    name: "gateway".into(),
                    api_key: Some(secret_string("k")),
                    anthropic: Some(AnthropicEndpoint {
                        api_base: "https://example.test/anthropic".into(),
                        api_key: None,
                        thinking_when_absent: ThinkingWhenAbsent::Omit,
                    }),
                    openai: Some(OpenAiEndpoint {
                        api_base: "https://example.test/v1".into(),
                        api_key: None,
                        api: OpenAiApi::Chat,
                        reasoning_echo: false,
                    }),
                    systemone: None,
                    model_rewrite: HashMap::new(),
                    provider_routing: None,
                    use_proxy: false,
                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: None,
                },
                "gateway",
            ),
        ];
        for (provider, expected) in cases {
            assert_eq!(provider.type_label(), expected);
            // And the label round-trips through the serde tag: the enum
            // serializes as {"type": <label>, ...}.
            let value = serde_json::to_value(&provider).unwrap();
            assert_eq!(value["type"], expected);
        }
    }

    #[test]
    fn load_reads_file_and_reports_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            "providers:\n  - name: p\n    type: github_copilot\nmodels:\n  - name: m\n    primary: p\n",
        )
        .unwrap();

        let config = Config::load(&path).unwrap();
        assert_eq!(config.models[0].name, "m");

        let missing = Config::load(dir.path().join("missing.yaml")).unwrap_err();
        assert!(missing.to_string().contains("read"));
        assert!(missing.to_string().contains("missing.yaml"));
    }

    #[test]
    fn parse_rejects_unknown_fields_and_invalid_yaml() {
        let unknown = Config::parse("unknown: true").unwrap_err();
        assert!(matches!(unknown, ProxyError::Yaml(_)));

        let invalid = Config::parse("providers: [").unwrap_err();
        assert!(matches!(invalid, ProxyError::Yaml(_)));
    }

    #[test]
    fn every_provider_variant_rejects_an_unknown_field() {
        // Every variant keeps serde's `deny_unknown_fields` after macro
        // expansion: an unrecognized key on any provider type must be a
        // YAML schema error that names the field.
        let providers = [
            "    type: github_copilot",
            "    type: anthropic\n    api_key: sk-test",
            "    type: openai_compat\n    api_key: sk-test\n    api_base: https://x.example/v1",
            "    type: openai_responses\n    api_key: sk-test\n    api_base: https://x.example/v1",
            "    type: systemone\n    api_key: sk-test",
            "    type: gateway\n    api_key: sk-test\n    anthropic:\n      api_base: https://x.example/anthropic",
        ];
        for provider in providers {
            let raw = format!(
                r#"
providers:
  - name: p
{provider}
    bogus_field: true
models:
  - name: m
    primary: p
"#
            );
            let err = Config::parse(&raw).unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(err, ProxyError::Yaml(_)),
                "unknown field should be a YAML error: {message}"
            );
            assert!(
                message.contains("bogus_field"),
                "the error should name the unknown field: {message}"
            );
        }
    }

    #[test]
    fn shared_fields_are_rejected_on_variants_that_do_not_declare_them() {
        // `provider_config!` splices each shared field only into the
        // variants that list it; a field outside a variant's capability
        // matrix must not parse.
        let cases = [
            (
                "provider_routing",
                "    type: github_copilot\n    provider_routing:\n      only: [\"DeepInfra\"]",
            ),
            (
                "provider_routing",
                "    type: openai_responses\n    api_key: sk-test\n    api_base: https://x.example/v1\n    provider_routing:\n      only: [\"DeepInfra\"]",
            ),
            (
                "provider_routing",
                "    type: systemone\n    api_key: sk-test\n    provider_routing:\n      only: [\"DeepInfra\"]",
            ),
            (
                "user_agent",
                "    type: github_copilot\n    user_agent: omp/18.14.0",
            ),
            (
                "referer",
                "    type: github_copilot\n    referer: https://omp.sh/",
            ),
            (
                "headers",
                "    type: github_copilot\n    headers:\n      X-Title: omp",
            ),
            (
                "auto_mode_model",
                "    type: systemone\n    api_key: sk-test\n    auto_mode_model: smol-4-8",
            ),
            (
                "reasoning_echo",
                "    type: openai_responses\n    api_key: sk-test\n    api_base: https://x.example/v1\n    reasoning_echo: true",
            ),
            (
                "thinking_when_absent",
                "    type: openai_compat\n    api_key: sk-test\n    api_base: https://x.example/v1\n    thinking_when_absent: omit",
            ),
        ];
        for (field, provider) in cases {
            let raw = format!(
                r#"
providers:
  - name: p
{provider}
models:
  - name: m
    primary: p
"#
            );
            let err = Config::parse(&raw).unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(err, ProxyError::Yaml(_)),
                "{field} should be rejected as a YAML schema error: {message}"
            );
            assert!(
                message.contains(field),
                "the error should name `{field}`: {message}"
            );
        }
    }

    #[test]
    fn duplicate_mapping_keys_keep_the_last_value() {
        // serde_yaml kept the later value for duplicate keys in a mapping,
        // and `config.example.yaml` documents that for `model_rewrite`.
        // serde-saphyr rejects duplicates by default; `yaml_options()`
        // opts back into last-wins so an existing config keeps loading.
        let raw = r#"
providers:
  - name: oa
    type: openai_compat
    api_key: "k"
    api_base: "https://example.test/v1"
    model_rewrite:
      "claude-a": "first"
      "claude-a": "second"
models:
  - name: m
    primary: oa
"#;
        let cfg = Config::parse(raw).unwrap();
        let rewrite = cfg.find_provider("oa").unwrap().model_rewrite();
        assert_eq!(rewrite.len(), 1);
        assert_eq!(rewrite.get("claude-a").unwrap(), "second");
    }

    #[test]
    fn duplicate_keys_in_shared_provider_fields_keep_the_last_value() {
        // The macro-spliced mapping fields keep YAML last-wins semantics:
        // duplicate keys inside `model_rewrite` (HashMap) and `headers`
        // (BTreeMap) collapse to the later entry on an ordinary provider
        // and on a gateway variant alike.
        let raw = r#"
providers:
  - name: router
    type: anthropic
    api_key: sk-test
    model_rewrite:
      claude-a: first
      claude-a: second
    headers:
      X-Title: first
      X-Title: final
models:
  - name: m
    primary: router
"#;
        let cfg = Config::parse(raw).unwrap();
        let provider = &cfg.providers[0];
        assert_eq!(provider.model_rewrite().len(), 1);
        assert_eq!(
            provider.model_rewrite().get("claude-a").map(String::as_str),
            Some("second")
        );
        expect_variant!(provider, ProviderConfig::Anthropic { headers, .. } => {
            assert_eq!(headers.len(), 1);
            assert_eq!(headers.get("X-Title").map(String::as_str), Some("final"));
        });

        let raw = r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    openai:
      api_base: "https://example.test/openai"
      api: chat
    model_rewrite:
      claude-b: first
      claude-b: second
    headers:
      X-Title: first
      X-Title: final
models:
  - name: m
    primary: gw
"#;
        let cfg = Config::parse(raw).unwrap();
        let gateway = &cfg.providers[0];
        assert_eq!(gateway.model_rewrite().len(), 1);
        assert_eq!(
            gateway.model_rewrite().get("claude-b").map(String::as_str),
            Some("second")
        );
        expect_variant!(gateway, ProviderConfig::Gateway { headers, .. } => {
            assert_eq!(headers.len(), 1);
            assert_eq!(headers.get("X-Title").map(String::as_str), Some("final"));
        });
    }

    #[test]
    fn yaml_merge_keys_are_not_expanded() {
        // serde_yaml had no YAML 1.1 merge-key support: `<<` was an
        // ordinary key. serde-saphyr expands merges by default, which
        // would let one mapping silently inject entries into another
        // inside a security-relevant config. `AsOrdinary` keeps the old
        // behavior, so the merge key holds a mapping where a string is
        // expected and the whole config is rejected. With the default
        // policy this parse would succeed with the merged entry present.
        let raw = r#"
providers:
  - name: oa
    type: openai_compat
    api_key: "k"
    api_base: "https://example.test/v1"
    model_rewrite: &base
      "claude-a": "upstream-a"
  - name: oa2
    type: openai_compat
    api_key: "k"
    api_base: "https://example.test/v1"
    model_rewrite:
      <<: *base
      "claude-b": "upstream-b"
models:
  - name: m
    primary: oa
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(matches!(err, ProxyError::Yaml(_)), "got: {err:?}");
    }

    #[test]
    fn merge_keys_remain_ordinary_inside_shared_blocks() {
        // `<<` stays an ordinary key inside macro-spliced shared fields
        // and endpoint blocks, as it is at the model_rewrite mapping.
        let raws = [
            r#"
providers:
  - name: first
    type: anthropic
    api_key: sk-test
    rate_limit: &base
      rpm: 10
  - name: second
    type: anthropic
    api_key: sk-test
    rate_limit:
      <<: *base
models:
  - name: m
    primary: first
"#,
            r#"
providers:
  - name: first
    type: gateway
    api_key: k
    anthropic: &ep
      api_base: "https://example.test/anthropic"
  - name: second
    type: gateway
    api_key: k
    anthropic:
      <<: *ep
models:
  - name: m
    primary: first
"#,
        ];
        for raw in raws {
            let err = Config::parse(raw).unwrap_err();
            assert!(
                matches!(err, ProxyError::Yaml(_)),
                "a merge key inside a shared block must stay ordinary: {err:?}"
            );
        }
    }

    #[test]
    fn parse_errors_never_echo_the_source_line() {
        // `with_snippet` defaults to true in serde-saphyr: the error
        // would quote the offending line *and its neighbours*, so an
        // error on the line after `api_key:` writes the key into the
        // startup log. `yaml_options()` turns snippets off; this test
        // fails if that ever regresses.
        let raw = r#"
server:
  api_key: "sk-SUPERSECRET-SENTINEL"
bogus: 1
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let err = Config::parse(raw).unwrap_err();
        let message = err.to_string();
        assert!(
            !message.contains("sk-SUPERSECRET-SENTINEL"),
            "the parse error leaked the api_key value: {message}"
        );
        assert!(
            message.contains("bogus"),
            "expected the offending field to be named: {message}"
        );
    }

    #[test]
    fn non_string_mapping_key_fails_loudly() {
        // The generic pre-pass parses into `serde_json::Value`, which
        // only has string keys, so a numeric top-level key makes it fall
        // back to the default `secrets:` config. The main parse must
        // still reject the file rather than start with the block
        // silently ignored.
        let raw = r#"
1: nope
providers:
  - name: copilot
    type: github_copilot
models:
  - name: gpt-4
    primary: copilot
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(matches!(err, ProxyError::Yaml(_)), "got: {err:?}");
    }

    #[test]
    fn openai_responses_variant_parses_yaml_with_defaults() {
        // The new Responses API provider type must parse a minimal
        // YAML block — model_rewrite and use_proxy have defaults so
        // only the required fields (name, api_key, api_base) are
        // strictly necessary.
        let raw = r#"
providers:
  - name: openai_direct
    type: openai_responses
    api_key: "${OPENAI_API_KEY}"
    api_base: "https://api.openai.com/v1"
models:
  - name: gpt-5
    primary: openai_direct
"#;
        let cfg = Config::parse(raw).unwrap();
        match &cfg.providers[0] {
            ProviderConfig::OpenaiResponses {
                name,
                api_key,
                api_base,
                model_rewrite,
                use_proxy,
                ..
            } => {
                assert_eq!(name, "openai_direct");
                assert_eq!(api_base, "https://api.openai.com/v1");
                // api_key is the env-expanded value of ${OPENAI_API_KEY}
                // which is unset in test, so it expands to empty.
                assert_eq!(api_key.expose_secret(), "");
                assert!(model_rewrite.is_empty());
                assert!(!use_proxy);
            }
            other => panic!("expected OpenaiResponses, got {other:?}"),
        }
    }

    #[test]
    fn openai_responses_variant_picks_up_model_rewrite_and_use_proxy() {
        // Non-default fields must survive the YAML round-trip and be
        // reachable via the accessor helpers.
        let raw = r#"
providers:
  - name: openai_direct
    type: openai_responses
    api_key: "k"
    api_base: "https://api.openai.com/v1"
    model_rewrite:
      "claude-sonnet-4.6": "gpt-5"
      "claude-opus-4.6": "gpt-5"
    use_proxy: true
models:
  - name: gpt-5
    primary: openai_direct
"#;
        let cfg = Config::parse(raw).unwrap();
        let p = &cfg.providers[0];
        assert_eq!(p.name(), "openai_direct");
        assert!(p.use_proxy());
        match p {
            ProviderConfig::OpenaiResponses { model_rewrite, .. } => {
                assert_eq!(model_rewrite.len(), 2);
                assert_eq!(model_rewrite.get("claude-sonnet-4.6").unwrap(), "gpt-5");
                assert_eq!(model_rewrite.get("claude-opus-4.6").unwrap(), "gpt-5");
            }
            _ => panic!("expected OpenaiResponses"),
        }
    }

    #[test]
    fn openai_responses_rejects_unknown_fields() {
        // deny_unknown_fields is on every variant; an unrecognized
        // key on openai_responses must surface as a YAML error.
        let raw = r#"
providers:
  - name: openai_direct
    type: openai_responses
    api_key: "k"
    api_base: "https://api.openai.com/v1"
    bogus_field: true
models:
  - name: gpt-5
    primary: openai_direct
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(matches!(err, ProxyError::Yaml(_)), "got: {err:?}");
    }

    // ─── `type: gateway` (dual-protocol) ──────────────────────────────

    /// A gateway carrying both protocol endpoints parses, and the
    /// provider-level accessors report the values the router and the
    /// admin endpoints consume. `api_base()` reports the Anthropic base
    /// first (its only consumer cannot tell which endpoint served).
    #[test]
    fn gateway_with_both_endpoints_parses_and_accessors_report_provider_level_values() {
        let raw = r#"
providers:
  - name: deepseek
    type: gateway
    api_key: "shared-key"
    anthropic:
      api_base: "https://api.deepseek.com/anthropic"
      thinking_when_absent: effort_low
    openai:
      api_base: "https://api.deepseek.com/v1"
      api: chat
      reasoning_echo: true
    model_rewrite:
      "claude-sonnet-4.6": "deepseek-chat"
    provider_routing:
      ignore: [deepinfra]
    use_proxy: true
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: "omp"
    rate_limit:
      max_concurrency: 8
models:
  - name: claude-sonnet-4.6
    primary: deepseek
"#;
        let cfg = Config::parse(raw).unwrap();
        let p = &cfg.providers[0];
        assert_eq!(p.name(), "deepseek");
        assert_eq!(p.type_label(), "gateway");
        assert!(p.use_proxy());
        assert_eq!(p.api_base(), Some("https://api.deepseek.com/anthropic"));
        assert!(p.provider_routing().is_some());
        assert_eq!(
            p.model_rewrite().get("claude-sonnet-4.6").map(String::as_str),
            Some("deepseek-chat")
        );
        assert_eq!(p.rate_limit().and_then(|r| r.max_concurrency), Some(8));

        let ProviderConfig::Gateway {
            api_key,
            anthropic,
            openai,
            ..
        } = p
        else {
            panic!("expected Gateway, got {p:?}");
        };
        assert_eq!(api_key.as_ref().unwrap().expose_secret(), "shared-key");
        let anthropic = anthropic.as_ref().expect("anthropic endpoint");
        assert_eq!(anthropic.api_base, "https://api.deepseek.com/anthropic");
        assert_eq!(
            anthropic.thinking_when_absent,
            ThinkingWhenAbsent::EffortLow
        );
        assert!(anthropic.api_key.is_none());
        let openai = openai.as_ref().expect("openai endpoint");
        assert_eq!(openai.api_base, "https://api.deepseek.com/v1");
        assert_eq!(openai.api, OpenAiApi::Chat);
        assert!(openai.reasoning_echo);

        // Serialization redacts the credential (secrecy has no
        // Serialize impl on purpose) without exposing which key is set.
        let value = serde_json::to_value(p).unwrap();
        assert_eq!(value["type"], "gateway");
        assert_eq!(value["api_key"], "[REDACTED]");
        assert!(value["anthropic"]["api_key"].is_null());
        assert!(value["openai"]["api_key"].is_null());
    }

    #[test]
    fn gateway_with_only_one_endpoint_parses() {
        // OpenAI-only gateway: the OpenAI base is what `api_base()`
        // reports.
        let raw = r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    openai:
      api_base: "https://example.test/v1"
      api: responses
models:
  - name: m
    primary: gw
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(cfg.providers[0].api_base(), Some("https://example.test/v1"));
        expect_variant!(&cfg.providers[0], ProviderConfig::Gateway { openai, anthropic, .. } => {
            assert!(anthropic.is_none());
            assert_eq!(openai.as_ref().unwrap().api, OpenAiApi::Responses);
        });

        // Anthropic-only gateway.
        let raw = r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    anthropic:
      api_base: "https://example.test/anthropic"
models:
  - name: m
    primary: gw
"#;
        let cfg = Config::parse(raw).unwrap();
        assert_eq!(
            cfg.providers[0].api_base(),
            Some("https://example.test/anthropic")
        );
        expect_variant!(&cfg.providers[0], ProviderConfig::Gateway { openai, anthropic, .. } => {
            assert!(openai.is_none());
            assert!(anthropic.is_some());
        });
    }

    #[test]
    fn gateway_without_any_endpoint_is_a_startup_error() {
        let raw = r#"
providers:
  - name: gw
    type: gateway
    api_key: k
models:
  - name: m
    primary: gw
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            err.to_string().contains("at least one of 'anthropic:' or 'openai:'"),
            "got: {err}"
        );
    }

    #[test]
    fn gateway_rejects_empty_endpoint_api_base() {
        for endpoint in [
            "    anthropic:\n      api_base: \"  \"\n",
            "    openai:\n      api_base: \"\"\n      api: chat\n",
        ] {
            let raw = format!(
                "providers:\n  - name: gw\n    type: gateway\n    api_key: k\n{endpoint}models:\n  - name: m\n    primary: gw\n"
            );
            let err = Config::parse(&raw).unwrap_err();
            assert!(err.to_string().contains("api_base must not be empty"), "got: {err}");
        }
    }

    #[test]
    fn gateway_requires_a_credential_for_every_endpoint() {
        // Provider-level key absent, endpoint key absent → error naming
        // the endpoint.
        let raw = r#"
providers:
  - name: gw
    type: gateway
    anthropic:
      api_base: "https://example.test/anthropic"
    openai:
      api_base: "https://example.test/v1"
      api: chat
models:
  - name: m
    primary: gw
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(err.to_string().contains("anthropic endpoint has no credential"), "got: {err}");

        // The provider-level key alone satisfies both endpoints.
        let raw = r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    anthropic:
      api_base: "https://example.test/anthropic"
    openai:
      api_base: "https://example.test/v1"
      api: chat
models:
  - name: m
    primary: gw
"#;
        Config::parse(raw).unwrap();

        // Per-endpoint overrides work without a provider-level key.
        let raw = r#"
providers:
  - name: gw
    type: gateway
    anthropic:
      api_base: "https://example.test/anthropic"
      api_key: anthropic-key
    openai:
      api_base: "https://example.test/v1"
      api: chat
      api_key: openai-key
models:
  - name: m
    primary: gw
"#;
        let cfg = Config::parse(raw).unwrap();
        expect_variant!(&cfg.providers[0], ProviderConfig::Gateway { api_key, anthropic, openai, .. } => {
            assert!(api_key.is_none());
            assert_eq!(
                anthropic.as_ref().unwrap().api_key.as_ref().unwrap().expose_secret(),
                "anthropic-key"
            );
            assert_eq!(
                openai.as_ref().unwrap().api_key.as_ref().unwrap().expose_secret(),
                "openai-key"
            );
        });
    }

    #[test]
    fn gateway_accepts_an_empty_env_expanded_endpoint_key() {
        // Matches the existing provider types: an unset `${VAR}` expands
        // to "" and is accepted (only `server.api_key` rejects empty).
        // Rejecting it here would break the no-migration promise.
        let raw = r#"
providers:
  - name: gw
    type: gateway
    anthropic:
      api_base: "https://example.test/anthropic"
      api_key: "${LLMPROXY_TEST_UNSET_GATEWAY_KEY}"
models:
  - name: m
    primary: gw
"#;
        let cfg = Config::parse(raw).unwrap();
        expect_variant!(&cfg.providers[0], ProviderConfig::Gateway { anthropic, .. } => {
            let key = anthropic.as_ref().unwrap().api_key.as_ref().unwrap();
            assert_eq!(key.expose_secret(), "");
        });
    }

    #[test]
    fn gateway_openai_endpoint_requires_api() {
        let raw = r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    openai:
      api_base: "https://example.test/v1"
models:
  - name: m
    primary: gw
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(matches!(err, ProxyError::Yaml(_)), "got: {err:?}");
    }

    #[test]
    fn gateway_rejects_reasoning_echo_with_responses_api() {
        let raw = r#"
providers:
  - name: gw
    type: gateway
    api_key: k
    openai:
      api_base: "https://example.test/v1"
      api: responses
      reasoning_echo: true
models:
  - name: m
    primary: gw
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(
            err.to_string().contains("reasoning_echo has no meaning with api: responses"),
            "got: {err}"
        );
    }

    #[test]
    fn gateway_endpoint_blocks_reject_unknown_fields() {
        // deny_unknown_fields on every endpoint struct, not just the
        // variant: a typo inside any endpoint block must not be silently
        // ignored (the block is the operator's whole intent).
        let endpoints = [
            "    anthropic:\n      api_base: \"https://example.test/anthropic\"\n      bogus: true\n",
            "    openai:\n      api_base: \"https://example.test/v1\"\n      api: chat\n      bogus: true\n",
            "    systemone:\n      api_base: \"https://example.test/systemone/v1\"\n      bogus: true\n",
        ];
        for endpoint in endpoints {
            let raw = format!(
                "providers:\n  - name: gw\n    type: gateway\n    api_key: k\n{endpoint}models:\n  - name: m\n    primary: gw\n"
            );
            let err = Config::parse(&raw).unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(err, ProxyError::Yaml(_)),
                "got non-YAML error: {message}"
            );
            assert!(
                message.contains("bogus"),
                "the unknown endpoint field should be named: {message}"
            );
        }
    }

    /// `reasoning_echo: true` parses correctly on `openai_compat`
    /// providers. Off by default when absent — the field is gated by
    /// `#[serde(default)]` so existing configs without the field still
    /// load.
    #[test]
    fn reasoning_echo_parses_and_defaults_to_false() {
        // Explicit `true` round-trips.
        let raw = r#"
providers:
  - name: opencode_zen
    type: openai_compat
    api_key: k
    api_base: https://opencode.ai/zen/v1
    reasoning_echo: true
models:
  - name: m
    primary: opencode_zen
"#;
        let cfg = Config::parse(raw).unwrap();
        expect_variant!(&cfg.providers[0], ProviderConfig::OpenaiCompat { reasoning_echo, .. } => {
            assert!(*reasoning_echo, "explicit true must parse as true");
        });

        // Field absent defaults to false.
        let raw = r#"
providers:
  - name: p
    type: openai_compat
    api_key: k
    api_base: https://example.test/v1
models:
  - name: m
    primary: p
"#;
        let cfg = Config::parse(raw).unwrap();
        expect_variant!(&cfg.providers[0], ProviderConfig::OpenaiCompat { reasoning_echo, .. } => {
            assert!(!*reasoning_echo, "absent field must default to false");
        });
    }

    /// `provider_routing` round-trips through YAML into both variants
    /// that support it. Lists are preserved verbatim (no normalization)
    /// because slugs are operator-supplied and OpenRouter documents no
    /// case-folding.
    #[test]
    fn provider_routing_parses_from_yaml() {
        let raw = r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      only: ["DeepInfra", "Together"]
      ignore: ["Azure"]
      sort: throughput
      allow_fallbacks: false
      data_collection: deny
      zdr: true
      quantizations: ["fp8", "bf16"]
      max_price: {prompt: "0.30", completion: "1.20"}
      preferred_min_throughput: {p50: 40, p90: 20}
  - name: or_compat
    type: openai_compat
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      only: ["DeepInfra"]
      sort: {by: latency, partition: model}
models:
  - name: m
    primary: or_anthropic
"#;
        let cfg = Config::parse(raw).unwrap();
        let routing = cfg.providers[0]
            .provider_routing()
            .expect("anthropic routing present");
        assert_eq!(
            routing.only.as_deref(),
            Some(["DeepInfra".to_string(), "Together".to_string()].as_slice())
        );
        assert_eq!(
            routing.ignore.as_deref(),
            Some(["Azure".to_string()].as_slice())
        );
        assert_eq!(routing.sort, Some(SortPreference::Name(SortKey::Throughput)));
        assert_eq!(routing.allow_fallbacks, Some(false));
        assert_eq!(routing.data_collection, Some(DataCollection::Deny));
        assert_eq!(routing.zdr, Some(true));
        assert_eq!(
            routing.quantizations.as_deref(),
            Some([Quantization::Fp8, Quantization::Bf16].as_slice())
        );
        let price = routing.max_price.as_ref().expect("max_price");
        assert_eq!(price.prompt.as_deref(), Some("0.30"));
        assert_eq!(price.completion.as_deref(), Some("1.20"));
        match routing
            .preferred_min_throughput
            .as_ref()
            .expect("cutoffs")
        {
            ThroughputCutoffs::Percentiles(map) => {
                assert_eq!(map.p50, Some(40.0));
                assert_eq!(map.p90, Some(20.0));
            }
            other => panic!("expected percentile map, got {other:?}"),
        }

        let routing = cfg.providers[1]
            .provider_routing()
            .expect("compat routing present");
        assert_eq!(
            routing.sort,
            Some(SortPreference::Config(SortConfig {
                by: Some(SortKey::Latency),
                partition: Some(Partition::Model),
            }))
        );
    }

    /// An omitted block yields `None` on both variants, so every existing
    /// config keeps its current wire bytes (no `provider` key injected).
    #[test]
    fn provider_routing_defaults_to_none() {
        let raw = r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
  - name: or_compat
    type: openai_compat
    api_key: k
    api_base: https://openrouter.ai/api/v1
models:
  - name: m
    primary: or_anthropic
"#;
        let cfg = Config::parse(raw).unwrap();
        assert!(cfg.providers[0].provider_routing().is_none());
        assert!(cfg.providers[1].provider_routing().is_none());
    }

    /// The pre-`provider_routing` top-level keys are removed, not
    /// aliased: a stale config refuses to start instead of silently
    /// running unconstrained. This is the migration guard.
    #[test]
    fn removed_top_level_routing_keys_are_a_parse_error() {
        for key in ["provider_allow", "provider_ignore"] {
            let raw = format!(
                r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    {key}: ["DeepInfra"]
models:
  - name: m
    primary: or_anthropic
"#
            );
            let err = Config::parse(&raw)
                .expect_err("a removed top-level routing key must fail to parse");
            assert!(
                format!("{err}").contains(key),
                "error should name the offending key ({key}): {err}"
            );
        }
    }

    /// A misspelled key inside the block is a hard parse error, not a
    /// silently-ignored constraint.
    #[test]
    fn provider_routing_rejects_unknown_fields() {
        let raw = r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      provider_allowed: ["DeepInfra"]
models:
  - name: m
    primary: or_anthropic
"#;
        assert!(
            Config::parse(raw).is_err(),
            "a misspelled provider_routing key must fail to parse"
        );
    }

    /// `provider_routing: {}` is a mistake — it means nothing and can
    /// only mislead. Same rule as an empty `rate_limit: {}`.
    #[test]
    fn provider_routing_empty_block_is_rejected() {
        let raw = r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing: {}
models:
  - name: m
    primary: or_anthropic
"#;
        let err = Config::parse(raw).expect_err("empty provider_routing");
        assert!(format!("{err}").contains("provider_routing"), "{err}");
    }

    /// `sort: {by, partition}` needs `by`; a bare `partition` cannot
    /// rank anything.
    #[test]
    fn provider_routing_sort_object_requires_by() {
        let raw = r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      sort: {partition: model}
models:
  - name: m
    primary: or_anthropic
"#;
        let err = Config::parse(raw).expect_err("sort without by");
        assert!(format!("{err}").contains("sort.by"), "{err}");
    }

    /// A typo inside the object form must not be silently accepted —
    /// `deny_unknown_fields` on `SortConfig` is what catches it.
    #[test]
    fn provider_routing_sort_object_typo_is_a_parse_error() {
        let raw = r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      sort: {by: throughput, partiton: model}
models:
  - name: m
    primary: or_anthropic
"#;
        let err = Config::parse(raw).expect_err("partiton typo");
        let msg = format!("{err}").to_lowercase();
        assert!(
            msg.contains("sort") || msg.contains("partiton"),
            "error should be actionable: {err}"
        );
    }

    /// `order` makes `sort` irrelevant upstream; configuring both is
    /// refused rather than silently dropping one of them.
    #[test]
    fn provider_routing_sort_and_order_together_are_rejected() {
        let raw = r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      sort: price
      order: ["DeepInfra"]
models:
  - name: m
    primary: or_anthropic
"#;
        let err = Config::parse(raw).expect_err("sort + order");
        assert!(format!("{err}").contains("sort"), "{err}");
    }

    /// An empty list can only mean "no filter", which is spelled by
    /// omitting the key — accepting `only: []` would silently do nothing.
    /// Blank and duplicated slugs are operator mistakes too.
    #[test]
    fn provider_routing_list_rules() {
        let base = |body: &str| {
            format!(
                r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
{body}
models:
  - name: m
    primary: or_anthropic
"#
            )
        };
        for body in [
            "      only: []",
            "      ignore: []",
            "      order: []",
            "      only: [\"DeepInfra\", \"DeepInfra\"]",
            "      ignore: [\"  \"]",
        ] {
            assert!(
                Config::parse(&base(body)).is_err(),
                "provider_routing with `{body}` must be rejected"
            );
        }
        assert!(Config::parse(&base("      only: [\"DeepInfra\"]")).is_ok());
    }

    /// `max_price` values are USD strings forwarded verbatim; only their
    /// shape is validated locally. `"0"` is meaningful (free endpoints),
    /// `nan`/`inf`/negative are not.
    #[test]
    fn provider_routing_max_price_validation() {
        let base = |body: &str| {
            format!(
                r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      max_price: {body}
models:
  - name: m
    primary: or_anthropic
"#
            )
        };
        for body in ["{}", "{prompt: cheap}", "{prompt: \"-1\"}", "{prompt: \"inf\"}", "{prompt: \"nan\"}"] {
            assert!(
                Config::parse(&base(body)).is_err(),
                "max_price: {body} must be rejected"
            );
        }
        // A typo'd key is rejected, not silently dropped (an unfiltered
        // output-price ceiling is exactly the silent-overcharge case).
        assert!(Config::parse(&base("{completiont: \"1.20\"}")).is_err());
        // "0" is legal and is forwarded as the same string.
        let cfg = Config::parse(&base("{prompt: \"0\"}")).unwrap();
        let routing = cfg.providers[0].provider_routing().expect("routing");
        let price = routing.max_price.as_ref().expect("max_price");
        assert_eq!(price.prompt.as_deref(), Some("0"));
    }

    /// `quantizations` is an allow-list; an empty one matches nothing,
    /// an unknown level is a typo. Every documented level parses.
    #[test]
    fn provider_routing_quantizations_validation() {
        let base = |body: &str| {
            format!(
                r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      quantizations: {body}
models:
  - name: m
    primary: or_anthropic
"#
            )
        };
        assert!(Config::parse(&base("[]")).is_err());
        assert!(Config::parse(&base("[\"fp64\"]")).is_err());
        let cfg = Config::parse(&base(
            r#"["int4","int8","fp4","mxfp4","nvfp4","fp6","fp8","mxfp8","fp16","bf16","fp32","unknown"]"#,
        ))
        .unwrap();
        let routing = cfg.providers[0].provider_routing().expect("routing");
        assert_eq!(
            routing.quantizations.as_ref().map(Vec::len),
            Some(12),
            "every documented quantization level must parse"
        );
    }

    /// `preferred_*` cutoffs are positive and finite, scalar or
    /// percentile map; an object with no percentile set is a mistake.
    #[test]
    fn provider_routing_preferred_cutoffs_validation() {
        let base = |body: &str| {
            format!(
                r#"
providers:
  - name: or_anthropic
    type: anthropic
    api_key: k
    api_base: https://openrouter.ai/api/v1
    provider_routing:
      {body}
models:
  - name: m
    primary: or_anthropic
"#
            )
        };
        assert!(Config::parse(&base("preferred_min_throughput: 40")).is_ok());
        assert!(Config::parse(&base("preferred_max_latency: 2.5")).is_ok());
        assert!(Config::parse(&base("preferred_max_latency: {p50: 1, p99: 4}")).is_ok());
        for body in [
            "preferred_min_throughput: 0",
            "preferred_min_throughput: -5",
            "preferred_max_latency: {}",
            "preferred_max_latency: {p50: 0}",
            "preferred_max_latency: {p50: -1}",
        ] {
            assert!(
                Config::parse(&base(body)).is_err(),
                "`{body}` must be rejected"
            );
        }
    }

    /// The routing block is only accepted on the variants that can
    /// drive OpenRouter's `provider` object. `github_copilot`,
    /// `openai_responses`, and `systemone` reject it.
    #[test]
    fn provider_routing_is_rejected_on_variants_without_it() {
        for ty in [
            "type: github_copilot",
            "type: openai_responses\n    api_base: https://api.example.test/v1",
            "type: systemone",
        ] {
            let raw = format!(
                r#"
providers:
  - name: p
    {ty}
    api_key: k
    provider_routing:
      only: ["DeepInfra"]
models:
  - name: m
    primary: p
"#
            );
            assert!(
                Config::parse(&raw).is_err(),
                "provider_routing must not parse on `{ty}`"
            );
        }
    }

    /// A routing block on a non-OpenRouter host still parses (the
    /// provider ignores it with a startup warning); this pins that the
    /// config layer does not try to police upstream hosts.
    #[test]
    fn provider_routing_on_non_openrouter_host_parses() {
        let raw = r#"
providers:
  - name: ds
    type: anthropic
    api_key: k
    api_base: https://api.deepseek.com/anthropic
    provider_routing:
      only: ["DeepInfra"]
models:
  - name: m
    primary: ds
"#;
        let cfg = Config::parse(raw).unwrap();
        assert!(cfg.providers[0].provider_routing().is_some());
    }

    // ── thinking_when_absent ───────────────────────────────────────

    /// The feature is on by default — an anthropic provider that omits
    /// the key must inject `disabled`, so operators don't have to repeat
    /// the option for every provider.
    #[test]
    fn thinking_when_absent_defaults_to_disabled() {
        let raw = r#"
providers:
  - name: qwen
    type: anthropic
    api_key: k
    api_base: https://example.com/anthropic
models:
  - name: m
    primary: qwen
"#;
        let cfg = Config::parse(raw).unwrap();
        match &cfg.providers[0] {
            ProviderConfig::Anthropic {
                thinking_when_absent,
                ..
            } => assert_eq!(*thinking_when_absent, ThinkingWhenAbsent::Disabled),
            other => panic!("expected an anthropic provider, got {other:?}"),
        }
    }

    #[test]
    fn thinking_when_absent_parses_disabled() {
        let raw = r#"
providers:
  - name: qwen
    type: anthropic
    api_key: k
    api_base: https://example.com/anthropic
    thinking_when_absent: disabled
models:
  - name: m
    primary: qwen
"#;
        let cfg = Config::parse(raw).unwrap();
        match &cfg.providers[0] {
            ProviderConfig::Anthropic {
                thinking_when_absent,
                ..
            } => assert_eq!(*thinking_when_absent, ThinkingWhenAbsent::Disabled),
            other => panic!("expected an anthropic provider, got {other:?}"),
        }
    }

    #[test]
    fn thinking_when_absent_parses_omit() {
        let raw = r#"
providers:
  - name: qwen
    type: anthropic
    api_key: k
    api_base: https://example.com/anthropic
    thinking_when_absent: omit
models:
  - name: m
    primary: qwen
"#;
        let cfg = Config::parse(raw).unwrap();
        match &cfg.providers[0] {
            ProviderConfig::Anthropic {
                thinking_when_absent,
                ..
            } => assert_eq!(*thinking_when_absent, ThinkingWhenAbsent::Omit),
            other => panic!("expected an anthropic provider, got {other:?}"),
        }
    }

    #[test]
    fn thinking_when_absent_parses_effort_low() {
        let raw = r#"
providers:
  - name: mm
    type: anthropic
    api_key: k
    api_base: https://api.minimaxi.com/anthropic
    thinking_when_absent: effort_low
models:
  - name: m
    primary: mm
"#;
        let cfg = Config::parse(raw).unwrap();
        match &cfg.providers[0] {
            ProviderConfig::Anthropic {
                thinking_when_absent,
                ..
            } => assert_eq!(*thinking_when_absent, ThinkingWhenAbsent::EffortLow),
            other => panic!("expected an anthropic provider, got {other:?}"),
        }
    }

    /// A misspelled value is a hard error. `thinking_when_absent`
    /// changes the outbound wire, so silently falling back to `disabled`
    /// (or to `omit`) would be a silent misconfiguration.
    #[test]
    fn thinking_when_absent_rejects_unknown_value() {
        for bad in ["disable", "none", "off", "true", "effort", "low"] {
            let raw = format!(
                r#"
providers:
  - name: qwen
    type: anthropic
    api_key: k
    api_base: https://example.com/anthropic
    thinking_when_absent: {bad}
models:
  - name: m
    primary: qwen
"#
            );
            assert!(
                Config::parse(&raw).is_err(),
                "thinking_when_absent: {bad} must fail to parse"
            );
        }
    }

    /// The setting must round-trip through serialization.
    #[test]
    fn thinking_when_absent_roundtrips() {
        let raw = r#"
providers:
  - name: qwen
    type: anthropic
    api_key: k
    api_base: https://example.com/anthropic
    thinking_when_absent: disabled
models:
  - name: m
    primary: qwen
"#;
        let cfg = Config::parse(raw).unwrap();
        let s = serde_saphyr::to_string(&cfg).unwrap();
        assert!(s.contains("thinking_when_absent: disabled"), "{s}");
        let reparsed = Config::parse(&s).unwrap();
        match &reparsed.providers[0] {
            ProviderConfig::Anthropic {
                thinking_when_absent,
                ..
            } => assert_eq!(*thinking_when_absent, ThinkingWhenAbsent::Disabled),
            other => panic!("expected an anthropic provider, got {other:?}"),
        }
    }

    /// The new `effort_low` value must round-trip through serialization
    /// as well — operators regenerate configs through `/admin/status`
    /// tooling and a variant that serializes differently from its YAML
    /// spelling would be silently rewritten.
    #[test]
    fn thinking_when_absent_effort_low_roundtrips() {
        let raw = r#"
providers:
  - name: mm
    type: anthropic
    api_key: k
    api_base: https://api.minimaxi.com/anthropic
    thinking_when_absent: effort_low
models:
  - name: m
    primary: mm
"#;
        let cfg = Config::parse(raw).unwrap();
        let s = serde_saphyr::to_string(&cfg).unwrap();
        assert!(s.contains("thinking_when_absent: effort_low"), "{s}");
        let reparsed = Config::parse(&s).unwrap();
        match &reparsed.providers[0] {
            ProviderConfig::Anthropic {
                thinking_when_absent,
                ..
            } => assert_eq!(*thinking_when_absent, ThinkingWhenAbsent::EffortLow),
            other => panic!("expected an anthropic provider, got {other:?}"),
        }
    }

    /// The reasoning-posture policy exists only in the Anthropic
    /// dialect: the OpenAI dialect spells the same knob
    /// `reasoning_effort` and has no per-provider policy for it. A
    /// gateway answers `/v1/messages` requests on its anthropic side,
    /// so that side's policy is the one that applies.
    #[test]
    fn thinking_policy_covers_the_anthropic_dialect_only() {
        let raw = r#"
providers:
  - name: anth
    type: anthropic
    api_key: k
    api_base: https://x.example/anthropic
    thinking_when_absent: effort_low
  - name: gw
    type: gateway
    api_key: k
    anthropic:
      api_base: https://x.example/anthropic
      thinking_when_absent: omit
    openai:
      api_base: https://x.example/v1
      api: chat
  - name: gw_openai_only
    type: gateway
    api_key: k
    openai:
      api_base: https://x.example/v1
      api: chat
  - name: compat
    type: openai_compat
    api_key: k
    api_base: https://x.example/v1
  - name: cp
    type: github_copilot
models:
  - name: m
    primary: anth
"#;
        let cfg = Config::parse(raw).unwrap();
        let policy = |name: &str| {
            cfg.providers
                .iter()
                .find(|p| p.name() == name)
                .expect("provider present")
                .thinking_policy()
        };
        assert_eq!(policy("anth"), Some(ThinkingWhenAbsent::EffortLow));
        assert_eq!(policy("gw"), Some(ThinkingWhenAbsent::Omit));
        assert_eq!(policy("gw_openai_only"), None);
        assert_eq!(policy("compat"), None);
        assert_eq!(policy("cp"), None);
    }

    // ── secrets overlay ────────────────────────────────────────────
    /// A minimal config whose provider key comes from `${<var>}`.
    ///
    /// Each test uses its own variable name: the process environment
    /// is global, and the test harness runs tests in parallel, so
    /// sharing one name would make these tests race each other.
    fn secret_config(var: &str, secrets_block: &str) -> String {
        format!(
            r#"
{secrets_block}
providers:
  - name: compat
    type: openai_compat
    api_key: "${{{var}}}"
    api_base: "https://example.test/v1"
models:
  - name: m
    primary: compat
"#
        )
    }

    fn api_key_of(cfg: &Config) -> String {
        match &cfg.providers[0] {
            ProviderConfig::OpenaiCompat { api_key, .. } => api_key.expose_secret().to_string(),
            other => panic!("expected an openai_compat provider, got {other:?}"),
        }
    }

    #[test]
    fn no_secrets_block_keeps_env_behavior() {
        let mut env = test_support::env_lock();
        env.set_var("LLMPROXY_SECRET_NOBLOCK", "from-env");
        let cfg = Config::parse(&secret_config("LLMPROXY_SECRET_NOBLOCK", "")).unwrap();
        assert_eq!(api_key_of(&cfg), "from-env");
        assert_eq!(cfg.secrets.provider, SecretsProvider::None);
    }

    #[test]
    fn null_secrets_block_is_ignored() {
        let mut env = test_support::env_lock();
        env.set_var("LLMPROXY_SECRET_NULL", "from-env");
        let cfg = Config::parse(&secret_config("LLMPROXY_SECRET_NULL", "secrets:")).unwrap();
        assert_eq!(api_key_of(&cfg), "from-env");
        assert_eq!(cfg.secrets.provider, SecretsProvider::None);
    }

    #[test]
    fn file_overlay_wins_over_environment() {
        const VAR: &str = "LLMPROXY_SECRET_OVERRIDE";
        let mut env = test_support::env_lock();
        env.set_var(VAR, "from-env");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.env");
        std::fs::write(&path, format!("{VAR}=from-file\n")).unwrap();
        let block = format!(
            "secrets:\n  provider: file\n  file:\n    path: {}\n    required: true",
            path.display()
        );
        let cfg = Config::parse(&secret_config(VAR, &block)).unwrap();
        assert_eq!(api_key_of(&cfg), "from-file");
    }

    #[test]
    fn file_overlay_supplies_keys_the_environment_lacks() {
        const VAR: &str = "LLMPROXY_SECRET_FILEONLY";
        let mut env = test_support::env_lock();
        env.remove_var(VAR);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.env");
        std::fs::write(&path, format!("{VAR}=from-file\n")).unwrap();
        let block = format!(
            "secrets:\n  provider: file\n  file:\n    path: {}",
            path.display()
        );
        let cfg = Config::parse(&secret_config(VAR, &block)).unwrap();
        assert_eq!(api_key_of(&cfg), "from-file");
    }

    #[test]
    fn file_overlay_falls_back_to_environment_for_absent_keys() {
        const VAR: &str = "LLMPROXY_SECRET_FALLBACK";
        let mut env = test_support::env_lock();
        env.set_var(VAR, "from-env");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.env");
        // The file does not mention the key at all.
        std::fs::write(&path, "SOMETHING_ELSE=1\n").unwrap();
        let block = format!(
            "secrets:\n  provider: file\n  file:\n    path: {}",
            path.display()
        );
        let cfg = Config::parse(&secret_config(VAR, &block)).unwrap();
        assert_eq!(api_key_of(&cfg), "from-env");
    }

    #[test]
    fn missing_required_file_fails_startup() {
        const VAR: &str = "LLMPROXY_SECRET_REQUIRED";
        let mut env = test_support::env_lock();
        env.set_var(VAR, "from-env");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("absent.env");
        let block = format!(
            "secrets:\n  provider: file\n  file:\n    path: {}\n    required: true",
            path.display()
        );
        let err = Config::parse(&secret_config(VAR, &block)).unwrap_err();
        assert!(format!("{err}").contains("read secrets file"), "{err}");
    }

    #[test]
    fn missing_optional_file_falls_back_to_environment() {
        const VAR: &str = "LLMPROXY_SECRET_OPTIONAL";
        let mut env = test_support::env_lock();
        env.set_var(VAR, "from-env");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("absent.env");
        let block = format!(
            "secrets:\n  provider: file\n  file:\n    path: {}\n    required: false",
            path.display()
        );
        let cfg = Config::parse(&secret_config(VAR, &block)).unwrap();
        assert_eq!(api_key_of(&cfg), "from-env");
    }

    #[test]
    fn file_provider_without_path_is_a_config_error() {
        let var = "LLMPROXY_SECRET_NOPATH";
        let block = "secrets:\n  provider: file\n";
        let err = Config::parse(&secret_config(var, block)).unwrap_err();
        assert!(format!("{err}").contains("secrets.file.path"), "{err}");
    }

    #[test]
    fn overlay_value_beats_the_default_form() {
        let overlay = HashMap::from([("LLMPROXY_D".to_string(), "from-file".to_string())]);
        assert_eq!(
            expand_env_vars_with_overlay("k=${LLMPROXY_D:-fallback}", &overlay),
            "k=from-file"
        );
    }

    #[test]
    fn overlay_empty_value_falls_through_to_the_default_form() {
        // An empty overlay value behaves exactly like an empty
        // environment variable: `${VAR:-default}` still uses the
        // default.
        let overlay = HashMap::from([("LLMPROXY_D".to_string(), String::new())]);
        assert_eq!(
            expand_env_vars_with_overlay("k=${LLMPROXY_D:-fallback}", &overlay),
            "k=fallback"
        );
        // Without the `:-` form it expands to empty, like an empty
        // environment variable does.
        assert_eq!(
            expand_env_vars_with_overlay("k=${LLMPROXY_D}", &overlay),
            "k="
        );
    }

    #[test]
    fn overlay_covers_the_unbraced_form_too() {
        let overlay = HashMap::from([("LLMPROXY_D".to_string(), "from-file".to_string())]);
        assert_eq!(
            expand_env_vars_with_overlay("k=$LLMPROXY_D", &overlay),
            "k=from-file"
        );
    }

    #[test]
    fn secrets_path_may_come_from_the_environment() {
        const VAR: &str = "LLMPROXY_SECRET_VIAPATH";
        const PATH_VAR: &str = "LLMPROXY_SECRETS_PATH_VIAENV";
        let mut env = test_support::env_lock();
        env.set_var(VAR, "from-env");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.env");
        std::fs::write(&path, format!("{VAR}=from-file\n")).unwrap();
        env.set_var(PATH_VAR, path.display().to_string());
        let quote = format!("\"${{{PATH_VAR}}}\"");
        let block = format!("secrets:\n  provider: file\n  file:\n    path: {quote}\n");
        let cfg = Config::parse(&secret_config(VAR, &block)).unwrap();
        assert_eq!(api_key_of(&cfg), "from-file");
    }

    #[test]
    fn secrets_block_round_trips_through_serde() {
        let raw = secret_config(
            "LLMPROXY_SECRET_ROUNDTRIP",
            "secrets:\n  provider: file\n  file:\n    path: /run/llmproxy/llmproxy.env\n    required: false\n",
        );
        let cfg = Config::parse(&raw).unwrap();
        let s = serde_saphyr::to_string(&cfg).unwrap();
        assert!(s.contains("provider: file"), "{s}");
        let reparsed = Config::parse(&s).unwrap();
        assert_eq!(reparsed.secrets.provider, SecretsProvider::File);
        assert_eq!(
            reparsed.secrets.file_path(),
            Some("/run/llmproxy/llmproxy.env")
        );
        assert!(!reparsed.secrets.file.required);
    }

    #[test]
    fn malformed_secrets_block_is_rejected() {
        let var = "LLMPROXY_SECRET_BAD";
        let block = "secrets:\n  provider: vault\n";
        let err = Config::parse(&secret_config(var, block)).unwrap_err();
        assert!(format!("{err}").contains("secrets:"), "{err}");
    }

    #[test]
    fn unknown_key_in_secrets_block_is_rejected() {
        let var = "LLMPROXY_SECRET_BOGUS";
        let block = "secrets:\n  bogus: 1\n";
        let err = Config::parse(&secret_config(var, block)).unwrap_err();
        assert!(format!("{err}").contains("secrets:"), "{err}");
    }

    // ------------------------------------------------------------------
    // Credentials must never appear in a `{:?}` dump or in a
    // serialized config. Both are inspection formats: a log line, a
    // `/admin/status` snapshot, a bug report. A credential in one of
    // them is a credential in a log file that outlives the process.
    // ------------------------------------------------------------------

    /// A provider config carrying a recognizable credential.
    fn provider_with_secret() -> ProviderConfig {
        ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: "compat".to_string(),
            api_key: secret_string("sk-super-secret-value"),
            api_base: "https://example.test/v1".to_string(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        }
    }

    #[test]
    fn provider_debug_output_hides_the_api_key() {
        let cfg = provider_with_secret();
        let dumped = format!("{cfg:?}");
        assert!(
            !dumped.contains("sk-super-secret-value"),
            "the api key leaked into the Debug output: {dumped}"
        );
        // The redaction marker is still there, so a reader can tell the
        // field was populated rather than empty.
        assert!(dumped.contains("[REDACTED"), "{dumped}");
    }

    #[test]
    fn serialized_provider_redacts_the_api_key() {
        let cfg = provider_with_secret();
        let dumped = serde_saphyr::to_string(&cfg).unwrap();
        assert!(
            !dumped.contains("sk-super-secret-value"),
            "the api key leaked into the serialized config: {dumped}"
        );
        assert!(dumped.contains("[REDACTED]"), "{dumped}");
    }

    #[test]
    fn serialized_config_redacts_every_credential() {
        let cfg = Config {
            server: ServerConfig {
                listen: "127.0.0.1:0".to_string(),
                api_key: Some(secret_string("sk-server-secret-value")),
                expose_upstream_details: true,
                max_request_bytes: crate::config::default_max_request_bytes(),
            },
            providers: vec![provider_with_secret()],
            ..Config::default()
        };
        let dumped = serde_saphyr::to_string(&cfg).unwrap();
        assert!(
            !dumped.contains("sk-server-secret-value"),
            "server.api_key leaked into the serialized config: {dumped}"
        );
        assert!(
            !dumped.contains("sk-super-secret-value"),
            "provider api_key leaked into the serialized config: {dumped}"
        );
    }

    #[test]
    fn config_debug_output_hides_every_credential() {
        let cfg = Config {
            server: ServerConfig {
                listen: "127.0.0.1:0".to_string(),
                api_key: Some(secret_string("sk-server-secret-value")),
                expose_upstream_details: true,
                max_request_bytes: crate::config::default_max_request_bytes(),
            },
            providers: vec![provider_with_secret()],
            ..Config::default()
        };
        let dumped = format!("{cfg:?}");
        assert!(
            !dumped.contains("sk-server-secret-value"),
            "server.api_key leaked into the Debug output: {dumped}"
        );
        assert!(
            !dumped.contains("sk-super-secret-value"),
            "provider api_key leaked into the Debug output: {dumped}"
        );
    }

    #[test]
    fn an_absent_server_api_key_stays_absent_when_serialized() {
        // Redaction must not turn "auth disabled" into "auth configured
        // with a placeholder" — the serialized form has to keep the
        // `null` / absent distinction.
        let cfg = Config::default();
        let dumped = serde_saphyr::to_string(&cfg).unwrap();
        assert!(
            !dumped.contains("[REDACTED]"),
            "an unset api_key must not serialize as a redacted value: {dumped}"
        );
    }

    #[test]
    fn a_redacted_config_can_still_be_reparsed() {
        // The redacted form is meant for inspection, but it must stay
        // parseable — otherwise "dump the config to paste into an issue"
        // would produce something that no longer loads.
        let cfg = Config {
            server: ServerConfig {
                listen: "127.0.0.1:0".to_string(),
                api_key: Some(secret_string("sk-server-secret-value")),
                expose_upstream_details: true,
                max_request_bytes: crate::config::default_max_request_bytes(),
            },
            providers: vec![provider_with_secret()],
            models: vec![ModelConfig {
                name: "m".to_string(),
                primary: "compat".to_string(),
                fallback_chain: Vec::new(),
                cooldown_seconds: default_cooldown_seconds(),
                max_retries_per_provider: default_max_retries(),
                max_retries_total: default_max_retries(),
            }],
            ..Config::default()
        };
        let dumped = serde_saphyr::to_string(&cfg).unwrap();
        let reparsed = Config::parse(&dumped).unwrap();
        assert_eq!(
            reparsed.server.api_key.as_ref().map(|k| k.expose_secret()),
            Some("[REDACTED]")
        );
    }

    #[test]
    fn shared_provider_fields_serialize_with_the_existing_skip_and_null_rules() {
        // Defaults: model_rewrite and use_proxy always serialize; optional
        // shared fields and identity keys are omitted; credential Options
        // keep their null-when-absent vs redacted-when-present distinction;
        // unique per-variant fields stay around the macro-spliced groups.
        const DEFAULTS: &str = r#"
providers:
  - name: copilot
    type: github_copilot
  - name: anthropic_default
    type: anthropic
    api_key: sk-test
  - name: compat_default
    type: openai_compat
    api_key: sk-test
    api_base: https://x.example/v1
  - name: responses_default
    type: openai_responses
    api_key: sk-test
    api_base: https://x.example/v1
  - name: systemone_default
    type: systemone
    api_key: sk-test
  - name: gateway_default
    type: gateway
    api_key: sk-test
    openai:
      api_base: https://x.example/v1
      api: chat
models:
  - name: m
    primary: copilot
"#;
        let cfg = Config::parse(DEFAULTS).unwrap();
        assert_eq!(cfg.providers.len(), 6);
        for p in &cfg.providers {
            let kind = p.type_label();
            let value = serde_json::to_value(p).unwrap();
            assert_eq!(
                value["model_rewrite"].as_object().map(|m| m.is_empty()),
                Some(true),
                "{kind}: empty model_rewrite must still serialize"
            );
            assert_eq!(value["use_proxy"], false, "{kind}");
            for omitted in [
                "auto_mode_model",
                "provider_routing",
                "rate_limit",
                "user_agent",
                "referer",
                "headers",
            ] {
                assert!(
                    value.get(omitted).is_none(),
                    "{kind}: default {omitted} must be omitted: {value}"
                );
            }
            match p {
                ProviderConfig::GithubCopilot {
                    name,
                    token_store_key,
                    ..
                } => {
                    assert_eq!(name, "copilot");
                    assert!(token_store_key.is_none());
                    assert_eq!(value["vscode_version"], "1.95.0");
                    assert_eq!(value["account_type"], "individual");
                    assert!(value.get("token_store_key").is_some());
                    assert!(value["token_store_key"].is_null(), "{value}");
                    assert!(value.get("api_key").is_none(), "{value}");
                }
                ProviderConfig::Anthropic { name, .. } => {
                    assert_eq!(name, "anthropic_default");
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert_eq!(value["api_base"], default_api_base_anthropic());
                    assert_eq!(value["thinking_when_absent"], "disabled");
                }
                ProviderConfig::OpenaiCompat { name, .. } => {
                    assert_eq!(name, "compat_default");
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert_eq!(value["reasoning_echo"], false);
                }
                ProviderConfig::OpenaiResponses { name, .. } => {
                    assert_eq!(name, "responses_default");
                    assert_eq!(value["api_key"], "[REDACTED]");
                }
                ProviderConfig::SystemOne { name, .. } => {
                    assert_eq!(name, "systemone_default");
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert_eq!(value["api_base"], default_api_base_systemone());
                }
                ProviderConfig::Gateway {
                    name,
                    api_key,
                    anthropic,
                    openai,
                    systemone,
                    ..
                } => {
                    assert_eq!(name, "gateway_default");
                    assert!(api_key.is_some());
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert!(anthropic.is_none());
                    assert!(systemone.is_none());
                    assert!(value.get("anthropic").is_none(), "{value}");
                    assert!(value.get("systemone").is_none(), "{value}");
                    assert!(openai.is_some());
                    let openai_value = &value["openai"];
                    assert!(openai_value.is_object(), "{value}");
                    assert_eq!(openai_value["api_base"], "https://x.example/v1");
                    assert_eq!(openai_value["api"], "chat");
                    assert_eq!(openai_value["reasoning_echo"], false);
                    assert!(openai_value.get("api_key").is_some());
                    assert!(openai_value["api_key"].is_null(), "{value}");
                }
            }
        }

        const FULL: &str = r#"
providers:
  - name: copilot_full
    type: github_copilot
    vscode_version: "1.96.0"
    account_type: business
    token_store_key: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    model_rewrite:
      claude-a: upstream-a
    auto_mode_model: auto-model
    use_proxy: true
    rate_limit:
      rpm: 12
  - name: anthropic_full
    type: anthropic
    api_key: sk-test
    api_base: https://openrouter.ai/api/v1
    model_rewrite:
      claude-a: upstream-a
    auto_mode_model: auto-model
    use_proxy: true
    provider_routing:
      only: ["DeepInfra"]
    thinking_when_absent: omit
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: omp
    rate_limit:
      rpm: 12
  - name: compat_full
    type: openai_compat
    api_key: sk-test
    api_base: https://openrouter.ai/api/v1
    model_rewrite:
      claude-a: upstream-a
    auto_mode_model: auto-model
    use_proxy: true
    provider_routing:
      only: ["DeepInfra"]
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: omp
    reasoning_echo: true
    rate_limit:
      rpm: 12
  - name: responses_full
    type: openai_responses
    api_key: sk-test
    api_base: https://x.example/v1
    model_rewrite:
      claude-a: upstream-a
    auto_mode_model: auto-model
    use_proxy: true
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: omp
    rate_limit:
      rpm: 12
  - name: systemone_full
    type: systemone
    api_key: sk-test
    api_base: "https://example.test/systemone/v1"
    model_rewrite:
      claude-a: upstream-a
    use_proxy: true
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: omp
    rate_limit:
      rpm: 12
  - name: gateway_full
    type: gateway
    anthropic:
      api_base: "https://example.test/anthropic"
      api_key: anthropic-key
      thinking_when_absent: effort_low
    openai:
      api_base: "https://example.test/openai"
      api_key: openai-key
      api: chat
      reasoning_echo: true
    systemone:
      api_base: "https://example.test/systemone/v1"
      api_key: systemone-key
    model_rewrite:
      claude-a: upstream-a
    auto_mode_model: auto-model
    provider_routing:
      only: ["DeepInfra"]
    use_proxy: true
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: omp
    rate_limit:
      rpm: 12
models:
  - name: m
    primary: copilot_full
"#;
        let assert_in_order = |haystack: &str, keys: &[&str]| {
            let positions: Vec<usize> = keys
                .iter()
                .map(|key| {
                    haystack
                        .find(&format!("\"{key}\""))
                        .unwrap_or_else(|| panic!("key `{key}` missing from {haystack}"))
                })
                .collect();
            assert!(
                positions.windows(2).all(|pair| pair[0] < pair[1]),
                "keys {keys:?} out of declaration order in {haystack}"
            );
        };

        let full_cfg = Config::parse(FULL).unwrap();
        assert_eq!(full_cfg.providers.len(), 6);
        for p in &full_cfg.providers {
            let kind = p.type_label();
            let value = serde_json::to_value(p).unwrap();
            let serialized = serde_json::to_string(p).unwrap();
            assert_eq!(value["model_rewrite"]["claude-a"], "upstream-a", "{kind}");
            assert_eq!(value["use_proxy"], true, "{kind}");
            assert_eq!(value["rate_limit"]["rpm"], 12, "{kind}");
            if matches!(p, ProviderConfig::GithubCopilot { .. }) {
                for omitted in ["user_agent", "referer", "headers"] {
                    assert!(
                        value.get(omitted).is_none(),
                        "{kind}: {omitted} must be omitted: {value}"
                    );
                }
            } else {
                assert_eq!(value["user_agent"], "omp/18.14.0", "{kind}");
                assert_eq!(value["referer"], "https://omp.sh/", "{kind}");
                assert_eq!(value["headers"]["X-Title"], "omp", "{kind}");
            }
            if matches!(p, ProviderConfig::SystemOne { .. }) {
                assert!(
                    value.get("auto_mode_model").is_none(),
                    "{kind}: auto_mode_model is unsupported: {value}"
                );
            } else {
                assert_eq!(value["auto_mode_model"], "auto-model", "{kind}");
            }
            let routing_supported = matches!(
                p,
                ProviderConfig::Anthropic { .. }
                    | ProviderConfig::OpenaiCompat { .. }
                    | ProviderConfig::Gateway { .. }
            );
            if routing_supported {
                assert_eq!(value["provider_routing"]["only"][0], "DeepInfra", "{kind}");
            } else {
                assert!(
                    value.get("provider_routing").is_none(),
                    "{kind}: provider_routing is unsupported: {value}"
                );
            }
            match p {
                ProviderConfig::GithubCopilot {
                    name,
                    token_store_key,
                    ..
                } => {
                    assert_eq!(name, "copilot_full");
                    assert!(token_store_key.is_some());
                    assert_eq!(value["vscode_version"], "1.96.0");
                    assert_eq!(value["account_type"], "business");
                    assert_eq!(value["token_store_key"], "[REDACTED]");
                    assert_in_order(
                        &serialized,
                        &[
                            "vscode_version",
                            "account_type",
                            "token_store_key",
                            "model_rewrite",
                            "auto_mode_model",
                            "use_proxy",
                            "rate_limit",
                        ],
                    );
                }
                ProviderConfig::Anthropic {
                    name,
                    api_key,
                    thinking_when_absent,
                    ..
                } => {
                    assert_eq!(name, "anthropic_full");
                    assert_eq!(api_key.expose_secret(), "sk-test");
                    assert_eq!(*thinking_when_absent, ThinkingWhenAbsent::Omit);
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert_eq!(value["thinking_when_absent"], "omit");
                    assert_in_order(
                        &serialized,
                        &[
                            "name",
                            "api_key",
                            "api_base",
                            "model_rewrite",
                            "auto_mode_model",
                            "use_proxy",
                            "provider_routing",
                            "thinking_when_absent",
                            "user_agent",
                            "referer",
                            "headers",
                            "rate_limit",
                        ],
                    );
                }
                ProviderConfig::OpenaiCompat {
                    name,
                    reasoning_echo,
                    ..
                } => {
                    assert_eq!(name, "compat_full");
                    assert!(*reasoning_echo);
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert_eq!(value["reasoning_echo"], true);
                    assert_in_order(
                        &serialized,
                        &[
                            "name",
                            "api_key",
                            "api_base",
                            "model_rewrite",
                            "auto_mode_model",
                            "use_proxy",
                            "provider_routing",
                            "user_agent",
                            "referer",
                            "headers",
                            "reasoning_echo",
                            "rate_limit",
                        ],
                    );
                }
                ProviderConfig::OpenaiResponses { name, .. } => {
                    assert_eq!(name, "responses_full");
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert_in_order(
                        &serialized,
                        &[
                            "name",
                            "api_key",
                            "api_base",
                            "model_rewrite",
                            "auto_mode_model",
                            "use_proxy",
                            "user_agent",
                            "referer",
                            "headers",
                            "rate_limit",
                        ],
                    );
                }
                ProviderConfig::SystemOne { name, api_base, .. } => {
                    assert_eq!(name, "systemone_full");
                    assert_eq!(api_base, "https://example.test/systemone/v1");
                    assert_eq!(value["api_base"], "https://example.test/systemone/v1");
                    assert_eq!(value["api_key"], "[REDACTED]");
                    assert_in_order(
                        &serialized,
                        &[
                            "name",
                            "api_key",
                            "api_base",
                            "model_rewrite",
                            "use_proxy",
                            "user_agent",
                            "referer",
                            "headers",
                            "rate_limit",
                        ],
                    );
                }
                ProviderConfig::Gateway {
                    name,
                    api_key,
                    anthropic,
                    openai,
                    systemone,
                    ..
                } => {
                    assert_eq!(name, "gateway_full");
                    assert!(api_key.is_none());
                    assert!(value.get("api_key").is_some(), "{value}");
                    assert!(value["api_key"].is_null(), "{value}");
                    assert_in_order(
                        &serialized,
                        &[
                            "name",
                            "api_key",
                            "anthropic",
                            "openai",
                            "systemone",
                            "model_rewrite",
                            "auto_mode_model",
                            "provider_routing",
                            "use_proxy",
                            "user_agent",
                            "referer",
                            "headers",
                            "rate_limit",
                        ],
                    );

                    let anthropic = anthropic.as_ref().expect("anthropic endpoint");
                    assert_eq!(anthropic.api_base, "https://example.test/anthropic");
                    assert_eq!(
                        anthropic
                            .api_key
                            .as_ref()
                            .expect("anthropic key")
                            .expose_secret(),
                        "anthropic-key"
                    );
                    assert_eq!(
                        anthropic.thinking_when_absent,
                        ThinkingWhenAbsent::EffortLow
                    );
                    let anthropic_value = &value["anthropic"];
                    assert!(anthropic_value.is_object(), "{value}");
                    assert_eq!(
                        anthropic_value["api_base"],
                        "https://example.test/anthropic"
                    );
                    assert_eq!(anthropic_value["api_key"], "[REDACTED]");
                    assert_eq!(anthropic_value["thinking_when_absent"], "effort_low");
                    assert!(anthropic_value.get("api").is_none(), "{value}");
                    assert_in_order(
                        &serde_json::to_string(anthropic).unwrap(),
                        &["api_base", "api_key", "thinking_when_absent"],
                    );

                    let openai = openai.as_ref().expect("openai endpoint");
                    assert_eq!(openai.api_base, "https://example.test/openai");
                    assert_eq!(
                        openai.api_key.as_ref().expect("openai key").expose_secret(),
                        "openai-key"
                    );
                    assert_eq!(openai.api, OpenAiApi::Chat);
                    assert!(openai.reasoning_echo);
                    let openai_value = &value["openai"];
                    assert!(openai_value.is_object(), "{value}");
                    assert_eq!(openai_value["api_base"], "https://example.test/openai");
                    assert_eq!(openai_value["api_key"], "[REDACTED]");
                    assert_eq!(openai_value["api"], "chat");
                    assert_eq!(openai_value["reasoning_echo"], true);
                    assert!(
                        openai_value.get("thinking_when_absent").is_none(),
                        "{value}"
                    );
                    assert_in_order(
                        &serde_json::to_string(openai).unwrap(),
                        &["api_base", "api_key", "api", "reasoning_echo"],
                    );

                    let systemone = systemone.as_ref().expect("systemone endpoint");
                    assert_eq!(systemone.api_base, "https://example.test/systemone/v1");
                    assert_eq!(
                        systemone
                            .api_key
                            .as_ref()
                            .expect("systemone key")
                            .expose_secret(),
                        "systemone-key"
                    );
                    let systemone_value = &value["systemone"];
                    assert!(systemone_value.is_object(), "{value}");
                    assert_eq!(
                        systemone_value["api_base"],
                        "https://example.test/systemone/v1"
                    );
                    assert_eq!(systemone_value["api_key"], "[REDACTED]");
                    assert_eq!(systemone_value.as_object().map(|o| o.len()), Some(2));
                    assert_in_order(
                        &serde_json::to_string(systemone).unwrap(),
                        &["api_base", "api_key"],
                    );

                    let dumped = serde_saphyr::to_string(p).unwrap();
                    let reparsed: ProviderConfig = serde_saphyr::from_str(&dumped).unwrap();
                    expect_variant!(&reparsed, ProviderConfig::Gateway {
                        api_key,
                        anthropic,
                        openai,
                        systemone,
                        ..
                    } => {
                        assert!(api_key.is_none());
                        let anthropic = anthropic.as_ref().expect("reparsed anthropic");
                        assert_eq!(anthropic.api_base, "https://example.test/anthropic");
                        assert_eq!(
                            anthropic
                                .api_key
                                .as_ref()
                                .expect("redacted anthropic key")
                                .expose_secret(),
                            "[REDACTED]"
                        );
                        assert_eq!(
                            anthropic.thinking_when_absent,
                            ThinkingWhenAbsent::EffortLow
                        );
                        let openai = openai.as_ref().expect("reparsed openai");
                        assert_eq!(openai.api_base, "https://example.test/openai");
                        assert_eq!(
                            openai
                                .api_key
                                .as_ref()
                                .expect("redacted openai key")
                                .expose_secret(),
                            "[REDACTED]"
                        );
                        assert_eq!(openai.api, OpenAiApi::Chat);
                        assert!(openai.reasoning_echo);
                        let systemone = systemone.as_ref().expect("reparsed systemone");
                        assert_eq!(systemone.api_base, "https://example.test/systemone/v1");
                        assert_eq!(
                            systemone
                                .api_key
                                .as_ref()
                                .expect("redacted systemone key")
                                .expose_secret(),
                            "[REDACTED]"
                        );
                    });
                }
            }
        }
    }

    // ── per-provider identity fields ──────────────────────────────────
    //
    // `user_agent` / `referer` / `headers` are per-provider and optional.
    // A missing key is not an error; a wrong-typed value is a startup
    // error (serde is type-driven, and a mistyped key must never be
    // silently ignored).

    const IDENTITY_PROVIDER_YAML: &str = r#"
providers:
  - name: compat
    type: openai_compat
    api_key: "key"
    api_base: "https://example.invalid"
models:
  - name: m
    primary: compat
"#;

    #[test]
    fn the_provider_identity_fields_are_absent_by_default() {
        let cfg = Config::parse(IDENTITY_PROVIDER_YAML).unwrap();
        let provider = &cfg.providers[0];
        expect_variant!(
            provider,
            ProviderConfig::OpenaiCompat { user_agent, referer, headers, .. } => {
                assert!(user_agent.is_none());
                assert!(referer.is_none());
                assert!(headers.is_empty());
            }
        );
    }

    #[test]
    fn the_provider_identity_fields_parse_on_every_supported_provider() {
        let raw = r#"
providers:
  - name: router
    type: anthropic
    api_key: "key"
    api_base: "https://example.invalid"
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: "omp"
  - name: compat
    type: openai_compat
    api_key: "key"
    api_base: "https://example.invalid"
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: "omp"
  - name: responses
    type: openai_responses
    api_key: "key"
    api_base: "https://example.invalid"
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: "omp"
  - name: typesafe
    type: systemone
    api_key: "key"
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: "omp"
  - name: gateway
    type: gateway
    api_key: "key"
    openai:
      api_base: "https://example.invalid"
      api: chat
    user_agent: "omp/18.14.0"
    referer: "https://omp.sh/"
    headers:
      X-Title: "omp"
models:
  - name: m
    primary: router
"#;
        let cfg = Config::parse(raw).unwrap();
        for provider in &cfg.providers {
            let (user_agent, referer, headers) = match provider {
                ProviderConfig::Anthropic {
                    user_agent,
                    referer,
                    headers,
                    ..
                }
                | ProviderConfig::OpenaiCompat {
                    user_agent,
                    referer,
                    headers,
                    ..
                }
                | ProviderConfig::OpenaiResponses {
                    user_agent,
                    referer,
                    headers,
                    ..
                }
                | ProviderConfig::SystemOne {
                    user_agent,
                    referer,
                    headers,
                    ..
                }
                | ProviderConfig::Gateway {
                    user_agent,
                    referer,
                    headers,
                    ..
                } => (user_agent, referer, headers),
                ProviderConfig::GithubCopilot { .. } => continue,
            };
            assert_eq!(user_agent.as_deref(), Some("omp/18.14.0"));
            assert_eq!(referer.as_deref(), Some("https://omp.sh/"));
            assert_eq!(headers.get("X-Title").map(String::as_str), Some("omp"));
        }
    }

    #[test]
    fn a_wrong_typed_provider_identity_field_is_a_startup_error() {
        let raw = r#"
providers:
  - name: compat
    type: openai_compat
    api_key: "key"
    api_base: "https://example.invalid"
    user_agent: 18
models:
  - name: m
    primary: compat
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(matches!(err, ProxyError::Yaml(_)), "got: {err:?}");
    }

    #[test]
    fn the_copilot_provider_rejects_the_identity_fields() {
        // GitHub gates on the client version, so the copilot provider
        // owns its identity. `deny_unknown_fields` makes a stray
        // `user_agent:` there a config error rather than a silent no-op.
        let raw = r#"
providers:
  - name: copilot
    type: github_copilot
    user_agent: "omp/18.14.0"
models:
  - name: m
    primary: copilot
"#;
        let err = Config::parse(raw).unwrap_err();
        assert!(matches!(err, ProxyError::Yaml(_)), "got: {err:?}");
    }

    #[test]
    fn the_absent_identity_fields_are_not_serialized() {
        // Field omission is correctness: the serialized config must not
        // grow empty identity keys.
        let cfg = Config::parse(IDENTITY_PROVIDER_YAML).unwrap();
        let dumped = serde_saphyr::to_string(&cfg).unwrap();
        // The top-level `user_agent:` is always present; the provider's
        // own identity fields must not add a second one.
        assert_eq!(dumped.matches("user_agent").count(), 1, "{dumped}");
        assert!(!dumped.contains("referer"), "{dumped}");
        assert!(!dumped.contains("headers"), "{dumped}");
    }

    // --- System One provider ---------------------------------------------

    #[test]
    fn systemone_provider_parses_with_the_official_default_base() {
        let yaml = r#"
providers:
  - name: typesafe
    type: systemone
    api_key: "k"
    model_rewrite:
      judge: jev-1.14
models:
  - name: judge
    primary: typesafe
"#;
        let cfg = Config::parse(yaml).unwrap();
        expect_variant!(&cfg.providers[0], ProviderConfig::SystemOne { api_base, model_rewrite, .. } => {
            assert_eq!(api_base, "https://api.typesafe.ai/v1");
            assert_eq!(model_rewrite.get("judge").map(String::as_str), Some("jev-1.14"));
        });
        assert_eq!(cfg.providers[0].type_label(), "systemone");
        assert_eq!(cfg.providers[0].api_base(), Some("https://api.typesafe.ai/v1"));
        assert_eq!(
            cfg.providers[0].model_rewrite().get("judge").map(String::as_str),
            Some("jev-1.14")
        );
    }

    #[test]
    fn systemone_provider_rejects_an_explicitly_empty_api_base() {
        let yaml = r#"
providers:
  - name: typesafe
    type: systemone
    api_key: "k"
    api_base: ""
models:
  - name: m
    primary: typesafe
"#;
        let err = Config::parse(yaml).unwrap_err().to_string();
        assert!(err.contains("api_base must not be empty"), "{err}");
    }

    #[test]
    fn systemone_provider_rejects_unknown_keys() {
        let yaml = r#"
providers:
  - name: typesafe
    type: systemone
    api_key: "k"
    reasoning_echo: true
models:
  - name: m
    primary: typesafe
"#;
        assert!(Config::parse(yaml).is_err());
    }

    #[test]
    fn a_gateway_may_carry_a_systemone_side() {
        let yaml = r#"
providers:
  - name: oc_go
    type: gateway
    api_key: "k"
    anthropic:
      api_base: "https://example.test/anthropic"
    systemone:
      api_base: "https://example.test/systemone/v1"
    model_rewrite:
      judge: jev-1.14
models:
  - name: judge
    primary: oc_go
"#;
        let cfg = Config::parse(yaml).unwrap();
        expect_variant!(&cfg.providers[0], ProviderConfig::Gateway { systemone, .. } => {
            let ep = systemone.as_ref().expect("systemone side present");
            assert_eq!(ep.api_base, "https://example.test/systemone/v1");
        });
    }

    #[test]
    fn a_gateway_with_only_a_systemone_side_is_rejected() {
        let yaml = r#"
providers:
  - name: oc_go
    type: gateway
    api_key: "k"
    systemone:
      api_base: "https://example.test/systemone/v1"
models:
  - name: m
    primary: oc_go
"#;
        let err = Config::parse(yaml).unwrap_err().to_string();
        assert!(
            err.contains("at least one of 'anthropic:' or 'openai:'"),
            "{err}"
        );
    }

    #[test]
    fn a_gateway_systemone_side_needs_an_api_base_and_a_credential() {
        let no_base = r#"
providers:
  - name: g
    type: gateway
    api_key: "k"
    openai: { api_base: "http://x", api: chat }
    systemone: { api_base: "" }
models:
  - name: m
    primary: g
"#;
        let err = Config::parse(no_base).unwrap_err().to_string();
        assert!(err.contains("systemone.api_base must not be empty"), "{err}");

        let no_key = r#"
providers:
  - name: g
    type: gateway
    openai: { api_base: "http://x", api: chat, api_key: "k" }
    systemone: { api_base: "http://y" }
models:
  - name: m
    primary: g
"#;
        let err = Config::parse(no_key).unwrap_err().to_string();
        assert!(err.contains("systemone endpoint has no credential"), "{err}");
    }

    #[test]
    fn gateway_with_systemone_and_openai_or_anthropic_combinations_roundtrip() {
        let assert_gateway = |provider: &ProviderConfig,
                              label: &str,
                              expected_api_base: &str,
                              expected_key: &str,
                              has_anthropic: bool,
                              has_openai: bool| {
            assert_eq!(provider.api_base(), Some(expected_api_base), "{label}");
            expect_variant!(provider, ProviderConfig::Gateway {
                api_key,
                anthropic,
                openai,
                systemone,
                ..
            } => {
                assert_eq!(
                    api_key.as_ref().expect("gateway key").expose_secret(),
                    expected_key,
                    "{label}"
                );
                assert_eq!(anthropic.is_some(), has_anthropic, "{label}");
                assert_eq!(openai.is_some(), has_openai, "{label}");
                if let Some(endpoint) = anthropic {
                    assert_eq!(
                        endpoint.api_base,
                        "https://example.test/anthropic",
                        "{label}"
                    );
                    assert_eq!(
                        endpoint.thinking_when_absent,
                        ThinkingWhenAbsent::Omit,
                        "{label}"
                    );
                }
                if let Some(endpoint) = openai {
                    assert_eq!(
                        endpoint.api_base,
                        "https://example.test/openai",
                        "{label}"
                    );
                    assert_eq!(endpoint.api, OpenAiApi::Chat, "{label}");
                    assert!(endpoint.reasoning_echo, "{label}");
                }
                let systemone = systemone
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label}: systemone endpoint missing"));
                assert_eq!(
                    systemone.api_base,
                    "https://example.test/systemone/v1",
                    "{label}"
                );
            });
        };

        let cases = [
            (
                "anthropic + systemone",
                "https://example.test/anthropic",
                true,
                false,
                r#"
providers:
  - name: g
    type: gateway
    api_key: "shared-key"
    anthropic:
      api_base: "https://example.test/anthropic"
      thinking_when_absent: omit
    systemone:
      api_base: "https://example.test/systemone/v1"
models:
  - name: m
    primary: g
"#,
            ),
            (
                "openai + systemone",
                "https://example.test/openai",
                false,
                true,
                r#"
providers:
  - name: g
    type: gateway
    api_key: "shared-key"
    openai:
      api_base: "https://example.test/openai"
      api: chat
      reasoning_echo: true
    systemone:
      api_base: "https://example.test/systemone/v1"
models:
  - name: m
    primary: g
"#,
            ),
            (
                "anthropic + openai + systemone",
                "https://example.test/anthropic",
                true,
                true,
                r#"
providers:
  - name: g
    type: gateway
    api_key: "shared-key"
    anthropic:
      api_base: "https://example.test/anthropic"
      thinking_when_absent: omit
    openai:
      api_base: "https://example.test/openai"
      api: chat
      reasoning_echo: true
    systemone:
      api_base: "https://example.test/systemone/v1"
models:
  - name: m
    primary: g
"#,
            ),
        ];
        for (label, expected_api_base, has_anthropic, has_openai, raw) in cases {
            let cfg = Config::parse(raw).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_gateway(
                &cfg.providers[0],
                label,
                expected_api_base,
                "shared-key",
                has_anthropic,
                has_openai,
            );
            let dumped = serde_saphyr::to_string(&cfg).unwrap();
            let reparsed = Config::parse(&dumped)
                .unwrap_or_else(|e| panic!("{label}: reparse failed: {e}"));
            assert_gateway(
                &reparsed.providers[0],
                label,
                expected_api_base,
                "[REDACTED]",
                has_anthropic,
                has_openai,
            );

            let provider_unknown =
                raw.replace("models:\n", "    bogus_gateway_field: true\nmodels:\n");
            let err = Config::parse(&provider_unknown).unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(err, ProxyError::Yaml(_)),
                "{label}: unknown provider field must be a YAML error: {message}"
            );
            assert!(
                message.contains("bogus_gateway_field"),
                "{label}: {message}"
            );

            let endpoint_unknown = raw.replace(
                "    systemone:\n",
                "    systemone:\n      bogus_systemone_field: true\n",
            );
            let err = Config::parse(&endpoint_unknown).unwrap_err();
            let message = err.to_string();
            assert!(
                matches!(err, ProxyError::Yaml(_)),
                "{label}: unknown endpoint field must be a YAML error: {message}"
            );
            assert!(
                message.contains("bogus_systemone_field"),
                "{label}: {message}"
            );
        }
    }
}
