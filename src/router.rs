//! Provider routing with fallback on cooldownable errors.
//!
//! Reference: litellm/router.py:async_function_with_retries and friends

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;

use crate::anthropic::MessagesRequest;
use crate::chat::ChatInbound;
use crate::config::{Config, ModelConfig};

use crate::cooldown::CooldownCache;
use crate::cooldown_hints::RecoveryHint;
use crate::error::{ProxyError, Result};
use crate::providers::{ChatOutput, ProviderOutput, ResponsesOutput, SharedProvider};
use crate::rate_limit::{ProviderRateLimiters, RateTicket, Throttled};
use crate::responses::ResponsesRequest;
use crate::systemone::SystemOneInbound;
use serde::Serialize;

/// Detect "this upstream cannot serve the requested model" responses
/// that arrive at runtime as a 400/404 `Upstream` error. Used by the
/// router to skip such providers instead of returning the error to the
/// client.
///
/// Heuristic: a 400 or 404 whose body *names the model in the same
/// breath as the failure* — `model_not_*` codes, "model not found",
/// "the requested model is not supported", DeepSeek's "supported API
/// model names ... but you passed", or Copilot's endpoint rejection.
/// The pairing matters: a bare `not supported` / `not_found` / quoted
/// `"model"` substring is not evidence that the *requested model* is
/// the problem. A FastAPI-style 422 echoes the request fields
/// (`loc: ["body","model"]`), and matching on those used to cool the
/// whole provider down for a client-side request-shape fault.
fn is_model_unsupported(err: &ProxyError) -> bool {
    let ProxyError::Upstream { status, body, .. } = err else {
        return false;
    };
    // Only these two statuses assert "no such model". A 404 that does not
    // match falls through to the cooldownable branch (401/402/404/408/429),
    // as do the other cooldownable 4xx statuses; remaining 4xx are client
    // faults that must surface.
    if !matches!(*status, 400 | 404) {
        return false;
    }
    let body_lower = body.to_ascii_lowercase();
    // Patterns observed across the providers we currently ship:
    // - Copilot:        "model_not_supported" / "The requested model is not supported"
    // - DeepSeek:       "The supported API model names are X or Y, but you passed Z"
    // - OpenAI generic: {"error":{"code":"model_not_found", ...}}
    body_lower.contains("model_not_")
        || body_lower.contains("model not found")
        || body_lower.contains("model not exist")
        || body_lower.contains("model does not exist")
        || body_lower.contains("model not supported")
        || body_lower.contains("model is not supported")
        || body_lower.contains("model is not a valid")
        || body_lower.contains("model is not available")
        || (body_lower.contains("supported api model") && body_lower.contains("you passed"))
        // The model name can sit between "model" and the failure phrase
        // (OpenAI's own 400 shape, and compat backends that omit the
        // `model_not_*` code): "The model `x` does not exist ...".
        || (body_lower.contains("model")
            && (body_lower.contains("does not exist")
                || body_lower.contains("not a valid")
                || body_lower.contains("not found")))
        // Copilot rejections of the wrong endpoint, e.g.
        // model "grok-4.5" is not accessible via the /chat/completions endpoint.
        // Gated on the trailing "the /" so generic routing errors like
        // "file is not accessible via fallback proxy" do not match. This
        // phrase is currently only observed in Copilot's endpoint-rejection
        // shape; if another source surfaces it, revisit the gate.
        || body_lower.contains("is not accessible via the /")
}

/// 413/415/422 are deterministic client faults: the same request would
/// be rejected by every provider in the chain the same way. They must
/// surface to the client without a cooldown and without failing over;
/// a FastAPI-style 422 whose `loc` names "model" must not be mistaken
/// for a model-catalog mismatch and bench the provider.
fn is_deterministic_client_fault(err: &ProxyError) -> bool {
    matches!(err, ProxyError::Upstream { status: 413 | 415 | 422, .. })
}

/// Outcome of one route's rate-limit gate at dispatch.
enum TicketAdmission {
    NoLimiter,
    Admitted(RateTicket),
    Throttled(Throttled),
}

pub struct Router {
    cfg: Arc<Config>,
    providers: HashMap<String, SharedProvider>,
    cooldown: CooldownCache,
    /// Per-provider client-side rate limiters (`rate_limit:` blocks).
    /// Built once from `cfg` here — `Router` already owns the config,
    /// so no construction-site anywhere (main or tests) needs to thread
    /// the map through. Providers without a block are simply absent
    /// and their dispatch is never gated.
    rate_limits: ProviderRateLimiters,
}

/// One step in a request's fallback chain. Three terminal facts we want
/// to surface to operators:
/// - `Failed`: an upstream call actually fired and returned a
///   cooldownable error (or a runtime model-unsupported 400). `body`
///   is the truncated, sanitized upstream body.
/// - `LocalSkip` with `LocalSkipReason::Cooldown`: the provider was
///   skipped before any HTTP call because it was already on cooldown.
/// - `LocalSkip` with `LocalSkipReason::ModelUnmapped`: the provider
///   was skipped because its `model_rewrite` table doesn't include
///   the requested model.
///
/// `body` is captured at the push site (see `truncate_for_log` in
/// `crate::util`); the cap exists so a 100 KiB Cloudflare page in the
/// log doesn't blow past grep, while still preserving enough of the
/// body to recognize the failure mode.
#[derive(Debug, Clone)]
pub enum RouteStep {
    /// Real upstream call returned a cooldownable or model-unsupported
    /// response. `body` is the sanitized upstream body (≤ 4 KiB at
    /// char boundary).
    Failed {
        provider: String,
        status: u16,
        body: String,
    },
    /// Local skip — no upstream call fired. The provider name and
    /// reason are recorded for operator visibility.
    LocalSkip {
        provider: String,
        reason: LocalSkipReason,
    },
}

/// Why a `RouteStep::LocalSkip` was taken. Used by `derive_fail_reason`
/// to label the `fail_reason=` log field and to drive
/// `format_attempts_header`'s filter (only upstream failures surface
/// in the `x-llmproxy-failed-providers` header -- see the third-party policy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalSkipReason {
    /// `cooldown.is_cooling_down(name)` was true at dispatch.
    Cooldown,
    /// `!provider.can_serve_model(&req.model)` (provider's
    /// `model_rewrite` excludes the requested model).
    ModelUnmapped,
    /// The provider's client-side rate limiter (`rate_limit:` block)
    /// could not admit the request within `max_wait` — pacing
    /// exhaustion, not an upstream fault. No cooldown is recorded;
    /// the very next request paces normally.
    Throttled,
    /// The provider does not speak the inbound protocol — an
    /// `anthropic` provider asked to serve a client-facing OpenAI
    /// Responses request. The provider is healthy; it just speaks
    /// another dialect, so **no cooldown is recorded** and no retry
    /// budget is spent.
    InboundProtocol,
    /// The request cannot be expressed in the provider's protocol (e.g.
    /// a Responses request the Chat Completions conversion cannot
    /// represent). Same no-cooldown rule as `InboundProtocol`.
    NotConvertible,
}

/// Why a streaming response terminated before normal completion. The
/// streaming helpers (`log_streaming_fallback` / `_completed` /
/// `_aborted`) consume this enum so the log vocabulary stays
/// consistent across `Router::stream` mid-stream failures and the
/// `stream_response` contract-violation branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbortReason {
    /// The upstream stream returned `Err(_)` mid-flow.
    UpstreamError,
    /// A streaming request was answered with non-stream output
    /// (provider contract violation).
    ContractViolation,
}

/// High-level classification of an "all providers failed" terminal
/// state. Derived from `&[RouteStep]` at the emit site so the log
/// vocabulary stays consistent across `messages_handler`'s three
/// terminal paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailReason {
    /// At least one `RouteStep::Failed` was recorded — a real upstream
    /// call returned an error.
    Upstream,
    /// Every step was `LocalSkip` with `LocalSkipReason::Cooldown` — no
    /// upstream call fired.
    Cooldown,
    /// Every step was `LocalSkip` with `LocalSkipReason::ModelUnmapped` —
    /// no upstream call fired (configuration gap).
    ModelSkip,
    /// Every step was `LocalSkip` with `LocalSkipReason::Throttled` — the
    /// chain's client-side
    /// rate limiters could not admit the request within `max_wait`.
    /// No upstream call fired and no cooldown was recorded.
    Throttled,
    /// Mixed skip classes — chain contains more than one kind of skip
    /// and no upstream attempt.
    Mixed,
    /// Every step was a protocol skip (`InboundProtocol` /
    /// `NotConvertible`) — the chain contains providers, but none of
    /// them can serve this request's protocol. No upstream call fired.
    ProtocolSkip,
}

impl std::fmt::Display for FailReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FailReason::Upstream => "upstream",
            FailReason::Cooldown => "cooldown",
            FailReason::ModelSkip => "model_skip",
            FailReason::Throttled => "throttled",
            FailReason::Mixed => "mixed",
            FailReason::ProtocolSkip => "protocol_skip",
        })
    }
}

impl RouteStep {
    /// Provider name for any variant. Used as the unquoted `provider`
    /// field in log lines and the `provider` component of `render`.
    pub fn provider(&self) -> &str {
        match self {
            RouteStep::Failed { provider, .. } => provider,
            RouteStep::LocalSkip { provider, .. } => provider,
        }
    }

    /// Stable label for the `failure=` field on per-step fallback
    /// lines. For a real upstream response this is the status code
    /// as a decimal string (`"429"`, `"503"`); for a local skip it's
    /// the reason name (`"cooldown"` / `"model_skip"` /
    /// `"throttled"` / `"protocol_skip"` / `"not_convertible"`).
    pub fn failure(&self) -> std::borrow::Cow<'static, str> {
        match self {
            RouteStep::Failed { status, .. } => std::borrow::Cow::Owned(status.to_string()),
            RouteStep::LocalSkip { reason, .. } => {
                std::borrow::Cow::Borrowed(reason_label(*reason))
            }
        }
    }

    /// `"<provider>:<status>"` for `Failed`, `"<provider>:cooldown"` /
    /// `"<provider>:model_skip"` / `"<provider>:throttled"` for
    /// `LocalSkip`. Used by log `failed_providers=` fields and the
    /// `x-llmproxy-failed-providers` header.
    pub fn render(&self) -> String {
        format!("{}:{}", self.provider(), self.failure())
    }

    /// True iff this step records an actual upstream HTTP response
    /// (i.e. `Failed`). Drives both `format_attempts_header`'s filter
    /// (only upstream failures go in the HTTP header) and the
    /// `max_retries_total` guard (only upstream calls count as cost).
    pub fn is_upstream_failure(&self) -> bool {
        matches!(self, RouteStep::Failed { .. })
    }
}

/// Maximum byte length of the upstream body that we keep on
/// `RouteStep::Failed` for logging. Pushed bodies are run through
/// `crate::util::truncate_for_log` at the push site so a 100 KiB
/// Cloudflare HTML page never reaches the WARN line. 4 KiB is the
/// empirical "human-scannable upper bound" — anything longer was
/// unreadable on the operator side anyway.
const FAILED_BODY_LOG_CAP_BYTES: usize = 4096;

/// Short bench for transient upstream/transport failures.
const TRANSIENT_COOLDOWN: Duration = Duration::from_secs(5);

/// Cooldown class for an upstream HTTP failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FailureCooldown {
    Transient,
    Sticky,
}

impl FailureCooldown {
    fn for_status(status: u16, extra_cooldownable: &[u16]) -> Self {
        if matches!(status, 402 | 429) || extra_cooldownable.contains(&status) {
            Self::Sticky
        } else {
            Self::Transient
        }
    }

    fn ttl(self, configured_cooldown: Duration) -> Duration {
        match self {
            Self::Transient => TRANSIENT_COOLDOWN,
            Self::Sticky => configured_cooldown,
        }
    }
}

/// Whether an in-place retry of the same provider can still succeed.
///
/// A retry is pointless when the upstream already told us that this
/// provider is out of capacity and when it will accept traffic again:
///
/// - a quota / rate-limit class status (402 / 429 plus the route-local
///   sticky set): the account is out of quota, an immediate second
///   request burns time and hits the same wall,
/// - an explicit recovery hint (header or body): the upstream named
///   the time it will serve requests again,
/// - the model-unsupported rule: the provider says it cannot serve
///   this model, so an identical retry cannot succeed either,
/// - OpenRouter provider-side envelopes, which have their own
///   advance/bench handling.
///
/// Every other failure (5xx, transport failure) keeps the ordinary
/// in-place retry: those can be transient.
fn retry_in_place_is_useful(err: &ProxyError, extra_cooldownable: &[u16]) -> bool {
    match err {
        ProxyError::Upstream {
            status,
            recovery,
            ..
        } => {
            if recovery.is_some() || is_model_unsupported(err) {
                return false;
            }
            FailureCooldown::for_status(*status, extra_cooldownable) != FailureCooldown::Sticky
        }
        // OpenRouter provider-side envelopes never retry the same body in
        // place: a plain one advances without a cooldown, a model-unsupported
        // one benches the provider for 60 s, and an exhausted `only` list
        // uses the exponential policy. Retrying here would duplicate the
        // recorded failure.
        ProxyError::OpenRouterProviderError { .. }
        | ProxyError::OpenRouterProvidersExhausted { .. } => false,
        _ => true,
    }
}

/// A chain entry after the pre-dispatch checks.
///
/// Shared by every chain walk (Messages complete/stream, Responses
/// complete/stream) so "is this provider eligible?" is decided in one
/// place: the cooldown check, the configured-name check and the
/// model-mapping check are the same for all four paths.
enum ChainEntry {
    /// The provider is on cooldown. A `LocalSkip` step with
    /// `LocalSkipReason::Cooldown` was recorded.
    Cooling,
    /// The chain names a provider that is not configured. No step is
    /// recorded: an unknown name is a configuration bug, not a routing
    /// event (the pre-existing behaviour).
    Unknown,
    /// The provider's `model_rewrite` excludes the requested model. A
    /// `LocalSkip` step with `LocalSkipReason::ModelUnmapped` was recorded.
    Unmappable,
    /// Ready to dispatch.
    Ready(SharedProvider),
}

/// What a failed provider attempt means for the chain.
enum AttemptOutcome {
    /// The failure was recorded. `cooldown` is the bench the failure
    /// earns; the caller applies it only when it gives up on this
    /// provider (retries exhausted, throttled, or moving to the next
    /// chain entry). Deferring the write is deliberate: an in-place
    /// retry that succeeds must not leave the provider it just served
    /// cooling down for the rest of the TTL.
    Recorded { cooldown: Option<PendingCooldown> },
    /// The failure was recorded, but this provider cannot serve the
    /// request: do **not** retry it in place, advance to the next chain
    /// entry. Used for a plain OpenRouter provider-side error (healthy
    /// for other requests, so no cooldown).
    Advance,
    /// The error aborts the whole request — it is not a routing event.
    Abort,
}

/// How a recorded failure should be cooled down once the request gives up
/// on the provider.
#[derive(Debug, Clone, Copy)]
enum CooldownPolicy {
    /// Exponential backoff from `base_ttl` unless the upstream supplied an
    /// explicit `recovery` hint (which wins outright).
    Exponential {
        base_ttl: Duration,
        recovery: Option<RecoveryHint>,
    },
    /// Fixed TTL: the model-unsupported rule, which must not lock a
    /// provider out for hours just because one model is unavailable.
    Fixed { ttl: Duration },
}

impl CooldownPolicy {
    /// Relative priority used when two failures are merged before the
    /// cooldown is applied. Backoff multiplies are not known until the
    /// cache records the failure, so this compares the base/hint values.
    fn effective_delay(&self) -> Duration {
        match self {
            CooldownPolicy::Exponential {
                recovery: Some(hint), ..
            } => hint.delay,
            CooldownPolicy::Exponential { base_ttl, .. } => *base_ttl,
            CooldownPolicy::Fixed { ttl } => *ttl,
        }
    }

    /// Explicit recovery hints outrank the backoff rule; within the same
    /// tier the longer delay wins.
    fn merge_rank(&self) -> (u8, Duration) {
        match self {
            CooldownPolicy::Exponential {
                recovery: Some(hint), ..
            } => (1, hint.delay),
            _ => (0, self.effective_delay()),
        }
    }
}

/// A cooldown waiting to be written, built by
/// `record_attempt_error_with` when a failure is recorded.
struct PendingCooldown {
    policy: CooldownPolicy,
    status: u16,
    reason: String,
}

/// Combine the pending cooldown of an earlier failed attempt with a
/// later one, keeping the **longer** bench.
///
/// A later short failure (5xx, transport) must not shorten a
/// rate-limit/quota bench earned by an earlier attempt: the provider is
/// still rate-limited either way, and re-trying it five seconds later
/// walks straight back into the same wall.
fn merge_pending_cooldown(
    current: Option<PendingCooldown>,
    next: Option<PendingCooldown>,
) -> Option<PendingCooldown> {
    match (current, next) {
        (Some(a), Some(b)) => Some(if b.policy.merge_rank() >= a.policy.merge_rank() {
            b
        } else {
            a
        }),
        (a, b) => a.or(b),
    }
}

/// A provider error that means "this provider cannot serve this
/// request at all" rather than "this provider is unhealthy".
///
/// Such an error is a **skip**: no cooldown is written, no retry
/// budget is spent, and the chain moves to the next provider. The
/// provider did nothing wrong — it either speaks another protocol or
/// cannot express this request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProtocolSkipReason {
    /// The provider does not implement the inbound protocol.
    InboundProtocol,
    /// The request cannot be expressed in the provider's protocol.
    NotConvertible,
}
impl ProtocolSkipReason {
    fn as_local_skip(&self) -> LocalSkipReason {
        match self {
            ProtocolSkipReason::InboundProtocol => LocalSkipReason::InboundProtocol,
            ProtocolSkipReason::NotConvertible => LocalSkipReason::NotConvertible,
        }
    }
}

/// Classify a provider error: a skip (move on, don't punish the
/// provider) or a real failure.
fn classify_provider_error(err: &ProxyError) -> Option<ProtocolSkipReason> {
    match err {
        ProxyError::ResponsesProtocolUnsupported
        | ProxyError::ChatProtocolUnsupported
        | ProxyError::SystemOneProtocolUnsupported => Some(ProtocolSkipReason::InboundProtocol),
        ProxyError::RequestNotConvertible { .. } => Some(ProtocolSkipReason::NotConvertible),
        // `Schema` is produced by the Responses→Chat conversion (a
        // schema that cannot be strictified). It is provider-specific:
        // a passthrough provider in the same chain can still serve the
        // request verbatim, so this is a local skip, not a chain abort.
        ProxyError::Schema(_) => Some(ProtocolSkipReason::NotConvertible),
        _ => None,
    }
}

/// Derive the high-level `FailReason` for a fallback chain that
/// produced no successful response. Returns `None` only for an empty
/// slice — callers that hold a terminal-state slice always have at
/// least one step (the all-cooldown and all-unmappable paths both
/// push at least one `LocalSkip` before reaching the terminal arm).
///
/// Classification:
/// - any `Failed` → `Upstream` (a real upstream call returned an
///   error and the chain gave up)
/// - all `LocalSkip` of one reason → that reason (`Cooldown` /
///   `ModelSkip` / `Throttled`)
/// - all protocol skips (`InboundProtocol` / `NotConvertible`) →
///   `ProtocolSkip`
/// - more than one skip class, no `Failed` → `Mixed`
pub fn derive_fail_reason(steps: &[RouteStep]) -> Option<FailReason> {
    let mut skip_class: Option<FailReason> = None;
    for step in steps {
        if step.is_upstream_failure() {
            return Some(FailReason::Upstream);
        }
        let class = match step {
            RouteStep::LocalSkip { reason, .. } => match reason {
                LocalSkipReason::Cooldown => FailReason::Cooldown,
                LocalSkipReason::ModelUnmapped => FailReason::ModelSkip,
                LocalSkipReason::Throttled => FailReason::Throttled,
                LocalSkipReason::InboundProtocol | LocalSkipReason::NotConvertible => {
                    FailReason::ProtocolSkip
                }
            },
            RouteStep::Failed { .. } => unreachable!("filtered above"),
        };
        match skip_class {
            None => skip_class = Some(class),
            Some(existing) if existing == class => {}
            Some(_) => return Some(FailReason::Mixed),
        }
    }
    skip_class
}

/// The most recent `RouteStep::Failed`'s provider, scanning the slice
/// in reverse. Used by `messages_handler`'s
/// `AllProvidersFailed` arm to pick the `UsageRecord.provider` for the
/// error row — there must always be at least one `Failed` in that
/// variant; the caller may `expect` `None` is unreachable.
///
/// Returns `None` if no `Failed` step is present (e.g. all-cooldown or
/// all-unmappable slices — those rows use `"<router>"` for the
/// `UsageRecord.provider`).
pub fn last_failed_provider(steps: &[RouteStep]) -> Option<&str> {
    steps.iter().rev().find_map(|s| match s {
        RouteStep::Failed { provider, .. } => Some(provider.as_str()),
        _ => None,
    })
}

/// The most recent `RouteStep::Failed`'s body, as a borrowed slice —
/// caller decides whether to render it (and pay the `summarize_for_log`
/// alloc + scan cost). Returns `None` if no `Failed` step is present
/// (all-skip slices have no upstream body to summarize). The reverse
/// walk is O(N) but `N` is the chain length (typically 1–3), and the
/// slice is already on the request's hot path through `attempts`.
///
/// Callers that need to log the body MUST run it through
/// `crate::util::summarize_for_log(..., "<empty error message>")`
/// themselves (returns the placeholder for empty bodies). The
/// returned `&str` borrows from the `RouteStep::Failed.body` inside
/// the caller's `attempts` slice, so the slice must outlive the
/// caller (true everywhere in the success / streaming-fallback paths
/// because the slice is on the handler stack frame).
pub fn last_failed_body(steps: &[RouteStep]) -> Option<&str> {
    steps.iter().rev().find_map(|s| match s {
        RouteStep::Failed { body, .. } => Some(body.as_str()),
        _ => None,
    })
}

/// Render the failed-provider chain for the
/// `x-llmproxy-failed-providers` HTTP response header. Filters to
/// upstream failures only (`is_upstream_failure()`) so callers see
/// real upstream errors, not local-skip bookkeeping. If `served_by`
/// is `Some`, attempts against that provider are dropped (a
/// successful primary after in-place retries must not show up in its
/// own response header -- third-party policy).
///
/// Returns `None` when the slice is empty or every step is filtered
/// out — the caller should skip setting the header in that case.
pub fn format_attempts_header(steps: &[RouteStep], served_by: Option<&str>) -> Option<String> {
    use std::fmt::Write;
    let mut out = String::new();
    let mut first = true;
    for step in steps {
        if !step.is_upstream_failure() {
            continue;
        }
        if let Some(skip) = served_by {
            if step.provider() == skip {
                continue;
            }
        }
        if !first {
            out.push(',');
        }
        // Unreachable: the `if !is_upstream_failure()` guard above
        // narrows to the `Failed` arm, which has `status` and
        // `provider`.
        let (provider, status) = match step {
            RouteStep::Failed {
                provider, status, ..
            } => (provider.as_str(), *status),
            RouteStep::LocalSkip { .. } => unreachable!("filtered above"),
        };
        let _ = write!(out, "{provider}:{status}");
        first = false;
    }
    if first {
        None
    } else {
        Some(out)
    }
}

/// Serialized health state of a single provider for the `/admin/status`
/// endpoint. Deliberately only two values. The proxy does not actively
/// probe upstreams, so `CoolingDown` means "a cooldownable failure is
/// still inside its TTL window (the router will skip this provider)",
/// NOT a broader "unavailable" claim; consumers render it as 🔴.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderHealth {
    Available,
    CoolingDown,
}

/// One provider's row in the status snapshot. Field names and semantics
/// are part of the `/admin/status` contract consumed by the Claude Code
/// statusline hook — keep changes backwards-compatible.
#[derive(Debug, Clone, Serialize)]
pub struct ProviderStatus {
    pub name: String,
    /// Stable kind label, equal to the provider config's serde `type`
    /// tag (`github_copilot`/`anthropic`/`openai_compat`/`openai_responses`).
    #[serde(rename = "type")]
    pub provider_type: &'static str,
    pub status: ProviderHealth,
    /// Client-visible model names whose chain (`primary` + `fallback`)
    /// includes this provider.
    pub models: Vec<String>,
    /// Upstream HTTP status that triggered the cooldown, when cooling.
    pub last_error_status: Option<u16>,
    /// Remaining cooldown in whole seconds (aligns with `Retry-After`),
    /// when cooling.
    pub cooling_down_remaining_secs: Option<u64>,
}

fn remember_soonest_cooldown(
    best: &mut Option<(String, SharedProvider, Duration)>,
    name: &str,
    provider: &SharedProvider,
    remaining: Duration,
) {
    if best
        .as_ref()
        .map(|(_, _, d)| remaining < *d)
        .unwrap_or(true)
    {
        *best = Some((name.to_string(), provider.clone(), remaining));
    }
}


const SYSTEMONE_EXTRA_COOLDOWNABLE: &[u16] = &[403, 451];

#[derive(Clone, Copy)]
struct WalkPolicy {
    attempts_per_provider: u32,
    failure_budget: Option<usize>,
    classify_protocol_errors: bool,
    cooldown_placement: CooldownPlacement,
    extra_cooldownable_statuses: &'static [u16],
    throttled: ThrottleReporting,
    abort_outcome: AbortAction,
    deadline: Option<Instant>,
    terminal: TerminalPolicy,
    report_fallbacks: bool,
}

#[derive(Clone, Copy)]
enum CooldownPlacement {
    DeferredUntilProviderExit,
    ApplyBeforeNextAttempt,
}

#[derive(Clone, Copy)]
enum ThrottleReporting {
    PushLocalSkipStep,
    Silent,
}

#[derive(Clone, Copy)]
enum AbortAction {
    ReturnError,
    AdvanceProvider,
}

#[derive(Clone, Copy)]
enum TerminalPolicy {
    ClientErrors { protocol_api_name: Option<&'static str> },
    NoVerdict,
}

fn retry_budget(model: &ModelConfig) -> usize {
    (model.max_retries_total as usize) * model.chain().count().max(1)
}

impl WalkPolicy {
    fn messages_complete(model: &ModelConfig) -> Self {
        Self {
            attempts_per_provider: model.max_retries_per_provider,
            failure_budget: Some(retry_budget(model)),
            classify_protocol_errors: true,
            cooldown_placement: CooldownPlacement::DeferredUntilProviderExit,
            extra_cooldownable_statuses: &[],
            throttled: ThrottleReporting::PushLocalSkipStep,
            abort_outcome: AbortAction::ReturnError,
            deadline: None,
            terminal: TerminalPolicy::ClientErrors {
                protocol_api_name: Some("Anthropic Messages API"),
            },
            report_fallbacks: true,
        }
    }

    fn messages_stream() -> Self {
        Self {
            attempts_per_provider: 1,
            failure_budget: None,
            classify_protocol_errors: true,
            cooldown_placement: CooldownPlacement::ApplyBeforeNextAttempt,
            extra_cooldownable_statuses: &[],
            throttled: ThrottleReporting::PushLocalSkipStep,
            abort_outcome: AbortAction::ReturnError,
            deadline: None,
            terminal: TerminalPolicy::ClientErrors {
                protocol_api_name: Some("Anthropic Messages API"),
            },
            report_fallbacks: true,
        }
    }

    fn responses(model: &ModelConfig, streaming: bool) -> Self {
        Self {
            attempts_per_provider: if streaming {
                1
            } else {
                model.max_retries_per_provider
            },
            failure_budget: Some(retry_budget(model)),
            classify_protocol_errors: true,
            cooldown_placement: CooldownPlacement::DeferredUntilProviderExit,
            extra_cooldownable_statuses: &[],
            throttled: ThrottleReporting::PushLocalSkipStep,
            abort_outcome: AbortAction::ReturnError,
            deadline: None,
            terminal: TerminalPolicy::ClientErrors {
                protocol_api_name: Some("OpenAI Responses API"),
            },
            report_fallbacks: true,
        }
    }

    fn chat(model: &ModelConfig, streaming: bool) -> Self {
        Self {
            attempts_per_provider: if streaming {
                1
            } else {
                model.max_retries_per_provider
            },
            failure_budget: Some(retry_budget(model)),
            classify_protocol_errors: true,
            cooldown_placement: CooldownPlacement::DeferredUntilProviderExit,
            extra_cooldownable_statuses: &[],
            throttled: ThrottleReporting::PushLocalSkipStep,
            abort_outcome: AbortAction::ReturnError,
            deadline: None,
            terminal: TerminalPolicy::ClientErrors {
                protocol_api_name: Some("OpenAI Chat Completions API"),
            },
            report_fallbacks: true,
        }
    }

    fn systemone(model: &ModelConfig) -> Self {
        Self {
            attempts_per_provider: model.max_retries_per_provider,
            failure_budget: Some(retry_budget(model)),
            classify_protocol_errors: true,
            cooldown_placement: CooldownPlacement::DeferredUntilProviderExit,
            extra_cooldownable_statuses: SYSTEMONE_EXTRA_COOLDOWNABLE,
            throttled: ThrottleReporting::PushLocalSkipStep,
            abort_outcome: AbortAction::ReturnError,
            deadline: None,
            terminal: TerminalPolicy::ClientErrors {
                protocol_api_name: Some("Jev System One API"),
            },
            report_fallbacks: true,
        }
    }

    fn auto_mode(model: &ModelConfig, deadline: Instant) -> Self {
        Self {
            attempts_per_provider: model.max_retries_per_provider,
            failure_budget: Some(retry_budget(model)),
            classify_protocol_errors: false,
            cooldown_placement: CooldownPlacement::DeferredUntilProviderExit,
            extra_cooldownable_statuses: &[],
            throttled: ThrottleReporting::Silent,
            abort_outcome: AbortAction::AdvanceProvider,
            deadline: Some(deadline),
            terminal: TerminalPolicy::NoVerdict,
            report_fallbacks: false,
        }
    }
}

enum CandidateAdmission<Prepared> {
    Ready {
        provider: SharedProvider,
        prepared: Prepared,
    },
    Unmappable,
    Skipped(&'static str),
}

enum TicketAcquisition {
    Acquired(Option<RateTicket>),
    Throttled(Throttled),
}

enum ConsumedResponse<Output> {
    Accepted {
        output: Output,
        retained_ticket: Option<RateTicket>,
    },
    Unusable(&'static str),
}

enum WalkOutcome<Output> {
    Success(WalkSuccess<Output>),
    Error(ProxyError),
    NoVerdict {
        attempts: Vec<RouteStep>,
        // Per-provider reasons that produced no verdict. Unlike
        // `attempts` (upstream HTTP failures only), this records local
        // skips and outcomes that leave no `RouteStep`, so the WARN
        // below explains why a chain ended empty instead of implying
        // nothing was tried.
        skipped: Vec<String>,
        deadline_expired: bool,
        // Sanitized display of the last failed attempt's error, kept
        // alongside the status-only `attempts` so the terminal WARN
        // explains deterministic aborts (413/415/422) whose body never
        // enters `attempts`.
        last_error: Option<String>,
    },
}

struct WalkSuccess<Output> {
    provider: SharedProvider,
    provider_name: String,
    output: Output,
    attempts: Vec<RouteStep>,
    retained_ticket: Option<RateTicket>,
}

#[async_trait]
trait RouteDriver {
    type Prepared: Send + Sync;
    type Response: Send;
    type Output;

    fn token_estimate(&self, router: &Router, chain: &[String]) -> Option<u64>;
    fn request_model(&self) -> &str;

    async fn admit(
        &self,
        router: &Router,
        provider_name: &str,
        attempts: &mut Vec<RouteStep>,
    ) -> CandidateAdmission<Self::Prepared>;

    async fn acquire_ticket(
        &self,
        router: &Router,
        provider_name: &str,
        prepared: &Self::Prepared,
        token_estimate: Option<u64>,
    ) -> TicketAcquisition;

    async fn call(
        &self,
        provider: &SharedProvider,
        provider_name: &str,
        prepared: &Self::Prepared,
    ) -> Result<Self::Response>;

    fn consume_response(
        &self,
        router: &Router,
        provider_name: &str,
        prepared: &Self::Prepared,
        response: Self::Response,
        ticket: Option<RateTicket>,
    ) -> ConsumedResponse<Self::Output>;

    fn on_throttled(&self, provider_name: &str, throttled: &Throttled);

    fn on_protocol_skip(&self, _provider_name: &str, _reason: LocalSkipReason) {}

    fn on_ticket_acquire_timeout(&self, _provider_name: &str) {}
}

async fn admit_client_route(
    router: &Router,
    provider_name: &str,
    model: &str,
    attempts: &mut Vec<RouteStep>,
) -> CandidateAdmission<()> {
    match router
        .classify_chain_entry(provider_name, model, attempts)
        .await
    {
        ChainEntry::Ready(provider) => CandidateAdmission::Ready {
            provider,
            prepared: (),
        },
        ChainEntry::Unmappable => CandidateAdmission::Unmappable,
        ChainEntry::Cooling => CandidateAdmission::Skipped("cooldown"),
        ChainEntry::Unknown => CandidateAdmission::Skipped("unconfigured"),
    }
}

async fn acquire_route_ticket<F>(
    router: &Router,
    provider_name: &str,
    token_estimate: Option<u64>,
    estimate: F,
) -> TicketAcquisition
where
    F: FnOnce() -> u64 + Send,
{
    match router
        .acquire_rate_ticket(provider_name, token_estimate, estimate)
        .await
    {
        TicketAdmission::Admitted(ticket) => TicketAcquisition::Acquired(Some(ticket)),
        TicketAdmission::NoLimiter => TicketAcquisition::Acquired(None),
        TicketAdmission::Throttled(throttled) => TicketAcquisition::Throttled(throttled),
    }
}

fn settle_ticket(ticket: Option<RateTicket>, total_tokens: u64) {
    if let Some(ticket) = ticket {
        ticket.settle(total_tokens);
    }
}

fn log_client_throttle(provider_name: &str, throttled: &Throttled) {
    tracing::warn!(
        provider = provider_name,
        eta_ms = throttled.eta.as_millis() as u64,
        "provider throttled by local rate limit; moving to the next chain entry"
    );
}

struct MessagesCompleteDriver<'a> {
    req: &'a MessagesRequest,
}

#[async_trait]
impl RouteDriver for MessagesCompleteDriver<'_> {
    type Prepared = ();
    type Response = ProviderOutput;
    type Output = ProviderOutput;

    fn token_estimate(&self, router: &Router, chain: &[String]) -> Option<u64> {
        router.token_estimate_if_needed(chain, || crate::tokenize::estimate_typed_tokens(self.req))
    }

    fn request_model(&self) -> &str {
        self.req.model.as_str()
    }

    async fn admit(
        &self,
        router: &Router,
        provider_name: &str,
        attempts: &mut Vec<RouteStep>,
    ) -> CandidateAdmission<()> {
        admit_client_route(router, provider_name, &self.req.model, attempts).await
    }

    async fn acquire_ticket(
        &self,
        router: &Router,
        provider_name: &str,
        _prepared: &(),
        token_estimate: Option<u64>,
    ) -> TicketAcquisition {
        acquire_route_ticket(router, provider_name, token_estimate, || {
            crate::tokenize::estimate_typed_tokens(self.req)
        })
        .await
    }

    async fn call(
        &self,
        provider: &SharedProvider,
        _provider_name: &str,
        _prepared: &(),
    ) -> Result<ProviderOutput> {
        provider.complete(self.req, &HashMap::new()).await
    }

    fn consume_response(
        &self,
        _router: &Router,
        _provider_name: &str,
        _prepared: &(),
        response: ProviderOutput,
        ticket: Option<RateTicket>,
    ) -> ConsumedResponse<ProviderOutput> {
        settle_ticket(ticket, Router::extract_output_usage_total(&response));
        ConsumedResponse::Accepted {
            output: response,
            retained_ticket: None,
        }
    }

    fn on_throttled(&self, provider_name: &str, throttled: &Throttled) {
        log_client_throttle(provider_name, throttled);
    }
}

struct MessagesStreamDriver<'a> {
    req: &'a MessagesRequest,
}

#[async_trait]
impl RouteDriver for MessagesStreamDriver<'_> {
    type Prepared = ();
    type Response = ProviderOutput;
    type Output = ProviderOutput;

    fn token_estimate(&self, router: &Router, chain: &[String]) -> Option<u64> {
        router.token_estimate_if_needed(chain, || crate::tokenize::estimate_typed_tokens(self.req))
    }

    fn request_model(&self) -> &str {
        self.req.model.as_str()
    }

    async fn admit(
        &self,
        router: &Router,
        provider_name: &str,
        attempts: &mut Vec<RouteStep>,
    ) -> CandidateAdmission<()> {
        admit_client_route(router, provider_name, &self.req.model, attempts).await
    }

    async fn acquire_ticket(
        &self,
        router: &Router,
        provider_name: &str,
        _prepared: &(),
        token_estimate: Option<u64>,
    ) -> TicketAcquisition {
        acquire_route_ticket(router, provider_name, token_estimate, || {
            crate::tokenize::estimate_typed_tokens(self.req)
        })
        .await
    }

    async fn call(
        &self,
        provider: &SharedProvider,
        _provider_name: &str,
        _prepared: &(),
    ) -> Result<ProviderOutput> {
        provider.stream(self.req, &HashMap::new()).await
    }

    fn consume_response(
        &self,
        _router: &Router,
        _provider_name: &str,
        _prepared: &(),
        response: ProviderOutput,
        ticket: Option<RateTicket>,
    ) -> ConsumedResponse<ProviderOutput> {
        ConsumedResponse::Accepted {
            output: response,
            retained_ticket: ticket,
        }
    }

    fn on_throttled(&self, provider_name: &str, throttled: &Throttled) {
        log_client_throttle(provider_name, throttled);
    }
}

struct ResponsesDriver<'a, 'b> {
    req: &'a ResponsesRequest,
    raw: &'b serde_json::Value,
    streaming: bool,
}

#[async_trait]
impl RouteDriver for ResponsesDriver<'_, '_> {
    type Prepared = ();
    type Response = ResponsesOutput;
    type Output = ResponsesOutput;

    fn token_estimate(&self, router: &Router, chain: &[String]) -> Option<u64> {
        router.token_estimate_if_needed(chain, || Router::responses_text_estimate(self.raw))
    }

    fn request_model(&self) -> &str {
        self.req.model.as_str()
    }

    async fn admit(
        &self,
        router: &Router,
        provider_name: &str,
        attempts: &mut Vec<RouteStep>,
    ) -> CandidateAdmission<()> {
        admit_client_route(router, provider_name, &self.req.model, attempts).await
    }

    async fn acquire_ticket(
        &self,
        router: &Router,
        provider_name: &str,
        _prepared: &(),
        token_estimate: Option<u64>,
    ) -> TicketAcquisition {
        acquire_route_ticket(router, provider_name, token_estimate, || {
            Router::responses_text_estimate(self.raw)
        })
        .await
    }

    async fn call(
        &self,
        provider: &SharedProvider,
        _provider_name: &str,
        _prepared: &(),
    ) -> Result<ResponsesOutput> {
        if self.streaming {
            provider
                .responses_stream(self.req, self.raw, &HashMap::new())
                .await
        } else {
            provider
                .responses_complete(self.req, self.raw, &HashMap::new())
                .await
        }
    }

    fn consume_response(
        &self,
        _router: &Router,
        _provider_name: &str,
        _prepared: &(),
        response: ResponsesOutput,
        ticket: Option<RateTicket>,
    ) -> ConsumedResponse<ResponsesOutput> {
        let retained_ticket = if self.streaming {
            ticket
        } else {
            settle_ticket(ticket, Router::extract_responses_usage_total(&response));
            None
        };
        ConsumedResponse::Accepted {
            output: response,
            retained_ticket,
        }
    }

    fn on_throttled(&self, provider_name: &str, throttled: &Throttled) {
        log_client_throttle(provider_name, throttled);
    }

    fn on_protocol_skip(&self, provider_name: &str, reason: LocalSkipReason) {
        tracing::debug!(
            provider = provider_name,
            model = self.request_model(),
            failure = %reason_label(reason),
            "provider skipped for the Responses protocol; advancing the chain"
        );
    }
}

struct ChatDriver<'a, 'b> {
    req: &'a ChatInbound<'b>,
    streaming: bool,
}

#[async_trait]
impl RouteDriver for ChatDriver<'_, '_> {
    type Prepared = ();
    type Response = ChatOutput;
    type Output = ChatOutput;

    fn token_estimate(&self, router: &Router, chain: &[String]) -> Option<u64> {
        router.token_estimate_if_needed(chain, || Router::chat_text_estimate(self.req.raw))
    }

    fn request_model(&self) -> &str {
        self.req.model
    }

    async fn admit(
        &self,
        router: &Router,
        provider_name: &str,
        attempts: &mut Vec<RouteStep>,
    ) -> CandidateAdmission<()> {
        admit_client_route(router, provider_name, self.req.model, attempts).await
    }

    async fn acquire_ticket(
        &self,
        router: &Router,
        provider_name: &str,
        _prepared: &(),
        token_estimate: Option<u64>,
    ) -> TicketAcquisition {
        acquire_route_ticket(router, provider_name, token_estimate, || {
            Router::chat_text_estimate(self.req.raw)
        })
        .await
    }

    async fn call(
        &self,
        provider: &SharedProvider,
        _provider_name: &str,
        _prepared: &(),
    ) -> Result<ChatOutput> {
        if self.streaming {
            provider.chat_stream(self.req, &HashMap::new()).await
        } else {
            provider.chat_complete(self.req, &HashMap::new()).await
        }
    }

    fn consume_response(
        &self,
        _router: &Router,
        _provider_name: &str,
        _prepared: &(),
        response: ChatOutput,
        ticket: Option<RateTicket>,
    ) -> ConsumedResponse<ChatOutput> {
        let retained_ticket = if self.streaming {
            ticket
        } else {
            settle_ticket(ticket, Router::extract_chat_usage_total(&response));
            None
        };
        ConsumedResponse::Accepted {
            output: response,
            retained_ticket,
        }
    }

    fn on_throttled(&self, provider_name: &str, throttled: &Throttled) {
        log_client_throttle(provider_name, throttled);
    }

    fn on_protocol_skip(&self, provider_name: &str, reason: LocalSkipReason) {
        tracing::debug!(
            provider = provider_name,
            model = self.request_model(),
            failure = %reason_label(reason),
            "provider skipped for the Chat Completions protocol; advancing the chain"
        );
    }
}

struct SystemOneDriver<'a, 'b> {
    req: &'a SystemOneInbound<'b>,
}

#[async_trait]
impl RouteDriver for SystemOneDriver<'_, '_> {
    type Prepared = ();
    type Response = serde_json::Value;
    type Output = serde_json::Value;

    fn token_estimate(&self, router: &Router, chain: &[String]) -> Option<u64> {
        router.token_estimate_if_needed(chain, || Router::systemone_text_estimate(self.req.raw))
    }

    fn request_model(&self) -> &str {
        self.req.model
    }

    async fn admit(
        &self,
        router: &Router,
        provider_name: &str,
        attempts: &mut Vec<RouteStep>,
    ) -> CandidateAdmission<()> {
        admit_client_route(router, provider_name, self.req.model, attempts).await
    }

    async fn acquire_ticket(
        &self,
        router: &Router,
        provider_name: &str,
        _prepared: &(),
        token_estimate: Option<u64>,
    ) -> TicketAcquisition {
        acquire_route_ticket(router, provider_name, token_estimate, || {
            Router::systemone_text_estimate(self.req.raw)
        })
        .await
    }

    async fn call(
        &self,
        provider: &SharedProvider,
        _provider_name: &str,
        _prepared: &(),
    ) -> Result<serde_json::Value> {
        provider.systemone_complete(self.req, &HashMap::new()).await
    }

    fn consume_response(
        &self,
        _router: &Router,
        _provider_name: &str,
        _prepared: &(),
        response: serde_json::Value,
        ticket: Option<RateTicket>,
    ) -> ConsumedResponse<serde_json::Value> {
        settle_ticket(ticket, Router::extract_systemone_usage_total(&response));
        ConsumedResponse::Accepted {
            output: response,
            retained_ticket: None,
        }
    }

    fn on_throttled(&self, provider_name: &str, throttled: &Throttled) {
        log_client_throttle(provider_name, throttled);
    }

    fn on_protocol_skip(&self, provider_name: &str, reason: LocalSkipReason) {
        tracing::debug!(
            provider = provider_name,
            model = self.request_model(),
            failure = %reason_label(reason),
            "provider skipped for the System One protocol; advancing the chain"
        );
    }
}

struct AutoClassifierCall {
    classifier_model: String,
    outbound: MessagesRequest,
    rewrite: HashMap<String, String>,
    /// Whether the proxy pinned the reasoning effort on this outbound
    /// body. Only then may a matching 400 strip it again.
    pinned_reasoning: bool,
}

struct AutoModeDriver<'a> {
    template: &'a MessagesRequest,
}

struct AutoModeResponse {
    output: ProviderOutput,
    started_at: crate::timestamp::Timestamp,
    elapsed_ms: u64,
}

#[async_trait]
impl RouteDriver for AutoModeDriver<'_> {
    type Prepared = AutoClassifierCall;
    type Response = AutoModeResponse;
    type Output = crate::auto_mode::ClassifiedCall;

    fn token_estimate(&self, router: &Router, chain: &[String]) -> Option<u64> {
        router.token_estimate_if_needed(chain, || {
            crate::tokenize::estimate_typed_tokens(self.template)
        })
    }

    fn request_model(&self) -> &str {
        self.template.model.as_str()
    }

    async fn admit(
        &self,
        router: &Router,
        provider_name: &str,
        _attempts: &mut Vec<RouteStep>,
    ) -> CandidateAdmission<AutoClassifierCall> {
        if router.cooldown.is_cooling_down(provider_name).await {
            tracing::debug!(
                provider = provider_name,
                "auto mode classifier: provider cooling down; skipping"
            );
            return CandidateAdmission::Skipped("cooldown");
        }
        let Some(provider) = router.providers.get(provider_name).cloned() else {
            return CandidateAdmission::Skipped("unconfigured");
        };
        let Some(classifier_model) = router
            .cfg
            .find_provider(provider_name)
            .and_then(|provider| provider.auto_mode_model())
            .map(String::from)
        else {
            tracing::debug!(
                provider = provider_name,
                "auto mode classifier: provider has no auto_mode_model; skipping"
            );
            return CandidateAdmission::Skipped("no_auto_mode_model");
        };
        let rewrite =
            HashMap::from([(classifier_model.clone(), classifier_model.clone())]);
        let mut outbound = self.template.clone();
        outbound.model = classifier_model.clone();
        // The classifier request is proxy-authored, so it must not
        // inherit a reasoning posture: the Anthropic dialect's provider
        // policy owns it, the OpenAI dialect has no such policy, so the
        // cheapest portable effort is pinned there instead.
        let policy = router
            .cfg
            .find_provider(provider_name)
            .and_then(|provider| provider.thinking_policy());
        let pinned_reasoning =
            crate::auto_mode::apply_classifier_reasoning(&mut outbound, policy);
        CandidateAdmission::Ready {
            provider,
            prepared: AutoClassifierCall {
                classifier_model,
                outbound,
                rewrite,
                pinned_reasoning,
            },
        }
    }

    async fn acquire_ticket(
        &self,
        router: &Router,
        provider_name: &str,
        prepared: &AutoClassifierCall,
        token_estimate: Option<u64>,
    ) -> TicketAcquisition {
        acquire_route_ticket(router, provider_name, token_estimate, || {
            crate::tokenize::estimate_typed_tokens(&prepared.outbound)
        })
        .await
    }

    async fn call(
        &self,
        provider: &SharedProvider,
        _provider_name: &str,
        prepared: &AutoClassifierCall,
    ) -> Result<AutoModeResponse> {
        let started_at = crate::timestamp::Timestamp::now();
        let wall = Instant::now();
        let result = provider
            .complete(&prepared.outbound, &prepared.rewrite)
            .await;
        let result = match result {
            // The upstream rejects the effort knob this proxy pinned:
            // strip it and retry once, the same fail-safe the provider
            // applies to its own injected parameters. Only the field
            // this proxy added is ever removed.
            Err(error) if prepared.pinned_reasoning && rejects_effort_param(&error) => {
                let mut stripped = prepared.outbound.clone();
                stripped.output_config = None;
                tracing::debug!(
                    "auto mode classifier: upstream rejected the pinned effort; retrying without it"
                );
                provider.complete(&stripped, &prepared.rewrite).await
            }
            other => other,
        };
        result.map(|output| AutoModeResponse {
            output,
            started_at,
            elapsed_ms: wall.elapsed().as_millis() as u64,
        })
    }

    fn consume_response(
        &self,
        _router: &Router,
        provider_name: &str,
        prepared: &AutoClassifierCall,
        response: AutoModeResponse,
        ticket: Option<RateTicket>,
    ) -> ConsumedResponse<crate::auto_mode::ClassifiedCall> {
        match response.output {
            ProviderOutput::Json(value) => {
                let usage = crate::auto_mode::stream_usage_from_value(&value);
                settle_ticket(
                    ticket,
                    crate::usage::UsageRecord::compute_total_tokens(usage.as_ref()),
                );
                let Some(text) = crate::auto_mode::completion_text(&value) else {
                    tracing::warn!(
                        provider = provider_name,
                        classifier_model = %prepared.classifier_model,
                        elapsed_ms = response.elapsed_ms,
                        "auto mode classifier: upstream returned no text content; trying the next provider"
                    );
                    return ConsumedResponse::Unusable("no_text");
                };
                let stop_reason = value
                    .get("stop_reason")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned);
                ConsumedResponse::Accepted {
                    output: crate::auto_mode::ClassifiedCall {
                        provider: provider_name.to_string(),
                        model: prepared.classifier_model.clone(),
                        text,
                        stop_reason,
                        usage,
                        started_at: response.started_at,
                        elapsed_ms: response.elapsed_ms,
                    },
                    retained_ticket: None,
                }
            }
            ProviderOutput::Stream(_) => {
                tracing::warn!(
                    provider = provider_name,
                    "auto mode classifier: provider returned a stream for a non-streaming call; skipping"
                );
                ConsumedResponse::Unusable("unexpected_stream")
            }
        }
    }

    fn on_throttled(&self, provider_name: &str, throttled: &Throttled) {
        tracing::debug!(
            provider = provider_name,
            eta_ms = throttled.eta.as_millis() as u64,
            "auto mode classifier: provider locally throttled; skipping"
        );
    }

    fn on_ticket_acquire_timeout(&self, provider_name: &str) {
        tracing::debug!(
            provider = provider_name,
            "auto mode classifier: review budget expired while waiting for the rate limiter"
        );
    }
}

/// Whether an upstream error is a 400 that blames the effort knob the
/// auto mode classifier pinned on its own outbound body.
///
/// Same matcher the provider uses for its own injected `output_config`
/// (a name reference plus a rejection verb, and nothing looser) — a
/// 400 that merely mentions the word is not enough.
fn rejects_effort_param(error: &ProxyError) -> bool {
    match error {
        ProxyError::Upstream {
            status: 400, body, ..
        } => crate::providers::anthropic::has_effort_param_error(body),
        _ => false,
    }
}

impl Router {
    async fn walk<D: RouteDriver>(
        &self,
        model: &ModelConfig,
        policy: &WalkPolicy,
        driver: &D,
    ) -> WalkOutcome<D::Output> {
        let mut attempts: Vec<RouteStep> = Vec::new();
        let mut last_error: Option<ProxyError> = None;
        let mut tried: Vec<String> = Vec::new();
        let mut unmappable: Vec<String> = Vec::new();
        let mut skipped: Vec<String> = Vec::new();
        let mut deadline_expired = false;
        let chain: Vec<String> = model.chain().map(String::from).collect();
        let token_estimate = driver.token_estimate(self, &chain);

        'chain: for name in &chain {
            if tried.contains(name) {
                continue;
            }
            tried.push(name.clone());
            let (provider, prepared) = match driver.admit(self, name, &mut attempts).await {
                CandidateAdmission::Ready {
                    provider,
                    prepared,
                } => (provider, prepared),
                CandidateAdmission::Unmappable => {
                    unmappable.push(name.clone());
                    continue;
                }
                CandidateAdmission::Skipped(reason) => {
                    skipped.push(format!("{name}:{reason}"));
                    continue;
                }
            };
            if policy.report_fallbacks && !attempts.is_empty() {
                let last = attempts.last().expect("non-empty checked above");
                tracing::info!(
                    model = driver.request_model(),
                    provider = %last.provider(),
                    failure = %last.failure(),
                    "fallback triggered"
                );
            }

            let mut pending_cooldown: Option<PendingCooldown> = None;
            for _ in 0..policy.attempts_per_provider {
                if let Some(deadline) = policy.deadline {
                    if Instant::now() >= deadline {
                        // The budget was already spent when this provider
                        // was reached: nothing was dispatched.
                        skipped.push(format!("{name}:deadline"));
                        deadline_expired = true;
                        break;
                    }
                }
                let acquisition_future =
                    driver.acquire_ticket(self, name, &prepared, token_estimate);
                let acquisition = match policy.deadline {
                    Some(deadline) => {
                        match tokio::time::timeout_at(
                            tokio::time::Instant::from_std(deadline),
                            acquisition_future,
                        )
                        .await
                        {
                            Ok(acquisition) => acquisition,
                            Err(_) => {
                                driver.on_ticket_acquire_timeout(name);
                                // The budget ran out while the request
                                // queued for a rate-limit slot: the
                                // upstream was never called.
                                skipped.push(format!("{name}:deadline_wait"));
                                deadline_expired = true;
                                break;
                            }
                        }
                    }
                    None => acquisition_future.await,
                };
                let ticket = match acquisition {
                    TicketAcquisition::Acquired(ticket) => ticket,
                    TicketAcquisition::Throttled(throttled) => {
                        driver.on_throttled(name, &throttled);
                        skipped.push(format!("{name}:throttled"));
                        if matches!(policy.throttled, ThrottleReporting::PushLocalSkipStep) {
                            attempts.push(RouteStep::LocalSkip {
                                provider: name.clone(),
                                reason: LocalSkipReason::Throttled,
                            });
                        }
                        break;
                    }
                };
                let call_future = driver.call(&provider, name, &prepared);
                let call_result = match policy.deadline {
                    Some(deadline) => {
                        match tokio::time::timeout_at(
                            tokio::time::Instant::from_std(deadline),
                            call_future,
                        )
                        .await
                        {
                            Ok(result) => result,
                            Err(_) => {
                                // The upstream call was in flight when the
                                // budget expired: it was dispatched and
                                // cut off.
                                skipped.push(format!("{name}:deadline_call"));
                                deadline_expired = true;
                                break;
                            }
                        }
                    }
                    None => call_future.await,
                };
                match call_result {
                    Ok(response) => {
                        self.cooldown.mark_success(name).await;
                        match driver.consume_response(self, name, &prepared, response, ticket) {
                            ConsumedResponse::Accepted {
                                output,
                                retained_ticket,
                            } => {
                                return WalkOutcome::Success(WalkSuccess {
                                    provider,
                                    provider_name: name.clone(),
                                    output,
                                    attempts,
                                    retained_ticket,
                                });
                            }
                            ConsumedResponse::Unusable(reason) => {
                                skipped.push(format!("{name}:{reason}"));
                                break;
                            }
                        }
                    }
                    Err(error) => {
                        // A quota-class failure or an explicit recovery
                        // hint means the upstream asked us to come back
                        // later: retrying the same provider in place
                        // would only burn the request's latency.
                        let retry_in_place =
                            retry_in_place_is_useful(&error, policy.extra_cooldownable_statuses);
                        if policy.classify_protocol_errors {
                            if let Some(skip) = classify_provider_error(&error) {
                                let reason = skip.as_local_skip();
                                driver.on_protocol_skip(name, reason);
                                attempts.push(RouteStep::LocalSkip {
                                    provider: name.clone(),
                                    reason,
                                });
                                if let Some(ticket) = ticket {
                                    ticket.refund();
                                }
                                break;
                            }
                        }
                        match self
                            .record_attempt_error_with(
                                name,
                                model,
                                &error,
                                &mut attempts,
                                policy.extra_cooldownable_statuses,
                            )
                            .await
                        {
                            AttemptOutcome::Recorded { cooldown } => {
                                match policy.cooldown_placement {
                                    CooldownPlacement::DeferredUntilProviderExit => {
                                        pending_cooldown =
                                            merge_pending_cooldown(pending_cooldown, cooldown);
                                    }
                                    CooldownPlacement::ApplyBeforeNextAttempt => {
                                        self.apply_pending_cooldown(name, cooldown).await;
                                    }
                                }
                                last_error = Some(error);
                                if !retry_in_place {
                                    // The provider is benched and the
                                    // upstream asked for a pause: hand
                                    // the request to the next chain entry
                                    // instead of retrying here.
                                    break;
                                }
                            }
                            AttemptOutcome::Advance => {
                                last_error = Some(error);
                                break;
                            }
                            AttemptOutcome::Abort => match policy.abort_outcome {
                                AbortAction::ReturnError => {
                                    self.apply_pending_cooldown(name, pending_cooldown.take())
                                        .await;
                                    return WalkOutcome::Error(error);
                                }
                                AbortAction::AdvanceProvider => {
                                    // Not recorded in `attempts`; surface
                                    // the provider in the terminal WARN so
                                    // the chain does not look untried.
                                    let detail = crate::util::summarize_for_log(
                                        &error.to_string(),
                                        "<empty error message>",
                                    );
                                    skipped.push(format!("{name}:rejected({detail})"));
                                    last_error = Some(error);
                                    break;
                                }
                            },
                        }
                    }
                }
            }
            self.apply_pending_cooldown(name, pending_cooldown.take())
                .await;
            if deadline_expired {
                break 'chain;
            }
            if let Some(failure_budget) = policy.failure_budget {
                let failed_count = attempts
                    .iter()
                    .filter(|step| step.is_upstream_failure())
                    .count();
                if failed_count >= failure_budget {
                    skipped.push("retry_budget_exhausted".to_string());
                    break 'chain;
                }
            }
        }

        match policy.terminal {
            TerminalPolicy::NoVerdict => {
                let last_error = last_error.map(|error| {
                    crate::util::summarize_for_log(&error.to_string(), "<empty error message>")
                });
                WalkOutcome::NoVerdict {
                    attempts,
                    skipped,
                    deadline_expired,
                    last_error,
                }
            }
            TerminalPolicy::ClientErrors { protocol_api_name } => {
                if let Some(error) = last_error {
                    return WalkOutcome::Error(ProxyError::AllProvidersFailed {
                        model: model.name.clone(),
                        attempts,
                        last: Box::new(error),
                    });
                }
                if !unmappable.is_empty() && unmappable.len() == chain.len() {
                    return WalkOutcome::Error(ProxyError::RouterBadRequest {
                        message: format!(
                            "no provider in chain '{}' can serve model '{}' (all {} entries have a model_rewrite that excludes it)",
                            model.name,
                            driver.request_model(),
                            unmappable.len()
                        ),
                        attempts: std::mem::take(&mut attempts),
                    });
                }
                let all_protocol_skips = policy.classify_protocol_errors
                    && !attempts.is_empty()
                    && attempts.iter().all(|step| {
                        matches!(
                            step,
                            RouteStep::LocalSkip {
                                reason: LocalSkipReason::InboundProtocol
                                    | LocalSkipReason::NotConvertible,
                                ..
                            }
                        )
                    });
                if all_protocol_skips {
                    if let Some(protocol_api_name) = protocol_api_name {
                        let detail = attempts
                            .iter()
                            .map(RouteStep::render)
                            .collect::<Vec<_>>()
                            .join(", ");
                        return WalkOutcome::Error(ProxyError::RouterBadRequest {
                            message: format!(
                                "no provider in chain '{}' can serve model '{}' through the {} ({})",
                                model.name,
                                driver.request_model(),
                                protocol_api_name,
                                detail
                            ),
                            attempts: std::mem::take(&mut attempts),
                        });
                    }
                }
                WalkOutcome::Error(ProxyError::AllProvidersCoolingDown {
                    model: model.name.clone(),
                    attempts: std::mem::take(&mut attempts),
                    retry_after_secs: None,
                })
            }
        }
    }
}

impl Router {
    pub fn new(
        cfg: Arc<Config>,
        providers: HashMap<String, SharedProvider>,
        cooldown: CooldownCache,
    ) -> Self {
        let rate_limits = ProviderRateLimiters::build(&cfg);
        Self {
            cfg,
            providers,
            cooldown,
            rate_limits,
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn cooldown(&self) -> &CooldownCache {
        &self.cooldown
    }

    pub fn providers(&self) -> &HashMap<String, SharedProvider> {
        &self.providers
    }

    pub fn find_model(&self, name: &str) -> Option<&ModelConfig> {
        self.cfg.find_model(name)
    }

    /// Snapshot of every configured provider's current health, in config
    /// declaration order (deterministic — never rely on the internal
    /// `providers` HashMap ordering). A provider is `CoolingDown` iff a
    /// live cooldown entry exists for it, which is exactly the signal the
    /// router's own dispatch (`is_cooling_down`) consumes, so the status
    /// endpoint can never disagree with actual routing decisions.
    pub async fn provider_status(&self) -> Vec<ProviderStatus> {
        let active = self.cooldown.active().await;
        let cooling: HashMap<&str, (u16, Duration)> = active
            .iter()
            .map(|(name, status, remaining)| (name.as_str(), (*status, *remaining)))
            .collect();

        let mut out = Vec::with_capacity(self.cfg.providers.len());
        for p in &self.cfg.providers {
            let name = p.name();
            let models = self
                .cfg
                .models
                .iter()
                .filter(|m| m.chain().any(|n| n == name))
                .map(|m| m.name.clone())
                .collect();
            let entry = cooling.get(name).copied();
            out.push(ProviderStatus {
                name: name.to_string(),
                provider_type: p.type_label(),
                status: if entry.is_some() {
                    ProviderHealth::CoolingDown
                } else {
                    ProviderHealth::Available
                },
                models,
                last_error_status: entry.map(|(s, _)| s),
                cooling_down_remaining_secs: entry.map(|(_, d)| d.as_secs()),
            });
        }
        out
    }

    /// Pick the first non-cooling-down provider in the model's chain.
    /// If all are cooling down, return the one with the shortest remaining cooldown.
    pub async fn select_provider(&self, model: &ModelConfig) -> Result<(String, SharedProvider)> {
        let mut best: Option<(String, SharedProvider, Duration)> = None;

        for name in model.chain() {
            let Some(provider) = self.providers.get(name) else {
                tracing::warn!(
                    "model '{}' references unknown provider '{}'",
                    model.name,
                    name
                );
                continue;
            };
            if !self.cooldown.is_cooling_down(name).await {
                return Ok((name.to_string(), provider.clone()));
            }
            let active = self.cooldown.active().await;
            if let Some((_, _, remaining)) = active.iter().find(|(n, _, _)| n == name) {
                remember_soonest_cooldown(&mut best, name, provider, *remaining);
            }
        }

        // Every candidate is on cooldown. Returning the soonest-expiring
        // would just trigger another cooldown mark and hand the caller
        // a generic 5xx. Fail fast with 503 + `Retry-After` instead so
        // clients back off.
        if let Some((_, _, remaining)) = best {
            return Err(ProxyError::AllProvidersCoolingDown {
                model: model.name.clone(),
                attempts: Vec::new(),
                retry_after_secs: Some(remaining.as_secs().max(1)),
            });
        }
        Err(ProxyError::AllProvidersCoolingDown {
            model: model.name.clone(),
            attempts: Vec::new(),
            retry_after_secs: None,
        })
    }

    /// Log the routing block when a 503 arrives from a provider that
    /// carries one.
    ///
    /// Hard filters can empty OpenRouter's candidate set, which surfaces
    /// as a cooldown rather than a config error — the operator needs the
    /// block in the log to see why the provider was skipped.
    fn warn_on_routing_503(&self, name: &str, status: u16, body: &str) {
        if status != 503 {
            return;
        }
        let Some(provider) = self.cfg.find_provider(name) else {
            return;
        };
        let Some(routing) = provider.provider_routing() else {
            return;
        };
        tracing::warn!(
            provider = name,
            status,
            api_base = provider.api_base().unwrap_or_default(),
            openrouter_routing = %crate::providers::routing_summary(routing),
            upstream_body = %crate::util::truncate_for_log(body, FAILED_BODY_LOG_CAP_BYTES),
            "upstream 503 on a provider with provider_routing: the policy may be \
             unsatisfiable (empty candidate set); it cools down and the chain \
             falls through — check openrouter_routing against the model's \
             available endpoints"
        );
    }

    /// Classify a chain entry: is this provider eligible to serve
    /// `model` right now?
    ///
    /// Records the local-skip steps it decides on (cooldown, model
    /// unmapped) so every chain walk reports the same steps in the same
    /// order.
    async fn classify_chain_entry(
        &self,
        name: &str,
        model: &str,
        attempts: &mut Vec<RouteStep>,
    ) -> ChainEntry {
        if self.cooldown.is_cooling_down(name).await {
            attempts.push(RouteStep::LocalSkip {
                provider: name.to_string(),
                reason: LocalSkipReason::Cooldown,
            });
            return ChainEntry::Cooling;
        }
        let Some(provider) = self.providers.get(name).cloned() else {
            return ChainEntry::Unknown;
        };
        // Providers with a non-empty model_rewrite only accept names
        // that are keys in their table. Skip them here so we don't
        // forward an unmapped name upstream (which would surface as
        // a misleading 400 and break the fallback chain).
        if !provider.can_serve_model(model) {
            tracing::debug!(
                provider = name,
                model = model,
                "provider's model_rewrite does not include this model; skipping"
            );
            attempts.push(RouteStep::LocalSkip {
                provider: name.to_string(),
                reason: LocalSkipReason::ModelUnmapped,
            });
            return ChainEntry::Unmappable;
        }
        ChainEntry::Ready(provider)
    }

    /// Record a failed provider attempt and classify the failure.
    ///
    /// `extra_cooldownable_statuses` is the route-local set of HTTP
    /// statuses that behave like cooldownable errors on this route
    /// (System One treats 403 and 451 as sticky per-backend
    /// restrictions). All other routes pass `&[]` explicitly through
    /// their policy.
    ///
    /// Deterministic 413/415/422 client faults abort; transport
    /// failures are recorded as status 0 with the transient cooldown;
    /// model-unsupported 400/404 use the short model-catalog cooldown.
    async fn record_attempt_error_with(
        &self,
        name: &str,
        model: &ModelConfig,
        err: &ProxyError,
        attempts: &mut Vec<RouteStep>,
        extra_cooldownable: &[u16],
    ) -> AttemptOutcome {
        // Deterministic client faults abort on every route: failing
        // over or cooling a provider down would mislabel the client's
        // request-shape error as an upstream outage.
        if is_deterministic_client_fault(err) {
            return AttemptOutcome::Abort;
        }
        if let ProxyError::Http(http_err) = err {
            // The upstream never answered: DNS failure, refused
            // connection, TLS error or timeout. There is no HTTP
            // status, and this is exactly the case the fallback chain
            // exists for -- before this branch a transport failure
            // aborted the whole request at the first provider, the
            // healthy fallbacks were never tried, and the dead
            // provider was not benched. Record status 0 (no response)
            // so the attempt log and the failed-providers header still
            // name it, and cool it down for the same 5 s a 5xx gets.
            attempts.push(RouteStep::Failed {
                provider: name.to_string(),
                status: 0,
                body: crate::util::truncate_for_log(
                    &crate::error::transport_failure_message(http_err),
                    FAILED_BODY_LOG_CAP_BYTES,
                )
                .to_string(),
            });
            return AttemptOutcome::Recorded {
                cooldown: Some(PendingCooldown {
                    policy: CooldownPolicy::Exponential {
                        base_ttl: Duration::from_secs(5),
                        recovery: None,
                    },
                    status: 0,
                    reason: crate::error::transport_failure_message(http_err),
                }),
            };
        }
        if is_model_unsupported(err) {
            // The upstream explicitly told us this provider can't serve
            // the requested model (HTTP 400/404 + body that mentions the
            // model). Treat it like a cooldownable error so the router
            // advances to the next provider instead of failing the whole
            // request — see fix-R11. Use a fixed short cooldown because
            // the upstream's view of its model catalog could change; it
            // must not grow with the exponential backoff counter.
            let ProxyError::Upstream { status, body, .. } = err else {
                return AttemptOutcome::Abort;
            };
            attempts.push(RouteStep::Failed {
                provider: name.to_string(),
                status: *status,
                body: crate::util::truncate_for_log(body, FAILED_BODY_LOG_CAP_BYTES).to_string(),
            });
            return AttemptOutcome::Recorded {
                cooldown: Some(PendingCooldown {
                    policy: CooldownPolicy::Fixed {
                        ttl: Duration::from_secs(60),
                    },
                    status: *status,
                    reason: body.clone(),
                }),
            };
        }
        let extra = matches!(
            err,
            ProxyError::Upstream { status, .. } if extra_cooldownable.contains(status)
        );
        if err.is_cooldownable() || extra {
            let ProxyError::Upstream {
                status,
                body,
                recovery,
            } = err
            else {
                // Cooldownable but without a status: nothing to record
                // and nothing to cool down on.
                return AttemptOutcome::Abort;
            };
            attempts.push(RouteStep::Failed {
                provider: name.to_string(),
                status: *status,
                body: crate::util::truncate_for_log(body, FAILED_BODY_LOG_CAP_BYTES).to_string(),
            });
            self.warn_on_routing_503(name, *status, body);
            let base_ttl = FailureCooldown::for_status(*status, extra_cooldownable)
                .ttl(Duration::from_secs(model.cooldown_seconds));
            return AttemptOutcome::Recorded {
                cooldown: Some(PendingCooldown {
                    policy: CooldownPolicy::Exponential {
                        base_ttl,
                        recovery: *recovery,
                    },
                    status: *status,
                    reason: body.clone(),
                }),
            };
        }
        if let ProxyError::OpenRouterProvidersExhausted {
            status,
            body,
            recovery,
        } = err {
            // The provider tried every remaining OpenRouter `only`
            // candidate and they all failed. Record the attempt and
            // return the bench through the deferred pending path so an
            // earlier failure from the same provider is merged instead of
            // written twice.
            attempts.push(RouteStep::Failed {
                provider: name.to_string(),
                status: *status,
                body: crate::util::truncate_for_log(body, FAILED_BODY_LOG_CAP_BYTES).to_string(),
            });
            return AttemptOutcome::Recorded {
                cooldown: Some(PendingCooldown {
                    policy: CooldownPolicy::Exponential {
                        base_ttl: Duration::from_secs(model.cooldown_seconds),
                        recovery: *recovery,
                    },
                    status: *status,
                    reason: body.clone(),
                }),
            };
        }
        if let ProxyError::OpenRouterProviderError { status, body } = err {
            // OpenRouter's wrapper for "the routed provider returned an
            // error", with no provider left to drop from the `only`
            // list. The same request may succeed on another provider;
            // record the attempt and advance without cooling the
            // provider down (it is healthy for other requests) and
            // without retrying the same body in place.
            //
            // The variant is produced only by an OpenRouter endpoint, so
            // no body-shape matching happens here: another backend that
            // answers 400 with the same words keeps the ordinary
            // handling below.
            attempts.push(RouteStep::Failed {
                provider: name.to_string(),
                status: *status,
                body: crate::util::truncate_for_log(body, FAILED_BODY_LOG_CAP_BYTES).to_string(),
            });
            // A model-unsupported phrase inside the provider's message
            // still means this provider cannot serve the model: that
            // bench is more specific than "try the next chain entry".
            if is_model_unsupported(&ProxyError::Upstream {
                status: *status,
                body: body.clone(),
                recovery: None,
            }) {
                return AttemptOutcome::Recorded {
                    cooldown: Some(PendingCooldown {
                        policy: CooldownPolicy::Fixed {
                            ttl: Duration::from_secs(60),
                        },
                        status: *status,
                        reason: body.clone(),
                    }),
                };
            }
            return AttemptOutcome::Advance;
        }
        AttemptOutcome::Abort
    }

    /// Write a recorded failure's cooldown into the cache. Called only
    /// when the request gives up on the provider — never after an
    /// in-place retry succeeded, so a healthy provider is not benched
    /// for an error it recovered from.
    async fn apply_pending_cooldown(&self, name: &str, pending: Option<PendingCooldown>) {
        let Some(p) = pending else {
            return;
        };
        match p.policy {
            CooldownPolicy::Exponential {
                base_ttl,
                recovery,
            } => {
                let max_backoff = Duration::from_secs(self.cfg.cooldown_max_backoff_seconds);
                self.cooldown
                    .record_failure(
                        name,
                        p.status,
                        &p.reason,
                        base_ttl,
                        recovery,
                        max_backoff,
                    )
                    .await;
            }
            CooldownPolicy::Fixed { ttl } => {
                self.cooldown
                    .mark_cooldown(name, ttl, p.status, &p.reason)
                    .await;
            }
        }
    }

    /// Execute a complete request with retries across the chain.
    ///
    /// Returns the response, the attempt log, and the **serving
    /// provider's name** (the chain entry that actually produced
    /// `resp`). The third tuple element is the explicit, non-inferred
    /// answer to "which provider served this request?" — it lets
    /// `messages_handler` record the serving provider in the
    /// `UsageRecord` without re-deriving it from `attempts`. On
    /// failure, the name is `None`.
    pub async fn complete(
        &self,
        model: &ModelConfig,
        req: &MessagesRequest,
    ) -> Result<(ProviderOutput, Vec<RouteStep>, Option<String>)> {
        let policy = WalkPolicy::messages_complete(model);
        let driver = MessagesCompleteDriver { req };
        match self.walk(model, &policy, &driver).await {
            WalkOutcome::Success(success) => Ok((
                success.output,
                success.attempts,
                Some(success.provider_name),
            )),
            WalkOutcome::Error(error) => Err(error),
            WalkOutcome::NoVerdict { .. } => {
                unreachable!("Messages complete policy always returns a client error")
            }
        }
    }

    /// Dispatch one auto-mode classifier stage across the model's chain.
    ///
    /// The review layer (`crate::auto_mode`) builds the request (the
    /// client's own two-stage classifier template); this method only
    /// decides **who serves it**. It walks `model_cfg.chain()` — the
    /// parent model's chain, so the classifier rides the same operator
    /// configured fallback order — with three deliberate differences
    /// from the client-facing walk:
    ///
    /// - A provider without `auto_mode_model` never classifies; the
    ///   entry is skipped locally (no cooldown, no retry budget).
    /// - The classifier id is exempt from `can_serve_model`: a
    ///   provider's non-empty `model_rewrite` table is the allow-list
    ///   for *client-facing* names, and the classifier id is the
    ///   provider's own upstream catalog name, not a client alias.
    /// - The outbound id is pinned through the runtime rewrite map
    ///   (`{id: id}`), which wins every provider's own table in
    ///   `merged_rewrite` — a provider's `model_rewrite` must never
    ///   redirect a classifier call to a client-facing alias.
    ///
    /// A provider cooling down for the parent request is skipped as
    /// well: same account, same budget. Cooldowns earned here are keyed
    /// by provider name and therefore also bench the parent traffic —
    /// deliberate: an upstream that rejects its own configured
    /// classifier id is misconfigured and should not be hammered, but
    /// the WARN below tells the operator exactly what to fix.
    ///
    /// `deadline` is the review's total budget. A dispatch whose wait
    /// or execution would cross it is dropped and the walk ends
    /// immediately (`None`): the caller answers `unavailable` for
    /// everything still pending, which is the fail-closed direction.
    ///
    /// `Err`-shaped provider outcomes never surface to the client —
    /// this call has no client-facing error path. Every failure either
    /// advances the chain or ends the walk with `None`.
    pub(crate) async fn auto_mode_classify(
        &self,
        model_cfg: &ModelConfig,
        template: &MessagesRequest,
        deadline: std::time::Instant,
    ) -> Option<crate::auto_mode::ClassifiedCall> {
        let policy = WalkPolicy::auto_mode(model_cfg, deadline);
        let driver = AutoModeDriver { template };
        match self.walk(model_cfg, &policy, &driver).await {
            WalkOutcome::Success(success) => {
                if success
                    .attempts
                    .iter()
                    .any(|step| step.is_upstream_failure())
                {
                    for step in &success.attempts {
                        tracing::debug!(
                            step = %step.render(),
                            "auto mode classifier: earlier chain attempt"
                        );
                    }
                }
                Some(success.output)
            }
            WalkOutcome::NoVerdict {
                attempts,
                skipped,
                deadline_expired,
                last_error,
            } => {
                let failed_providers: Vec<String> = attempts
                    .iter()
                    .filter(|step| step.is_upstream_failure())
                    .map(RouteStep::render)
                    .collect();
                tracing::warn!(
                    model = %model_cfg.name,
                    attempts = failed_providers.len(),
                    failed_providers = %failed_providers.join(","),
                    skipped = %skipped.join(","),
                    deadline_expired,
                    last_error = %last_error.as_deref().unwrap_or(""),
                    "auto mode classifier: no eligible provider produced a verdict; actions awaiting this classifier call will be unavailable"
                );
                None
            }
            WalkOutcome::Error(_) => {
                unreachable!("NoVerdict policy never returns a client error")
            }
        }
    }

    /// Execute a streaming request. Returns the first provider's stream; if
    /// the request fails before streaming starts, falls back. Once bytes
    /// start flowing, the caller sees the entire stream.
    pub async fn stream(
        &self,
        model: &ModelConfig,
        req: &MessagesRequest,
    ) -> Result<(SharedProvider, ProviderOutput, Vec<RouteStep>, Option<RateTicket>)> {
        let policy = WalkPolicy::messages_stream();
        let driver = MessagesStreamDriver { req };
        match self.walk(model, &policy, &driver).await {
            WalkOutcome::Success(success) => Ok((
                success.provider,
                success.output,
                success.attempts,
                success.retained_ticket,
            )),
            WalkOutcome::Error(error) => Err(error),
            WalkOutcome::NoVerdict { .. } => {
                unreachable!("Messages stream policy always returns a client error")
            }
        }
    }

    /// Gate one dispatch through the provider's client-side rate
    /// limiter (`rate_limit:` block).
    ///
    /// `NoLimiter` — the provider has no limiter, dispatch immediately.
    /// `Admitted(ticket)` — admitted, possibly after a bounded wait; the
    /// ticket carries the token-window charge to settle and the
    /// concurrency slot that releases when it drops. `Throttled(throttled)`
    /// — the wait cap was exceeded; the caller treats the provider as a
    /// local skip (no cooldown — pacing exhaustion is transient local
    /// state, not an upstream fault).
    async fn acquire_rate_ticket(
        &self,
        name: &str,
        cached_estimate_tokens: Option<u64>,
        estimate: impl FnOnce() -> u64,
    ) -> TicketAdmission {
        let Some(limiter) = self.rate_limits.get(name) else {
            return TicketAdmission::NoLimiter;
        };
        // Pre-flight token estimate (input + max_tokens reserve) for
        // the TPM window; the ticket's settle replaces it with the
        // upstream-reported usage. rpm-only and concurrency-only
        // limiters never look at it, so skip the walk for them.
        let est = if limiter.needs_token_estimate() {
            cached_estimate_tokens.unwrap_or_else(estimate)
        } else {
            0
        };
        match limiter.acquire(est).await {
            Ok(ticket) => TicketAdmission::Admitted(ticket),
            Err(throttled) => TicketAdmission::Throttled(throttled),
        }
    }

    /// The token estimate for this request, computed **once** per
    /// dispatch: the chain walk and every retry re-enter the gate, and
    /// the estimate depends only on the request. `None` when no
    /// provider in the chain has a token window — then nobody needs the
    /// figure and the walk is skipped entirely.
    fn token_estimate_if_needed(
        &self,
        chain: &[String],
        estimate: impl FnOnce() -> u64,
    ) -> Option<u64> {
        let needed = chain.iter().any(|name| {
            self.rate_limits
                .get(name)
                .is_some_and(|limiter| limiter.needs_token_estimate())
        });
        needed.then(estimate)
    }

    /// Ceiling on the output-token reserve in the pre-dispatch estimate.
    ///
    /// `max_tokens` / `max_output_tokens` come from the raw client body
    /// and are unvalidated `u64`s there; `u64::MAX` would make the
    /// estimate (and the window arithmetic) nonsense. No real model
    /// generates anywhere near this, and the figure only shapes the
    /// tpm pacing charge, so clamping it is safe.
    const MAX_OUTPUT_RESERVE_TOKENS: u64 = 1_000_000;

    /// Input heuristic + the `max_output_tokens` reserve for one raw
    /// Responses body. The reserve is the client's `max_output_tokens`
    /// — the Responses twin of `max_tokens` — so a `tpm` sized as
    /// "typical input + max_tokens" stays binding the way the documented
    /// invariant assumes.
    fn responses_text_estimate(raw: &serde_json::Value) -> u64 {
        let input: u64 = crate::tokenize::estimate_request_tokens(raw).into();
        let reserve = raw
            .get("max_output_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
            .min(Self::MAX_OUTPUT_RESERVE_TOKENS);
        input.saturating_add(reserve)
    }

    /// Input heuristic + the output reserve for one raw Chat body. The
    /// reserve is `max_completion_tokens` when present (the GPT-5
    /// family's field) and `max_tokens` otherwise, so a `tpm` sized as
    /// "typical input + max_tokens" stays binding the way the documented
    /// invariant assumes.
    fn chat_text_estimate(raw: &serde_json::Value) -> u64 {
        let input: u64 = crate::tokenize::estimate_request_tokens(raw).into();
        // Resolve each key independently: a present-but-null
        // `max_completion_tokens` must not shadow a real `max_tokens`.
        let reserve = raw
            .get("max_completion_tokens")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                raw.get("max_tokens")
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0)
            .min(Self::MAX_OUTPUT_RESERVE_TOKENS);
        input.saturating_add(reserve)
    }

    /// The request-text heuristic for a System One body, **excluding the
    /// image-bearing subtrees** (`assets`, `image`, `images`).
    ///
    /// Jev ingests the `state` once and evaluates the questions in
    /// parallel, so counting the body once tracks the upstream's billing.
    /// A base64 image would otherwise be counted as text at roughly
    /// chars/3.5 — a 500 KiB JPEG would estimate at ~190k tokens while the
    /// upstream bills a few hundred — so the image fields are dropped
    /// before the walk. `assets` is Jev/TypeSafe, `image`/`images` are the
    /// Qwen decision-model dialect; both speak the same protocol. The
    /// residual undercount is the reference multiplicity: each use of an
    /// image adds it again to the expanded request.
    fn systemone_text_estimate(raw: &serde_json::Value) -> u64 {
        if ["assets", "image", "images"]
            .iter()
            .any(|key| raw.get(*key).is_some())
        {
            let mut copy = raw.clone();
            if let Some(obj) = copy.as_object_mut() {
                for key in ["assets", "image", "images"] {
                    obj.remove(key);
                }
            }
            crate::tokenize::estimate_request_tokens(&copy).into()
        } else {
            crate::tokenize::estimate_request_tokens(raw).into()
        }
    }

    /// The figure that settles a System One rate-limit window:
    /// `usage.input_tokens` only.
    ///
    /// It is the billable figure (images included) and is assumed to be
    /// the one the upstream's tokens/second limit counts; output tokens are
    /// free. A zero/absent figure keeps the estimate (conservative).
    pub(crate) fn extract_systemone_usage_total(out: &serde_json::Value) -> u64 {
        out.get("usage")
            .and_then(|u| u.get("input_tokens"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
    }

    /// Total tokens a Responses JSON output reports — the figure that
    /// replaces the pre-flight estimate in the rate-limit token window.
    /// The Responses API carries an explicit `total_tokens`; when it is
    /// absent, input + output is the same number. A stream settles from
    /// the terminal event instead, in the server wrapper.
    pub(crate) fn extract_responses_usage_total(out: &ResponsesOutput) -> u64 {
        let ResponsesOutput::Json(v) = out else {
            return 0;
        };
        let num = |v: &serde_json::Value| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                .unwrap_or(0)
        };
        let usage = &v["usage"];
        let explicit = num(&usage["total_tokens"]);
        if explicit > 0 {
            return explicit;
        }
        num(&usage["input_tokens"]).saturating_add(num(&usage["output_tokens"]))
    }

    /// Total tokens a Chat Completions JSON output reports — the figure
    /// that replaces the pre-flight estimate in the rate-limit token
    /// window. `usage.total_tokens` when present, else
    /// `prompt_tokens + completion_tokens` (same precedence as the
    /// Responses twin). A stream settles from the `include_usage` chunk
    /// instead, in the server wrapper.
    pub(crate) fn extract_chat_usage_total(out: &ChatOutput) -> u64 {
        let ChatOutput::Json(v) = out else {
            return 0;
        };
        let num = |v: &serde_json::Value| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                .unwrap_or(0)
        };
        let usage = &v["usage"];
        let explicit = num(&usage["total_tokens"]);
        if explicit > 0 {
            return explicit;
        }
        num(&usage["prompt_tokens"]).saturating_add(num(&usage["completion_tokens"]))
    }

    /// Total tokens (input + output + cache writes) the upstream
    /// reports for a completed response — the figure that replaces the
    /// pre-flight estimate in the rate-limit token window. Mirrors
    /// `UsageRecord::compute_total_tokens`'s trio so `/admin/usage`
    /// totals and the limiter account the same number (pinned together
    /// by `settle_total_matches_compute_total_tokens` below). Absent
    /// usage fields (some compat backends omit them) count as 0: the
    /// estimate stays charged, which is the conservative direction.
    pub(crate) fn extract_output_usage_total(out: &ProviderOutput) -> u64 {
        let ProviderOutput::Json(v) = out else {
            return 0;
        };
        fn num(v: &serde_json::Value) -> u64 {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                .unwrap_or(0)
        }
        let usage = &v["usage"];
        num(&usage["input_tokens"])
            .saturating_add(num(&usage["output_tokens"]))
            .saturating_add(num(&usage["cache_creation_input_tokens"]))
    }

    /// Execute a client-facing OpenAI Responses request (`POST
    /// /v1/responses`) with retries across the chain.
    ///
    /// Returns the response, the attempt log and the serving provider's
    /// name — the same triple `complete` returns, so the server layer
    /// records usage and builds the `x-llmproxy-failed-providers` header
    /// the same way on both paths. The fourth element is the rate-limit
    /// ticket (absent when the provider has no `rate_limit` block); it
    /// is already settled for a JSON answer, and the caller only needs
    /// it to release the concurrency slot — which dropping it does.
    pub async fn responses_complete(
        &self,
        model: &ModelConfig,
        req: &ResponsesRequest,
        raw: &serde_json::Value,
    ) -> Result<(ResponsesOutput, Vec<RouteStep>, Option<String>, Option<RateTicket>)> {
        let (provider, output, attempts, ticket) = self
            .responses_chain(model, req, raw, false)
            .await?;
        let name = provider.name().to_string();
        Ok((output, attempts, Some(name), ticket))
    }

    /// Streaming counterpart of [`Router::responses_complete`]. Returns
    /// the serving provider alongside the stream so the server can
    /// report it, plus the rate-limit ticket, which rides with the stream
    /// exactly as it does on the Messages path (settled at the terminal
    /// frame, released when the body is dropped).
    pub async fn responses_stream(
        &self,
        model: &ModelConfig,
        req: &ResponsesRequest,
        raw: &serde_json::Value,
    ) -> Result<(SharedProvider, ResponsesOutput, Vec<RouteStep>, Option<RateTicket>)> {
        self.responses_chain(model, req, raw, true).await
    }

    /// The shared chain walk behind the client-facing Responses path.
    ///
    /// Behaves like `complete`/`stream` — same pre-dispatch
    /// classification, same cooldown policy, same retry accounting —
    /// with one addition: a provider that cannot serve the request
    /// *at all* (it speaks another protocol, or the request cannot be
    /// expressed in its protocol) is **skipped**, not failed. A skip
    /// records no cooldown and spends no retry budget: the provider is
    /// healthy, it just cannot serve this particular request.
    async fn responses_chain(
        &self,
        model: &ModelConfig,
        req: &ResponsesRequest,
        raw: &serde_json::Value,
        streaming: bool,
    ) -> Result<(SharedProvider, ResponsesOutput, Vec<RouteStep>, Option<RateTicket>)> {
        let policy = WalkPolicy::responses(model, streaming);
        let driver = ResponsesDriver {
            req,
            raw,
            streaming,
        };
        match self.walk(model, &policy, &driver).await {
            WalkOutcome::Success(success) => Ok((
                success.provider,
                success.output,
                success.attempts,
                success.retained_ticket,
            )),
            WalkOutcome::Error(error) => Err(error),
            WalkOutcome::NoVerdict { .. } => {
                unreachable!("Responses policy always returns a client error")
            }
        }
    }

    /// Execute a client-facing OpenAI Chat Completions request
    /// (`POST /v1/chat/completions`) with retries across the chain.
    ///
    /// Same return shape as [`Router::responses_complete`]: the response,
    /// the attempt log and the serving provider's name, plus the rate-limit
    /// ticket (already settled for a JSON answer; the caller only needs it
    /// to release the concurrency slot).
    pub async fn chat_complete(
        &self,
        model: &ModelConfig,
        req: &ChatInbound<'_>,
    ) -> Result<(ChatOutput, Vec<RouteStep>, Option<String>, Option<RateTicket>)> {
        let (provider, output, attempts, ticket) = self.chat_chain(model, req, false).await?;
        let name = provider.name().to_string();
        Ok((output, attempts, Some(name), ticket))
    }

    /// Streaming counterpart of [`Router::chat_complete`]. Returns the
    /// serving provider alongside the stream so the server can report it,
    /// plus the rate-limit ticket, which rides with the stream exactly as
    /// it does on the Messages/Responses paths.
    pub async fn chat_stream(
        &self,
        model: &ModelConfig,
        req: &ChatInbound<'_>,
    ) -> Result<(SharedProvider, ChatOutput, Vec<RouteStep>, Option<RateTicket>)> {
        self.chat_chain(model, req, true).await
    }

    /// The shared chain walk behind the client-facing Chat Completions
    /// path.
    ///
    /// Behaves like `responses_chain` — same pre-dispatch classification,
    /// cooldown policy, retry accounting and pacing gate — with the same
    /// addition: a provider that speaks another protocol (or cannot express
    /// the request) is **skipped**, not failed. A skip records no cooldown,
    /// spends no retry budget and refunds the rate ticket.
    async fn chat_chain(
        &self,
        model: &ModelConfig,
        req: &ChatInbound<'_>,
        streaming: bool,
    ) -> Result<(SharedProvider, ChatOutput, Vec<RouteStep>, Option<RateTicket>)> {
        let policy = WalkPolicy::chat(model, streaming);
        let driver = ChatDriver { req, streaming };
        match self.walk(model, &policy, &driver).await {
            WalkOutcome::Success(success) => Ok((
                success.provider,
                success.output,
                success.attempts,
                success.retained_ticket,
            )),
            WalkOutcome::Error(error) => Err(error),
            WalkOutcome::NoVerdict { .. } => {
                unreachable!("Chat policy always returns a client error")
            }
        }
    }

    /// Execute a client-facing Jev / TypeSafe System One request
    /// (`POST /v1/systemone`) with retries across the chain.
    ///
    /// Same return shape as [`Router::chat_complete`]: the response, the
    /// attempt log, the serving provider's name, and the rate-limit ticket.
    /// The non-streaming path settles the ticket in-chain, so the fourth
    /// element is always `None`; it is kept for symmetry with the callers
    /// that hold a ticket for a stream.
    pub async fn systemone_complete(
        &self,
        model: &ModelConfig,
        req: &SystemOneInbound<'_>,
    ) -> Result<(
        serde_json::Value,
        Vec<RouteStep>,
        Option<String>,
        Option<RateTicket>,
    )> {
        let (provider, output, attempts, ticket) = self.systemone_chain(model, req).await?;
        Ok((output, attempts, Some(provider.name().to_string()), ticket))
    }

    /// The shared chain walk behind the client-facing System One path.
    ///
    /// Behaves like `chat_chain` — same pre-dispatch classification,
    /// cooldown policy, retry accounting and pacing gate — with the same
    /// protocol-skip semantics. One addition: 403 and 451 are treated as
    /// cooldownable **on this route only** (region / entitlement
    /// restrictions are sticky per-backend conditions that must advance the
    /// chain; the global policy is unchanged).
    async fn systemone_chain(
        &self,
        model: &ModelConfig,
        req: &SystemOneInbound<'_>,
    ) -> Result<(SharedProvider, serde_json::Value, Vec<RouteStep>, Option<RateTicket>)> {
        let policy = WalkPolicy::systemone(model);
        let driver = SystemOneDriver { req };
        match self.walk(model, &policy, &driver).await {
            WalkOutcome::Success(success) => Ok((
                success.provider,
                success.output,
                success.attempts,
                success.retained_ticket,
            )),
            WalkOutcome::Error(error) => Err(error),
            WalkOutcome::NoVerdict { .. } => {
                unreachable!("System One policy always returns a client error")
            }
        }
    }

}
fn reason_label(reason: LocalSkipReason) -> &'static str {
    match reason {
        LocalSkipReason::Cooldown => "cooldown",
        LocalSkipReason::ModelUnmapped => "model_skip",
        LocalSkipReason::InboundProtocol => "protocol_skip",
        LocalSkipReason::Throttled => "throttled",
        LocalSkipReason::NotConvertible => "not_convertible",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cooldown_hints::RecoverySource;
    use crate::config::{ModelConfig, ProviderConfig, RateLimitConfig};
    use crate::expect_variant;
    use crate::providers::Provider;
    use crate::secrets::secret_string;
    use async_trait::async_trait;
    use bytes::Bytes;
    use futures_util::stream;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn no_rewrite() -> &'static HashMap<String, String> {
        static EMPTY: std::sync::LazyLock<HashMap<String, String>> =
            std::sync::LazyLock::new(HashMap::new);
        &EMPTY
    }

    /// A mock provider: returns the given status as an upstream error the
    /// first `fail_count` times, then succeeds.
    struct MockProvider {
        name: String,
        fail_status: u16,
        fail_count: u32,
        call_count: AtomicU32,
    }

    #[async_trait]
    impl Provider for MockProvider {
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
            let n = self.call_count.fetch_add(1, Ordering::SeqCst);
            if n < self.fail_count {
                return Err(ProxyError::Upstream {
                    status: self.fail_status,
                    body: "rate limited".into(),
                    recovery: None,
                });
            }
            Ok(ProviderOutput::Json(serde_json::json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "m",
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            if self.fail_count > 0 {
                return Err(ProxyError::Upstream {
                    status: self.fail_status,
                    body: "rate limited".into(),
                    recovery: None,
                });
            }
            Ok(ProviderOutput::Stream(Box::new(stream::empty())))
        }
    }

    /// A provider that fails with a caller-chosen error shape, for
    /// classification tests. `Transport` produces a *real*
    /// `reqwest::Error` (the type has no public constructor) by
    /// dialling a port that refuses connections.
    enum TestError {
        Transport,
        ThinkingNotSupported,
        Upstream { status: u16, body: String },
    }

    struct ErrorProvider {
        name: String,
        err: TestError,
        call_count: AtomicU32,
    }

    impl ErrorProvider {
        async fn make_err(&self) -> ProxyError {
            match &self.err {
                TestError::Transport => {
                    let e = reqwest::Client::new()
                        .get("http://127.0.0.1:1/")
                        .send()
                        .await
                        .expect_err("port 1 must refuse the connection");
                    ProxyError::Http(e)
                }
                TestError::ThinkingNotSupported => ProxyError::ThinkingNotSupported {
                    body: serde_json::json!({
                        "type": "error",
                        "error": {
                            "type": "thinking_not_supported",
                            "message": "Provider 'primary' does not support thinking/reasoning mode for model 'm'",
                        }
                    })
                    .to_string(),
                },
                TestError::Upstream { status, body } => ProxyError::Upstream {
                    status: *status,
                    body: body.clone(),
                    recovery: None,
                },
            }
        }
    }

    #[async_trait]
    impl Provider for ErrorProvider {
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
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(self.make_err().await)
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(self.make_err().await)
        }
    }

    struct NonCooldownProvider {
        name: String,
    }

    #[async_trait]
    impl Provider for NonCooldownProvider {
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
            Err(ProxyError::BadRequest("invalid request".into()))
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("invalid stream request".into()))
        }
    }

    fn build_test_router() -> Router {
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(MockProvider {
                name: "primary".into(),
                fail_status: 429,
                fail_count: u32::MAX, // always fail
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0, // always succeed
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );

        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };

        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    fn dummy_request() -> MessagesRequest {
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn falls_back_on_429() {
        let router = build_test_router();
        let model = router.find_model("m").unwrap();
        let req = dummy_request();
        let (out, attempts, _served) = router.complete(model, &req).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(attempts.len(), 1);
        expect_variant!(
            &attempts[0],
            RouteStep::Failed {
                provider, status, ..
            } => {
                assert_eq!(provider, "primary");
                assert_eq!(*status, 429);
            }
        );
    }

    #[tokio::test]
    async fn complete_retries_per_provider_count() {
        // max_retries_per_provider must actually retry against the same
        // provider. Configure primary to fail twice then succeed, with
        // max_retries_per_provider = 3 — the third attempt must hit
        // primary (not the backup) and produce a successful response.
        let call_count = Arc::new(AtomicU32::new(0));
        let primary = Arc::new(CountingMockProvider {
            name: "primary".into(),
            // A transient status: quota-class failures (402/429) and
            // errors that carry a recovery hint are NOT retried in
            // place -- see `quota_class_failure_is_not_retried_in_place`.
            fail_status: 503,
            fail_count: 2,
            call_count: call_count.clone(),
        }) as SharedProvider;
        let backup = Arc::new(CountingMockProvider {
            name: "backup".into(),
            fail_status: 0,
            fail_count: 0,
            call_count: Arc::new(AtomicU32::new(0)),
        }) as SharedProvider;

        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary);
        providers.insert("backup".to_string(), backup);

        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 3,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers.clone(), CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let (out, attempts, _served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        // Primary was hit exactly 3 times: 2 failures + 1 success.
        assert_eq!(call_count.load(Ordering::SeqCst), 3);
        // The attempts vector records the two failures before the success.
        assert_eq!(attempts.len(), 2);
        for a in &attempts {
            expect_variant!(
                a,
                RouteStep::Failed {
                    provider, status, ..
                } => {
                    assert_eq!(provider, "primary");
                    assert_eq!(*status, 503);
                }
            );
        }
        // The two failures earn a bench, but the provider then served the
        // request: it must not be cooling down afterwards (the bench is
        // applied only when the request gives up on the provider).
        assert!(!router.cooldown().is_cooling_down("primary").await);
        // Touch `.name()` on each mock provider so the trait impl method
        // is not just compiled but actually exercised in this test.
        for (label, expected) in [("primary", "primary"), ("backup", "backup")] {
            assert_eq!(providers.get(label).unwrap().name(), expected);
        }
    }

    /// A router whose primary always fails and whose backup always
    /// succeeds, with a configurable in-place retry budget.
    fn build_retry_test_router(
        primary: SharedProvider,
        backup: SharedProvider,
        max_retries_per_provider: u32,
    ) -> Router {
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary);
        providers.insert("backup".to_string(), backup);

        let provider_cfg = |name: &str| ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: name.to_string(),
            api_key: secret_string("k"),
            api_base: "http://x".into(),
            model_rewrite: Default::default(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,
            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        };

        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![provider_cfg("primary"), provider_cfg("backup")],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    /// A provider that always fails with a 503 that carries an explicit
    /// recovery hint: the upstream named the time it will serve again.
    struct HintedFailureProvider {
        name: String,
        call_count: AtomicU32,
    }

    #[async_trait]
    impl Provider for HintedFailureProvider {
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
            let _ = self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::Upstream {
                status: 503,
                body: "busy, come back later".into(),
                recovery: Some(RecoveryHint {
                    delay: Duration::from_secs(120),
                    source: RecoverySource::Header,
                }),
            })
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            unimplemented!()
        }
    }

    /// A provider that always fails with a 404 whose body names the model
    /// as unsupported.
    struct ModelUnsupportedFailureProvider {
        name: String,
        call_count: AtomicU32,
    }

    #[async_trait]
    impl Provider for ModelUnsupportedFailureProvider {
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
            let _ = self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::Upstream {
                status: 404,
                body: "model_not_found: the requested model is not supported".into(),
                recovery: None,
            })
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            unimplemented!()
        }
    }

    /// A quota-class failure (429) means the upstream is out of capacity:
    /// the chain must advance instead of hammering the same provider.
    #[tokio::test]
    async fn quota_class_failure_is_not_retried_in_place() {
        let primary = Arc::new(MockProvider {
            name: "primary".into(),
            fail_status: 429,
            fail_count: u32::MAX,
            call_count: AtomicU32::new(0),
        });
        let primary_calls = primary.clone();
        let backup = Arc::new(MockProvider {
            name: "backup".into(),
            fail_status: 0,
            fail_count: 0,
            call_count: AtomicU32::new(0),
        });
        let backup_calls = backup.clone();
        let router = build_retry_test_router(primary, backup, 3);
        let model = router.find_model("m").unwrap();

        let (out, attempts, served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        // One attempt against the quota-exhausted provider, then the
        // chain moved on -- the retry budget was not spent.
        assert_eq!(primary_calls.call_count.load(Ordering::SeqCst), 1);
        assert_eq!(backup_calls.call_count.load(Ordering::SeqCst), 1);
        assert_eq!(attempts.len(), 1);
        // The quota failure earned a bench.
        assert!(router.cooldown().is_cooling_down("primary").await);
    }

    /// An explicit recovery hint means the upstream named the time it
    /// will accept traffic again: an immediate retry is pointless.
    #[tokio::test]
    async fn hinted_failure_is_not_retried_in_place() {
        let primary = Arc::new(HintedFailureProvider {
            name: "primary".into(),
            call_count: AtomicU32::new(0),
        });
        let primary_calls = primary.clone();
        let backup = Arc::new(MockProvider {
            name: "backup".into(),
            fail_status: 0,
            fail_count: 0,
            call_count: AtomicU32::new(0),
        });
        let router = build_retry_test_router(primary, backup, 3);
        let model = router.find_model("m").unwrap();

        let (out, _attempts, served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(primary_calls.call_count.load(Ordering::SeqCst), 1);
        // The hint sets the bench: 120 s, not the model's 60 s.
        let active = router.cooldown().active().await;
        let (_, _, remaining) = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("primary must be benched");
        assert!(*remaining > Duration::from_secs(60));
    }

    /// A model the provider cannot serve will not start serving it on a
    /// second identical attempt.
    #[tokio::test]
    async fn model_unsupported_failure_is_not_retried_in_place() {
        let primary = Arc::new(ModelUnsupportedFailureProvider {
            name: "primary".into(),
            call_count: AtomicU32::new(0),
        });
        let primary_calls = primary.clone();
        let backup = Arc::new(MockProvider {
            name: "backup".into(),
            fail_status: 0,
            fail_count: 0,
            call_count: AtomicU32::new(0),
        });
        let router = build_retry_test_router(primary, backup, 3);
        let model = router.find_model("m").unwrap();

        let (out, _attempts, served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(primary_calls.call_count.load(Ordering::SeqCst), 1);
    }

    fn build_custom_router(
        providers: Vec<SharedProvider>,
        cooldown_seconds: u64,
        max_backoff_seconds: u64,
        max_retries_per_provider: u32,
    ) -> Router {
        let names: Vec<String> = providers
            .iter()
            .map(|p| p.name().to_string())
            .collect();
        let mut map = HashMap::new();
        let mut provider_cfgs = Vec::new();
        for provider in &providers {
            let name = provider.name().to_string();
            map.insert(name.clone(), provider.clone());
            provider_cfgs.push(ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name,
                api_key: secret_string("k"),
                api_base: "http://x".into(),
                model_rewrite: Default::default(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,
                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            });
        }
        let cfg = Config {
            providers: provider_cfgs,
            models: vec![ModelConfig {
                name: "m".into(),
                primary: names[0].clone(),
                fallback_chain: names[1..].to_vec(),
                cooldown_seconds,
                max_retries_per_provider,
                max_retries_total: 4,
            }],
            cooldown_max_backoff_seconds: max_backoff_seconds,
            ..Config::default()
        };
        Router::new(Arc::new(cfg), map, CooldownCache::new())
    }

    struct RecoveryProvider {
        name: String,
        status: u16,
        body: &'static str,
        recovery: Option<RecoveryHint>,
        calls: AtomicU32,
    }

    #[async_trait]
    impl Provider for RecoveryProvider {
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
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::Upstream {
                status: self.status,
                body: self.body.into(),
                recovery: self.recovery,
            })
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::Upstream {
                status: self.status,
                body: self.body.into(),
                recovery: self.recovery,
            })
        }
    }

    fn healthy_mock(name: &str) -> Arc<MockProvider> {
        Arc::new(MockProvider {
            name: name.into(),
            fail_status: 0,
            fail_count: 0,
            call_count: AtomicU32::new(0),
        })
    }

    async fn remaining_for(cache: &CooldownCache, provider: &str) -> Duration {
        cache
            .active()
            .await
            .into_iter()
            .find(|(name, _, _)| name == provider)
            .map_or(Duration::ZERO, |(_, _, remaining)| remaining)
    }

    async fn seed_expired_failures(cache: &CooldownCache, provider: &str) {
        let hint = RecoveryHint {
            delay: Duration::from_millis(1),
            source: RecoverySource::Header,
        };
        for _ in 0..3 {
            cache
                .record_failure(
                    provider,
                    429,
                    "seed",
                    Duration::from_secs(10),
                    Some(hint),
                    Duration::from_secs(100),
                )
                .await;
            // Let the 1 ms bench expire so each failure advances the
            // consecutive-failure counter.
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
    }

    async fn assert_backoff_counter_was_reset(cache: &CooldownCache, provider: &str) {
        cache
            .record_failure(
                provider,
                429,
                "probe",
                Duration::from_secs(10),
                None,
                Duration::from_secs(100),
            )
            .await;
        let remaining = remaining_for(cache, provider).await;
        assert!(
            remaining > Duration::from_secs(9) && remaining <= Duration::from_secs(10),
            "counter should restart at the 10s baseline, got {remaining:?}"
        );
    }

    #[tokio::test]
    async fn recovery_hint_sets_cooldown_and_next_request_skips_primary() {
        let primary = Arc::new(RecoveryProvider {
            name: "primary".into(),
            status: 429,
            body: "rate limited",
            recovery: Some(RecoveryHint {
                delay: Duration::from_secs(1800),
                source: RecoverySource::Header,
            }),
            calls: AtomicU32::new(0),
        });
        let backup = healthy_mock("backup");
        let router = build_custom_router(
            vec![primary.clone() as SharedProvider, backup as SharedProvider],
            60,
            120,
            1,
        );
        let model = router.find_model("m").unwrap();

        let (out, _attempts, _served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        let active = router.cooldown().active().await;
        let (_, status, remaining) = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("hinted failure must cool primary down");
        assert_eq!(*status, 429);
        // The explicit hint (1800s) is not truncated by the 120s backoff cap.
        assert!(
            *remaining > Duration::from_secs(1790)
                && *remaining <= Duration::from_secs(1800),
            "expected ~1800s from the hint, got {remaining:?}"
        );
        assert_eq!(primary.calls.load(Ordering::SeqCst), 1);

        let (_out, attempts, _served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(
            attempts.iter().any(|step| matches!(
                step,
                RouteStep::LocalSkip {
                    provider,
                    reason: LocalSkipReason::Cooldown,
                } if provider == "primary"
            )),
            "primary must be skipped while its hinted cooldown is active: {attempts:?}"
        );
        assert_eq!(
            primary.calls.load(Ordering::SeqCst),
            1,
            "the cooling primary must not be called again"
        );
    }

    #[tokio::test]
    async fn unhinted_429_backoff_doubles_with_the_previous_failure_count() {
        let fresh_primary = Arc::new(RecoveryProvider {
            name: "primary".into(),
            status: 429,
            body: "rate limited",
            recovery: None,
            calls: AtomicU32::new(0),
        });
        let fresh_router = build_custom_router(
            vec![
                fresh_primary as SharedProvider,
                healthy_mock("backup") as SharedProvider,
            ],
            10,
            100,
            1,
        );
        let _ = fresh_router
            .complete(fresh_router.find_model("m").unwrap(), &dummy_request())
            .await
            .unwrap();
        let first = remaining_for(fresh_router.cooldown(), "primary").await;
        assert!(
            first > Duration::from_secs(9) && first <= Duration::from_secs(10),
            "first unhinted 429 should use the 10s baseline, got {first:?}"
        );

        let primary = Arc::new(RecoveryProvider {
            name: "primary".into(),
            status: 429,
            body: "rate limited",
            recovery: None,
            calls: AtomicU32::new(0),
        });
        let router = build_custom_router(
            vec![primary as SharedProvider, healthy_mock("backup") as SharedProvider],
            10,
            100,
            1,
        );
        let seed_hint = RecoveryHint {
            delay: Duration::from_millis(1),
            source: RecoverySource::Header,
        };
        router
            .cooldown()
            .record_failure(
                "primary",
                429,
                "seed",
                Duration::from_secs(10),
                Some(seed_hint),
                Duration::from_secs(100),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(5)).await;
        let _ = router
            .complete(router.find_model("m").unwrap(), &dummy_request())
            .await
            .unwrap();
        let second = remaining_for(router.cooldown(), "primary").await;
        assert!(
            second > Duration::from_secs(19) && second <= Duration::from_secs(20),
            "the second consecutive failure should double to 20s, got {second:?}"
        );
    }

    #[tokio::test]
    async fn model_unsupported_400_stays_fixed_60_seconds_and_ignores_hint() {
        let primary = Arc::new(RecoveryProvider {
            name: "primary".into(),
            status: 400,
            body: r#"{"error":{"code":"model_not_supported","message":"The requested model is not supported.","param":"model","type":"invalid_request_error"}}"#,
            recovery: Some(RecoveryHint {
                delay: Duration::from_secs(3600),
                source: RecoverySource::Body,
            }),
            calls: AtomicU32::new(0),
        });
        let router = build_custom_router(
            vec![primary as SharedProvider, healthy_mock("backup") as SharedProvider],
            30,
            120,
            1,
        );
        seed_expired_failures(router.cooldown(), "primary").await;
        let _ = router
            .complete(router.find_model("m").unwrap(), &dummy_request())
            .await
            .unwrap();
        let remaining = remaining_for(router.cooldown(), "primary").await;
        assert!(
            remaining > Duration::from_secs(58) && remaining <= Duration::from_secs(60),
            "model-unsupported must stay fixed at 60s, got {remaining:?}"
        );
    }

    #[tokio::test]
    async fn model_unsupported_404_stays_fixed_60_seconds_and_ignores_hint() {
        let primary = Arc::new(RecoveryProvider {
            name: "primary".into(),
            status: 404,
            body: r#"{"error":{"message":"model not found"}}"#,
            recovery: Some(RecoveryHint {
                delay: Duration::from_secs(3600),
                source: RecoverySource::Header,
            }),
            calls: AtomicU32::new(0),
        });
        let router = build_custom_router(
            vec![primary as SharedProvider, healthy_mock("backup") as SharedProvider],
            30,
            120,
            1,
        );
        seed_expired_failures(router.cooldown(), "primary").await;
        let _ = router
            .complete(router.find_model("m").unwrap(), &dummy_request())
            .await
            .unwrap();
        let remaining = remaining_for(router.cooldown(), "primary").await;
        assert!(
            remaining > Duration::from_secs(58) && remaining <= Duration::from_secs(60),
            "a model-unsupported 404 must stay fixed at 60s, got {remaining:?}"
        );
    }

    #[test]
    fn explicit_hint_outranks_unhinted_backoff_when_merging() {
        let backoff = PendingCooldown {
            policy: CooldownPolicy::Exponential {
                base_ttl: Duration::from_secs(300),
                recovery: None,
            },
            status: 429,
            reason: "first".into(),
        };
        let hinted = PendingCooldown {
            policy: CooldownPolicy::Exponential {
                base_ttl: Duration::from_secs(5),
                recovery: Some(RecoveryHint {
                    delay: Duration::from_secs(10),
                    source: RecoverySource::Header,
                }),
            },
            status: 429,
            reason: "second".into(),
        };
        let merged = merge_pending_cooldown(Some(backoff), Some(hinted)).unwrap();
        assert!(
            matches!(
                merged.policy,
                CooldownPolicy::Exponential {
                    recovery: Some(RecoveryHint { .. }),
                    ..
                }
            ),
            "explicit hint must win over an unhinted backoff base"
        );
        assert_eq!(merged.policy.effective_delay(), Duration::from_secs(10));
    }

    struct SystemOneRetryProvider {
        name: String,
        failures_remaining: AtomicU32,
        calls: AtomicU32,
    }

    #[async_trait]
    impl Provider for SystemOneRetryProvider {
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
            Err(ProxyError::BadRequest("not used".into()))
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("not used".into()))
        }

        async fn systemone_complete(
            &self,
            _req: &SystemOneInbound<'_>,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<serde_json::Value> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self
                .failures_remaining
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
            {
                // A transient failure: quota-class failures are never
                // retried in place, so only a transient one exercises
                // the "the retry succeeded" path.
                return Err(ProxyError::Upstream {
                    status: 503,
                    body: "busy".into(),
                    recovery: None,
                });
            }
            Ok(serde_json::json!({"model": "jev-1.14.0", "answers": {}}))
        }
    }

    #[tokio::test]
    async fn systemone_in_place_retry_success_does_not_leave_cooldown() {
        let primary = Arc::new(SystemOneRetryProvider {
            name: "primary".into(),
            failures_remaining: AtomicU32::new(1),
            calls: AtomicU32::new(0),
        });
        let backup = Arc::new(SystemOneMockProvider::serving("backup"));
        let router = build_custom_router(
            vec![primary.clone() as SharedProvider, backup.clone() as SharedProvider],
            60,
            14400,
            2,
        );
        let model = router.find_model("m").unwrap();
        let raw = systemone_body();
        let (out, attempts, served_by, _) = router
            .systemone_complete(model, &systemone_req(&raw))
            .await
            .expect("primary succeeds on its second in-place attempt");
        assert_eq!(out["model"], "jev-1.14.0");
        assert_eq!(served_by.as_deref(), Some("primary"));
        assert_eq!(primary.calls.load(Ordering::SeqCst), 2);
        assert_eq!(primary.failures_remaining.load(Ordering::SeqCst), 0);
        assert_eq!(backup.calls.load(Ordering::SeqCst), 0);
        assert_eq!(attempts.len(), 1);
        assert!(!router.cooldown().is_cooling_down("primary").await);
        assert!(router.cooldown().active().await.is_empty());
    }

    struct SystemOneAbortAfterRateLimitProvider {
        name: String,
        calls: AtomicU32,
    }

    #[async_trait]
    impl Provider for SystemOneAbortAfterRateLimitProvider {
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
            Err(ProxyError::BadRequest("not used".into()))
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("not used".into()))
        }

        async fn systemone_complete(
            &self,
            _req: &SystemOneInbound<'_>,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<serde_json::Value> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                return Err(ProxyError::Upstream {
                    status: 429,
                    body: "busy".into(),
                    recovery: Some(RecoveryHint {
                        delay: Duration::from_secs(900),
                        source: RecoverySource::Header,
                    }),
                });
            }
            Err(ProxyError::Upstream {
                status: 422,
                body: r#"{"detail":[{"loc":["body","model"],"msg":"bad"}]}"#.into(),
                recovery: None,
            })
        }
    }

    /// A provider that fails once with a transient error and then with a
    /// deterministic client fault (422).
    struct SystemOneAbortAfterTransientProvider {
        name: String,
        calls: AtomicU32,
    }

    #[async_trait]
    impl Provider for SystemOneAbortAfterTransientProvider {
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
            Err(ProxyError::BadRequest("not used".into()))
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("not used".into()))
        }

        async fn systemone_complete(
            &self,
            _req: &SystemOneInbound<'_>,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<serde_json::Value> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                return Err(ProxyError::Upstream {
                    status: 503,
                    body: "blip".into(),
                    recovery: None,
                });
            }
            Err(ProxyError::Upstream {
                status: 422,
                body: r#"{"detail":[{"loc":["body","model"],"msg":"bad"}]}"#.into(),
                recovery: None,
            })
        }
    }

    #[tokio::test]
    async fn systemone_quota_failure_benches_the_provider_and_falls_through() {
        // A 429 with a recovery hint is a quota-class failure: the
        // provider is benched for the hinted time and the chain advances
        // instead of retrying it in place.
        let primary = Arc::new(SystemOneAbortAfterRateLimitProvider {
            name: "primary".into(),
            calls: AtomicU32::new(0),
        });
        let backup = Arc::new(SystemOneMockProvider::serving("backup"));
        let router = build_custom_router(
            vec![primary.clone() as SharedProvider, backup.clone() as SharedProvider],
            60,
            14400,
            2,
        );
        let model = router.find_model("m").unwrap();
        let raw = systemone_body();
        let (out, _attempts, served_by, _) = router
            .systemone_complete(model, &systemone_req(&raw))
            .await
            .expect("the backup serves the request");
        assert_eq!(out["model"], "jev-1.14.0");
        assert_eq!(served_by.as_deref(), Some("backup"));
        assert_eq!(primary.calls.load(Ordering::SeqCst), 1);
        assert_eq!(backup.calls.load(Ordering::SeqCst), 1);
        assert!(
            router.cooldown().is_cooling_down("primary").await,
            "the 429 must bench the provider"
        );
        let remaining = remaining_for(router.cooldown(), "primary").await;
        assert!(
            remaining > Duration::from_secs(898) && remaining <= Duration::from_secs(900),
            "the 900s hint must set the bench, got {remaining:?}"
        );
    }

    #[tokio::test]
    async fn systemone_abort_applies_the_earlier_pending_cooldown() {
        // A transient failure is retried in place; the retry hits a
        // deterministic client fault (422), which aborts the request.
        // The pending cooldown from the first attempt must still be
        // applied when the request gives up.
        let primary = Arc::new(SystemOneAbortAfterTransientProvider {
            name: "primary".into(),
            calls: AtomicU32::new(0),
        });
        let backup = healthy_mock("backup");
        let router = build_custom_router(
            vec![primary.clone() as SharedProvider, backup],
            60,
            14400,
            2,
        );
        let model = router.find_model("m").unwrap();
        let raw = systemone_body();
        let err = router
            .systemone_complete(model, &systemone_req(&raw))
            .await
            .unwrap_err();
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 422);
        });
        assert_eq!(primary.calls.load(Ordering::SeqCst), 2);
        assert!(
            router.cooldown().is_cooling_down("primary").await,
            "the 503 earned before the 422 abort must be applied"
        );
        let remaining = remaining_for(router.cooldown(), "primary").await;
        assert!(
            remaining > Duration::ZERO && remaining <= Duration::from_secs(5),
            "the pending transient bench must survive the abort, got {remaining:?}"
        );
    }

    #[tokio::test]
    async fn every_dispatch_path_resets_backoff_counter_on_success() {
        let direct = build_custom_router(vec![healthy_mock("primary") as SharedProvider], 10, 100, 1);
        seed_expired_failures(direct.cooldown(), "primary").await;
        let _ = direct
            .complete(direct.find_model("m").unwrap(), &dummy_request())
            .await
            .unwrap();
        assert_backoff_counter_was_reset(direct.cooldown(), "primary").await;

        let streaming = build_custom_router(vec![healthy_mock("primary") as SharedProvider], 10, 100, 1);
        seed_expired_failures(streaming.cooldown(), "primary").await;
        let _ = streaming
            .stream(streaming.find_model("m").unwrap(), &dummy_request())
            .await
            .unwrap();
        assert_backoff_counter_was_reset(streaming.cooldown(), "primary").await;

        let responses = build_responses_router(
            Arc::new(ResponsesMockProvider::serving("primary")),
            Arc::new(ResponsesMockProvider::serving("backup")),
        );
        seed_expired_failures(responses.cooldown(), "primary").await;
        let _ = responses
            .responses_complete(
                responses.find_model("m").unwrap(),
                &dummy_responses_request(),
                &serde_json::json!({}),
            )
            .await
            .unwrap();
        assert_backoff_counter_was_reset(responses.cooldown(), "primary").await;

        let chat = build_chat_router(
            Arc::new(ChatMockProvider::serving("primary")),
            Arc::new(ChatMockProvider::serving("backup")),
        );
        seed_expired_failures(chat.cooldown(), "primary").await;
        let raw_chat = chat_raw();
        let chat_req = ChatInbound::from_raw(&raw_chat, None).unwrap();
        let _ = chat
            .chat_complete(chat.find_model("m").unwrap(), &chat_req)
            .await
            .unwrap();
        assert_backoff_counter_was_reset(chat.cooldown(), "primary").await;

        let systemone = build_systemone_router(
            Arc::new(SystemOneMockProvider::serving("primary")),
            Arc::new(SystemOneMockProvider::serving("backup")),
        );
        seed_expired_failures(systemone.cooldown(), "primary").await;
        let raw_systemone = systemone_body();
        let _ = systemone
            .systemone_complete(
                systemone.find_model("m").unwrap(),
                &systemone_req(&raw_systemone),
            )
            .await
            .unwrap();
        assert_backoff_counter_was_reset(systemone.cooldown(), "primary").await;
    }

    /// Helper for `complete_retries_per_provider_count`: like MockProvider
    /// but tracks call count in an externally-shared AtomicU32 so the
    /// assertion can read it.
    struct CountingMockProvider {
        name: String,
        fail_status: u16,
        fail_count: u32,
        call_count: Arc<AtomicU32>,
    }

    #[async_trait]
    impl Provider for CountingMockProvider {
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
            let n = self.call_count.fetch_add(1, Ordering::SeqCst);
            if n < self.fail_count {
                return Err(ProxyError::Upstream {
                    status: self.fail_status,
                    body: format!("fail #{n}"),
                    recovery: None,
                });
            }
            Ok(ProviderOutput::Json(serde_json::json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "m",
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            unimplemented!()
        }
    }

    #[tokio::test]
    async fn cooldown_blocks_primary() {
        let router = build_test_router();
        let model = router.find_model("m").unwrap();
        let req = dummy_request();

        // First call: primary fails 429, fallback succeeds.
        let (_out, _attempts, _served) = router.complete(model, &req).await.unwrap();

        // Second call: primary should be cooling down, backup used directly.
        let (out, attempts, _served) = router.complete(model, &req).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert!(
            attempts.iter().any(|s| matches!(
                s,
                RouteStep::LocalSkip {
                    reason: LocalSkipReason::Cooldown,
                    ..
                }
            )),
            "primary skip must be recorded as RouteStep::LocalSkip::Cooldown, got {attempts:?}"
        );
        assert!(
            !attempts.iter().any(|s| s.is_upstream_failure()),
            "no upstream call should have fired against cooling-down primary"
        );
    }

    #[tokio::test]
    async fn select_provider_skips_cooldown() {
        let router = build_test_router();
        let model = router.find_model("m").unwrap();
        router
            .cooldown
            .mark_cooldown("primary", Duration::from_secs(60), 429, "")
            .await;
        let (name, _p) = router.select_provider(model).await.unwrap();
        assert_eq!(name, "backup");
    }

    #[tokio::test]
    async fn provider_status_reflects_cooldown_and_models() {
        // The status snapshot must mirror the cooldown cache exactly:
        // a provider with a live cooldown entry is CoolingDown with the
        // triggering status + remaining TTL; everything else is
        // Available. `models` lists every client model whose chain
        // includes the provider.
        let router = build_test_router();
        router
            .cooldown()
            .mark_cooldown("primary", Duration::from_secs(60), 429, "rate limited")
            .await;

        let statuses = router.provider_status().await;
        assert_eq!(statuses.len(), 2, "both configured providers must appear");

        let primary = statuses.iter().find(|s| s.name == "primary").unwrap();
        assert_eq!(primary.status, ProviderHealth::CoolingDown);
        assert_eq!(primary.provider_type, "openai_compat");
        assert_eq!(primary.last_error_status, Some(429));
        let remaining = primary.cooling_down_remaining_secs.unwrap();
        assert!(
            (55..=60).contains(&remaining),
            "429 cooldown should report ~60s remaining, got {remaining}"
        );

        let backup = statuses.iter().find(|s| s.name == "backup").unwrap();
        assert_eq!(backup.status, ProviderHealth::Available);
        assert_eq!(backup.last_error_status, None);
        assert_eq!(backup.cooling_down_remaining_secs, None);

        // Model "m" has chain primary -> backup, so both list it.
        for s in &statuses {
            assert_eq!(s.models, vec!["m".to_string()]);
        }

        // Serialization must emit the documented contract keywords so the
        // statusline hook can branch on a fixed enum.
        let arr = serde_json::to_value(&statuses).unwrap();
        let arr = arr.as_array().unwrap();
        let primary_json = arr.iter().find(|v| v["name"] == "primary").unwrap();
        assert_eq!(primary_json["type"], "openai_compat");
        assert_eq!(primary_json["status"], "cooling_down");
        assert_eq!(primary_json["last_error_status"], 429);
        assert!(primary_json["cooling_down_remaining_secs"].is_u64());
        let backup_json = arr.iter().find(|v| v["name"] == "backup").unwrap();
        assert_eq!(backup_json["status"], "available");
        assert!(backup_json["last_error_status"].is_null());
        assert!(backup_json["cooling_down_remaining_secs"].is_null());
    }

    #[tokio::test]
    async fn provider_status_all_available_when_no_cooldown() {
        let router = build_test_router();
        let statuses = router.provider_status().await;
        assert_eq!(statuses.len(), 2);
        assert!(statuses
            .iter()
            .all(|s| s.status == ProviderHealth::Available));
        assert!(statuses.iter().all(|s| s.last_error_status.is_none()));
    }

    #[tokio::test]
    async fn select_provider_returns_retry_after_matching_soonest_cooldown() {
        // When every candidate provider is on cooldown, the router must
        // fail fast with 503 + Retry-After instead of calling the
        // soonest-expiring provider (which would just trip another
        // cooldown and hand the client a generic 5xx).
        let router = build_test_router();
        let model = router.find_model("m").unwrap();
        router
            .cooldown()
            .mark_cooldown("primary", Duration::from_secs(60), 429, "primary")
            .await;
        router
            .cooldown()
            .mark_cooldown("backup", Duration::from_secs(10), 503, "backup")
            .await;

        let err = router
            .select_provider(model)
            .await
            .err()
            .expect("all providers cooling down must error");

        // retry_after_secs is the soonest-remaining cooldown (backup = 10s);
        // allow 9 in case scheduler crossed a second boundary.
        assert!(
            matches!(
                err,
                ProxyError::AllProvidersCoolingDown {
                    ref model,
                    ref attempts,
                    retry_after_secs: Some(secs),
                } if model == "m" && (9..=10).contains(&secs) && attempts.is_empty()
            ),
            "expected AllProvidersCoolingDown with retry_after ~10, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn select_provider_errors_when_chain_has_no_known_provider() {
        let router = build_test_router();
        let empty = Router::new(
            Arc::new(router.config().clone()),
            HashMap::new(),
            CooldownCache::new(),
        );
        let model = empty.find_model("m").unwrap();

        let error = empty
            .select_provider(model)
            .await
            .err()
            .expect("selection should fail");

        assert!(matches!(
            error,
            ProxyError::AllProvidersCoolingDown { ref model, .. } if model == "m"
        ));
    }

    #[tokio::test]
    async fn stream_falls_back_on_cooldownable_error() {
        let router = build_test_router();
        let model = router.find_model("m").unwrap();

        let (provider, output, attempts, _ticket) =
            router.stream(model, &dummy_request()).await.unwrap();

        assert_eq!(provider.name(), "backup");
        assert!(matches!(output, ProviderOutput::Stream(_)));
        assert_eq!(attempts.len(), 1);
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
        assert!(router.cooldown().is_cooling_down("primary").await);
    }

    /// Streaming twin of the rpm-exhaustion scenario: the gate refuses
    /// pre-first-byte, the chain advances to backup, and the throttle is
    /// a *local skip* — the provider must NOT land in the cooldown cache
    /// (pacing exhaustion is transient local state, not an upstream
    /// fault, so the provider stays available once the window slides).
    #[tokio::test]
    async fn stream_throttle_is_a_local_skip_without_cooldown() {
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(MockProvider {
                name: "primary".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
                    use_proxy: false,
                    provider_routing: None,
                    reasoning_echo: false,

                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: Some(RateLimitConfig {
                        rpm: Some(1),
                        tpm: Some(100_000),
                        max_concurrency: None,
                        max_wait_ms: Some(0),
                    }),
                },
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();
        let req = dummy_request();

        // First request: admitted, served by the primary.
        let (provider, output, attempts, _ticket) =
            router.stream(model, &req).await.unwrap();
        assert_eq!(provider.name(), "primary");
        assert!(
            attempts.is_empty(),
            "healthy dispatch records no attempts, got {attempts:?}"
        );
        assert!(matches!(output, ProviderOutput::Stream(_)));

        // Second request: the gate refuses instantly (max_wait 0 — the
        // first request's entry is still inside the 60 s window) and the
        // chain advances to backup. LocalSkip, never a cooldown.
        let (provider, output, attempts, _ticket) =
            router.stream(model, &req).await.unwrap();
        assert_eq!(provider.name(), "backup");
        assert!(matches!(output, ProviderOutput::Stream(_)));
        assert_eq!(attempts.len(), 1, "the throttled primary is the only step");
        expect_variant!(&attempts[0], RouteStep::LocalSkip { provider, reason } => {
            assert_eq!(provider, "primary");
            assert_eq!(*reason, LocalSkipReason::Throttled);
        });
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    /// Streaming twin of `falls_back_on_429`: a 402 returned by primary's
    /// `stream()` before any bytes flow must (a) be recorded as a
    /// cooldownable attempt and (b) advance the router to backup. This
    /// verifies that `Router::stream()` uses the same classification as
    /// `Router::complete()`.
    #[tokio::test]
    async fn stream_falls_back_on_402_quota() {
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(MockProvider {
                name: "primary".into(),
                fail_status: 402,
                fail_count: u32::MAX,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let (provider, output, attempts, _ticket) =
            router.stream(model, &dummy_request()).await.unwrap();

        assert_eq!(provider.name(), "backup");
        assert!(matches!(output, ProviderOutput::Stream(_)));
        assert_eq!(attempts.len(), 1);
        match &attempts[0] {
            RouteStep::Failed {
                provider,
                status,
                body,
            } => {
                assert_eq!(provider, "primary");
                assert_eq!(*status, 402);
                assert_eq!(body, "rate limited");
            }
            other => panic!("expected RouteStep::Failed, got {other:?}"),
        }

        // Quota cooldown must use the configured cooldown_seconds, not
        // the 5s transient fallback — mirrors the wire-level TTL test
        // at tests/integration_router.rs:1111-1209.
        let active = router.cooldown().active().await;
        let primary_entry = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("primary must be on cooldown after 402");
        assert_eq!(primary_entry.1, 402);
        let ttl = primary_entry.2;
        assert!(
            ttl <= Duration::from_secs(60) && ttl > Duration::from_secs(55),
            "402 cooldown must use configured ~60s, got {ttl:?}"
        );
    }

    /// 403 must surface immediately and NOT enter cooldown — without
    /// this, a non-quota authorization failure could silently mask a
    /// policy misconfiguration by chaining the request to a provider
    /// with different access controls. Do not cooldown 403 globally.
    #[tokio::test]
    async fn stream_surfaces_403_without_cooldown() {
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(MockProvider {
                name: "primary".into(),
                fail_status: 403,
                fail_count: u32::MAX,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        // No backup — a single-provider chain must surface 403 directly.
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".into(),
                api_key: secret_string("k"),
                api_base: "http://x".into(),
                model_rewrite: Default::default(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            }],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec![],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 1,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let error = router
            .stream(model, &dummy_request())
            .await
            .err()
            .expect("403 must surface immediately");
        assert!(matches!(error, ProxyError::Upstream { status: 403, .. }));

        // 403 must not be recorded in the cooldown cache.
        assert!(!router.cooldown().is_cooling_down("primary").await);
        assert!(router.cooldown().active().await.is_empty());
    }

    #[tokio::test]
    async fn complete_and_stream_return_non_cooldownable_error_immediately() {
        let base = build_test_router();
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(NonCooldownProvider {
                name: "primary".into(),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        let router = Router::new(
            Arc::new(base.config().clone()),
            providers,
            CooldownCache::new(),
        );
        let model = router.find_model("m").unwrap();

        // Touch the NonCooldownProvider's name() method so the trait
        // impl is covered by this test, not just compiled.
        assert_eq!(router.providers.get("primary").unwrap().name(), "primary");

        let complete = router
            .complete(model, &dummy_request())
            .await
            .err()
            .expect("complete should fail");
        let stream = router
            .stream(model, &dummy_request())
            .await
            .err()
            .expect("stream should fail");

        assert!(
            matches!(complete, ProxyError::BadRequest(ref message) if message == "invalid request")
        );
        assert!(
            matches!(stream, ProxyError::BadRequest(ref message) if message == "invalid stream request")
        );
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn complete_and_stream_error_when_every_candidate_is_skipped() {
        let router = build_test_router();
        let model = router.find_model("m").unwrap();
        router
            .cooldown()
            .mark_cooldown("primary", Duration::from_secs(60), 429, "")
            .await;
        router
            .cooldown()
            .mark_cooldown("backup", Duration::from_secs(60), 429, "")
            .await;

        let complete = router
            .complete(model, &dummy_request())
            .await
            .err()
            .expect("request should fail");
        let stream = router
            .stream(model, &dummy_request())
            .await
            .err()
            .expect("request should fail");

        // No upstream call ever fired — both providers were on cooldown
        // from the start — so this is the legacy "all cooling down" path,
        // not AllProvidersFailed. The router distinguishes the two cases:
        // "no attempt happened" stays as AllProvidersCoolingDown,
        // "at least one attempt failed" becomes AllProvidersFailed.
        assert!(matches!(
            complete,
            ProxyError::AllProvidersCoolingDown { .. }
        ));
        assert!(matches!(stream, ProxyError::AllProvidersCoolingDown { .. }));
    }

    #[tokio::test]
    async fn max_retries_total_zero_stops_before_fallback() {
        let router = build_test_router();
        let mut model = router.find_model("m").unwrap().clone();
        model.max_retries_total = 0;

        let error = router
            .complete(&model, &dummy_request())
            .await
            .err()
            .expect("request should fail");

        assert!(matches!(error, ProxyError::AllProvidersFailed { .. }));
        assert!(router.cooldown().is_cooling_down("primary").await);
        assert!(!router.cooldown().is_cooling_down("backup").await);
    }

    #[tokio::test]
    async fn stream_with_zero_total_failure_budget_still_falls_back() {
        let router = build_test_router();
        let mut model = router.find_model("m").unwrap().clone();
        model.max_retries_total = 0;

        let (provider, output, attempts, _ticket) = router
            .stream(&model, &dummy_request())
            .await
            .expect("the stream route has no total failure budget");

        assert_eq!(provider.name(), "backup");
        assert!(matches!(output, ProviderOutput::Stream(_)));
        assert_eq!(attempts.len(), 1);
        expect_variant!(
            &attempts[0],
            RouteStep::Failed {
                provider, status, ..
            } => {
                assert_eq!(provider, "primary");
                assert_eq!(*status, 429);
            }
        );
        assert!(router.cooldown().is_cooling_down("primary").await);
        assert!(!router.cooldown().is_cooling_down("backup").await);
    }

    #[tokio::test]
    async fn complete_skips_unknown_provider_in_chain() {
        // When a model chain references a provider that doesn't exist, the
        // router should skip it and try the next one instead of erroring.
        let base = build_test_router();
        let mut model = base.find_model("m").unwrap().clone();
        model.fallback_chain = vec!["missing".into(), "backup".into()];

        let (out, attempts, _served) = router_clone_with(&base)
            .complete(&model, &dummy_request())
            .await
            .unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        // Only the 429 attempt against primary is recorded; the missing
        // provider is silently skipped without recording an attempt.
        assert_eq!(attempts.len(), 1);
        expect_variant!(
            &attempts[0],
            RouteStep::Failed {
                provider, status, ..
            } => {
                assert_eq!(provider, "primary");
                assert_eq!(*status, 429);
            }
        );
    }

    #[tokio::test]
    async fn stream_skips_unknown_provider_in_chain() {
        let base = build_test_router();
        let mut model = base.find_model("m").unwrap().clone();
        model.fallback_chain = vec!["missing".into(), "backup".into()];

        let (provider, output, attempts, _ticket) = router_clone_with(&base)
            .stream(&model, &dummy_request())
            .await
            .unwrap();
        assert_eq!(provider.name(), "backup");
        assert!(matches!(output, ProviderOutput::Stream(_)));
        assert_eq!(attempts.len(), 1);
        expect_variant!(
            &attempts[0],
            RouteStep::Failed {
                provider, status, ..
            } => {
                assert_eq!(provider, "primary");
                assert_eq!(*status, 429);
            }
        );
    }

    #[tokio::test]
    async fn complete_skips_provider_already_tried() {
        // A duplicated entry in the chain (e.g. fallback_chain contains the
        // primary again) should be skipped on the second pass — the router
        // already recorded a failed attempt and moved on.
        //
        // For the duplicate to actually be reached, the primary AND the
        // other fallbacks must fail. Configure every provider as a
        // fail-forever stub and verify the router records at most one
        // attempt per provider name.
        let mut providers = HashMap::new();
        for name in ["primary", "backup"] {
            providers.insert(
                name.to_string(),
                Arc::new(MockProvider {
                    name: name.into(),
                    fail_status: 429,
                    fail_count: u32::MAX,
                    call_count: AtomicU32::new(0),
                }) as SharedProvider,
            );
        }
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into(), "primary".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 5,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let error = router
            .complete(model, &dummy_request())
            .await
            .err()
            .expect("request should fail");
        assert!(matches!(error, ProxyError::AllProvidersFailed { .. }));
        // Each provider was attempted exactly once even though the chain
        // listed primary twice.
        assert_eq!(
            router
                .cooldown()
                .active()
                .await
                .iter()
                .filter(|(n, _, _)| n == "primary" || n == "backup")
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn auto_mode_classify_skips_provider_already_tried() {
        // The chain lists "p" twice: the classifier walk must not
        // dispatch it a second time (same dedupe as the client walks),
        // even though the total budget still has room.
        let p = Arc::new(MockProvider {
            name: "p".into(),
            fail_status: 400,
            fail_count: u32::MAX,
            call_count: AtomicU32::new(0),
        });
        let mut providers = HashMap::new();
        providers.insert("p".to_string(), p.clone() as SharedProvider);
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![ProviderConfig::OpenaiCompat {
                auto_mode_model: Some("judge".into()),
                name: "p".into(),
                api_key: secret_string("k"),
                api_base: "http://x".into(),
                model_rewrite: Default::default(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            }],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "p".into(),
                fallback_chain: vec!["p".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 5,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let result = router
            .auto_mode_classify(
                model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(p.call_count.load(Ordering::SeqCst), 1);
    }

    /// Always fails with the OpenRouter provider-error variant: the
    /// router records a Failed step and advances (no cooldown).
    struct OpenRouterProviderErrorProvider {
        name: String,
        call_count: Arc<AtomicU32>,
    }

    #[async_trait]
    impl Provider for OpenRouterProviderErrorProvider {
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
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::OpenRouterProviderError {
                status: 400,
                body: "Provider returned error".into(),
            })
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::OpenRouterProviderError {
                status: 400,
                body: "Provider returned error".into(),
            })
        }
    }

    #[tokio::test]
    async fn auto_mode_classify_total_budget_counts_advance_failures() {
        // max_total = max_retries_total (1) * chain len (3) = 3. The
        // OpenRouter provider-error from "adv" records a Failed step
        // and advances; the total budget derives from the attempt log,
        // so 1 (advance) + 2 (recorded 500s from "rec") exhausts it
        // before "third" is dispatched. A plain 400 Abort records no
        // step and is not what this exercises.
        let adv = Arc::new(OpenRouterProviderErrorProvider {
            name: "adv".into(),
            call_count: Arc::new(AtomicU32::new(0)),
        });
        let rec = Arc::new(MockProvider {
            name: "rec".into(),
            fail_status: 500,
            fail_count: u32::MAX,
            call_count: AtomicU32::new(0),
        });
        let third = Arc::new(MockProvider {
            name: "third".into(),
            fail_status: 500,
            fail_count: 0,
            call_count: AtomicU32::new(0),
        });
        let mut providers = HashMap::new();
        providers.insert("adv".to_string(), adv.clone() as SharedProvider);
        providers.insert("rec".to_string(), rec.clone() as SharedProvider);
        providers.insert("third".to_string(), third.clone() as SharedProvider);
        let judge = |name: &str| ProviderConfig::OpenaiCompat {
            auto_mode_model: Some("judge".into()),
            name: name.into(),
            api_key: secret_string("k"),
            api_base: "http://x".into(),
            model_rewrite: Default::default(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,

            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        };
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![judge("adv"), judge("rec"), judge("third")],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "adv".into(),
                fallback_chain: vec!["rec".into(), "third".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 2,
                max_retries_total: 1,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let result = router
            .auto_mode_classify(
                model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(adv.call_count.load(Ordering::SeqCst), 1);
        assert_eq!(rec.call_count.load(Ordering::SeqCst), 2);
        assert_eq!(third.call_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn stream_skips_provider_already_tried() {
        let mut providers = HashMap::new();
        for name in ["primary", "backup"] {
            providers.insert(
                name.to_string(),
                Arc::new(MockProvider {
                    name: name.into(),
                    fail_status: 429,
                    fail_count: u32::MAX,
                    call_count: AtomicU32::new(0),
                }) as SharedProvider,
            );
        }
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into(), "primary".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 5,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let error = router
            .stream(model, &dummy_request())
            .await
            .err()
            .expect("request should fail");
        assert!(matches!(error, ProxyError::AllProvidersFailed { .. }));
    }

    #[tokio::test]
    async fn select_provider_retry_after_is_primary_when_primary_remaining_is_shorter() {
        // When all providers are cooling down, the router must return
        // AllProvidersCoolingDown with retry_after_secs equal to the
        // soonest-remaining cooldown — here primary expires first, so
        // the value comes from primary's 5s window.
        let router = build_test_router();
        let model = router.find_model("m").unwrap();
        router
            .cooldown()
            .mark_cooldown("primary", Duration::from_secs(5), 429, "")
            .await;
        router
            .cooldown()
            .mark_cooldown("backup", Duration::from_secs(120), 503, "")
            .await;

        let err = router
            .select_provider(model)
            .await
            .err()
            .expect("all providers cooling down must error");

        assert!(
            matches!(
                err,
                ProxyError::AllProvidersCoolingDown {
                    retry_after_secs: Some(secs),
                    ..
                } if (1..=5).contains(&secs)
            ),
            "expected retry_after_secs from primary's 5s window, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn complete_returns_all_providers_failed_with_last_error_when_chain_exhausted() {
        // When every candidate actually fires and returns an upstream
        // error, the router must surface the last one as
        // AllProvidersFailed (not AllProvidersCoolingDown) so operators
        // can see the real cause.
        let mut providers = HashMap::new();
        for name in ["primary", "backup"] {
            providers.insert(
                name.to_string(),
                Arc::new(MockProvider {
                    name: name.into(),
                    fail_status: 503,
                    fail_count: u32::MAX,
                    call_count: AtomicU32::new(0),
                }) as SharedProvider,
            );
        }
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let err = router
            .complete(model, &dummy_request())
            .await
            .err()
            .expect("request should fail");
        match err {
            ProxyError::AllProvidersFailed {
                model,
                attempts,
                last,
            } => {
                assert_eq!(model, "m");
                assert_eq!(attempts.len(), 2);
                match (&attempts[0], &attempts[1]) {
                    (
                        RouteStep::Failed {
                            provider: p0,
                            status: s0,
                            ..
                        },
                        RouteStep::Failed {
                            provider: p1,
                            status: s1,
                            ..
                        },
                    ) => {
                        assert_eq!(p0, "primary");
                        assert_eq!(*s0, 503);
                        assert_eq!(p1, "backup");
                        assert_eq!(*s1, 503);
                    }
                    _ => panic!("expected two RouteStep::Failed entries"),
                }
                // `last` must be the last upstream error (backup's),
                // not the legacy generic "all cooling down" message.
                match last.as_ref() {
                    ProxyError::Upstream { status, body, .. } => {
                        assert_eq!(*status, 503);
                        assert_eq!(body, "rate limited");
                    }
                    other => panic!("expected wrapped Upstream, got {other:?}"),
                }
            }
            other => panic!("expected AllProvidersFailed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn non_429_upstream_uses_short_cooldown_ttl() {
        // A 503 (or any non-429 cooldownable status) should mark the provider
        // for the default short TTL, not the model's cooldown_seconds.
        let router = build_test_router();
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(MockProvider {
                name: "primary".into(),
                fail_status: 503,
                fail_count: u32::MAX,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        let router = Router::new(
            Arc::new(router.config().clone()),
            providers,
            CooldownCache::new(),
        );
        let model = router.find_model("m").unwrap();
        let (_out, _attempts, _served) = router.complete(model, &dummy_request()).await.unwrap();

        // Backup succeeded; primary should now be on a short cooldown.
        assert!(router.cooldown().is_cooling_down("primary").await);
    }

    /// Build a two-provider router: `primary` fails with `err`, `backup`
    /// always succeeds.
    fn router_with_failing_primary(err: TestError) -> Router {
        let base = build_test_router();
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(ErrorProvider {
                name: "primary".into(),
                err,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        Router::new(
            Arc::new(base.config().clone()),
            providers,
            CooldownCache::new(),
        )
    }

    #[tokio::test]
    async fn transport_failure_falls_back_and_cools_provider() {
        // A DNS/connect/TLS/timeout failure has no HTTP status and used
        // to abort the request at the first provider. It must behave
        // like a 5xx: record the attempt (status 0 = no response), cool
        // the provider down briefly, and try the fallback.
        let router = router_with_failing_primary(TestError::Transport);
        let model = router.find_model("m").unwrap();
        let (out, attempts, served) = router
            .complete(model, &dummy_request())
            .await
            .unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(attempts.len(), 1);
        match &attempts[0] {
            RouteStep::Failed {
                provider, status, ..
            } => {
                assert_eq!(provider, "primary");
                assert_eq!(*status, 0);
            }
            other => panic!("expected RouteStep::Failed, got {other:?}"),
        }
        assert!(router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn deterministic_422_aborts_without_cooldown_or_fallback() {
        // A FastAPI-style 422 whose `loc` names "model" is a client
        // fault: every provider would reject it the same way. It must
        // surface immediately -- no cooldown, no failed-over attempt.
        let body = r#"{"detail":[{"loc":["body","model"],"msg":"field required","type":"value_error"}]}"#;
        let router = router_with_failing_primary(TestError::Upstream {
            status: 422,
            body: body.into(),
        });
        let model = router.find_model("m").unwrap();
        let err = match router.complete(model, &dummy_request()).await {
            Err(e) => e,
            Ok(_) => panic!("a 422 must surface"),
        };
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 422);
        });
        assert!(!router.cooldown().is_cooling_down("primary").await);
        assert!(!router.cooldown().is_cooling_down("backup").await);
    }

    #[tokio::test]
    async fn deterministic_422_aborts_on_the_stream_path() {
        let router = router_with_failing_primary(TestError::Upstream {
            status: 415,
            body: "unsupported media type".into(),
        });
        let model = router.find_model("m").unwrap();
        let err = match router.stream(model, &dummy_request()).await {
            Err(e) => e,
            Ok(_) => panic!("a 415 must surface"),
        };
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 415);
        });
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    /// Fails with the given errors in order, then succeeds. Used to
    /// pin the "later failure must not shorten an earlier bench" rule.
    struct FailSequenceProvider {
        name: String,
        errors: std::sync::Mutex<std::collections::VecDeque<ProxyError>>,
        call_count: AtomicU32,
    }

    #[async_trait]
    impl Provider for FailSequenceProvider {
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
            self.call_count.fetch_add(1, Ordering::SeqCst);
            match self.errors.lock().unwrap().pop_front() {
                Some(e) => Err(e),
                None => Ok(ProviderOutput::Json(serde_json::json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": "m",
                    "stop_reason": "end_turn",
                    "stop_sequence": null,
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))),
            }
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("unused in this test".into()))
        }
        async fn systemone_complete(
            &self,
            _req: &SystemOneInbound<'_>,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<serde_json::Value> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            match self.errors.lock().unwrap().pop_front() {
                Some(e) => Err(e),
                None => Ok(serde_json::json!({
                    "model": "jev-1.14.0",
                    "answers": {},
                    "usage": {"input_tokens": 10, "output_tokens": 2}
                })),
            }
        }
    }

    #[tokio::test]
    async fn a_later_long_bench_wins_over_an_earlier_short_failure() {
        // Attempt 1: 503 (short TTL, transient, retried in place).
        // Attempt 2: 429 (long TTL). The deferred merge must keep the
        // longer bench: the provider is still rate-limited, so the 60 s
        // bench wins.
        //
        // The reverse order -- a long bench followed by a short one --
        // is unreachable through the router now: a quota failure ends
        // the provider instead of being retried in place.
        // `cooldown::tests::active_until_is_never_shortened` pins that
        // invariant at the cache level.
        let base = build_test_router();
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(FailSequenceProvider {
                name: "primary".into(),
                errors: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
                    ProxyError::Upstream {
                        status: 503,
                        body: "blip".into(),
                        recovery: None,
                    },
                    ProxyError::Upstream {
                        status: 429,
                        body: "slow down".into(),
                        recovery: None,
                    },
                ])),
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        let mut cfg = base.config().clone();
        cfg.models[0].max_retries_per_provider = 2;
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();
        let (_out, attempts, served) = router.complete(model, &dummy_request()).await.unwrap();
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(attempts.len(), 2);

        let active = router.cooldown().active().await;
        let (_, status, remaining) = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("primary must be cooling down");
        assert_eq!(*status, 429, "the longer 429 bench must win");
        assert!(
            *remaining > Duration::from_secs(30),
            "expected the 60 s bench, got {remaining:?}"
        );
    }

    #[tokio::test]
    async fn thinking_not_supported_surfaces_without_cooldown() {
        // The friendly cross-model thinking error is proxy-authored
        // guidance ("reconfigure the fallback chain"), not an upstream
        // outage. Routing it as a 400 previously matched
        // is_model_unsupported, cooled the provider for 60 s and failed
        // over -- so the client never saw the guidance.
        let router = router_with_failing_primary(TestError::ThinkingNotSupported);
        let model = router.find_model("m").unwrap();
        let err = match router.complete(model, &dummy_request()).await {
            Err(e) => e,
            Ok(_) => panic!("the guidance must reach the caller"),
        };
        expect_variant!(err, ProxyError::ThinkingNotSupported { .. } => {});
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    fn router_clone_with(base: &Router) -> Router {
        Router::new(
            Arc::new(base.config().clone()),
            base.providers.clone(),
            base.cooldown.clone(),
        )
    }

    /// A provider that accepts a fixed allow-list of model names; every
    /// other model is rejected at dispatch time via `can_serve_model`.
    /// Used by the chain-skip tests.
    struct RestrictedMockProvider {
        name: String,
        allowed: Vec<String>,
        call_count: Arc<AtomicU32>,
    }

    #[async_trait]
    impl Provider for RestrictedMockProvider {
        fn name(&self) -> &str {
            &self.name
        }

        fn configured_model_rewrite(&self) -> &HashMap<String, String> {
            no_rewrite()
        }

        // Intentional test override: the allow-list is test-local rather
        // than a configured rewrite table.
        fn can_serve_model(&self, model: &str) -> bool {
            // Empty allow-list means "no restriction" (matches the
            // OpenAiCompatProvider contract for an unconfigured rewrite
            // table). Non-empty list is an explicit allow-list.
            self.allowed.is_empty() || self.allowed.iter().any(|m| m == model)
        }
        async fn complete(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Ok(ProviderOutput::Json(serde_json::json!({
                "id": "msg_ok",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": "m",
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            unimplemented!()
        }
    }

    fn build_restricted_router(
        primary_allowed: Vec<String>,
        backup_allowed: Vec<String>,
    ) -> (Router, Arc<AtomicU32>, Arc<AtomicU32>) {
        let primary_count = Arc::new(AtomicU32::new(0));
        let backup_count = Arc::new(AtomicU32::new(0));
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(RestrictedMockProvider {
                name: "primary".into(),
                allowed: primary_allowed,
                call_count: primary_count.clone(),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(RestrictedMockProvider {
                name: "backup".into(),
                allowed: backup_allowed,
                call_count: backup_count.clone(),
            }) as SharedProvider,
        );
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        (
            Router::new(Arc::new(cfg), providers, CooldownCache::new()),
            primary_count,
            backup_count,
        )
    }

    #[tokio::test]
    async fn complete_skips_provider_that_cannot_serve_model_and_uses_next() {
        // Primary has a model_rewrite that excludes `m-allowed-1`.
        // Backup accepts it. The router must skip primary without
        // calling it and succeed on backup.
        let (router, primary_count, backup_count) =
            build_restricted_router(vec!["other-model".into()], vec![]);
        let model = router.find_model("m").unwrap();
        let req = dummy_request();

        // Touch the RestrictedMockProvider's name() method on each side
        // so the trait impl is covered by this test (and the helper
        // doesn't remain a compiled-but-never-called shell).
        assert_eq!(router.providers.get("primary").unwrap().name(), "primary");
        assert_eq!(router.providers.get("backup").unwrap().name(), "backup");

        let (out, attempts, _served) = router.complete(model, &req).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(
            primary_count.load(Ordering::SeqCst),
            0,
            "primary must be skipped, not called"
        );
        assert_eq!(backup_count.load(Ordering::SeqCst), 1);
        // Skipped provider recorded as RouteStep::LocalSkip with ModelUnmapped
        // (no upstream call fired against it).
        assert!(
            attempts.iter().any(|s| matches!(
                s,
                RouteStep::LocalSkip {
                    reason: LocalSkipReason::ModelUnmapped,
                    ..
                }
            )),
            "primary skip must be recorded as LocalSkip::ModelUnmapped, got {attempts:?}"
        );
        assert!(
            !attempts.iter().any(|s| s.is_upstream_failure()),
            "no upstream call should have fired against the unmapped primary"
        );
    }

    #[tokio::test]
    async fn complete_returns_bad_request_when_no_provider_can_serve_model() {
        // Both providers have a rewrite that excludes `m-bad`. The router
        // must surface a 400-level BadRequest so the operator sees that
        // the configuration gap (not a transient upstream failure) is the
        // cause.
        let (router, primary_count, backup_count) =
            build_restricted_router(vec!["unrelated-a".into()], vec!["unrelated-b".into()]);
        let model = router.find_model("m").unwrap();
        let req = dummy_request();

        let err = router
            .complete(model, &req)
            .await
            .err()
            .expect("request should fail");
        match err {
            ProxyError::RouterBadRequest { message, .. } => {
                assert!(
                    message.contains("m") && message.contains("can serve"),
                    "message should mention the model + cause: {message}"
                );
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }
        // Neither provider should have been called.
        assert_eq!(primary_count.load(Ordering::SeqCst), 0);
        assert_eq!(backup_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn complete_skips_mismatched_provider_but_still_falls_back_on_cooldownable_error() {
        // Primary excludes `m`, backup accepts it. Primary is still
        // skipped at dispatch (so it doesn't get a 400 from upstream),
        // and backup succeeds. The dispatch-skip is a distinct path
        // from cooldown-based skip — both should coexist.
        let (router, primary_count, backup_count) =
            build_restricted_router(vec!["other".into()], vec![]);
        let model = router.find_model("m").unwrap();

        let (out, _attempts, _served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(primary_count.load(Ordering::SeqCst), 0);
        assert_eq!(backup_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stream_skips_provider_that_cannot_serve_model_and_uses_next() {
        // Same scenario as `complete_skips_provider_...`, but on the
        // streaming path. The first byte must come from backup.
        struct StreamingMockProvider {
            name: String,
            allowed: Vec<String>,
            call_count: Arc<AtomicU32>,
        }
        #[async_trait]
        impl Provider for StreamingMockProvider {
            fn name(&self) -> &str {
                &self.name
            }

            fn configured_model_rewrite(&self) -> &HashMap<String, String> {
                no_rewrite()
            }

            // Intentional test override: the allow-list is test-local rather
            // than a configured rewrite table.
            fn can_serve_model(&self, model: &str) -> bool {
                self.allowed.is_empty() || self.allowed.iter().any(|m| m == model)
            }
            async fn complete(
                &self,
                _req: &MessagesRequest,
                _model_rewrite: &HashMap<String, String>,
            ) -> Result<ProviderOutput> {
                unimplemented!()
            }
            async fn stream(
                &self,
                _req: &MessagesRequest,
                _model_rewrite: &HashMap<String, String>,
            ) -> Result<ProviderOutput> {
                self.call_count.fetch_add(1, Ordering::SeqCst);
                let s: Box<dyn futures_util::Stream<Item = Result<Bytes>> + Send + Unpin> =
                    Box::new(stream::empty());
                Ok(ProviderOutput::Stream(s))
            }
        }
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(StreamingMockProvider {
                name: "primary".into(),
                allowed: vec!["other-model".into()],
                call_count: Arc::new(AtomicU32::new(0)),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(StreamingMockProvider {
                name: "backup".into(),
                allowed: vec![],
                call_count: Arc::new(AtomicU32::new(0)),
            }) as SharedProvider,
        );
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let (provider, _output, attempts, _ticket) =
            router.stream(model, &dummy_request()).await.unwrap();
        assert_eq!(provider.name(), "backup");
        // The streaming twin of `complete_skips_provider_...`:
        // primary is unmappable, so it's recorded as a
        // RouteStep::LocalSkip with LocalSkipReason::ModelUnmapped and never called.
        assert!(
            attempts.iter().any(|s| matches!(
                s,
                RouteStep::LocalSkip {
                    reason: LocalSkipReason::ModelUnmapped,
                    ..
                }
            )),
            "primary skip must be recorded as LocalSkip::ModelUnmapped, got {attempts:?}"
        );
        assert!(
            !attempts.iter().any(|s| s.is_upstream_failure()),
            "no upstream call should have fired against the unmapped primary"
        );
    }

    #[tokio::test]
    async fn stream_returns_bad_request_when_no_provider_can_serve_model() {
        let (router, _pc, _bc) =
            build_restricted_router(vec!["other".into()], vec!["another".into()]);
        let model = router.find_model("m").unwrap();

        let err = router
            .stream(model, &dummy_request())
            .await
            .err()
            .expect("stream should fail");
        assert!(
            matches!(
                err,
                ProxyError::RouterBadRequest { ref message, .. } if message.contains("can serve")
            ),
            "expected RouterBadRequest, got {err:?}"
        );
    }

    #[test]
    fn is_model_unsupported_recognises_common_shapes() {
        // (status, body, expected). The signal is the *pairing* of the
        // model with a failure phrase, not a bare substring: the old
        // matcher accepted any 4xx body containing `"model"` or
        // `not_supported`, which cooled the whole provider down for a
        // client-side request-shape fault (and for the proxy's own
        // thinking_not_supported envelope).
        let cases = [
            (
                400,
                r#"{"error":{"code":"model_not_supported","message":"The requested model is not supported.","param":"model","type":"invalid_request_error"}}"#,
                true,
            ),
            (
                400,
                r#"{"error":{"message":"Model Not Exist","type":"invalid_request_error","code":"model_not_found"}}"#,
                true,
            ),
            (404, r#"{"error":{"message":"model not found"}}"#, true),
            (
                400,
                r#"{"error":{"message":"The supported API model names are deepseek-v4-pro or deepseek-v4-flash, but you passed claude-sonnet-4.5.","param":null,"code":"invalid_request_error"}}"#,
                true,
            ),
            // Plain 400 with no model signal must NOT be treated as
            // model-unsupported — that would mask real request errors.
            (400, r#"{"error":{"message":"missing field `messages`"}}"#, false),
            (400, r#"rate limited"#, false),
            // Bare "model" without a failure cue is also not enough.
            (400, r#"{"error":"invalid value for field `model`"}"#, false),
            // FastAPI-style body validation: echoes the request fields,
            // including "model" in `loc`, but names no model failure.
            (
                422,
                r#"{"detail":[{"loc":["body","model"],"msg":"field required","type":"value_error"}]}"#,
                false,
            ),
            // The proxy's own thinking envelope carries
            // `thinking_not_supported` and the word "model"; it is
            // proxy-authored guidance and must surface, not cool down.
            (
                400,
                r#"{"type":"error","error":{"type":"thinking_not_supported","message":"Provider 'x' does not support thinking/reasoning mode for model 'm'"}}"#,
                false,
            ),
            // Copilot endpoint rejection (responses-only model sent to
            // the chat endpoint): must be treated as model-unsupported so
            // the router falls back instead of leaking a 400.
            (
                400,
                r#"{"error":{"message":"model \"grok-4.5\" is not accessible via the /chat/completions endpoint"}}"#,
                true,
            ),
            // Generic routing error must NOT match: the pattern is gated
            // on "the /" so this stays a surfaced failure.
            (
                400,
                r#"{"error":{"message":"file is not accessible via fallback proxy"}}"#,
                false,
            ),
            // The model name sits between "model" and the failure phrase
            // (OpenAI's own shape; some compat backends omit the
            // `model_not_*` code).
            (
                400,
                r#"{"error":{"code":"invalid_request_error","message":"The model `gpt-5.1` does not exist or you do not have access to it."}}"#,
                true,
            ),
            (
                400,
                r#"{"error":{"message":"The model 'x' is not a valid model ID"}}"#,
                true,
            ),
            // Only 400/404 assert "no such model"; 429 takes the
            // cooldownable branch instead.
            (429, r#"{"error":"model_not_supported"}"#, false),
        ];
        for (status, body, expected) in cases {
            let err = ProxyError::Upstream {
                status,
                body: body.into(),
                recovery: None,
            };
            assert_eq!(
                is_model_unsupported(&err),
                expected,
                "status={status} body={body} expected={expected}"
            );
        }
    }

    #[test]
    fn quota_402_body_is_not_model_unsupported() {
        // Copilot's monthly-quota exhaustion uses HTTP 402 with a body
        // that does not mention any model-support keyword. The router
        // must treat it as cooldownable quota failure, not as a
        // model-catalog mismatch. This guards the precedence: the
        // cooldownable branch fires first at runtime, and
        // `is_model_unsupported` must agree.
        let quota = ProxyError::Upstream {
            status: 402,
            body: "You have exceeded your monthly quota".into(),
            recovery: None,
        };
        assert!(!is_model_unsupported(&quota));
        // The 402 must be classified as cooldownable at the error
        // boundary so the router advances to the next provider.
        assert!(quota.is_cooldownable());
    }

    #[test]
    fn is_model_unsupported_only_for_4xx_status() {
        // A 5xx error mentioning model must still be the regular
        // cooldownable branch, not the model-unsupported one.
        let err = ProxyError::Upstream {
            status: 503,
            body: r#"{"error":"model_not_supported"}"#.into(),
            recovery: None,
        };
        assert!(!is_model_unsupported(&err));
        // 401/429 — handled by the cooldownable branch.
        let err = ProxyError::Upstream {
            status: 401,
            body: r#"unauthorized, please check your token"#.into(),
            recovery: None,
        };
        assert!(!is_model_unsupported(&err));
    }

    /// A mock provider that always returns an upstream 400 whose body
    /// looks like a model-unsupported envelope (e.g. Copilot rejecting
    /// `claude-sonnet-4.5`). The router must treat this as a
    /// "skip this provider, try the next one" signal.
    struct ModelUnsupportedProvider {
        name: String,
        body: String,
        call_count: AtomicU32,
    }

    #[async_trait]
    impl Provider for ModelUnsupportedProvider {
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
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::Upstream {
                status: 400,
                body: self.body.clone(),
                recovery: None,
            })
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Err(ProxyError::Upstream {
                status: 400,
                body: self.body.clone(),
                recovery: None,
            })
        }
    }

    #[tokio::test]
    async fn complete_skips_provider_returning_runtime_model_unsupported() {
        // Primary returns 400 + model_not_supported body. The router must
        // skip it and try backup. Backup succeeds.
        let primary = Arc::new(ModelUnsupportedProvider {
            name: "primary".into(),
            body: r#"{"error":{"code":"model_not_supported","message":"The requested model is not supported.","param":"model","type":"invalid_request_error"}}"#.into(),
            call_count: AtomicU32::new(0),
        });
        let backup = Arc::new(MockProvider {
            name: "backup".into(),
            fail_status: 0,
            fail_count: 0,
            call_count: AtomicU32::new(0),
        });
        let mut providers: HashMap<String, SharedProvider> = HashMap::new();
        providers.insert("primary".to_string(), primary.clone() as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);

        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        // Touch the ModelUnsupportedProvider's name() method so the trait
        // impl is covered by this test (it would otherwise only exist as
        // a compiled-but-never-called method on the mock helper).
        assert_eq!(primary.name(), "primary");

        let (out, attempts, _served) = router.complete(model, &dummy_request()).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        // Primary was tried once (returned the 400), backup took over.
        assert_eq!(primary.call_count.load(Ordering::SeqCst), 1);
        // The skipped primary must be in the attempts list so the
        // operator can see why it was skipped.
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
    }

    #[tokio::test]
    async fn stream_skips_provider_returning_runtime_model_unsupported() {
        // Streaming twin of the complete() model-unsupported skip: the
        // primary answers the stream() call with 400 + model_not_supported;
        // the router must record the attempt, cool the primary down, and
        // fall back to the backup's stream. Covers router.rs stream()
        // is_model_unsupported branch (the 400 skip on the streaming path)
        // AND ModelUnsupportedProvider::stream.
        let primary = Arc::new(ModelUnsupportedProvider {
            name: "primary".into(),
            body: r#"{"error":{"code":"model_not_supported","message":"The requested model is not supported.","param":"model","type":"invalid_request_error"}}"#.into(),
            call_count: AtomicU32::new(0),
        });
        let backup = Arc::new(MockProvider {
            name: "backup".into(),
            fail_status: 0,
            fail_count: 0, // stream succeeds with an empty stream
            call_count: AtomicU32::new(0),
        });
        let mut providers: HashMap<String, SharedProvider> = HashMap::new();
        providers.insert("primary".to_string(), primary.clone() as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);

        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let (provider, _out, attempts, _ticket) =
            router.stream(model, &dummy_request()).await.unwrap();
        // Backup served the stream after primary was skipped.
        assert_eq!(provider.name(), "backup");
        assert_eq!(primary.call_count.load(Ordering::SeqCst), 1);
        // The skipped primary must appear in attempts with its 400 body.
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
        // A model-unsupported skip cools the provider down (60s) so the
        // next request bypasses it entirely.
        assert!(router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn complete_does_not_skip_provider_returning_generic_400() {
        // A 400 that does NOT mention model/not-supported must surface
        // as an error, not be silently swallowed by the model-unsupported
        // skip path. This is the guard against over-eager skipping.
        let primary = Arc::new(ModelUnsupportedProvider {
            name: "primary".into(),
            body: r#"{"error":{"message":"missing field `messages`"}}"#.into(),
            call_count: AtomicU32::new(0),
        });
        let backup = Arc::new(MockProvider {
            name: "backup".into(),
            fail_status: 0,
            fail_count: 0,
            call_count: AtomicU32::new(0),
        });
        let mut providers: HashMap<String, SharedProvider> = HashMap::new();
        providers.insert("primary".to_string(), primary.clone() as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);

        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();

        let err = router
            .complete(model, &dummy_request())
            .await
            .err()
            .expect("generic 400 must surface as Err");
        match err {
            ProxyError::Upstream { status, .. } => assert_eq!(status, 400),
            other => panic!("expected Upstream 400, got {other:?}"),
        }
        assert_eq!(primary.call_count.load(Ordering::SeqCst), 1);
    }

    // ─── attempt classification: FailReason / failure() / render ────────

    fn failed_step(provider: &str, status: u16) -> RouteStep {
        RouteStep::Failed {
            provider: provider.to_string(),
            status,
            body: "boom".to_string(),
        }
    }

    fn skipped_step(provider: &str, reason: LocalSkipReason) -> RouteStep {
        RouteStep::LocalSkip {
            provider: provider.to_string(),
            reason,
        }
    }

    #[test]
    fn fail_reason_display_covers_every_classification() {
        // One assertion per variant keeps the log vocabulary (`fail_reason=`)
        // stable — a renamed label here silently changes operator greps.
        assert_eq!(
            derive_fail_reason(&[failed_step("p", 429)]).unwrap().to_string(),
            "upstream"
        );
        assert_eq!(
            derive_fail_reason(&[skipped_step("p", LocalSkipReason::Cooldown)])
                .unwrap()
                .to_string(),
            "cooldown"
        );
        assert_eq!(
            derive_fail_reason(&[skipped_step("p", LocalSkipReason::ModelUnmapped)])
                .unwrap()
                .to_string(),
            "model_skip"
        );
        assert_eq!(
            derive_fail_reason(&[skipped_step("p", LocalSkipReason::Throttled)])
                .unwrap()
                .to_string(),
            "throttled"
        );
        assert_eq!(
            derive_fail_reason(&[
                skipped_step("p", LocalSkipReason::Cooldown),
                skipped_step("b", LocalSkipReason::Throttled),
            ])
            .unwrap()
            .to_string(),
            "mixed"
        );
    }

    #[test]
    fn derive_fail_reason_shapes() {
        assert_eq!(derive_fail_reason(&[]), None, "empty slice → None");
        // Any upstream failure dominates, whatever the local skips say.
        assert_eq!(
            derive_fail_reason(&[
                skipped_step("p", LocalSkipReason::Throttled),
                failed_step("p", 429),
            ]),
            Some(FailReason::Upstream)
        );
        // A single skip class, no upstream call → that class.
        assert_eq!(
            derive_fail_reason(&[
                skipped_step("a", LocalSkipReason::Cooldown),
                skipped_step("b", LocalSkipReason::Cooldown),
            ]),
            Some(FailReason::Cooldown)
        );
        assert_eq!(
            derive_fail_reason(&[skipped_step("a", LocalSkipReason::ModelUnmapped)]),
            Some(FailReason::ModelSkip)
        );
        assert_eq!(
            derive_fail_reason(&[
                skipped_step("a", LocalSkipReason::Throttled),
                skipped_step("b", LocalSkipReason::Throttled),
            ]),
            Some(FailReason::Throttled)
        );
    }

    #[test]
    fn local_skip_failure_labels_and_render() {
        assert_eq!(
            skipped_step("mm", LocalSkipReason::Throttled).failure().as_ref(),
            "throttled"
        );
        assert_eq!(
            skipped_step("mm", LocalSkipReason::Cooldown).failure().as_ref(),
            "cooldown"
        );
        assert_eq!(
            skipped_step("mm", LocalSkipReason::ModelUnmapped)
                .failure()
                .as_ref(),
            "model_skip"
        );
        assert_eq!(skipped_step("mm", LocalSkipReason::Throttled).render(), "mm:throttled");
        assert_eq!(failed_step("mm", 429).render(), "mm:429");
    }

    #[test]
    fn last_failed_provider_scans_in_reverse() {
        let steps = [
            failed_step("first", 429),
            skipped_step("skipped", LocalSkipReason::Cooldown),
            failed_step("last", 503),
        ];
        assert_eq!(last_failed_provider(&steps), Some("last"));
        assert_eq!(last_failed_provider(&[skipped_step("p", LocalSkipReason::Throttled)]), None);
    }

    #[test]
    fn extract_output_usage_total_of_a_stream_output_is_zero() {
        // A stream output carries no usage JSON: the helper contributes 0
        // to the settle, so the pre-flight estimate stays charged (the
        // conservative direction) instead of refunding unseen tokens.
        let out = ProviderOutput::Stream(Box::new(stream::empty()));
        assert_eq!(Router::extract_output_usage_total(&out), 0);
    }

    #[test]
    fn settle_total_matches_compute_total_tokens() {        // The limiter's settle figure and the /admin/usage row's total
        // must stay the same number: pin the trio (input + output +
        // cache_creation; cache_read deliberately excluded by both) on
        // both implementations so a change to either cannot silently
        // diverge from the other.
        let sample = serde_json::json!({
            "usage": {
                "input_tokens": 3,
                "output_tokens": 7,
                "cache_creation_input_tokens": 2,
                "cache_read_input_tokens": 100,
            }
        });
        let usage = crate::usage::StreamUsage {
            input_tokens: Some(3),
            output_tokens: Some(7),
            cache_creation_input_tokens: Some(2),
            cache_read_input_tokens: Some(100),
            ..Default::default()
        };
        let via_router = Router::extract_output_usage_total(&ProviderOutput::Json(sample));
        let via_usage_record =
            crate::usage::UsageRecord::compute_total_tokens(Some(&usage));
        assert_eq!(via_router, 12);
        assert_eq!(via_router, via_usage_record);
    }

    /// A router whose `primary` carries the given `rate_limit` block.
    fn router_with_rate_limit(rl: Option<RateLimitConfig>) -> Router {
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(MockProvider {
                name: "primary".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );

        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "primary".into(),
                api_key: secret_string("k"),
                api_base: "http://x".into(),
                model_rewrite: Default::default(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: rl,
            }],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: Vec::new(),
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 1,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    // --- OpenAI Responses chain walk -----------------------------------

    /// A provider whose `responses_complete`/`responses_stream` behaviour
    /// is configurable: it either serves the request, skips it for a
    /// protocol reason, or fails like a normal upstream.
    struct ResponsesMockProvider {
        name: String,
        /// `None` → serve. `Some(reason)` → skip with that reason.
        skip: Option<ProtocolSkipReason>,
        /// Serve but fail the upstream call with this status first.
        fail_status: Option<u16>,
        calls: AtomicU32,
    }

    enum ResponsesMockOutcome {
        Serve,
        Skip(ProtocolSkipReason),
    }

    impl ResponsesMockProvider {
        fn serving(name: &str) -> Self {
            Self {
                name: name.to_string(),
                skip: None,
                fail_status: None,
                calls: AtomicU32::new(0),
            }
        }
        fn skipping(name: &str, reason: ProtocolSkipReason) -> Self {
            Self {
                name: name.to_string(),
                skip: Some(reason),
                fail_status: None,
                calls: AtomicU32::new(0),
            }
        }
        fn outcome(&self) -> ResponsesMockOutcome {
            match self.skip {
                Some(r) => ResponsesMockOutcome::Skip(r),
                None => ResponsesMockOutcome::Serve,
            }
        }
    }

    #[async_trait]
    impl Provider for ResponsesMockProvider {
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
            Err(ProxyError::BadRequest("not used".into()))
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("not used".into()))
        }
        async fn responses_complete(
            &self,
            _req: &ResponsesRequest,
            _raw: &serde_json::Value,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ResponsesOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(status) = self.fail_status {
                return Err(ProxyError::Upstream {
                    status,
                    body: "upstream said no".into(),
                    recovery: None,
                });
            }
            match self.outcome() {
                ResponsesMockOutcome::Skip(ProtocolSkipReason::InboundProtocol) => {
                    Err(ProxyError::ResponsesProtocolUnsupported)
                }
                ResponsesMockOutcome::Skip(ProtocolSkipReason::NotConvertible) => {
                    Err(ProxyError::RequestNotConvertible {
                        detail: "cannot be expressed".into(),
                    })
                }
                ResponsesMockOutcome::Serve => Ok(ResponsesOutput::Json(serde_json::json!({
                    "id": "resp_ok",
                    "object": "response",
                    "model": "m",
                    "status": "completed"
                }))),
            }
        }
    }

    /// Build a router whose chain is `primary` → `backup`, with the two
    /// given providers.
    fn build_responses_router(
        primary: Arc<ResponsesMockProvider>,
        backup: Arc<ResponsesMockProvider>,
    ) -> Router {
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 2,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    #[test]
    fn chain_token_estimate_is_skipped_when_no_limiter_counts_tokens() {
        // The estimate exists for the TPM window only: an rpm-only (or
        // concurrency-only) limiter must not pay for the request-text
        // walk — the request path skips it entirely.
        let chain = vec!["primary".to_string()];
        let req = dummy_request();

        let rpm_only = router_with_rate_limit(Some(RateLimitConfig {
            rpm: Some(1),
            tpm: None,
            max_concurrency: None,
            max_wait_ms: None,
        }));
        assert_eq!(
            rpm_only.token_estimate_if_needed(&chain, || {
                crate::tokenize::estimate_typed_tokens(&req)
            }),
            None,
            "an rpm-only limiter needs no token estimate"
        );

        let with_tpm = router_with_rate_limit(Some(RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        let est = with_tpm
            .token_estimate_if_needed(&chain, || crate::tokenize::estimate_typed_tokens(&req))
            .expect("tpm needs it");
        assert!(est > 0, "the estimate must be computed for a tpm limiter");
    }

    #[test]
    fn failure_cooldown_ttl_classes_match_policy() {
        let configured = Duration::from_secs(90);
        assert_eq!(
            FailureCooldown::for_status(500, &[]).ttl(configured),
            TRANSIENT_COOLDOWN
        );
        assert_eq!(FailureCooldown::for_status(402, &[]).ttl(configured), configured);
        assert_eq!(
            FailureCooldown::for_status(429, &[403, 451]).ttl(configured),
            configured
        );
        assert_eq!(
            FailureCooldown::for_status(403, &[]).ttl(configured),
            TRANSIENT_COOLDOWN
        );
        assert_eq!(
            FailureCooldown::for_status(403, &[403, 451]).ttl(configured),
            configured
        );
    }

    #[test]
    fn derive_fail_reason_keeps_early_mixed_exit_before_failed() {
        let skip_a = RouteStep::LocalSkip {
            provider: "a".into(),
            reason: LocalSkipReason::Cooldown,
        };
        let skip_b = RouteStep::LocalSkip {
            provider: "b".into(),
            reason: LocalSkipReason::Throttled,
        };
        let failed = RouteStep::Failed {
            provider: "c".into(),
            status: 500,
            body: String::new(),
        };
        assert_eq!(
            derive_fail_reason(&[skip_a, skip_b, failed]),
            Some(FailReason::Mixed)
        );
        let skip_a2 = RouteStep::LocalSkip {
            provider: "a".into(),
            reason: LocalSkipReason::Cooldown,
        };
        let failed2 = RouteStep::Failed {
            provider: "c".into(),
            status: 500,
            body: String::new(),
        };
        assert_eq!(
            derive_fail_reason(&[skip_a2, failed2]),
            Some(FailReason::Upstream)
        );
    }

    #[test]
    fn token_estimate_if_needed_is_lazy_and_runs_once() {
        let count = std::cell::Cell::new(0usize);
        let chain = vec!["primary".to_string()];

        let no_limiter = router_with_rate_limit(None);
        assert_eq!(
            no_limiter.token_estimate_if_needed(&chain, || {
                count.set(count.get() + 1);
                7
            }),
            None
        );
        assert_eq!(count.get(), 0, "no limiter must not run the walk");

        let with_tpm = router_with_rate_limit(Some(RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        assert_eq!(
            with_tpm.token_estimate_if_needed(&[], || {
                count.set(count.get() + 1);
                7
            }),
            None
        );
        assert_eq!(count.get(), 0, "an empty chain must not run the walk");

        let rpm_only = router_with_rate_limit(Some(RateLimitConfig {
            rpm: Some(1),
            tpm: None,
            max_concurrency: None,
            max_wait_ms: None,
        }));
        assert_eq!(
            rpm_only.token_estimate_if_needed(&chain, || {
                count.set(count.get() + 1);
                7
            }),
            None
        );
        assert_eq!(count.get(), 0, "an rpm-only limiter must not run the walk");

        assert_eq!(
            with_tpm.token_estimate_if_needed(&chain, || {
                count.set(count.get() + 1);
                7
            }),
            Some(7)
        );
        assert_eq!(count.get(), 1, "a tpm limiter runs the closure exactly once");
    }

    #[tokio::test]
    async fn acquire_rate_ticket_uses_the_cached_estimate_for_tpm() {
        let count = std::cell::Cell::new(0usize);
        let router = router_with_rate_limit(Some(RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        let admission = router
            .acquire_rate_ticket("primary", Some(123), || {
                count.set(count.get() + 1);
                999
            })
            .await;
        assert!(matches!(admission, TicketAdmission::Admitted(_)));
        assert_eq!(count.get(), 0, "a cached estimate must skip the closure");
        let limiter = router.rate_limits.get("primary").expect("configured");
        assert_eq!(limiter.charged_tokens(), 123);

        let router = router_with_rate_limit(Some(RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        let admission = router
            .acquire_rate_ticket("primary", None, || {
                count.set(count.get() + 1);
                45
            })
            .await;
        assert!(matches!(admission, TicketAdmission::Admitted(_)));
        assert_eq!(count.get(), 1, "a missing estimate runs the closure once");
        let limiter = router.rate_limits.get("primary").expect("configured");
        assert_eq!(limiter.charged_tokens(), 45);
    }

    #[tokio::test]
    async fn acquire_rate_ticket_skips_estimate_for_missing_and_rpm_only_limiters() {
        let count = std::cell::Cell::new(0usize);
        let no_limiter = router_with_rate_limit(None);
        let admission = no_limiter
            .acquire_rate_ticket("primary", None, || {
                count.set(count.get() + 1);
                10
            })
            .await;
        assert!(matches!(admission, TicketAdmission::NoLimiter));
        assert_eq!(count.get(), 0);

        let rpm_only = router_with_rate_limit(Some(RateLimitConfig {
            rpm: Some(1),
            tpm: None,
            max_concurrency: None,
            max_wait_ms: None,
        }));
        let admission = rpm_only
            .acquire_rate_ticket("primary", Some(50), || {
                count.set(count.get() + 1);
                10
            })
            .await;
        assert!(matches!(admission, TicketAdmission::Admitted(_)));
        assert_eq!(
            count.get(),
            0,
            "an rpm-only limiter must ignore the estimate closure"
        );
    }

    #[tokio::test]
    async fn acquire_rate_ticket_reports_the_limiter_eta_when_throttled() {
        let count = std::cell::Cell::new(0usize);
        let router = router_with_rate_limit(Some(RateLimitConfig {
            rpm: None,
            tpm: Some(10),
            max_concurrency: None,
            max_wait_ms: Some(1000),
        }));
        let admission = router
            .acquire_rate_ticket("primary", None, || {
                count.set(count.get() + 1);
                20
            })
            .await;
        match admission {
            TicketAdmission::Throttled(th) => {
                assert!(th.eta.is_zero(), "an impossible estimate never waits");
            }
            _ => panic!("expected a throttled admission"),
        }
        assert_eq!(count.get(), 1);
        let limiter = router.rate_limits.get("primary").expect("configured");
        assert_eq!(limiter.charged_tokens(), 0);
    }
    // ─── provider_routing: 503 warning ────────────────────────────────

    /// A router whose primary fails with `status`, optionally carrying a
    /// `provider_routing` block on an OpenRouter host.
    fn build_router_with_routing(
        status: u16,
        routing: Option<crate::config::ProviderRouting>,
    ) -> Router {
        let mut providers = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(MockProvider {
                name: "primary".into(),
                fail_status: status,
                fail_count: u32::MAX,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        let compat = |name: &str, routing| ProviderConfig::OpenaiCompat {
            auto_mode_model: None,
            name: name.into(),
            api_key: secret_string("k"),
            api_base: "https://openrouter.ai/api/v1".into(),
            model_rewrite: Default::default(),
            use_proxy: false,
            provider_routing: routing,
            reasoning_echo: false,
            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: None,
        };
        let cfg = Config {
            providers: vec![compat("primary", routing), compat("backup", None)],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    /// 503 + a routing block → the unsatisfiable-policy WARN fires, the
    /// chain still falls through, and the cooldown TTL stays the fixed
    /// 5 s (not `cooldown_seconds`).
    #[tokio::test]
    async fn a_503_with_a_routing_block_warns_and_keeps_the_five_second_cooldown() {
        let capture = crate::tracing_capture::TracingCapture::install();
        let routing = crate::config::ProviderRouting {
            sort: Some(crate::config::SortPreference::Name(
                crate::config::SortKey::Throughput,
            )),
            only: Some(vec!["DeepInfra".into()]),
            ..Default::default()
        };
        let router = build_router_with_routing(503, Some(routing));
        let model = router.find_model("m").unwrap();

        let (_, _, served) = router
            .complete(model, &dummy_request())
            .await
            .expect("backup serves the request");
        assert_eq!(served.as_deref(), Some("backup"));

        let log = capture.take();
        assert!(
            log.contains("upstream 503 on a provider with provider_routing"),
            "expected the routing 503 WARN, got:\n{log}"
        );
        assert!(log.contains("sort"), "the block summary must be logged: {log}");
        let active = router.cooldown().active().await;
        let (_, status, remaining) = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("primary cooled down");
        assert_eq!(*status, 503);
        assert!(
            *remaining <= Duration::from_secs(5),
            "503 uses the fixed 5 s TTL, got {remaining:?}"
        );
    }

    /// The gate is block-presence, not upstream wording: a differently
    /// worded 503 still warns.
    #[tokio::test]
    async fn the_routing_503_warn_does_not_depend_on_the_upstream_wording() {
        let capture = crate::tracing_capture::TracingCapture::install();
        let router = build_router_with_routing(
            503,
            Some(crate::config::ProviderRouting {
                max_price: Some(crate::config::MaxPrice {
                    completion: Some("1.20".into()),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        );
        let model = router.find_model("m").unwrap();
        let _ = router.complete(model, &dummy_request()).await.unwrap();
        let log = capture.take();
        assert!(
            log.contains("upstream 503 on a provider with provider_routing"),
            "{log}"
        );
    }

    /// A 503 without a routing block, and a non-503 with one, are
    /// ordinary routing events and must not emit the warning.
    #[tokio::test]
    async fn the_routing_503_warn_is_scoped_to_the_503_plus_block_case() {
        // 503, no block.
        let capture = crate::tracing_capture::TracingCapture::install();
        let router = build_router_with_routing(503, None);
        let model = router.find_model("m").unwrap();
        let _ = router.complete(model, &dummy_request()).await.unwrap();
        let log = capture.take();
        assert!(
            !log.contains("upstream 503 on a provider with provider_routing"),
            "a provider without a routing block must not warn: {log}"
        );
        drop(capture);

        // 429, block present.
        let capture = crate::tracing_capture::TracingCapture::install();
        let router = build_router_with_routing(
            429,
            Some(crate::config::ProviderRouting {
                only: Some(vec!["DeepInfra".into()]),
                ..Default::default()
            }),
        );
        let model = router.find_model("m").unwrap();
        let _ = router.complete(model, &dummy_request()).await.unwrap();
        let log = capture.take();
        assert!(
            !log.contains("upstream 503 on a provider with provider_routing"),
            "a 429 must not warn: {log}"
        );
    }

    #[test]
    fn responses_token_estimate_mirrors_the_messages_twin() {
        let chain = vec!["primary".to_string()];
        let raw = serde_json::json!({"model": "m", "input": "hi there"});

        let rpm_only = router_with_rate_limit(Some(RateLimitConfig {
            rpm: Some(1),
            tpm: None,
            max_concurrency: None,
            max_wait_ms: None,
        }));
        assert_eq!(
            rpm_only.token_estimate_if_needed(&chain, || Router::responses_text_estimate(&raw)),
            None
        );

        let with_tpm = router_with_rate_limit(Some(RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        let est = with_tpm
            .token_estimate_if_needed(&chain, || Router::responses_text_estimate(&raw))
            .expect("tpm needs it");
        assert!(est > 0);

        // The reserve is part of the estimate, exactly as `max_tokens`
        // is on the Messages path: a tpm sized as "input + max_tokens"
        // must stay binding.
        let reserved = serde_json::json!({
            "model": "m",
            "input": "hi there",
            "max_output_tokens": 4096
        });
        let with_reserve = with_tpm
            .token_estimate_if_needed(&chain, || Router::responses_text_estimate(&reserved))
            .expect("tpm needs it");
        assert!(
            with_reserve >= est + 4096,
            "max_output_tokens must inflate the estimate ({with_reserve} vs {est})"
        );
    }

    #[test]
    fn responses_usage_total_prefers_the_explicit_total() {
        let json_out = |usage: serde_json::Value| {
            ResponsesOutput::Json(serde_json::json!({
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "usage": usage
            }))
        };
        assert_eq!(
            Router::extract_responses_usage_total(&json_out(
                serde_json::json!({"input_tokens": 5, "output_tokens": 7, "total_tokens": 12})
            )),
            12
        );
        // No `total_tokens` — the sum is the same figure.
        assert_eq!(
            Router::extract_responses_usage_total(&json_out(
                serde_json::json!({"input_tokens": 5, "output_tokens": 7})
            )),
            12
        );
        // No usage at all: the estimate stays charged (conservative).
        assert_eq!(
            Router::extract_responses_usage_total(&json_out(serde_json::json!({}))),
            0
        );
        // A stream output never settles from here; the server wrapper
        // settles it at the terminal event.
        assert_eq!(
            Router::extract_responses_usage_total(&ResponsesOutput::Stream(Box::new(
                futures_util::stream::empty()
            ))),
            0
        );
    }

    /// Build a Responses router whose `primary` carries a tight rate
    /// limit (one rpm, a tpm high enough not to bind) and whose `backup`
    /// carries none.
    fn build_responses_rate_limited_router(primary: Arc<ResponsesMockProvider>) -> Router {
        let backup = Arc::new(ResponsesMockProvider::serving("backup"));
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary.clone() as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
                    use_proxy: false,
                    provider_routing: None,
                    reasoning_echo: false,
                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: Some(RateLimitConfig {
                        rpm: Some(1),
                        tpm: None,
                        max_concurrency: None,
                        max_wait_ms: Some(0),
                    }),
                },
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    #[tokio::test]
    async fn responses_throttle_is_a_local_skip_without_cooldown() {
        let primary = Arc::new(ResponsesMockProvider::serving("primary"));
        let router = build_responses_rate_limited_router(primary.clone());
        let model = router.find_model("m").unwrap();

        // First request consumes the single rpm slot on the primary.
        let (_, _, served, _ticket) = router
            .responses_complete(
                model,
                &dummy_responses_request(),
                &serde_json::json!({}),
            )
            .await
            .expect("the primary serves the first request");
        assert_eq!(served.as_deref(), Some("primary"));

        // Second request: the gate refuses pre-dispatch, the chain
        // advances, and the provider is NOT cooled down — pacing
        // exhaustion is transient local state.
        let (_, attempts, served, _ticket) = router
            .responses_complete(
                model,
                &dummy_responses_request(),
                &serde_json::json!({}),
            )
            .await
            .expect("the backup serves the throttled request");
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].render(), "primary:throttled");
        assert!(!attempts[0].is_upstream_failure());
        assert!(!router.cooldown().is_cooling_down("primary").await);
        assert_eq!(
            primary.calls.load(Ordering::SeqCst),
            1,
            "a throttled dispatch never reaches the provider"
        );
    }

    #[tokio::test]
    async fn a_protocol_skip_refunds_the_rate_ticket() {
        // The gate runs before the provider call, so a skip has already
        // charged the rpm/tpm windows. A provider that cannot serve the
        // request must not lose capacity for it: without the refund its
        // `/v1/messages` traffic would be throttled by requests that
        // were never sent.
        let primary = Arc::new(ResponsesMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let router = build_responses_rate_limited_router(primary.clone());
        let model = router.find_model("m").unwrap();
        let raw = serde_json::json!({"model": "m", "input": "hi"});

        for _ in 0..3 {
            let (_, attempts, served, _ticket) = router
                .responses_complete(model, &dummy_responses_request(), &raw)
                .await
                .expect("the backup serves the request");
            assert_eq!(served.as_deref(), Some("backup"));
            assert_eq!(
                attempts[0].render(),
                "primary:protocol_skip",
                "a refunded skip is still a protocol skip, never a throttle"
            );
        }

        let limiter = router.rate_limits.get("primary").expect("configured");
        assert_eq!(
            limiter.charged_tokens(),
            0,
            "a skip must return the token estimate"
        );
        // The skip is decided by the provider's own method (that is how
        // a real `anthropic` provider reports "wrong protocol"), so the
        // call counter advances — what must not happen is a charged
        // window, asserted above.
        let _ = &primary;
    }

    fn dummy_responses_request() -> ResponsesRequest {
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "input": "hi"
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn responses_protocol_skip_advances_the_chain_without_cooldown() {
        let primary = Arc::new(ResponsesMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ResponsesMockProvider::serving("backup"));
        let router = build_responses_router(primary.clone(), backup.clone());

        let model = router.find_model("m").unwrap();
        let (out, attempts, served, _ticket) = router
            .responses_complete(model, &dummy_responses_request(), &serde_json::json!({}))
            .await
            .expect("the backup provider serves the request");

        assert!(matches!(out, ResponsesOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        // The skip is recorded, the serving provider is not.
        assert_eq!(attempts.len(), 1);
        match &attempts[0] {
            RouteStep::LocalSkip { provider, reason } => {
                assert_eq!(provider, "primary");
                assert_eq!(*reason, LocalSkipReason::InboundProtocol);
            }
            other => panic!("expected a LocalSkip, got {other:?}"),
        }
        // A protocol skip must NOT cool the provider down — it is healthy,
        // it just speaks another dialect.
        assert!(
            !router.cooldown().is_cooling_down("primary").await,
            "a protocol skip must not write a cooldown"
        );
    }

    #[tokio::test]
    async fn responses_not_convertible_skip_is_recorded_and_advances() {
        let primary = Arc::new(ResponsesMockProvider::skipping(
            "primary",
            ProtocolSkipReason::NotConvertible,
        ));
        let backup = Arc::new(ResponsesMockProvider::serving("backup"));
        let router = build_responses_router(primary.clone(), backup.clone());

        let model = router.find_model("m").unwrap();
        let (_, attempts, served, _ticket) = router
            .responses_complete(model, &dummy_responses_request(), &serde_json::json!({}))
            .await
            .expect("the backup provider serves the request");

        assert_eq!(served.as_deref(), Some("backup"));
        match &attempts[0] {
            RouteStep::LocalSkip { provider, reason } => {
                assert_eq!(provider, "primary");
                assert_eq!(*reason, LocalSkipReason::NotConvertible);
            }
            other => panic!("expected a LocalSkip, got {other:?}"),
        }
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn responses_skip_spends_no_retry_budget() {
        // max_retries_total is 3 in the fixture; a protocol skip must
        // not count against it — the request still reaches the backup.
        let primary = Arc::new(ResponsesMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ResponsesMockProvider::serving("backup"));
        let router = build_responses_router(primary.clone(), backup.clone());

        let model = router.find_model("m").unwrap();
        let (_, _, served, _ticket) = router
            .responses_complete(model, &dummy_responses_request(), &serde_json::json!({}))
            .await
            .expect("the backup provider serves the request");
        assert_eq!(served.as_deref(), Some("backup"));
        // The skipped provider was dispatched exactly once: the skip is
        // not retried against the same provider.
        assert_eq!(primary.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn responses_all_skipped_is_a_400_naming_every_provider() {
        let primary = Arc::new(ResponsesMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ResponsesMockProvider::skipping(
            "backup",
            ProtocolSkipReason::NotConvertible,
        ));
        let router = build_responses_router(primary.clone(), backup.clone());

        let model = router.find_model("m").unwrap();
        let err = router
            .responses_complete(model, &dummy_responses_request(), &serde_json::json!({}))
            .await
            .err()
            .expect("every provider skipped → the request cannot be served");
        match err {
            ProxyError::RouterBadRequest { message, attempts } => {
                assert!(message.contains("primary:protocol_skip"), "{message}");
                assert!(message.contains("backup:not_convertible"), "{message}");
                assert_eq!(attempts.len(), 2);
            }
            other => panic!("expected RouterBadRequest, got {other:?}"),
        }
        // No upstream call fired, so nothing was cooled down.
        assert!(!router.cooldown().is_cooling_down("primary").await);
        assert!(!router.cooldown().is_cooling_down("backup").await);
    }

    #[tokio::test]
    async fn responses_cooldown_mixed_with_a_protocol_skip_stays_cooling_down() {
        // A chain whose entries are "cannot serve" plus "try again
        // later" is not a configuration dead end: the 400 terminal is
        // reserved for a chain that holds *only* protocol skips. Here
        // the cooldown must win, and the attempt log keeps both
        // reasons side by side.
        let primary = Arc::new(ResponsesMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ResponsesMockProvider::serving("backup"));
        let router = build_responses_router(primary.clone(), backup.clone());
        router
            .cooldown()
            .mark_cooldown("backup", Duration::from_secs(60), 429, "rate limited")
            .await;

        let model = router.find_model("m").unwrap();
        let err = router
            .responses_complete(model, &dummy_responses_request(), &serde_json::json!({}))
            .await
            .err()
            .expect("every provider is unusable right now");
        match err {
            ProxyError::AllProvidersCoolingDown { attempts, .. } => {
                assert_eq!(attempts.len(), 2);
                assert_eq!(attempts[0].render(), "primary:protocol_skip");
                assert_eq!(attempts[1].render(), "backup:cooldown");
            }
            other => panic!("expected AllProvidersCoolingDown, got {other:?}"),
        }
        assert_eq!(
            backup.calls.load(Ordering::SeqCst),
            0,
            "a cooling provider is never dispatched"
        );
    }

    #[tokio::test]
    async fn responses_upstream_failure_still_falls_back_and_cools_down() {
        let primary = Arc::new(ResponsesMockProvider {
            name: "primary".into(),
            skip: None,
            fail_status: Some(429),
            calls: AtomicU32::new(0),
        });
        let backup = Arc::new(ResponsesMockProvider::serving("backup"));
        let router = build_responses_router(primary.clone(), backup.clone());

        let model = router.find_model("m").unwrap();
        let (_, attempts, served, _ticket) = router
            .responses_complete(model, &dummy_responses_request(), &serde_json::json!({}))
            .await
            .expect("the backup provider serves the request");

        assert_eq!(served.as_deref(), Some("backup"));
        // The fixture allows two attempts per provider, but a quota
        // failure is never retried in place: one attempt, then the
        // chain advances.
        assert_eq!(attempts.len(), 1);
        for step in &attempts {
            assert!(
                matches!(
                    step,
                    RouteStep::Failed {
                        provider: _,
                        status: 429,
                        ..
                    }
                ),
                "expected a 429 failure, got {step:?}"
            );
        }
        // A real upstream failure DOES cool the provider down.
        assert!(router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn responses_stream_uses_the_same_skip_rules() {
        let primary = Arc::new(ResponsesMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ResponsesMockProvider::serving("backup"));
        let router = build_responses_router(primary, backup);

        let model = router.find_model("m").unwrap();
        // The streaming backup provider has no `responses_stream`
        // override, so it inherits the trait default (protocol
        // unsupported) — the whole chain is skipped, which must be a
        // 400 with per-provider reasons, exactly like the non-streaming
        // path.
        let err = router
            .responses_stream(model, &dummy_responses_request(), &serde_json::json!({}))
            .await
            .err()
            .expect("no provider speaks the Responses protocol");
        match err {
            ProxyError::RouterBadRequest { message, .. } => {
                assert!(message.contains("protocol_skip"), "{message}");
            }
            other => panic!("expected RouterBadRequest, got {other:?}"),
        }
    }

    // --- OpenAI Chat Completions chain walk ----------------------------

    /// A provider whose `chat_*` behaviour is configurable: serve, skip
    /// for a protocol reason, or fail like a normal upstream.
    struct ChatMockProvider {
        name: String,
        /// `None` → serve. `Some(reason)` → skip with that reason.
        skip: Option<ProtocolSkipReason>,
        /// Serve but fail the upstream call with this status.
        fail_status: Option<u16>,
        calls: AtomicU32,
    }

    impl ChatMockProvider {
        fn serving(name: &str) -> Self {
            Self {
                name: name.to_string(),
                skip: None,
                fail_status: None,
                calls: AtomicU32::new(0),
            }
        }
        fn skipping(name: &str, reason: ProtocolSkipReason) -> Self {
            Self {
                name: name.to_string(),
                skip: Some(reason),
                fail_status: None,
                calls: AtomicU32::new(0),
            }
        }
        fn outcome(&self) -> std::result::Result<(), ProxyError> {
            if let Some(status) = self.fail_status {
                return Err(ProxyError::Upstream {
                    status,
                    body: "upstream said no".into(),
                    recovery: None,
                });
            }
            match self.skip {
                Some(ProtocolSkipReason::InboundProtocol) => Err(ProxyError::ChatProtocolUnsupported),
                Some(ProtocolSkipReason::NotConvertible) => Err(ProxyError::RequestNotConvertible {
                    detail: "cannot be expressed".into(),
                }),
                None => Ok(()),
            }
        }
    }

    #[async_trait]
    impl Provider for ChatMockProvider {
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
            Err(ProxyError::BadRequest("not used".into()))
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("not used".into()))
        }
        async fn chat_complete(
            &self,
            _req: &ChatInbound<'_>,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ChatOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.outcome()?;
            Ok(ChatOutput::Json(serde_json::json!({
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "m",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
            })))
        }
        async fn chat_stream(
            &self,
            _req: &ChatInbound<'_>,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ChatOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.outcome()?;
            Ok(ChatOutput::Stream(Box::new(futures_util::stream::iter([
                Ok(Bytes::from_static(b"data: {\"choices\":[]}\n\n")),
                Ok(Bytes::from_static(b"data: [DONE]\n\n")),
            ]))))
        }
    }

    /// Build a router whose chain is `primary` → `backup`.
    fn build_chat_router(
        primary: Arc<ChatMockProvider>,
        backup: Arc<ChatMockProvider>,
    ) -> Router {
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 2,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    fn chat_raw() -> serde_json::Value {
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        })
    }

    #[tokio::test]
    async fn chat_protocol_skip_advances_the_chain_without_cooldown() {
        let primary = Arc::new(ChatMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ChatMockProvider::serving("backup"));
        let router = build_chat_router(primary.clone(), backup.clone());

        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();
        let (out, attempts, served, _ticket) = router
            .chat_complete(model, &req)
            .await
            .expect("the backup provider serves the request");

        assert!(matches!(out, ChatOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].render(), "primary:protocol_skip");
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn chat_all_skipped_is_a_400_naming_the_chat_protocol() {
        let primary = Arc::new(ChatMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ChatMockProvider::skipping(
            "backup",
            ProtocolSkipReason::NotConvertible,
        ));
        let router = build_chat_router(primary, backup);

        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();
        let err = router
            .chat_complete(model, &req)
            .await
            .err()
            .expect("every provider skipped");

        expect_variant!(err, ProxyError::RouterBadRequest { message, attempts } => {
            assert!(message.contains("OpenAI Chat Completions API"), "{message}");
            assert!(message.contains("primary:protocol_skip"), "{message}");
            assert!(message.contains("backup:not_convertible"), "{message}");
            assert_eq!(attempts.len(), 2);
        });
        assert!(!router.cooldown().is_cooling_down("primary").await);
        assert!(!router.cooldown().is_cooling_down("backup").await);
    }

    #[tokio::test]
    async fn chat_skip_spends_no_retry_budget() {
        let primary = Arc::new(ChatMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ChatMockProvider::serving("backup"));
        let router = build_chat_router(primary.clone(), backup);

        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();
        let (_, _, served, _ticket) = router
            .chat_complete(model, &req)
            .await
            .expect("the backup provider serves the request");

        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(
            primary.calls.load(Ordering::SeqCst),
            1,
            "a skip is not retried against the same provider"
        );
    }

    #[tokio::test]
    async fn chat_cooldown_mixed_with_a_protocol_skip_stays_cooling_down() {
        let primary = Arc::new(ChatMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ChatMockProvider::serving("backup"));
        let router = build_chat_router(primary, backup.clone());
        router
            .cooldown()
            .mark_cooldown("backup", Duration::from_secs(60), 429, "rate limited")
            .await;

        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();
        let err = router.chat_complete(model, &req).await.err().expect("unusable");

        expect_variant!(err, ProxyError::AllProvidersCoolingDown { attempts, .. } => {
            assert_eq!(attempts.len(), 2);
            assert_eq!(attempts[0].render(), "primary:protocol_skip");
            assert_eq!(attempts[1].render(), "backup:cooldown");
        });
        assert_eq!(backup.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn chat_stream_uses_the_same_skip_rules() {
        let primary = Arc::new(ChatMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let backup = Arc::new(ChatMockProvider::serving("backup"));
        let router = build_chat_router(primary, backup);

        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();
        let (provider, out, attempts, _ticket) = router
            .chat_stream(model, &req)
            .await
            .expect("the backup provider serves the stream");

        assert_eq!(provider.name(), "backup");
        assert!(matches!(out, ChatOutput::Stream(_)));
        assert_eq!(attempts[0].render(), "primary:protocol_skip");
    }

    #[tokio::test]
    async fn chat_upstream_failure_still_falls_back_and_cools_down() {
        let primary = Arc::new(ChatMockProvider {
            name: "primary".into(),
            skip: None,
            fail_status: Some(429),
            calls: AtomicU32::new(0),
        });
        let backup = Arc::new(ChatMockProvider::serving("backup"));
        let router = build_chat_router(primary.clone(), backup);

        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();
        let (_, _, served, _ticket) = router
            .chat_complete(model, &req)
            .await
            .expect("the backup provider serves the request");

        assert_eq!(served.as_deref(), Some("backup"));
        assert!(router.cooldown().is_cooling_down("primary").await);
    }

    #[test]
    fn chat_token_estimate_prefers_max_completion_tokens_then_max_tokens() {
        let with_both = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
            "max_completion_tokens": 1000,
        });
        let with_max_tokens = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
        });
        let no_reserve = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        // A present-but-null `max_completion_tokens` must not shadow a real
        // `max_tokens`.
        let null_completion = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": null,
            "max_tokens": 10,
        });
        let input = u64::from(crate::tokenize::estimate_request_tokens(&no_reserve));
        assert_eq!(Router::chat_text_estimate(&with_both), input + 1000);
        assert_eq!(Router::chat_text_estimate(&with_max_tokens), input + 10);
        assert_eq!(Router::chat_text_estimate(&null_completion), input + 10);
        assert_eq!(Router::chat_text_estimate(&no_reserve), input);

        // An absurd reserve is clamped so the estimate (and the tpm
        // window arithmetic) never sees u64::MAX.
        let absurd = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": u64::MAX,
        });
        assert_eq!(
            Router::chat_text_estimate(&absurd),
            input + Router::MAX_OUTPUT_RESERVE_TOKENS
        );
    }

    #[test]
    fn chat_usage_total_prefers_total_tokens_then_prompt_plus_completion() {
        let explicit = ChatOutput::Json(serde_json::json!({
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 20}
        }));
        assert_eq!(Router::extract_chat_usage_total(&explicit), 20);

        let summed = ChatOutput::Json(serde_json::json!({
            "usage": {"prompt_tokens": 5, "completion_tokens": 7}
        }));
        assert_eq!(Router::extract_chat_usage_total(&summed), 12);

        let absent = ChatOutput::Json(serde_json::json!({}));
        assert_eq!(Router::extract_chat_usage_total(&absent), 0);

        // Upstream-controlled numbers must not overflow the sum.
        let saturated = ChatOutput::Json(serde_json::json!({
            "usage": {"prompt_tokens": u64::MAX, "completion_tokens": 1}
        }));
        assert_eq!(Router::extract_chat_usage_total(&saturated), u64::MAX);

        let stream = ChatOutput::Stream(Box::new(futures_util::stream::empty()));
        assert_eq!(Router::extract_chat_usage_total(&stream), 0);
    }

    /// A chat router whose `primary` carries a tight rate limit.
    fn build_chat_rate_limited_router(primary: Arc<ChatMockProvider>) -> Router {
        let backup = Arc::new(ChatMockProvider::serving("backup"));
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
                    use_proxy: false,
                    provider_routing: None,
                    reasoning_echo: false,
                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: Some(RateLimitConfig {
                        rpm: Some(1),
                        tpm: None,
                        max_concurrency: None,
                        max_wait_ms: Some(0),
                    }),
                },
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 3,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    #[tokio::test]
    async fn chat_throttle_is_a_local_skip_without_cooldown() {
        let primary = Arc::new(ChatMockProvider::serving("primary"));
        let router = build_chat_rate_limited_router(primary.clone());
        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();

        let (_, _, served, _ticket) = router
            .chat_complete(model, &req)
            .await
            .expect("the primary serves the first request");
        assert_eq!(served.as_deref(), Some("primary"));

        let (_, attempts, served, _ticket) = router
            .chat_complete(model, &req)
            .await
            .expect("the backup serves the throttled request");
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(attempts[0].render(), "primary:throttled");
        assert!(!attempts[0].is_upstream_failure());
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn chat_skip_refunds_the_rate_ticket() {
        let primary = Arc::new(ChatMockProvider::skipping(
            "primary",
            ProtocolSkipReason::InboundProtocol,
        ));
        let router = build_chat_rate_limited_router(primary);
        let raw = chat_raw();
        let req = ChatInbound::from_raw(&raw, None).unwrap();
        let model = router.find_model("m").unwrap();

        for _ in 0..3 {
            let (_, attempts, served, _ticket) = router
                .chat_complete(model, &req)
                .await
                .expect("the backup serves the request");
            assert_eq!(served.as_deref(), Some("backup"));
            assert_eq!(attempts[0].render(), "primary:protocol_skip");
        }
        let limiter = router.rate_limits.get("primary").expect("configured");
        assert_eq!(limiter.charged_tokens(), 0, "a skip returns the estimate");
    }

    /// A schema the Responses→Chat conversion cannot strictify is a
    /// provider-specific failure: a passthrough provider in the same
    /// chain can still serve the request. It must be a local skip, never
    /// a chain abort.
    #[test]
    fn a_schema_failure_is_classified_as_a_not_convertible_skip() {
        let err = ProxyError::Schema(crate::conversion::util::SchemaError {
            message: "strictify_schema: external $ref at /x not supported".into(),
        });
        assert!(matches!(
            classify_provider_error(&err),
            Some(ProtocolSkipReason::NotConvertible)
        ));
    }

    // --- System One chain walk ------------------------------------------

    struct SystemOneMockProvider {
        name: String,
        /// `None` → serve. `Some(())` → protocol skip.
        skip: bool,
        /// Serve but fail the upstream call with this status and body.
        fail: Option<(u16, String)>,
        calls: AtomicU32,
    }

    impl SystemOneMockProvider {
        fn serving(name: &str) -> Self {
            Self {
                name: name.to_string(),
                skip: false,
                fail: None,
                calls: AtomicU32::new(0),
            }
        }
        fn skipping(name: &str) -> Self {
            Self {
                name: name.to_string(),
                skip: true,
                fail: None,
                calls: AtomicU32::new(0),
            }
        }
        fn failing(name: &str, status: u16) -> Self {
            Self::failing_with_body(name, status, "upstream said no")
        }
        fn failing_with_body(name: &str, status: u16, body: &str) -> Self {
            Self {
                name: name.to_string(),
                skip: false,
                fail: Some((status, body.to_string())),
                calls: AtomicU32::new(0),
            }
        }
    }

    #[async_trait]
    impl Provider for SystemOneMockProvider {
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
            Err(ProxyError::BadRequest("not used".into()))
        }
        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            Err(ProxyError::BadRequest("not used".into()))
        }
        async fn systemone_complete(
            &self,
            _req: &SystemOneInbound<'_>,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<serde_json::Value> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.skip {
                return Err(ProxyError::SystemOneProtocolUnsupported);
            }
            if let Some((status, body)) = &self.fail {
                return Err(ProxyError::Upstream {
                    status: *status,
                    body: body.clone(),
                    recovery: None,
                });
            }
            Ok(serde_json::json!({
                "model": "jev-1.14.0",
                "answers": {},
                "usage": {"input_tokens": 10, "output_tokens": 2}
            }))
        }
    }

    fn build_systemone_router<P: Provider + 'static, Q: Provider + 'static>(
        primary: Arc<P>,
        backup: Arc<Q>,
    ) -> Router {
        build_systemone_router_with_rate_limit(primary, backup, None)
    }

    fn build_systemone_router_with_rate_limit<
        P: Provider + 'static,
        Q: Provider + 'static,
    >(
        primary: Arc<P>,
        backup: Arc<Q>,
        rate_limit: Option<RateLimitConfig>,
    ) -> Router {
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary as SharedProvider);
        providers.insert("backup".to_string(), backup as SharedProvider);
        let provider_config = |name: &str| ProviderConfig::SystemOne {
            name: name.to_string(),
            api_key: secret_string("k"),
            api_base: "http://x".into(),
            model_rewrite: HashMap::new(),
            use_proxy: false,
            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit: rate_limit.clone(),
        };
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![provider_config("primary"), provider_config("backup")],
            models: vec![ModelConfig {
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 2,
            }],
            ..Config::default()
        };
        Router::new(Arc::new(cfg), providers, CooldownCache::new())
    }

    fn systemone_body() -> serde_json::Value {
        serde_json::json!({
            "model": "jev-1.14",
            "state": "hello",
            "questions": {"q": {"type": "noul", "instructions": "yes?"}}
        })
    }

    fn systemone_req<'a>(raw: &'a serde_json::Value) -> SystemOneInbound<'a> {
        SystemOneInbound {
            raw,
            model: "jev-1.14",
            client_session: None,
            danger_zone_images: false,
            danger_zone_long_context: false,
        }
    }

    #[tokio::test]
    async fn systemone_chain_advances_on_403_and_451() {
        for status in [403u16, 451] {
            let primary = Arc::new(SystemOneMockProvider::failing("primary", status));
            let backup = Arc::new(SystemOneMockProvider::serving("backup"));
            let router = build_systemone_router(primary.clone(), backup.clone());
            let model = router.find_model("m").unwrap().clone();
            let raw = systemone_body();
            let (out, attempts, served_by, _) =
                router.systemone_complete(&model, &systemone_req(&raw)).await.unwrap();
            assert_eq!(out["model"], "jev-1.14.0");
            assert_eq!(served_by.as_deref(), Some("backup"));
            assert_eq!(backup.calls.load(Ordering::SeqCst), 1);
            assert!(attempts
                .iter()
                .any(|s| matches!(s, RouteStep::Failed { status: s, .. } if *s == status)));
        }
    }

    #[tokio::test]
    async fn systemone_merges_pending_failures_and_keeps_the_longer_bench() {
        let primary = Arc::new(FailSequenceProvider {
            name: "primary".into(),
            errors: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
                ProxyError::Upstream {
                    status: 503,
                    body: "blip".into(),
                    recovery: None,
                },
                ProxyError::Upstream {
                    status: 429,
                    body: "slow down".into(),
                    recovery: None,
                },
            ])),
            call_count: AtomicU32::new(0),
        });
        let backup = Arc::new(SystemOneMockProvider::serving("backup"));
        let base = build_systemone_router(primary.clone(), backup.clone());
        let mut cfg = base.config().clone();
        cfg.models[0].max_retries_per_provider = 2;
        let router = Router::new(Arc::new(cfg), base.providers.clone(), CooldownCache::new());
        let model = router.find_model("m").unwrap().clone();
        let raw = systemone_body();
        let (out, attempts, served_by, _) = router
            .systemone_complete(&model, &systemone_req(&raw))
            .await
            .unwrap();
        assert_eq!(out["model"], "jev-1.14.0");
        assert_eq!(served_by.as_deref(), Some("backup"));
        assert_eq!(primary.call_count.load(Ordering::SeqCst), 2);
        assert_eq!(backup.calls.load(Ordering::SeqCst), 1);
        let statuses: Vec<u16> = attempts
            .iter()
            .filter_map(|step| match step {
                RouteStep::Failed {
                    provider, status, ..
                } if provider == "primary" => Some(*status),
                _ => None,
            })
            .collect();
        assert_eq!(statuses, vec![503, 429]);
        let active = router.cooldown().active().await;
        let (_, status, remaining) = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("primary must be cooling down");
        assert_eq!(
            *status, 429,
            "deferred merge keeps the longer 429 base over the earlier 503"
        );
        assert!(*remaining <= Duration::from_secs(60));
        assert!(*remaining > Duration::from_secs(30));
    }

    #[tokio::test]
    async fn systemone_chain_aborts_on_a_model_blamed_422_without_cooldown() {
        // A real FastAPI validation body: `loc` contains the quoted token
        // `"model"`, which `is_model_unsupported` matches. The route must
        // still abort — no cooldown, no fallback.
        let body = r#"{"detail":[{"type":"string_type","loc":["body","model"],"msg":"Input should be a valid string"}]}"#;
        let primary =
            Arc::new(SystemOneMockProvider::failing_with_body("primary", 422, body));
        let backup = Arc::new(SystemOneMockProvider::serving("backup"));
        let router = build_systemone_router(primary.clone(), backup.clone());
        let model = router.find_model("m").unwrap().clone();
        let raw = systemone_body();
        for _ in 0..2 {
            let err = router
                .systemone_complete(&model, &systemone_req(&raw))
                .await
                .unwrap_err();
            expect_variant!(err, ProxyError::Upstream { status, .. } => {
                assert_eq!(status, 422);
            });
        }
        assert_eq!(
            primary.calls.load(Ordering::SeqCst),
            2,
            "422 must not cool the provider down"
        );
        assert_eq!(backup.calls.load(Ordering::SeqCst), 0);
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn systemone_chain_aborts_on_413_and_415() {
        for status in [413u16, 415] {
            let primary = Arc::new(SystemOneMockProvider::failing("primary", status));
            let backup = Arc::new(SystemOneMockProvider::serving("backup"));
            let router = build_systemone_router(primary.clone(), backup.clone());
            let model = router.find_model("m").unwrap().clone();
            let raw = systemone_body();
            let err = router
                .systemone_complete(&model, &systemone_req(&raw))
                .await
                .unwrap_err();
            expect_variant!(err, ProxyError::Upstream { status: s, .. } => {
                assert_eq!(s, status);
            });
            assert_eq!(backup.calls.load(Ordering::SeqCst), 0);
            assert!(!router.cooldown().is_cooling_down("primary").await);
        }
    }

    #[tokio::test]
    async fn systemone_throttle_is_a_skip_not_a_cooldown() {
        let primary = Arc::new(SystemOneMockProvider::serving("primary"));
        let backup = Arc::new(SystemOneMockProvider::serving("backup"));
        let rate_limit = RateLimitConfig {
            rpm: None,
            tpm: Some(1),
            max_concurrency: None,
            max_wait_ms: Some(0),
        };
        let router = build_systemone_router_with_rate_limit(
            primary.clone(),
            backup.clone(),
            Some(rate_limit),
        );
        let model = router.find_model("m").unwrap().clone();
        let raw = systemone_body();
        let err = router
            .systemone_complete(&model, &systemone_req(&raw))
            .await
            .unwrap_err();
        expect_variant!(err, ProxyError::AllProvidersCoolingDown { attempts, .. } => {
            assert!(!attempts.is_empty());
            assert!(attempts.iter().all(|s| matches!(
                s,
                RouteStep::LocalSkip { reason: LocalSkipReason::Throttled, .. }
            )));
        });
        assert_eq!(primary.calls.load(Ordering::SeqCst), 0, "never dispatched");
        assert_eq!(backup.calls.load(Ordering::SeqCst), 0, "never dispatched");
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn systemone_skip_refunds_the_rate_ticket() {
        let primary = Arc::new(SystemOneMockProvider::skipping("primary"));
        let backup = Arc::new(SystemOneMockProvider::serving("backup"));
        let rate_limit = RateLimitConfig {
            rpm: None,
            tpm: Some(1_000_000),
            max_concurrency: None,
            max_wait_ms: Some(0),
        };
        let router = build_systemone_router_with_rate_limit(
            primary.clone(),
            backup.clone(),
            Some(rate_limit),
        );
        let model = router.find_model("m").unwrap().clone();
        let raw = systemone_body();
        for _ in 0..3 {
            let (_, attempts, served, _) = router
                .systemone_complete(&model, &systemone_req(&raw))
                .await
                .expect("the backup serves the request");
            assert_eq!(served.as_deref(), Some("backup"));
            assert_eq!(attempts[0].render(), "primary:protocol_skip");
        }
        let limiter = router.rate_limits.get("primary").expect("configured");
        assert_eq!(limiter.charged_tokens(), 0, "a skip returns the estimate");
    }

    #[tokio::test]
    async fn systemone_chain_skips_a_protocol_mismatch() {
        let primary = Arc::new(SystemOneMockProvider::skipping("primary"));
        let backup = Arc::new(SystemOneMockProvider::serving("backup"));
        let router = build_systemone_router(primary.clone(), backup.clone());
        let model = router.find_model("m").unwrap().clone();
        let raw = systemone_body();
        let (_, attempts, served_by, _) =
            router.systemone_complete(&model, &systemone_req(&raw)).await.unwrap();
        assert_eq!(served_by.as_deref(), Some("backup"));
        assert!(attempts.iter().any(|s| matches!(
            s,
            RouteStep::LocalSkip { reason: LocalSkipReason::InboundProtocol, .. }
        )));
    }

    #[tokio::test]
    async fn systemone_chain_of_only_skips_is_a_400_naming_the_protocol() {
        let primary = Arc::new(SystemOneMockProvider::skipping("primary"));
        let backup = Arc::new(SystemOneMockProvider::skipping("backup"));
        let router = build_systemone_router(primary, backup);
        let model = router.find_model("m").unwrap().clone();
        let raw = systemone_body();
        let err = router
            .systemone_complete(&model, &systemone_req(&raw))
            .await
            .unwrap_err();
        expect_variant!(err, ProxyError::RouterBadRequest { message, .. } => {
            assert!(message.contains("Jev System One API"), "message={message}");
        });
    }

    #[test]
    fn systemone_usage_settles_to_input_tokens_only() {
        let out = serde_json::json!({
            "model": "m", "answers": {},
            "usage": {"input_tokens": 100, "output_tokens": 20}
        });
        assert_eq!(Router::extract_systemone_usage_total(&out), 100);
        let missing = serde_json::json!({"answers": {}});
        assert_eq!(Router::extract_systemone_usage_total(&missing), 0);
    }

    #[test]
    fn systemone_estimate_excludes_image_payloads() {
        let mut raw = systemone_body();
        let text_only = Router::systemone_text_estimate(&raw);
        // Jev/TypeSafe `assets`
        raw["assets"] = serde_json::json!({
            "img-1": {"type": "image", "format": "jpg", "data_base64": "A".repeat(100_000)}
        });
        assert_eq!(
            Router::systemone_text_estimate(&raw),
            text_only,
            "base64 image bytes must not be counted as text"
        );
        // Qwen `image` / `images`
        raw.as_object_mut().unwrap().remove("assets");
        raw["image"] = serde_json::json!({"data_base64": "A".repeat(100_000)});
        assert_eq!(Router::systemone_text_estimate(&raw), text_only);
        raw.as_object_mut().unwrap().remove("image");
        raw["images"] = serde_json::json!([{"data_base64": "A".repeat(100_000)}]);
        assert_eq!(Router::systemone_text_estimate(&raw), text_only);
    }

    #[test]
    fn systemone_token_estimate_requires_a_token_counting_limiter() {
        let chain = vec!["primary".to_string()];
        let raw = systemone_body();
        let rpm_only = router_with_rate_limit(Some(RateLimitConfig {
            rpm: Some(1),
            tpm: None,
            max_concurrency: None,
            max_wait_ms: None,
        }));
        assert_eq!(
            rpm_only.token_estimate_if_needed(&chain, || Router::systemone_text_estimate(&raw)),
            None
        );
        let with_tpm = router_with_rate_limit(Some(RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        assert!(with_tpm
            .token_estimate_if_needed(&chain, || Router::systemone_text_estimate(&raw))
            .is_some_and(|v| v > 0));
    }

    // ── OpenRouter provider-side error handling ────────────────────────

    fn openrouter_envelope() -> String {
        serde_json::json!({
            "error": {
                "error_type": "invalid_request",
                "message": "Provider returned error",
                "type": "invalid_request_error"
            },
            "metadata": {
                "provider_name": "Cloudflare",
                "raw": "{\"errors\":[{\"message\":\"AiError: AiError: cannot pickle\",\"code\":8007}]}"
            },
            "request_id": "gen-test-1",
            "type": "error"
        })
        .to_string()
    }

    /// The provider-side error with a model-unsupported phrase inside
    /// the upstream message: the provider cannot serve this model, which
    /// is a stronger signal than "try the next chain entry".
    fn openrouter_model_unsupported_envelope() -> String {
        serde_json::json!({
            "error": {
                "message": "Provider returned error",
                "type": "invalid_request_error"
            },
            "metadata": {
                "provider_name": "Cloudflare",
                "raw": "model_not_found: the model does not exist"
            },
            "request_id": "gen-test-2",
            "type": "error"
        })
        .to_string()
    }

    #[derive(Clone, Copy)]
    enum OpenRouterFailure {
        /// The provider-side error, in its dedicated variant.
        Envelope,
        /// Every candidate failed: the `only` list is exhausted.
        Exhausted,
        /// The same body, but as a plain 400 from a provider that is not
        /// OpenRouter: the router must not read it as a provider error.
        Plain400,
        /// A provider-side error that also says the model is unknown.
        EnvelopeModelUnsupported,
    }

    struct OpenRouterFailureProvider {
        name: String,
        kind: OpenRouterFailure,
        calls: Arc<AtomicU32>,
    }

    #[async_trait]
    impl Provider for OpenRouterFailureProvider {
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
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.kind {
                OpenRouterFailure::Envelope => Err(ProxyError::OpenRouterProviderError {
                    status: 400,
                    body: openrouter_envelope(),
                }),
                OpenRouterFailure::Exhausted => Err(ProxyError::OpenRouterProvidersExhausted {
                    status: 400,
                    body: openrouter_envelope(),
                    recovery: None,
                }),
                OpenRouterFailure::Plain400 => Err(ProxyError::Upstream {
                    status: 400,
                    body: openrouter_envelope(),
                    recovery: None,
                }),
                OpenRouterFailure::EnvelopeModelUnsupported => {
                    Err(ProxyError::OpenRouterProviderError {
                        status: 400,
                        body: openrouter_model_unsupported_envelope(),
                    })
                }
            }
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.kind {
                OpenRouterFailure::Envelope => Err(ProxyError::OpenRouterProviderError {
                    status: 400,
                    body: openrouter_envelope(),
                }),
                OpenRouterFailure::Exhausted => Err(ProxyError::OpenRouterProvidersExhausted {
                    status: 400,
                    body: openrouter_envelope(),
                    recovery: None,
                }),
                OpenRouterFailure::Plain400 => Err(ProxyError::Upstream {
                    status: 400,
                    body: openrouter_envelope(),
                    recovery: None,
                }),
                OpenRouterFailure::EnvelopeModelUnsupported => {
                    Err(ProxyError::OpenRouterProviderError {
                        status: 400,
                        body: openrouter_model_unsupported_envelope(),
                    })
                }
            }
        }
    }

    fn openrouter_failure_config(cooldown_seconds: u64) -> Config {
        Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "primary".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                    name: "backup".into(),
                    api_key: secret_string("k"),
                    api_base: "http://x".into(),
                    model_rewrite: Default::default(),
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
                name: "m".into(),
                primary: "primary".into(),
                fallback_chain: vec!["backup".into()],
                cooldown_seconds,
                max_retries_per_provider: 3,
                max_retries_total: 6,
            }],
            ..Config::default()
        }
    }

    fn openrouter_failure_router(
        kind: OpenRouterFailure,
        cooldown_seconds: u64,
    ) -> (Router, Arc<AtomicU32>) {
        let primary_calls = Arc::new(AtomicU32::new(0));
        let mut providers: HashMap<String, SharedProvider> = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(OpenRouterFailureProvider {
                name: "primary".into(),
                kind,
                calls: primary_calls.clone(),
            }) as SharedProvider,
        );
        providers.insert(
            "backup".to_string(),
            Arc::new(MockProvider {
                name: "backup".into(),
                fail_status: 0,
                fail_count: 0,
                call_count: AtomicU32::new(0),
            }) as SharedProvider,
        );
        (
            Router::new(
                Arc::new(openrouter_failure_config(cooldown_seconds)),
                providers,
                CooldownCache::new(),
            ),
            primary_calls,
        )
    }

    #[tokio::test]
    async fn openrouter_provider_error_advances_without_retrying_in_place() {
        let (router, primary_calls) =
            openrouter_failure_router(OpenRouterFailure::Envelope, 60);
        let model = router.find_model("m").unwrap();
        let req = dummy_request();
        let (out, attempts, served) = router.complete(model, &req).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(
            primary_calls.load(Ordering::SeqCst),
            1,
            "the same provider must not be retried in place"
        );
        match &attempts[0] {
            RouteStep::Failed {
                provider, status, ..
            } => {
                assert_eq!(provider, "primary");
                assert_eq!(*status, 400);
            }
            other => panic!("expected RouteStep::Failed, got {other:?}"),
        }
        assert!(
            !router.cooldown().is_cooling_down("primary").await,
            "a provider-side 400 is not an upstream cooldown"
        );
    }

    #[tokio::test]
    async fn openrouter_exhaustion_cools_down_and_advances() {
        let (router, primary_calls) =
            openrouter_failure_router(OpenRouterFailure::Exhausted, 60);
        let model = router.find_model("m").unwrap();
        let req = dummy_request();
        let (out, attempts, served) = router.complete(model, &req).await.unwrap();
        assert!(matches!(out, ProviderOutput::Json(_)));
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert!(attempts[0].is_upstream_failure());
        assert!(
            router.cooldown().is_cooling_down("primary").await,
            "an exhausted only list cools the provider down"
        );
    }

    #[tokio::test]
    async fn an_all_advance_chain_surfaces_failed_attempts() {
        let primary_calls = Arc::new(AtomicU32::new(0));
        let mut providers: HashMap<String, SharedProvider> = HashMap::new();
        providers.insert(
            "primary".to_string(),
            Arc::new(OpenRouterFailureProvider {
                name: "primary".into(),
                kind: OpenRouterFailure::Envelope,
                calls: primary_calls.clone(),
            }) as SharedProvider,
        );
        let mut cfg = openrouter_failure_config(60);
        cfg.models[0].fallback_chain.clear();
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap();
        match router.complete(model, &dummy_request()).await {
            Ok(_) => panic!("the only provider failed"),
            Err(ProxyError::AllProvidersFailed { attempts, .. }) => {
                assert_eq!(attempts.len(), 1);
                assert!(attempts[0].is_upstream_failure());
            }
            Err(other) => panic!("expected AllProvidersFailed, got {other:?}"),
        }
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn openrouter_provider_error_advances_before_streaming() {
        let (router, primary_calls) =
            openrouter_failure_router(OpenRouterFailure::Envelope, 60);
        let model = router.find_model("m").unwrap();
        let mut req = dummy_request();
        req.stream = true;
        let (_provider, out, attempts, _ticket) = router.stream(model, &req).await.unwrap();
        assert!(matches!(out, ProviderOutput::Stream(_)));
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert!(attempts[0].is_upstream_failure());
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    /// The provider-side shape is recognised by the **variant** the
    /// OpenRouter provider raises, never by the body text: a backend that
    /// is not OpenRouter but answers 400 with the same words keeps the
    /// ordinary handling (surface the 400, no failover).
    #[tokio::test]
    async fn a_plain_400_with_the_openrouter_body_is_not_a_provider_error() {
        let (router, primary_calls) =
            openrouter_failure_router(OpenRouterFailure::Plain400, 60);
        let model = router.find_model("m").unwrap();
        let err = match router.complete(model, &dummy_request()).await {
            Ok(_) => panic!("the 400 must surface"),
            Err(err) => err,
        };
        expect_variant!(err, ProxyError::Upstream { status, .. } => {
            assert_eq!(status, 400);
        });
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert!(
            !router.cooldown().is_cooling_down("primary").await,
            "a plain 400 is not a provider error"
        );
    }

    /// A model-unsupported phrase inside the provider's message is a
    /// stronger signal than "try the next chain entry": the provider
    /// cannot serve this model and has to be benched for it.
    #[tokio::test]
    async fn openrouter_provider_error_keeps_the_model_unsupported_bench() {
        let (router, primary_calls) =
            openrouter_failure_router(OpenRouterFailure::EnvelopeModelUnsupported, 60);
        let model = router.find_model("m").unwrap();
        let req = dummy_request();
        let (_out, attempts, served) = router.complete(model, &req).await.unwrap();
        assert_eq!(served.as_deref(), Some("backup"));
        // Model-unsupported is not retried in place (the same rule as a
        // plain 400): the provider is benched once and the chain advances.
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert_eq!(attempts.len(), 1);
        assert!(attempts.iter().all(|s| s.is_upstream_failure()));
        let active = router.cooldown().active().await;
        let (_, status, remaining) = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("a model the provider cannot serve keeps its bench");
        assert_eq!(*status, 400);
        assert!(
            *remaining > Duration::from_secs(58) && *remaining <= Duration::from_secs(60),
            "model-unsupported stays at the fixed 60 s bench, got {remaining:?}"
        );
    }

    /// A transient failure remembered in the deferred pending cooldown
    /// must not be written a second time when the in-place retry returns
    /// an exhausted OpenRouter `only` list: one failure, one bench, and
    /// the terminal error's status owns the deadline.
    #[tokio::test]
    async fn openrouter_exhausted_after_transient_retry_writes_one_bench() {
        let primary = Arc::new(FailSequenceProvider {
            name: "primary".into(),
            errors: std::sync::Mutex::new(std::collections::VecDeque::from(vec![
                ProxyError::Upstream {
                    status: 502,
                    body: "bad gateway".into(),
                    recovery: None,
                },
                ProxyError::OpenRouterProvidersExhausted {
                    status: 400,
                    body: "all candidates failed".into(),
                    recovery: None,
                },
            ])),
            call_count: AtomicU32::new(0),
        });
        let calls = primary.clone();
        let router = build_custom_router(
            vec![primary as SharedProvider, healthy_mock("backup") as SharedProvider],
            60,
            120,
            3,
        );
        let model = router.find_model("m").unwrap();
        let (_out, attempts, served) = router.complete(model, &dummy_request()).await.unwrap();
        assert_eq!(served.as_deref(), Some("backup"));
        assert_eq!(calls.call_count.load(Ordering::SeqCst), 2, "one transient retry only");
        assert_eq!(attempts.len(), 2);
        let active = router.cooldown().active().await;
        let (_, status, remaining) = active
            .iter()
            .find(|(name, _, _)| name == "primary")
            .expect("the exhausted provider must be benched");
        assert_eq!(
            *status, 400,
            "the exhausted failure's status owns the deadline"
        );
        assert!(
            *remaining > Duration::from_secs(58) && *remaining <= Duration::from_secs(60),
            "expected the 60 s model cooldown, got {remaining:?}"
        );
    }

    enum ScriptOut {
        Text(String),
        NoText,
        Stream,
        Fail500,
        FailStatus(u16),
    }

    /// A provider whose non-streaming replies are scripted per call, for
    /// exercising the classifier's success and shape-mismatch branches.
    struct ScriptedProvider {
        name: String,
        outputs: std::sync::Mutex<std::collections::VecDeque<ScriptOut>>,
        call_count: AtomicU32,
        delay: Duration,
    }

    impl ScriptedProvider {
        fn new(name: &str, outputs: Vec<ScriptOut>, delay: Duration) -> Self {
            Self {
                name: name.into(),
                outputs: std::sync::Mutex::new(outputs.into()),
                call_count: AtomicU32::new(0),
                delay,
            }
        }
    }

    #[async_trait]
    impl Provider for ScriptedProvider {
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
            self.call_count.fetch_add(1, Ordering::SeqCst);
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            let out = self
                .outputs
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(ScriptOut::Text("ok".into()));
            match out {
                ScriptOut::Text(text) => Ok(ProviderOutput::Json(serde_json::json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                    "model": "m",
                    "stop_reason": "end_turn",
                    "stop_sequence": null,
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))),
                ScriptOut::NoText => Ok(ProviderOutput::Json(serde_json::json!({
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "hmm"}],
                    "model": "m",
                    "stop_reason": "end_turn",
                    "stop_sequence": null,
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }))),
                ScriptOut::Stream => Ok(ProviderOutput::Stream(Box::new(stream::empty()))),
                ScriptOut::Fail500 => Err(ProxyError::Upstream {
                    status: 500,
                    body: "upstream failed".into(),
                    recovery: None,
                }),
                ScriptOut::FailStatus(status) => Err(ProxyError::Upstream {
                    status,
                    body: "scripted failure".into(),
                    recovery: None,
                }),
            }
        }

        async fn stream(
            &self,
            _req: &MessagesRequest,
            _model_rewrite: &HashMap<String, String>,
        ) -> Result<ProviderOutput> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Ok(ProviderOutput::Stream(Box::new(stream::empty())))
        }
    }

    fn classifier_provider(name: &str, rate_limit: Option<RateLimitConfig>) -> ProviderConfig {
        ProviderConfig::OpenaiCompat {
            auto_mode_model: Some("judge".into()),
            name: name.into(),
            api_key: secret_string("k"),
            api_base: "http://x".into(),
            model_rewrite: Default::default(),
            use_proxy: false,
            provider_routing: None,
            reasoning_echo: false,
            user_agent: None,
            referer: None,
            headers: std::collections::BTreeMap::new(),
            rate_limit,
        }
    }

    fn classifier_router(
        provider_cfgs: Vec<ProviderConfig>,
        chain: Vec<&str>,
        providers: HashMap<String, SharedProvider>,
    ) -> (Router, ModelConfig) {
        let cfg = Config {
            server: Default::default(),
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: provider_cfgs,
            models: vec![ModelConfig {
                name: "m".into(),
                primary: chain[0].into(),
                fallback_chain: chain.iter().skip(1).map(|s| s.to_string()).collect(),
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 5,
            }],
            ..Config::default()
        };
        let router = Router::new(Arc::new(cfg), providers, CooldownCache::new());
        let model = router.find_model("m").unwrap().clone();
        (router, model)
    }

    #[tokio::test]
    async fn auto_mode_classify_skips_cooling_missing_and_unconfigured_providers() {
        let cooling = Arc::new(ScriptedProvider::new("cooling", vec![], Duration::ZERO));
        let other = Arc::new(ScriptedProvider::new("other", vec![], Duration::ZERO));
        let mut providers = HashMap::new();
        providers.insert("cooling".to_string(), cooling.clone() as SharedProvider);
        providers.insert("other".to_string(), other.clone() as SharedProvider);
        let mut other_cfg = classifier_provider("other", None);
        if let ProviderConfig::OpenaiCompat { auto_mode_model, .. } = &mut other_cfg {
            *auto_mode_model = None;
        }
        let (router, model) = classifier_router(
            vec![
                classifier_provider("cooling", None),
                classifier_provider("missing", None),
                other_cfg,
            ],
            vec!["cooling", "missing", "other"],
            providers,
        );
        router
            .cooldown()
            .mark_cooldown("cooling", Duration::from_secs(60), 429, "test")
            .await;
        let result = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(cooling.call_count.load(Ordering::SeqCst), 0);
        assert_eq!(other.call_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn auto_mode_classify_stops_before_starting_when_deadline_already_passed() {
        let p = Arc::new(ScriptedProvider::new("p", vec![], Duration::ZERO));
        let mut providers = HashMap::new();
        providers.insert("p".to_string(), p.clone() as SharedProvider);
        let (router, model) =
            classifier_router(vec![classifier_provider("p", None)], vec!["p"], providers);
        let result = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() - Duration::from_secs(1),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(p.call_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn auto_mode_classify_throttled_locally_returns_none_without_calling() {
        let capture = crate::tracing_capture::TracingCapture::install();
        let p = Arc::new(ScriptedProvider::new("p", vec![], Duration::ZERO));
        let mut providers = HashMap::new();
        providers.insert("p".to_string(), p.clone() as SharedProvider);
        let limit = RateLimitConfig {
            rpm: None,
            tpm: Some(1),
            max_concurrency: None,
            max_wait_ms: Some(0),
        };
        let (router, model) = classifier_router(
            vec![classifier_provider("p", Some(limit))],
            vec!["p"],
            providers,
        );
        let result = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(p.call_count.load(Ordering::SeqCst), 0);
        let log = capture.take();
        assert!(
            log.contains("auto mode classifier: provider locally throttled; skipping"),
            "expected the throttle debug line, got:\n{log}"
        );
        assert!(log.contains("eta_ms=0"), "expected the throttle eta: {log}");
    }

    #[tokio::test]
    async fn auto_mode_classify_waiting_for_concurrency_respects_deadline() {
        let p = Arc::new(ScriptedProvider::new(
            "p",
            vec![],
            Duration::from_millis(150),
        ));
        let mut providers = HashMap::new();
        providers.insert("p".to_string(), p.clone() as SharedProvider);
        let limit = RateLimitConfig {
            rpm: None,
            tpm: None,
            max_concurrency: Some(1),
            max_wait_ms: Some(5000),
        };
        let (router, model) = classifier_router(
            vec![classifier_provider("p", Some(limit))],
            vec!["p"],
            providers,
        );
        let router = Arc::new(router);
        let first = {
            let router = router.clone();
            let model = model.clone();
            tokio::spawn(async move {
                router
                    .auto_mode_classify(
                        &model,
                        &dummy_request(),
                        std::time::Instant::now() + Duration::from_secs(5),
                    )
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        let second = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_millis(20),
            )
            .await;
        assert!(second.is_none());
        let first = first.await.unwrap();
        assert!(first.is_some());
        assert_eq!(p.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn auto_mode_classify_times_out_a_slow_classifier_call() {
        let p = Arc::new(ScriptedProvider::new(
            "p",
            vec![],
            Duration::from_millis(200),
        ));
        let mut providers = HashMap::new();
        providers.insert("p".to_string(), p.clone() as SharedProvider);
        let (router, model) =
            classifier_router(vec![classifier_provider("p", None)], vec!["p"], providers);
        let result = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_millis(20),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(p.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn auto_mode_classify_rejects_json_without_text_content() {
        let p = Arc::new(ScriptedProvider::new(
            "p",
            vec![ScriptOut::NoText],
            Duration::ZERO,
        ));
        let mut providers = HashMap::new();
        providers.insert("p".to_string(), p.clone() as SharedProvider);
        let (router, model) =
            classifier_router(vec![classifier_provider("p", None)], vec!["p"], providers);
        let result = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(p.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn auto_mode_classify_rejects_stream_output() {
        let p = Arc::new(ScriptedProvider::new(
            "p",
            vec![ScriptOut::Stream],
            Duration::ZERO,
        ));
        let mut providers = HashMap::new();
        providers.insert("p".to_string(), p.clone() as SharedProvider);
        let (router, model) =
            classifier_router(vec![classifier_provider("p", None)], vec!["p"], providers);
        let result = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await;
        assert!(result.is_none());
        assert_eq!(p.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn auto_mode_classify_advances_after_413_abort_without_cooldown() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![ScriptOut::FailStatus(413)],
            Duration::ZERO,
        ));
        let backup = Arc::new(ScriptedProvider::new(
            "backup",
            vec![ScriptOut::Text("ok".into())],
            Duration::ZERO,
        ));
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary.clone() as SharedProvider);
        providers.insert("backup".to_string(), backup.clone() as SharedProvider);
        let (router, model) = classifier_router(
            vec![
                classifier_provider("primary", None),
                classifier_provider("backup", None),
            ],
            vec!["primary", "backup"],
            providers,
        );
        let call = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await
            .expect("backup answers after the deterministic abort");
        assert_eq!(call.text, "ok");
        assert_eq!(primary.call_count.load(Ordering::SeqCst), 1);
        assert_eq!(backup.call_count.load(Ordering::SeqCst), 1);
        assert!(!router.cooldown().is_cooling_down("primary").await);
    }

    #[tokio::test]
    async fn auto_mode_classify_returns_success_after_an_earlier_failure() {
        let fail = Arc::new(ScriptedProvider::new(
            "fail",
            vec![ScriptOut::Fail500],
            Duration::ZERO,
        ));
        let ok = Arc::new(ScriptedProvider::new(
            "ok",
            vec![ScriptOut::Text("not_flagged".into())],
            Duration::ZERO,
        ));
        let mut providers = HashMap::new();
        providers.insert("fail".to_string(), fail.clone() as SharedProvider);
        providers.insert("ok".to_string(), ok.clone() as SharedProvider);
        let (router, model) = classifier_router(
            vec![
                classifier_provider("fail", None),
                classifier_provider("ok", None),
            ],
            vec!["fail", "ok"],
            providers,
        );
        let call = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await
            .expect("second provider answers");
        assert_eq!(call.text, "not_flagged");
        assert_eq!(fail.call_count.load(Ordering::SeqCst), 1);
        assert_eq!(ok.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn auto_mode_classify_terminal_warn_names_failed_and_rejected_providers() {
        let capture = crate::tracing_capture::TracingCapture::install();
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![ScriptOut::Fail500],
            Duration::ZERO,
        ));
        let backup = Arc::new(ScriptedProvider::new(
            "backup",
            vec![ScriptOut::FailStatus(413)],
            Duration::ZERO,
        ));
        let mut providers = HashMap::new();
        providers.insert("primary".to_string(), primary.clone() as SharedProvider);
        providers.insert("backup".to_string(), backup.clone() as SharedProvider);
        let (router, model) = classifier_router(
            vec![
                classifier_provider("primary", None),
                classifier_provider("backup", None),
            ],
            vec!["primary", "backup"],
            providers,
        );
        let result = router
            .auto_mode_classify(
                &model,
                &dummy_request(),
                std::time::Instant::now() + Duration::from_secs(10),
            )
            .await;
        assert!(result.is_none());
        let log = capture.take();
        assert!(
            log.contains(
                "auto mode classifier: no eligible provider produced a verdict"
            ),
            "expected the terminal WARN, got:\n{log}"
        );
        assert!(log.contains("attempts=1"), "{log}");
        assert!(log.contains("failed_providers=primary:500"), "{log}");
        assert!(
            log.contains(
                "backup:rejected(upstream error: status=413, body=scripted failure)"
            ),
            "rejected provider detail missing: {log}"
        );
        assert!(
            log.contains(
                "last_error=upstream error: status=413, body=scripted failure"
            ),
            "last error missing: {log}"
        );
    }
}
