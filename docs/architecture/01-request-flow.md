# 1. Request flow details

Part of the [architecture index](../architecture.md).


### `/v1/messages`

```
auth middleware (shared bearer token, optional via server.api_key)
 → AppJson<MessagesRequest> extractor (src/extractor.rs)
 → messages_handler (src/server.rs)
    → Router::find_model(model) → ModelConfig { primary, fallback_chain, cooldown, retries }
    → stream? Router::stream : Router::complete (src/router.rs)
       → for each provider in chain (skip cooling down / can't serve model)
          → provider.complete|stream(req, model_rewrite)
             → gateway? encode-first endpoint: anthropic → openai_responses → openai_chat
             → conversion to the endpoint's native format
             → reqwest call (proxied or direct shared client)
             → conversion back to Anthropic shape
       → on cooldownable error: record attempt, cooldown provider, next in chain
    → Anthropic JSON response, or SSE stream
```

The response carries `x-llmproxy-failed-providers` (e.g.
`copilot:429,deepseek:500`; a transport failure has no HTTP status and appears
as `provider:0`) when fallback happened, and `server.rs` emits an Anthropic
`event: error` SSE chunk on mid-stream upstream failure so clients don't see a
truncated 200.

### Streaming bookkeeping

`ChatMappedStream` owns the Chat streaming lifecycle: it scans for the
`include_usage` chunk (`ChatUsageScanner` in `src/usage.rs`), settles the
rate-limit ticket, records the usage row, and on a mid-stream transport failure
appends one `data: {"error":…}` chunk (no `[DONE]`) — the shape OpenAI SDKs
raise on. A transport error after `[DONE]` ends cleanly. `PassthroughErrorScrub`
(shared with the Responses passthrough) hides upstream error wording when
`expose_upstream_details=false`.

### Fallback semantics

Cooldownable = 429/401/408/404/5xx/402 (402 = quota exhaustion), plus **transport
failures** (`ProxyError::Http`: DNS, refused connection, TLS, timeout) — the
upstream never answered, which is what the chain exists for. A transport failure
is recorded as status `0` in the attempt log and in `x-llmproxy-failed-providers`
(there is no HTTP response), cooled with the 5 s backoff baseline (doubling per
consecutive failure and capped at `cooldown_max_backoff_seconds` when there is no
recovery hint), and renders as 502 on
every route. The `Http` Display and the cooldown reason walk reqwest's `source()`
chain (`error::transport_failure_message`) so they name the real fault and the
endpoint — `upstream transport failure to api.example.com: Connection refused
(os error 111)` — instead of reqwest's reason-free "error sending request for
url (…)", which the log's URL redaction used to reduce to `for url ( )`. The
path, query and userinfo stay out of the message, and the log's redaction
(`util::summarize_for_log`) keeps a URL's `scheme://host` while stripping
path/query/userinfo (HTML `src=`/`href=`/`url(...)` attribute URLs are still
stripped whole), so a bare URL in a logged body still names its domain.

### Recovery hints and exponential backoff

Every upstream error that enters cooldown first looks for an explicit recovery
time in the response headers and error body (`src/cooldown_hints.rs`):

- **Generic headers, any status**: `retry-after-ms` and `retry-after` (seconds
  or an HTTP-date).
- **Rate-limit headers, quota-class statuses only** (402/403/429/451): any
  header whose name contains both `ratelimit` and `reset` (relative seconds,
  Unix seconds/milliseconds, RFC 3339 or IMF-fixdate timestamps, or a compound
  duration such as `6m0s`; ignored when the matching `*-status` header says the
  limit is not reached), plus the JSON keys `resets_at` / `reset_at` /
  `resets_in_seconds` / `retry_after` / `retry_after_seconds` / `retry_after_ms`
  anywhere in the body.
- **Free text, quota-class statuses only**: phrases such as `resets in 4h 57m`
  or `try again in 5 minutes` are only read from JSON string fields whose key
  looks like a message (`message`, `msg`, `error`, `detail`, `reason`,
  `description`, `error_description`), or from a non-JSON body prefix of 64 KiB.
  Text-derived relative delays are capped at 7 days.

Relative delays must be positive, fractional durations are supported
(`1.5 seconds`, `2m59.56s`), absolute times must be in the future and no more
than 31 days away, and the latest valid candidate wins. Extraction is silent on
failure; header values are never logged, while error bodies may still appear
in the WARN reason (truncated and URL-redacted via
`util::summarize_for_log`) and in client responses according to
`expose_upstream_details`.

Without an explicit recovery time the delay backs off exponentially per
consecutive failure: `base_ttl * 2^(consecutive_failures - 1)`, capped at the
global `cooldown_max_backoff_seconds` (default 14400s; the cap never shrinks
below `base_ttl`). `base_ttl` keeps the existing classification: 402/429 and the
System One route's 403/451 use `model.cooldown_seconds`, every other cooldownable
error (5xx, transport failures) uses 5s. An explicit recovery delay is used
verbatim and is not truncated by the backoff cap. An active `until` is only ever
extended, never shortened; a later failure that does not extend the deadline
leaves both `until` and `status` untouched, and a failure arriving while the
provider is already benched does not advance the consecutive-failure counter.
Expired entries keep their failure count, and `mark_success` zeroes it, so an
in-place retry that eventually succeeds leaves no cooldown. A 400/404 matching
`is_model_unsupported` stays a fixed 60s and neither counts toward nor advances
the backoff counter. The WARN log carries `cooldown_source`
(`header`/`body`/`backoff`), `consecutive_failures` and the final
`duration_secs`.

A failure's cooldown is **deferred** (`PendingCooldown` in
`AttemptOutcome::Recorded`) and written only when the request gives up on the
provider — retries exhausted, a local throttle ended them, or the chain
advances — so a transient 5xx followed by a successful in-place retry does not
leave a healthy provider benched for the TTL.

400s surface to the client unless `is_model_unsupported` matches; 413/415/422
are deterministic client faults and always abort locally (no cooldown, no
failover) on all five dispatch paths. `is_model_unsupported` is restricted to
400/404 and requires the failure phrase to name the model (`model_not_*`, "model
not found", "the requested model is not supported", DeepSeek's "supported API
model names … but you passed", Copilot's endpoint rejection) — a bare `"model"`
substring, a quoted JSON key or a FastAPI 422 field echo is not a match. Retry
caps: `max_retries_per_provider`, `max_retries_total`. No retry once streaming
starts.

**Quota-class failures are not retried in place.** A 402/429 (plus the
route-local sticky set — System One's 403/451), any error that carries an
explicit recovery hint, and the `is_model_unsupported` rule all say the same
thing: asking this provider again right now cannot succeed. The account is out
of quota, the upstream named the time it will accept traffic again, or it does
not carry the model at all. The router records the failure, benches the
provider and hands the request to the next chain entry instead of spending the
in-place retry budget — the retry could only burn the client's latency.
Transient failures (5xx, transport errors) keep the ordinary in-place retry.

### A 200 JSON body on a streaming call is an upstream error, not a stream

Copilot (unknown models) and several DeepSeek-style gateways answer `stream:
true` with HTTP 200 plus a `{"error":…}` body. Forwarding those bytes as SSE
hides the failure: the client gets an empty/malformed stream and the chain never
falls back.

**All** streaming entry points — including the Messages route's three providers
(`anthropic` passthrough, `openai_compat`'s `OpenAiSseToAnthropic`,
`openai_responses`) and `openai_compat`/`github_copilot`'s Chat passthrough —
run the response through `providers::reject_json_stream`, which turns an
explicit `application/json` 200 into `ProxyError::Upstream` (400 for an error
envelope, 502 for other JSON; an envelope requires a **non-null** `error`,
because a spec-valid non-streamed `Response` carries `"error": null` and must
not be mistaken for one); a real SSE response passes untouched.

The non-streaming twins share the rule: `anthropic::complete` and
`openai_responses::complete` classify a 200 body with a non-null error object as
`Upstream{400}` before parsing (`openai_compat::complete` already did), so an
envelope is neither forwarded as a message nor flattened into a
`ProxyError::Json` 500.

### OpenRouter provider-side errors

OpenRouter's wrapper for "the routed provider rejected this request" is a 400
(or a 200 error envelope) shaped:

```json
{"error":{"message":"Provider returned error","code":…},
 "metadata":{"provider_name":…,"raw":…},
 "request_id":"gen-…"}
```

It is not OpenRouter's own schema validation and not our client's fault, so the
same body may succeed elsewhere.

- Detection is an **exact** message match plus a `gen-` request id
  (`providers::is_openrouter_provider_error_body`), never a substring.
- With `provider_routing.only` configured, the `anthropic` provider removes the
  named provider from the outbound `provider.only` (case-insensitive;
  `sort`/`zdr`/`allow_fallbacks`/soft hints and every other routing field are
  preserved byte for byte) and re-sends, bounded by the list length — no
  separate retry constant.
- No matching entry, or no `only` block, means no local retry.
- When the last candidate is removed the provider returns
  `ProxyError::OpenRouterProvidersExhausted` (502 to the client).
- The router records `RouteStep::Failed` for both shapes and returns
  `AttemptOutcome::Advance`: **no in-place retry and no cooldown** for the plain
  provider-error 400 (the provider is healthy for other requests), while the
  exhausted variant benches the provider starting at `model.cooldown_seconds`
  (the hint when one is present, otherwise exponential backoff; the deployment
  configures 300s) so `only` resets automatically after the cooldown.
- The exhausted variant is recorded through the same deferred `PendingCooldown`
  path as other failures, so a transient retry that ends in exhaustion still
  writes exactly one bench.

Both OpenRouter provider-side error shapes are **not retried in place**: the
plain error advances the chain without a bench, and the exhausted variant
benches and advances.
- One structured WARN per provider-side error names the OpenRouter provider, the
  generation id and the innermost embedded provider message, so the raw
  Cloudflare pydantic text is never lost again.
