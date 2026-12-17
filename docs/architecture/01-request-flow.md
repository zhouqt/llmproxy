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
             → gateway? anthropic side natively, else the OpenAI side's converter
             → conversion to provider-native format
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
(there is no HTTP response), cooled with the 5 s backoff baseline（无恢复提示时
连续失败逐次翻倍，上限为 `cooldown_max_backoff_seconds`），and renders as 502 on
every route. The `Http` Display and the cooldown reason walk reqwest's `source()`
chain (`error::transport_failure_message`) so they name the real fault and the
endpoint — `upstream transport failure to api.example.com: Connection refused
(os error 111)` — instead of reqwest's reason-free "error sending request for
url (…)", which the log's URL redaction used to reduce to `for url ( )`. The
path, query and userinfo stay out of the message, and the log's redaction
(`util::summarize_for_log`) keeps a URL's `scheme://host` while stripping
path/query/userinfo (HTML `src=`/`href=`/`url(...)` attribute URLs are still
stripped whole), so a bare URL in a logged body still names its domain.

### 恢复信号与指数退避

每条会进入 cooldown 的上游错误都先尝试从响应头和错误正文提取明确的恢复时间
（`src/cooldown_hints.rs`）：`retry-after-ms`、`retry-after`（秒或 HTTP-date）、
名称同时含 `ratelimit` 与 `reset` 的头（相对秒、Unix 秒/毫秒、`6m0s` 之类的复合时长；
若对应 `*-status` 表示未受限则忽略），以及 JSON 键 `resets_at` / `reset_at` /
`resets_in_seconds` / `retry_after` / `retry_after_seconds` / `retry_after_ms` 和
前 64 KiB 正文中的 `resets in 4h 57m`、`try again in 5 minutes` 等文本。相对时长须大于 0，
绝对时间须晚于当前且不超过 31 天；多个有效候选取最晚时间。提取失败静默回退，原始头值或
正文不会写入日志或客户端响应。

没有明确恢复时间时按连续失败次数指数退避：`base_ttl * 2^(consecutive_failures - 1)`，
上限为全局 `cooldown_max_backoff_seconds`（默认 14400 秒）。`base_ttl` 沿用现有分类：
402/429 与 System One 路由专属的 403/451 用 `model.cooldown_seconds`，其余可冷却错误
（含 5xx 与传输失败）用 5 秒。明确的恢复时间直接使用其延迟，即使超过退避上限也不截断；
已生效的 `until` 只延长不缩短。过期 entry 保留连续失败计数，`mark_success` 成功时清零，
因此原地重试最终成功的 provider 不会留下 cooldown。400/404 命中 `is_model_unsupported`
仍是固定 60 秒，不计入也不推进退避计数。日志字段增加 `cooldown_source`
（`header`/`body`/`backoff`）、`consecutive_failures` 与最终 `duration_secs`。

A failure's cooldown is **deferred** (`PendingCooldown` in
`AttemptOutcome::Recorded`) and written only when the request gives up on the
provider — retries exhausted, a local throttle ended them, or the chain
advances — so a 429 followed by a successful in-place retry does not leave a
healthy provider benched for the TTL. The pending value carries `base_ttl`,
the optional recovery hint and the failure status; `apply_pending_cooldown`
hands it to `CooldownCache::record_failure`, which computes the final delay.

400s surface to the client unless `is_model_unsupported` matches; 413/415/422
are deterministic client faults and always abort locally (no cooldown, no
failover) on all five dispatch paths. `is_model_unsupported` is restricted to
400/404 and requires the failure phrase to name the model (`model_not_*`, "model
not found", "the requested model is not supported", DeepSeek's "supported API
model names … but you passed", Copilot's endpoint rejection) — a bare `"model"`
substring, a quoted JSON key or a FastAPI 422 field echo is not a match. Retry
caps: `max_retries_per_provider`, `max_retries_total`. No retry once streaming
starts.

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
  （有恢复提示按提示，否则指数退避；部署配置为 300 秒） so `only` resets
  automatically after the cooldown.
- One structured WARN per provider-side error names the OpenRouter provider, the
  generation id and the innermost embedded provider message, so the raw
  Cloudflare pydantic text is never lost again.
