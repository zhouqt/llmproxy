# 8. Config semantics

Part of the [architecture index](../architecture.md).


### Field-omission is correctness

Providers serialize the full typed request struct (`.json(&req)`); every
optional field carries `skip_serializing_if = "Option::is_none"`. Absence vs.
presence on the wire matters: `prompt_cache_key`/`prompt_cache_retention`,
`reasoning_effort`, `reasoning`, `max_tokens` vs `max_completion_tokens` (GPT-5
family) are all gated this way. Tests assert presence AND absence
(`body_partial_json` + a `JsonFieldAbsent` matcher).

### YAML parsing semantics are pinned

Config parsing goes through `serde-saphyr` (pure Rust; it replaced the archived
`serde_yaml` → `unsafe-libyaml` chain, RUSTSEC-2024-0449). `Config::parse` and
the `secrets:` pre-pass both call `yaml_options()` in `src/config.rs`, which
restores three behaviors `serde-saphyr` does not default to:

- duplicate keys keep the **last** value (`config.example.yaml` promises this
  for `model_rewrite` entries and repeated fields in one block)
- YAML merge keys (`<<`) stay **ordinary keys** instead of being expanded
  (expansion would let one mapping silently inject fields into another)
- `with_snippet = false` keeps source lines out of parse errors — a syntax error
  next to an `api_key:` line must never echo the secret into the startup log

`serde-saphyr` has no generic `Value`/`from_value`; the `secrets:` pre-pass
parses into `serde_json::Value`.

### effort propagation

`output_config.effort` (explicit) or `thinking.budget_tokens` (derived:
≥8000→high, ≥2000→medium, else low) → `reasoning_effort` on Chat Completions,
`reasoning: {type:"enabled", effort}` on Responses. Passthrough forwards
`output_config`/`thinking` verbatim. Known gaps remain for
provider-specific effort forwarding.

### `thinking_when_absent`

`anthropic` provider only; `disabled` (default) | `omit` | `effort_low`.

- `disabled` injects `thinking:{type:"disabled"}` when the client request has no
  `thinking` field, so third-party compat backends don't default to reasoning.
  The feature is on by default; `omit` keeps the wire byte-identical and is the
  per-provider opt-out.
- `effort_low` sends no `thinking` and injects `output_config:{effort:"low"}`
  only when **both** `thinking` and `output_config` are absent — for upstreams
  that force thinking on at default effort `max` and 400 on `disabled` (MiniMax
  M3.1-Flash; drops classifier latency from ~20s to ~3s).

The trigger is strictly *absence* — `adaptive` (what Claude Code's main request
sends) passes through untouched. If upstream 400s and the error blames the
injected parameter (`thinking`, or `output_config`/`effort`), that field is
dropped and retried once (stream is safe: 400 precedes SSE bytes).

OpenAI-family providers need a different mechanism (`reasoning_effort:"none"`)
and do not support this key.

### Anthropic passthrough thinking retry

`complete()` strips thinking blocks and retries **once** on the cross-model
"must be passed back" 400 (only when history has a thinking block). `stream()`
never retries that class — once SSE flows, retrying would double-emit to the
client; it surfaces a friendly `thinking_not_supported` error instead, carried
by the dedicated `ProxyError::ThinkingNotSupported` variant. That variant
renders as a 400 with the same Anthropic envelope but takes no part in cooldown
or `is_model_unsupported` — routing it as `Upstream{400}` used to cool the
provider for 60 s and fail over, so the client never saw the guidance.

### `cooldown_max_backoff_seconds`

Optional top-level global setting, default 14400 (4 hours), must be greater
than 0 (`0` is a startup config error). It only caps the exponential backoff
used when no explicit recovery time is available; a valid recovery time given
by the upstream in a response header or error body is never truncated by this
cap (up to 31 days is accepted). There is no per-provider override. Details:
§1.

### `max_request_bytes`

Maximum **inbound** request body, default 32 MiB.

axum's stock `DefaultBodyLimit` is 2 MiB and every extractor built on `Bytes`
(including `Json`) honours it — so a long Claude Code session used to be
rejected by the proxy itself, before it reached any provider, with a 400 that
said nothing useful and *nothing at all in the log* (the handler's log line is
downstream of the extractor; axum's own rejection event is TRACE-level under
`axum::rejection`).

The limit is applied as axum's `DefaultBodyLimit::max()` on the `/v1` routes,
with the number carried alongside it as the `InboundBodyLimit` request extension
so the extractor can name it. Over the limit → **413**
(`ProxyError::PayloadTooLarge`), not 400; the auth middleware still runs first,
so an unauthenticated oversize body is a 401.

**`0` is not "unlimited"** — axum has no numeric unlimited mode
(`Limited::new(body, 0)` rejects every body carrying data) and `0` is a startup
config error. There is deliberately no unlimited setting: an unbounded body is
an unbounded-memory target for anyone holding the bearer token.

### `model_rewrite`

Maps incoming Claude names → upstream names. **Non-empty table = explicit
allow-list** (`can_serve_model`); the router skips a provider for names not in
the table rather than forwarding an unmapped name and getting a misleading 400.
Empty table = pass any name verbatim.

### `/v1/models` vs `/admin/models`

`/v1/models` is the routing view; `/admin/models` is the catalog view.

`/v1/models` aggregates the static `config.models` entries with every provider's
`list_models()` result, dedupes by id (routing priority: chain primary first),
then **drops every id the router cannot dispatch**. This filter is load-bearing
because the two sources use different namespaces: a provider catalog reports
**upstream ids** — the *values* of `model_rewrite` — while `Router::find_model`
dispatches on the client-facing `config.models[*].name` (the rewrite *keys*).
The two differ whenever a rewrite is configured, so an unfiltered catalog would
advertise names (e.g. `deepseek-v4-pro`) that `/v1/messages` and `/v1/responses`
answer with 400 `unknown model`.

`/admin/models` is the un-deduplicated per-provider catalog (upstream ids
included) — that is the endpoint for "what does this provider actually offer",
and it is also where to confirm Copilot's advertised model ids.

### `provider_routing`

Optional OpenRouter routing block (`only` / `ignore` / `sort` / `order` /
`allow_fallbacks` / `require_parameters` / `data_collection` / `zdr` /
`enforce_distillable_text` / `quantizations` / `max_price` /
`preferred_min_throughput` / `preferred_max_latency`), serialized verbatim into
the upstream `provider` request object (`ProviderPreferences`). Only when the
provider's `api_base` resolves to `openrouter.ai` (case-insensitive,
`*.openrouter.ai` subdomains included); on any other backend the block is
ignored with a one-shot startup warning, since strict Anthropic-compat /
OpenAI-compat backends like DeepSeek would 400 on the unknown top-level field.

Available on both `openai_compat` and `anthropic` provider types; injected
before any retry loop so it survives strip-think / strip-reasoning passes.

The block **replaced** the former top-level `provider_allow` / `provider_ignore`
keys (no alias: a stale config refuses to start); `only`/`ignore` are
OpenRouter's own keywords.

Startup errors: an empty block, an empty list, a blank/duplicate slug,
`sort`+`order` together, and a non-positive/non-finite `max_price`/`preferred_*`
value.

**Operational caveats:**

- `only` is a hard ceiling and every hard filter can empty the candidate set →
  503, which `is_cooldownable()` treats as a provider cooldown (5 s baseline,
  exponentially backing off per consecutive failure up to
  `cooldown_max_backoff_seconds` when there is no recovery hint),
  so a mistyped slug silently routes the request elsewhere; the router logs a
  WARN when a 503 comes from a provider carrying a routing block.
- `sort` disables OpenRouter's load balancing ("the top-ranked endpoint gets
  every request").
- A *base* slug (`deepinfra`) matches every endpoint variant (`deepinfra/turbo`).
- `max_price` is USD per **million** tokens (strings, forwarded verbatim);
  `preferred_*` are soft hints (latency in seconds).
- A *client-supplied* `provider` object is overridden by the config one — the
  config is the operator's policy.

### `rate_limit`

Optional per-provider client-side pacing block (all six provider types): `rpm` /
`tpm` / `max_concurrency` / `max_wait_ms` (default 2000, `0` = never wait,
ceiling 600000). At least one of the three pacing knobs is required; `0` on any
knob is a config error. See §6 for the accounting semantics.

The purpose is to keep the upstream from ever seeing a limit-violating request,
so the 429 → cooldown → fallback cascade never starts. Example: MiniMax Token
Plan paid tier is 200 rpm / 10M tpm → set `rpm: 190 / tpm: 9500000`.

### `type: systemone`

A Jev / TypeSafe System One endpoint (`POST {api_base}/systemone`). `api_key`
required, `api_base` defaults to `https://api.typesafe.ai/v1` (explicitly empty
is a startup error), `model_rewrite` is the usual allow-list, and the
identity/rate-limit knobs behave as on the other types. It serves
`/v1/systemone` only; on `/v1/messages` it returns a clear 400 (the Messages
chain has no protocol-skip path), while `/v1/responses` and
`/v1/chat/completions` treat it as a protocol skip. `model` is required on the
wire (the official OpenAPI and both SDKs require/send it). Multipart and
compressed request bodies are not supported (see §4).

### `type: gateway`

One provider entry for one upstream account that exposes up to four
endpoints (`anthropic`, `openai_chat`, `openai_responses`, `systemone`).
Endpoints are declared flat, one URL per dialect (`anthropic: <url>`) with an
optional `<endpoint>_api_key` override and the provider-level `api_key` as
the default credential. Every LLM route is served by every configured LLM
dialect, encode-first; see §5.

### `server.expose_upstream_details`

Default `true`. It decides what a *client* sees when an upstream fails:

- `true` passes the upstream body through and names the failing backends in
  `x-llmproxy-failed-providers` (today's behaviour, byte for byte)
- `false` replaces both with generic wording

"Both" is wider than the response body: it also covers the `event: error` frames
the SSE adapters synthesise from an upstream error object
(`OpenAiSseToAnthropic`'s error branch — which recognises every in-stream shape:
nested object, bare `{"error":"…"}` string, top-level `{"type":"error"}` and
vLLM's `{"object":"error"}` — and `ResponsesStreamTranslator`'s
`response.failed`/`error` frames — those frames never reach
`format_stream_error()`, so the flag is threaded into the adapters themselves),
**and** the Anthropic provider's own passthrough stream, whose `event: error`
frames are `Ok(bytes)` that never reach the server's error rendering: the
provider carries the flag and wraps its stream in `PassthroughErrorScrub` when
details are hidden, which recognises the Anthropic envelope and rewrites only
`error.message` (keeping `error.type` and the frame's schema intact), and the
error variants that only *carry* upstream text (`ProxyError::UpstreamText` /
`Http` / `Internal`).

On the passthrough Responses and Chat streams, `PassthroughErrorScrub`
identifies an error frame by its nested `error` object or by its `event:` line
(not only by a top-level `type`) and rewrites the nested message/code as well as
the flattened top-level copy, dropping `param`.

On the `/v1/responses` route the flag is carried by `OpenAiError` itself: it
genericises the wording and gates the `x-llmproxy-failed-providers` header, but
never rewrites an `Internal` 500 into a 502 (the Anthropic-shaped
`without_upstream_details` is not reused there). `ProxyError::Other` is by
contract client-side wording and stays readable.

The operator keeps the full detail in the logs and in `/admin/usage` either way.

### Provider names are header-safe

A provider name ends up in the `x-llmproxy-failed-providers` header, so
`Config::validate` restricts names to ASCII letters, digits, `.`, `_` and `-` —
a name that is not a legal HTTP header value is a config error, not a
request-time panic.

### `/admin/status` contract

`ProviderHealth` is deliberately binary (`available`/`cooling_down`) and reflects
in-memory cooldown state only — it never probes upstreams. Consumed by a Claude
Code statusline hook; keep shape backwards-compatible.
