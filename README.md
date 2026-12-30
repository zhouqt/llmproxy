# llmproxy

A Rust HTTP proxy that lets Claude Code (and any Anthropic-API-compatible
client) talk to multiple LLM providers through a single endpoint, with
automatic fallback when a provider hits its rate limit.

## Features

- **Anthropic-format in, mixed-format out**: accepts `/v1/messages` requests
  in Anthropic format, forwards to providers in their native format
  (OpenAI Chat Completions, OpenAI Responses, or Anthropic Messages),
  translates responses back.
- **Multi-provider fallback**: configure a primary plus a fallback chain per
  model. On 429 / 5xx / 401, the failing provider is cooled down
  (configurable TTL, default 5 min) and the next provider in the chain is
  tried automatically.
- **GitHub Copilot**: full OAuth device flow with token persistence and
  background refresh — no manual token copying. Auto-routes GPT-5.x
  requests to Copilot's `/v1/responses` endpoint (Copilot rejects
  `/v1/chat/completions` for GPT-5.x with `unsupported_api_for_model`).
- **OpenAI Responses API passthrough** via `type: openai_responses` for
  upstreams that expose `/v1/responses` (direct OpenAI GPT-5.x, etc.).
- **OpenAI Chat Completions inbound** via `POST /v1/chat/completions`:
  generic OpenAI SDK / chat-completions clients get a protocol-native
  passthrough to `openai_compat` and Copilot backends, with the same
  fallback, pacing and usage accounting as the other routes.
- **Jev / TypeSafe System One inbound** via `POST /v1/systemone` and
  `type: systemone` (or a gateway's `systemone:` side): decision models
  (`state` + typed questions, calibrated answers) get a protocol-native
  passthrough with the usual fallback, pacing and usage accounting.
- **Dual-protocol gateways** via `type: gateway`: one upstream account
  that exposes both an Anthropic and an OpenAI endpoint is served by the
  endpoint native to each client protocol, under one cooldown and pacing
  budget.
- **OpenRouter, MiniMax, DeepSeek, OpenCode Zen, and any other
  OpenAI-compatible endpoint** supported out of the box.
- **Per-provider proxy opt-in**: each provider declares whether it should
  route through the global SOCKS/HTTP proxy or connect directly. Useful
  when some providers are regionally blocked but others are reachable
  without a proxy. The proxy maintains exactly two shared connection
  pools (proxied + direct) so all `use_proxy: true` providers share one
  pool, and all `use_proxy: false` providers share another.
- **Single shared API key** for clients (optional).
- **Streaming** (SSE) supported end-to-end with tool-use and thinking blocks.

## Quick start

```bash
# 1. Build (or use the prebuilt binary inside the podman container)
cargo build --release

# 2. Configure
cp config.example.yaml config.yaml
# Edit config.yaml: set api_key, set provider keys (or use env vars)

# 3. Run
LLMPROXY_API_KEY=sk-local-xxx \
  OPENROUTER_API_KEY=sk-or-xxx \
  DEEPSEEK_API_KEY=sk-ds-xxx \
  MINIMAX_API_KEY=sk-mm-xxx \
  OPENCODE_API_KEY=sk-oc-xxx \
  ./target/release/llmproxy --config config.yaml
```

Point Claude Code at it:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=sk-local-xxx
claude-code "hello"
```

An OpenAI SDK client uses the same bearer token with the proxy as its
base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local-xxx")
client.chat.completions.create(
    model="claude-sonnet-4.6",
    messages=[{"role": "user", "content": "hello"}],
)
```

Or test directly:

```bash
curl -N http://127.0.0.1:8080/v1/messages \
  -H "Authorization: Bearer sk-local-xxx" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4.6",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "hi"}]
  }'
```

For full configuration field reference see `config.example.yaml`.

## API reference

All routes are mounted under the address set by `server.listen`. Routes
under `/v1/` and `/admin/` require the bearer token from `server.api_key`
(when set); `/health` is public. Errors on `/v1/messages` use the
Anthropic envelope; `/v1/responses` and `/v1/chat/completions` use the
OpenAI envelope; `/v1/systemone` uses the System One envelope
(`{"detail": …}`, with the 422 `loc/msg/type` array for body validation).

### `POST /v1/messages`

Anthropic Messages API. Accepts the same request body shape as Claude
Code's own client. The proxy translates it to whatever the chosen
provider's native format requires (Anthropic Messages or OpenAI Chat
Completions), sends it, and translates the response back.

Request body: standard Anthropic Messages shape.

```json
{
  "model": "claude-sonnet-4.6",
  "max_tokens": 1024,
  "messages": [
    {"role": "user", "content": "What is the capital of France?"}
  ],
  "stream": false,
  "system": "Be concise."
}
```

| Field         | Type      | Notes                                       |
|---------------|-----------|---------------------------------------------|
| `model`       | string    | Must match a `name` in the `models:` config block |
| `messages`    | array     | Standard Anthropic message array            |
| `max_tokens`  | integer   | Required by Anthropic's API                 |
| `stream`      | boolean   | `true` for SSE streaming, default `false`   |
| `system`      | string    | Optional system prompt                      |
| `temperature` | number    | Optional                                    |
| `tools`       | array     | Optional tool definitions                   |

**Non-streaming response** (HTTP 200): standard Anthropic Messages JSON.

```json
{
  "id": "msg_...",
  "type": "message",
  "role": "assistant",
  "content": [{"type": "text", "text": "Paris."}],
  "model": "claude-sonnet-4.6",
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 14, "output_tokens": 4}
}
```

**Streaming response** (HTTP 200, `Content-Type: text/event-stream`):
SSE stream of Anthropic events:

```
event: message_start
data: {"type":"message_start","message":{...}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Paris"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}

event: message_stop
data: {"type":"message_stop"}
```

If the upstream stream errors mid-flight, an extra `event: error` chunk is
emitted before the connection terminates so clients can distinguish a
truncation from a clean end:

```
event: error
data: {"type":"error","error":{"type":"upstream_error","message":"..."}}
```

### `POST /v1/chat/completions`

OpenAI Chat Completions API, for generic OpenAI SDK and chat-completions
clients. Every LLM provider dialect can serve it: Chat-speaking upstreams get
the client's body as-is, the other dialects receive a translated request and
their answer is translated back.

Request body: standard Chat Completions shape. `model` (must match a
`name` in the `models:` config block) and `messages` are required;
everything else is forwarded untouched on the native path.

```json
{
  "model": "claude-sonnet-4.6",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "stream": false
}
```

What the proxy patches in a native passthrough body:

- `model` through the provider's `model_rewrite` table;
- `stream` to match the entry point;
- on a streaming request only, `stream_options.include_usage: true` when
  the client did not specify it. The upstream then emits one extra final
  chunk with `choices: []` and the token usage (and `usage: null` on the
  other chunks), which is the only source for `/admin/usage` and the
  `tpm` window. Pass `stream_options: {"include_usage": false}`
  explicitly to opt out and keep the stream byte-identical.

**Non-streaming response**: on the native path, the upstream's own JSON with
`model` echoed back as the client-facing name; unmodelled upstream fields
survive verbatim. On a converted path, a Chat-shaped body built from the
upstream response. `x-llmproxy-failed-providers` is set when a fallback
happened.

**Streaming response**: on the native path, the upstream's SSE chunks
forwarded verbatim (including `data: [DONE]`); converted paths emit Chat SSE
chunks. If the transport fails mid-stream, one `data: {"error":{...}}` chunk
is appended and no `[DONE]` follows, so an OpenAI SDK raises instead of
seeing a truncated success.

Which providers serve this route:

| Provider type | Behaviour |
|---|---|
| `openai_compat` | native passthrough to `/chat/completions` |
| `github_copilot` | native passthrough to `/chat/completions` (never endpoint-negotiated) |
| `gateway` | encode-first across its endpoints: `openai_chat` → `openai_responses` → `anthropic` |
| `openai_responses` | converts Chat→Responses and Responses→Chat |
| `anthropic` | converts Chat→Messages and Messages→Chat |
| `systemone` | protocol skip |

A chain in which every provider is skipped returns HTTP 400 naming each
provider and its reason (`protocol_skip` for a provider that does not speak
LLM messages at all, `not_convertible` for a structurally unrepresentable
request). Skips never trigger a cooldown or consume retry budget. Provider-side
outbound fixes still apply to a passthrough body (e.g. Copilot's high-risk
field strip).

### `POST /v1/systemone`

Jev / TypeSafe System One API, for decision-model clients. The route is a
**protocol-native passthrough**: providers that speak System One receive the
client's body as-is, and providers that do not are skipped (never converted,
never cooled down). There is no streaming mode.

Request body: official System One shape. `model`, `state` and `questions` are
required; everything else is forwarded untouched.

```json
{
  "model": "judge",
  "state": "The customer was billed twice and wants a refund today.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which queue should own this ticket?",
      "criteria": {"billing": "Payments and refunds", "technical": "Product errors"}
    },
    "escalate": {"type": "noul", "instructions": "Does this need a human now?"},
    "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["routine", "soon", "urgent"]}
  }
}
```

What the proxy patches in a passthrough body: `model` through the provider's
`model_rewrite` table (the client-facing name must be a rewrite key when the
table is non-empty). A body with a non-empty `assets` object or a `box`
question gets `TypeSafe-Danger-Zone-Images: true` automatically; a client-sent
`TypeSafe-Danger-Zone-Long-Context: true` is forwarded. Every other field —
including `assets` and vendor extensions — survives verbatim.

**Response**: the upstream's own JSON, unmodified. Unlike the other routes,
`model` is **not** echoed back as the client-facing name: the System One field
is the model that answered (documented as the resolved versioned id, e.g.
`jev-1.14.0`), which clients log and pin thresholds against.
`x-llmproxy-failed-providers` is set when a fallback happened.

Which providers serve this route:

| Provider type | Behaviour |
|---|---|
| `systemone` | native passthrough to `/systemone` |
| `gateway` with a `systemone:` endpoint | native passthrough through that endpoint |
| every other provider | protocol skip |

A chain in which every provider is skipped returns HTTP 400 naming each
provider and its reason (`protocol_skip`). Skips never trigger a cooldown or
consume retry budget.

**Region / entitlement failures are routing events.** OpenCode Go answers
`403` when the model is unavailable in the caller's country or the workspace
has no active Go subscription, and the official API answers `451` in some
regions. On this route both advance the fallback chain (long cooldown) instead
of aborting the request.

**Limitations:**

- Multipart image requests are **not** proxied. Both official SDKs send
  `multipart/form-data` whenever assets are attached, and the JSON extractor
  rejects that with 400 — use a JSON body with base64 `assets` instead.
- A gzip/zstd-compressed request body is rejected with 400 (the official
  Python/JavaScript SDKs may compress by default; disable it with
  `TypeSafeClient(compression=False)` / `{compression: false}`).
- Errors from local validation use the upstream's 422 shape
  (`{"detail":[{"loc","msg","type"}]}`); other proxy errors use
  `{"detail": "<message>"}`.

### `POST /v1/messages/count_tokens`

Rough token estimate for a Messages-shaped request body. Useful for
budgeting before sending. The estimate is `ceil(input_chars / 4)` — fast
but approximate; not suitable for billing.

Request: same body shape as `/v1/messages` (most fields are ignored).

Response:

```json
{"input_tokens": 42}
```

### `GET /v1/models`

Lists models from the `models:` config block, in OpenAI-style envelope.

```json
{
  "object": "list",
  "data": [
    {"id": "claude-sonnet-4.6", "object": "model", "created": 0, "owned_by": "llmproxy"},
    {"id": "claude-haiku-4.6",  "object": "model", "created": 0, "owned_by": "llmproxy"}
  ]
}
```

### `POST /admin/copilot/auth`

Triggers GitHub Copilot OAuth device flow on demand. Useful for first-time
setup or when the cached token has been revoked.

Requires `server.api_key` (admin routes share the same bearer auth as
`/v1/messages`). Returns 404 if no `github_copilot` provider is
configured.

Response (HTTP 200):

```json
{
  "status": "ok",
  "message": "bootstrap started; complete the device flow within the timeout",
  "device_code": "...",
  "user_code": "ABCD-1234",
  "verification_uri": "https://github.com/login/device",
  "expires_in": 899,
  "interval": 5
}
```

Show `user_code` to the user; they visit `verification_uri` and paste it.
The proxy polls for the token in the background and stores it at
`$XDG_DATA_HOME/llmproxy/github_token.json`.

If a bootstrap is already in progress, returns HTTP 409.

### `GET /admin/status`

Live health of every configured provider, driven by the router's cooldown
state: a provider that returned a cooldownable error (401/402/404/408/429 or
any 5xx) inside its TTL window is reported as `cooling_down`; otherwise
`available`. The endpoint answers purely from in-memory state and never
contacts upstreams. Requires the same bearer auth as other `/admin/` routes.

Response (HTTP 200):

```json
{
  "status": "ok",
  "providers": [
    {
      "name": "deepseek",
      "type": "openai_compat",
      "status": "available",
      "models": ["claude-sonnet-4.6", "gpt-4o"],
      "last_error_status": null,
      "cooling_down_remaining_secs": null
    },
    {
      "name": "copilot",
      "type": "github_copilot",
      "status": "cooling_down",
      "models": ["gpt-5"],
      "last_error_status": 429,
      "cooling_down_remaining_secs": 137
    }
  ],
  "summary": {"total": 2, "available": 1, "cooling_down": 1}
}
```

`providers[]` is in config declaration order. Per provider: `type` is the
config tag (`github_copilot` / `anthropic` / `openai_compat` /
`openai_responses` / `systemone` / `gateway`), `models` lists the client models whose fallback chain
includes the provider, and `last_error_status` / `cooling_down_remaining_secs`
are non-null only while cooling. `summary` gives the counts. Designed for a
Claude Code statusline hook — see `docs/PLANS/provider-status-endpoint.md`.

### `GET /health`

Liveness probe. No auth required. Returns `200 OK` with body `OK`.

## Response headers

In addition to the headers the response itself carries (e.g.
`content-type`), the proxy adds:

| Header                              | When                                                |
|-------------------------------------|-----------------------------------------------------|
| `x-llmproxy-failed-providers`       | When the response succeeded via a fallback provider (or when the chain was exhausted). Value is a comma-separated list of `name:status` pairs (e.g. `deepseek:401,copilot:404`). |
| `x-accel-buffering: no`             | Streaming responses only — disables proxy buffering (nginx et al.). |
| `cache-control: no-cache`           | Streaming responses only.                          |

## Error envelope

Errors returned to the client use the Anthropic Messages error shape:

```json
{
  "type": "error",
  "error": {
    "type": "api_error | authentication_error | invalid_request_error | upstream_error | ...",
    "message": "human-readable description"
  }
}
```

HTTP status codes:

| Code | Meaning                                                              |
|------|----------------------------------------------------------------------|
| 400  | Malformed request body, missing required field, unsupported model   |
| 401  | Missing or wrong `Authorization: Bearer` / `x-api-key`              |
| 408  | Upstream request timed out (proxy still returning the timeout)      |
| 429  | All providers in the chain are in cooldown (returned after `max_retries_total`) |
| 500  | Internal proxy error                                                 |
| 502  | All providers failed; body contains the last upstream error          |
| 503  | All providers cooling down at request start (no upstream call attempted) |

For 502/503, the response also includes `x-llmproxy-failed-providers` so
clients can see which providers were tried.

On `/v1/responses` and `/v1/chat/completions` the same status codes apply
but the body is the OpenAI envelope
(`{"error":{"message","type","code","param"}}`) instead of the Anthropic
one.

## How fallback works

For every `/v1/messages`, `/v1/responses`, `/v1/chat/completions` and
`/v1/systemone` request the router:

1. Looks up the model config to get `[primary, fallback1, fallback2, ...]`.
2. Filters providers that can't serve the requested model — see
   `can_serve_model` under [Provider types](#provider-types) below.
3. Picks the first provider not in the cooldown cache.
4. Sends the request. On a **cooldownable** status (429, 401, 408, 404, 5xx)
   marks the provider as cooling down for `cooldown_seconds` (default 300s)
   and retries up to `max_retries_per_provider` times, then moves to the
   next provider in the chain.
5. Returns the first successful response. If all providers are exhausted
   or `max_retries_total` is reached, returns the last upstream error with
   `x-llmproxy-failed-providers` listing what was tried.

After the cooldown TTL expires, the provider is retried automatically on
the next request.

## Provider types

The `type` field of each provider entry selects which struct shape the
rest of the entry follows:

### `github_copilot`

Talks to GitHub Copilot's API using OAuth device flow. First request after
a fresh install prints a one-time code (`POST /admin/copilot/auth` does
this on demand). Token persists at
`$XDG_DATA_HOME/llmproxy/github_token.json`.

**GPT-5 routing**: Copilot rejects `/v1/chat/completions` for GPT-5.x
models with `unsupported_api_for_model`. The proxy auto-routes any
incoming model name starting with `gpt-5` to Copilot's `/v1/responses`
endpoint (Responses API). All other names go to `/v1/chat/completions`
as before. No configuration flag is needed — the dispatch happens
per-request.

Note: only `gpt-5*` model names are routed to `/v1/responses`. Models
from the `o-series` (`o1*`, `o3*`, `o4*`) continue to use
`/v1/chat/completions`, since Copilot's Responses endpoint does not
serve them. The proxy still applies the same request-shape
adjustments (`max_completion_tokens` instead of `max_tokens`,
`in_memory` → `24h` cache retention escalation) to o-series on the
Chat Completions path.

That GPT-5 auto-routing is a `/v1/messages` path behaviour. A client
calling `/v1/chat/completions` directly asked for Chat Completions, so
Copilot is posted to `/chat/completions` and nothing else; a
responses-only model surfaces its own 400 (use `/v1/responses` instead).

| Field           | Default      | Notes                                                |
|-----------------|--------------|------------------------------------------------------|
| `name`          | (required)   | Internal key referenced by `models:`                 |
| `vscode_version`| `"1.95.0"`   | User-Agent string. Some Copilot endpoints gate by client version. |
| `account_type`  | `"individual"` | `individual` / `business` / `enterprise`. Determines Copilot SKU. |
| `model_rewrite` | `{}`         | Map of `incoming-model-name → upstream-model-name`   |
| `use_proxy`     | `false`      | Route through the global proxy                       |

### `anthropic`

Native Anthropic Messages passthrough. Forwards `/v1/messages` requests
verbatim to `{api_base}/messages` and streams the response unchanged.
Used for OpenRouter's `/api/v1/messages` endpoint and any other gateway
that speaks Anthropic Messages without translation. It speaks no OpenAI
protocol, so `/v1/responses` and `/v1/chat/completions` skip it.

| Field           | Default                          | Notes                                                |
|-----------------|----------------------------------|------------------------------------------------------|
| `name`          | (required)                       | Internal key                                         |
| `api_key`       | (required)                       | Bearer token                                         |
| `api_base`      | `https://openrouter.ai/api/v1`   | Base URL up to but not including `/messages`         |
| `model_rewrite` | `{}`                             | Map of `incoming-model-name → upstream-model-name`   |
| `use_proxy`     | `false`                          |                                                      |

### `openai_compat`

Any OpenAI-Chat-Completions-compatible endpoint (DeepSeek, MiniMax,
OpenCode Zen, etc.). Serves `/v1/chat/completions` natively (the client
body is forwarded as-is) and the other two routes by conversion.

| Field           | Default   | Notes                                                |
|-----------------|-----------|------------------------------------------------------|
| `name`          | (required)| Internal key                                         |
| `api_key`       | (required)| Bearer token                                         |
| `api_base`      | (required)| Base URL up to but not including `/chat/completions` |
| `model_rewrite` | `{}`      | Map of `incoming-model-name → upstream-model-name`    |
| `use_proxy`     | `false`   |                                                      |

### `openai_responses`

Any backend exposing OpenAI's Responses API (`POST /v1/responses`).
Used for direct OpenAI GPT-5.x access (which requires `/v1/responses`
rather than `/v1/chat/completions`) and any reverse proxy that exposes
the same endpoint. It does not serve `/v1/chat/completions` (protocol
skip): there is no Chat↔Responses converter yet.

Conversion is Anthropic Messages ↔ Responses API: `system` →
`instructions`, `messages[]` → flat `input[]` (with `tool_use`/`tool_result`
folded into `function_call` / `function_call_output` items),
`thinking.budget_tokens` → `reasoning.effort`. Streaming is translated
event-by-event (`response.output_text.delta` → `content_block_delta`,
`response.function_call_arguments.delta` → `input_json_delta`, etc.).

| Field           | Default   | Notes                                                |
|-----------------|-----------|------------------------------------------------------|
| `name`          | (required)| Internal key                                         |
| `api_key`       | (required)| Bearer token                                         |
| `api_base`      | (required)| Base URL up to but not including `/responses`, e.g. `https://api.openai.com/v1` |
| `model_rewrite` | `{}`      | Map of `incoming-model-name → upstream-model-name`    |
| `use_proxy`     | `false`   |                                                      |

### `systemone`

A Jev / TypeSafe System One endpoint (`POST {api_base}/systemone`). It
serves `/v1/systemone` only. On `/v1/messages` it returns a client-visible
400 ("speaks the Jev System One API only") — the Messages chain has no
protocol-skip path, so a `systemone` entry first in a Messages chain aborts
that request instead of falling through to the next provider. On
`/v1/responses` and `/v1/chat/completions` it is a normal protocol skip.
No streaming, no conversion.

| Field           | Default   | Notes                                                |
|-----------------|-----------|------------------------------------------------------|
| `name`          | (required)| Internal key                                         |
| `api_key`       | (required)| Bearer token                                         |
| `api_base`      | `https://api.typesafe.ai/v1` | Base URL including `/v1`, up to but not including `/systemone` |
| `model_rewrite` | `{}`      | Map of `incoming-model-name → upstream-model-name`; non-empty = allow-list |
| `use_proxy` / `user_agent` / `referer` / `headers` / `rate_limit` | — | Same meaning as on the other provider types |

```yaml
- name: typesafe
  type: systemone
  api_key: "${TYPESAFE_API_KEY}"
  model_rewrite:
    "judge": "jev-latest"
```

### `gateway`

One upstream account that exposes up to four endpoints. Every LLM route is
served by every configured LLM dialect: the gateway picks an endpoint
encode-first and translates the request (and the response) for it. A
structurally unrepresentable request is `not_convertible` and advances to
the next endpoint; a missing dialect is never a protocol skip.

| Inbound | Preference order |
|---------|------------------|
| `POST /v1/messages` | `anthropic` → `openai_responses` → `openai_chat` |
| `POST /v1/responses` | `openai_responses` → `openai_chat` → `anthropic` |
| `POST /v1/chat/completions` | `openai_chat` → `openai_responses` → `anthropic` |
| `POST /v1/systemone` | `systemone` only (never translated) |

The optional `systemone:` endpoint is **strictly additive**: it does not
satisfy the "at least one LLM endpoint" requirement; a systemone-only
gateway is a startup error. Use the standalone `type: systemone` for a
one-endpoint backend.

Because the provider name is what the router keys on, all endpoints share a
single cooldown entry, a single `rate_limit` window, a single
`model_rewrite` table and one outbound identity: a 429 from
`/v1/messages` also skips `/v1/responses` and `/v1/systemone` for that
gateway, which is the point — same account, same budget. Once a request has
been sent to an endpoint there is no cross-endpoint failover; fallback
across providers is the chain's job.

```yaml
- name: deepseek_dual
  type: gateway
  api_key: "${DEEPSEEK_API_KEY}"        # default for every endpoint
  anthropic: "https://api.deepseek.com/anthropic"
  openai_chat: "https://api.deepseek.com/v1"
  model_rewrite:
    "claude-sonnet-4.6": "deepseek-v4-flash"
```

| Field             | Default   | Notes                                                |
|-------------------|-----------|------------------------------------------------------|
| `name`            | (required)| Internal key                                         |
| `api_key`         | (required unless every endpoint sets its own) | Default credential for every endpoint |
| `anthropic`       | —         | URL of the Anthropic Messages endpoint               |
| `anthropic_api_key` | —       | Overrides `api_key` for this endpoint                 |
| `anthropic_thinking_when_absent` | `disabled` | `disabled` / `omit` / `effort_low` |
| `openai_chat`     | —         | URL of the Chat Completions endpoint                  |
| `openai_chat_api_key` | —     | Overrides `api_key` for this endpoint                 |
| `openai_chat_reasoning_echo` | `false` | Chat-only reasoning echo                  |
| `openai_responses`| —         | URL of the Responses endpoint                        |
| `openai_responses_api_key` | — | Overrides `api_key` for this endpoint                 |
| `systemone`       | —         | URL of the System One endpoint; strictly additive     |
| `systemone_api_key` | —       | Overrides `api_key` for this endpoint                 |
| `model_rewrite`   | `{}`      | Shared map of `incoming-model-name → upstream-model-name` |
| `provider_routing`| —         | OpenRouter routing block; ignored with a warning on `openai_responses` |
| `use_proxy`       | `false`   | Shared by every endpoint                              |

At least one of `anthropic:` / `openai_chat:` / `openai_responses:` must be
present.

#### `model_rewrite` and `can_serve_model`

When a provider's `model_rewrite` table is non-empty, the proxy treats it
as that provider's model catalog: only model names present as keys in the
rewrite table are considered servable. The router skips the provider for
any incoming model name that's not in the table — this avoids sending
e.g. `claude-sonnet-4.6` to a DeepSeek-style upstream that doesn't know
that name and would return 400.

When `model_rewrite` is empty, the provider accepts any model name
verbatim (you trust the upstream to resolve it). For OpenCode Zen, the
rewrite table maps Claude-style names to free-tier model IDs so the
provider can serve `claude-haiku-4.6` etc. via `hy3-free`.

## Proxy configuration

The top-level `proxy:` block defines the outgoing proxy used by providers
with `use_proxy: true`. Per-provider opt-in, **defaulting to `false`**, so
by default no provider uses the proxy.

Supported URL schemes:

| Scheme             | Notes                            |
|--------------------|----------------------------------|
| `socks5h://host:p` | SOCKS5, remote DNS resolution    |
| `socks5://host:p`  | SOCKS5, local DNS resolution     |
| `http://host:p`    | HTTP CONNECT                     |
| `https://host:p`   | HTTPS CONNECT                    |

```yaml
proxy:
  url: "socks5h://192.0.2.10:6666"
  timeout_secs: 600
```

The proxy maintains exactly **two** shared `reqwest::Client` instances at
startup: one with the proxy applied and one without. Each provider picks
one based on `use_proxy`. This means all proxy-enabled providers share
one connection pool (and all direct providers share another) — no
per-provider pool fragmentation.

## Logging

Log output goes to **stderr** and is controlled entirely by the
`RUST_LOG` environment variable — there is no logging section in
`config.yaml`. The default filter (used when `RUST_LOG` is unset) is:

```
llmproxy=info,tower_http=info
```

`RUST_LOG` uses the standard `tracing-subscriber` `EnvFilter` syntax, so
you can set a global level, per-crate levels, or both:

```sh
# Normal operation — INFO-level request/fallback events
RUST_LOG=info

# Debug the router: also show per-provider routing decisions and the
# thinking/tool-conversion internals under `llmproxy`
RUST_LOG=info,llmproxy=debug

# Deepest detail — background model-cache refreshes etc. only appear at
# TRACE, so use this when diagnosing cache/auth issues
RUST_LOG=llmproxy=trace
```

What to expect at each level:

| Level | Typical messages                                                    |
|-------|---------------------------------------------------------------------|
| INFO  | `request completed` (model, provider, elapsed), `fallback triggered` |
| WARN  | `provider marked cooldown`, `fallback triggered` (transient failure) |
| WARN  | `all providers failed` (chain exhausted), copilot auth problems       |
| ERROR | `upstream stream error`, background refresh failures                  |
| DEBUG | bootstrap progress, conversion internals (`tool_call_debug` target)   |
| TRACE | `copilot models cached` (background cache maintenance)                |

When running under `docker compose`, `RUST_LOG` is forwarded from the
host (or `.env`) via `docker-compose.yaml`; set it there or in `.env`
to change the level without touching `config.yaml`.

## Architecture

- **axum** HTTP server with Bearer-token middleware
- **reqwest** HTTP client with `socks` feature for outgoing proxy
- **tokio** async runtime + `RwLock` for in-memory state
- **serde** + `serde-saphyr` for config; `tracing` for logs
- **No persistence** for cooldown state — restarts clear all cooldowns

## References

- OAuth + API conversion: [`copilot-api-py`](../copilot-api-py/)
- Fallback / cooldown algorithm: [`litellm`](https://github.com/BerriAI/litellm) (`router_utils/cooldown_*.py`)

## Limitations

- No persistent cooldown storage across restarts.
- No metrics or usage-tracking endpoint; the only live operational view is
  the per-provider health snapshot at `GET /admin/status` (logs go to
  stderr).
- Tool-use streaming supported; prompt caching passed through but not optimized.
- `count_tokens` is a rough word-based estimate (4 chars / token), not
  provider-accurate. Don't use it for billing.