# 5. The gateway provider

Part of the [architecture index](../architecture.md).


**Composition, not a new protocol.** One provider name owns up to four
endpoint wrappers: an optional `AnthropicProvider`, an optional
`OpenAiCompatProvider` (`openai_chat`), an optional `OpenaiResponsesProvider`
(`openai_responses`) and an optional `SystemOneProvider`. Every method
delegates to the wrapper that already speaks the target dialect.

### Universal LLM routes, encode-first endpoint selection

A gateway is one upstream account with flat endpoint URLs:
`anthropic: <url>`, `openai_chat: <url>`, `openai_responses: <url>` and
`systemone: <url>`, each with an optional `<endpoint>_api_key` override.

Every LLM route is served by every configured LLM dialect:

- `POST /v1/messages`: `anthropic` → `openai_responses` → `openai_chat`
- `POST /v1/responses`: `openai_responses` → `openai_chat` → `anthropic`
- `POST /v1/chat/completions`: `openai_chat` → `openai_responses` → `anthropic`
- `POST /v1/systemone`: `systemone` only — never translated

Selection is **encode-first**: the router acquires the rate ticket before
dispatching to a provider, and the provider converts the request to the
candidate endpoint's dialect before sending any HTTP. A structurally
unrepresentable request (`RequestNotConvertible`) records a
`not_convertible` skip, refunds the rate ticket, spends no retry budget
and cools nothing, then the next endpoint is tried. A missing dialect is
**never** a protocol skip. Once bytes have been sent there is no
cross-endpoint failover (Copilot's documented 400/404 endpoint negotiation
is the one exception, and it happens inside the Copilot transport).

The `systemone:` side is **strictly additive** — it does not satisfy the
"at least one LLM endpoint" rule; a systemone-only gateway is a startup
error, and `POST /v1/systemone` is served only by it.

The gateway's own code contains no conversion and no HTTP: it composes the
existing wrappers, which also means every provider-specific outbound fix
(thinking injection, high-risk field strip, endpoint quirks of that wrapper)
applies unchanged on its side.

### One name, one budget

Because the name is the unit the router keys on, **all endpoints share one
cooldown entry, one rate-limit window and one `model_rewrite` table** — a 429
from `/v1/messages` also skips the Chat and System One endpoints for that
gateway, which is intended: they are the same account's budget.

`can_serve_model`/`merged_rewrite` read the shared table (never an endpoint's),
`list_models` is the deduplicated union, and a single `OutboundIdentity` is
built once and cloned to every endpoint so `"auto"` headers are stable per
name.

### Startup validation

- at least one LLM endpoint (`anthropic:`, `openai_chat:` or
  `openai_responses:`)
- a non-empty URL per configured endpoint
- a credential per endpoint (endpoint `api_key`, else the provider-level
  `api_key`)
- a `provider_routing` block on `openai_responses` is **ignored with a
  startup warning** (that passthrough never injects the OpenRouter `provider`
  object), while on `openai_chat` and `anthropic` it applies as usual
- the old nested `anthropic:` / `openai:` / `systemone:` block schema is
  rejected by a pre-parse pass with migration guidance
