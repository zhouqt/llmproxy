# 5. The gateway provider

Part of the [architecture index](../architecture.md).


**Composition, not a new protocol.** One provider name owns an optional
`AnthropicProvider`, an optional OpenAI side (`OpenAiCompatProvider` for
`api: chat`, `OpenaiResponsesProvider` for `api: responses`) and an optional
`SystemOneProvider`, and every method delegates to the wrapper that already
speaks that protocol.

### Native protocol first, conversion only when the endpoint is absent

A gateway is one upstream account with up to three endpoints:
`anthropic: {api_base, api_key?, thinking_when_absent?}`,
`openai: {api_base, api_key?, api (required: chat | responses), reasoning_echo?}`
and `systemone: {api_base, api_key?}`.

- `/v1/messages` — served by the `anthropic:` side when it exists; otherwise the
  OpenAI side's converter
- `/v1/responses` — served by the `openai:` side only — a protocol skip without
  one
- `/v1/chat/completions` — served by an `api: chat` side only — a skip otherwise
- `/v1/systemone` — served by the `systemone:` side only — a skip otherwise

The `systemone:` side is **strictly additive** — it does not satisfy the "at
least one of `anthropic:` / `openai:`" rule, because `/v1/messages` has no
protocol-skip path and a systemone-only gateway would answer it with an internal
500.

There is **no provider-internal cross-endpoint failover** — one inbound request
has exactly one candidate endpoint per gateway, and failover happens across
chain entries as usual.

The gateway's own code contains no conversion and no HTTP: it composes the
existing wrappers, which also means every provider-specific outbound fix
(thinking injection, high-risk field strip, endpoint quirks of that wrapper) applies
unchanged on its side.

### One name, one budget

Because the name is the unit the router keys on, **all sides share one cooldown
entry, one rate-limit window and one `model_rewrite` table** — a 429 from
`/v1/messages` also skips `/v1/responses` and `/v1/systemone` for that gateway,
which is intended: they are the same account's budget.

`can_serve_model`/`merged_rewrite` read the shared table (never a side's),
`list_models` is the deduplicated union, and a single `OutboundIdentity` is built
once and cloned to every side so `"auto"` headers are stable per name.

### Startup validation

- at least one of the two LLM endpoints (`anthropic:` / `openai:`)
- a non-empty `api_base` per endpoint
- a credential per endpoint (endpoint `api_key`, else the provider-level `api_key`)
- `reasoning_echo` is never combined with `api: responses`
- a `provider_routing` block on an `api: responses` endpoint is **ignored with a
  startup warning** (that passthrough never injects the OpenRouter `provider`
  object), while on the `api: chat` and `anthropic` sides it applies as usual
