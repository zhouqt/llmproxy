# Architecture deep dive

The long-form companion to `AGENTS.md`. `AGENTS.md` carries the map: what the
service is, the commands, the request flow, and one-line invariants. This file
is the index of the detailed sections: each section is a small file under
`docs/architecture/` carrying the reasoning, the exact semantics, and the edge
cases that are easy to get wrong when you change the code.

Read the relevant section file before editing the corresponding module. The
section numbers (§n) are the ones referenced from `AGENTS.md`.

1. [Request flow details](architecture/01-request-flow.md) — the `/v1/messages`
   flow, streaming bookkeeping, fallback semantics, the 200-JSON-body-on-a-stream
   error, OpenRouter provider-side errors.
2. [The `/v1/responses` route](architecture/02-responses-route.md) — routing by
   protocol, skip semantics, two body views, wire tolerance and converted bodies,
   Responses SSE bookkeeping.
3. [The `/v1/chat/completions` route](architecture/03-chat-route.md) — pure
   passthrough, no conversion anywhere on it.
4. [The `/v1/systemone` route](architecture/04-systemone-route.md) — passthrough
   details, errors, 403/451 cooldowns, compatibility limits, other upstreams.
5. [The gateway provider](architecture/05-gateway.md) — native protocol first,
   one name one budget, startup validation.
6. [Client-side rate limiting](architecture/06-rate-limiting.md) — where the gate
   sits, token estimates and settles, ownership-driven release, bounded client
   strings.
7. [Client identity](architecture/07-client-identity.md) — two levels, header
   values, why the default looks like the real client, best-effort behaviour.
8. [Config semantics](architecture/08-config-semantics.md) — field omission, YAML
   parsing, effort propagation, `thinking_when_absent`, thinking retry,
   `max_request_bytes`, `model_rewrite`, `/v1/models` vs `/admin/models`,
   `provider_routing`, `rate_limit`, provider types, `expose_upstream_details`,
   provider names, `/admin/status`.
9. [Supply chain](architecture/09-supply-chain.md) — what is enforced vs. what
   only reports, pinned inputs.
10. [Wire-format invariants](architecture/10-wire-format-invariants.md) —
    unmodelled content blocks round-trip, Chat dialect tool-call invariants.
11. [Copilot provider](architecture/11-copilot.md) — 402 and the `/models`
    cache, token lifecycle, endpoint choice, token store encryption.
12. [Auto mode review](architecture/12-auto-mode-review.md) — request stripping,
    batched and per_action dispatch, prompt safety, verdict vocabulary,
    streaming injection, classifier calls.
