# 7. Client identity

Part of the [architecture index](../architecture.md).


### Two levels, and only two (`src/identity.rs`)

1. The **global default** User-Agent — the top-level `user_agent:` — is attached
   to the two shared reqwest clients, so it reaches every provider.
2. **Each provider** (`anthropic` / `openai_compat` / `openai_responses` /
   `systemone` / `gateway`) may override it with its own `user_agent:`, and may
   add its own `referer:` and `headers:`.

**The provider block IS the scope** — there is no global attribution block and
no name-based header routing.

### Why the default looks like the real client

Non-Copilot outbound requests present the Claude Code client identity:

```
User-Agent: claude-cli/2.1.224 (external, claude-vscode, agent-sdk/0.3.224)
```

plus, on the `anthropic` provider, `anthropic-version: 2023-06-01` and
`x-app: cli` (both verified by pointing a mock server at the real CLI).

This is what lets upstream gateways classify the proxy as Claude Code rather
than an unknown client: the bare `claude-code/<ver>` CLI format is not
recognized, and the real client sends no `anthropic-client-platform` header.
Copilot deliberately keeps `GitHubCopilotChat/<version>` (it overrides the
header per-request and GitHub gates by client version).

### Header values

`referer:` is sent as `HTTP-Referer`, the header an app registry (OpenRouter)
credits traffic on: without it the request shows up as "Unknown" whatever the UA
says (`X-Title` only names a *new* app; `X-OpenRouter-Title` is ignored by
OpenRouter).

`headers:` values may be:

- `"auto"` — one id per provider, stable
- `"auto-request"` — a fresh id per outbound request
- `"client-session"` — the **client's conversation id**, falling back to the
  provider's stable id
- an empty value omits the header

`"client-session"` is threaded from the inbound `x-claude-code-session-id` (then
`x-session-id`, then `x-conversation-id`) by `extractor::AppMessages` into
`MessagesRequest.client_session` — `#[serde(skip)]`, so it never reaches an
outbound body, `anthropic` passthrough included — and then into
`OutboundIdentity::apply_with_session` at each provider's dispatch
(`complete`/`stream`, or `systemone_complete` on the System One route);
`list_models` has no client behind it and takes the stable fallback. It exists
for upstreams whose session header drives routing affinity and prompt caching
(OpenCode Go's required `x-opencode-session`).

### Best-effort, can never stop the proxy

A bad *value* (illegal header name/value, an empty UA, an illegal UA) is dropped
with a warning that names the field and the reason and **never the value** (the
config accepts `${VAR}`, and runtime logs are not covered by
`tools/scan-secrets.sh`); only a bad *structure* (an unknown key, a wrong YAML
type) is a fatal startup error, decided by serde.

Two consequences worth remembering:

- An illegal global `user_agent:` degrades to the built-in default *before* the
  clients are built (`ClientBuilder::build()` would otherwise return `Err` and
  abort startup).
- The identity headers are applied with `RequestBuilder::headers` (which
  replaces per name) *after* the provider's own `.bearer_auth()`, so the
  credential keeps reqwest's "sensitive" marking. The reserved-name list
  (`user-agent`, `authorization`, `content-type`, `accept`, `x-api-key`,
  `anthropic-version`, `x-app`, …) is what stops an operator from clobbering
  either.

The `github_copilot` provider has none of these keys (GitHub gates by client
version), so setting one there is a config error.
