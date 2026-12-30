# AGENTS.md

This file provides guidance to AI coding agents (Claude Code and other harnesses) when working with code in this repository.

## What this is

`llmproxy` is a Rust HTTP proxy that lets Claude Code (or any Anthropic-Messages-API client) talk to multiple LLM providers through one endpoint. It accepts Anthropic Messages format on `/v1/messages`, translates to each provider's native format (OpenAI Chat Completions, OpenAI Responses, or Anthropic Messages), translates the response back, and falls back across a per-model provider chain on cooldownable errors.

Four client-facing routes share that chain walk and route **by provider protocol** rather than through a single hub:

- `POST /v1/messages` — Anthropic Messages shape; translates to each provider's native format and back.
- `POST /v1/responses` — OpenAI Responses shape, for generic OpenAI SDK / Codex-style clients.
- `POST /v1/chat/completions` — OpenAI Chat Completions shape; a pure passthrough — no conversion exists on it.
- `POST /v1/systemone` — Jev / TypeSafe System One shape (`state` + typed questions → calibrated answers); a pure passthrough, with no streaming mode and no conversion.

Deep detail (request flows, wire tolerance, SSE bookkeeping, supply chain, Copilot, auto mode) lives in `docs/architecture.md`, an index of twelve small section files under `docs/architecture/`; section references (§n) throughout this file point to those sections. The operator reference for auto mode review is `docs/auto-mode-review.md`.

## Commands

```bash
cargo build                      # debug build
cargo build --release            # release binary → /tmp/llmproxy-target
cargo run -- --config config.yaml    # run (add --release for prod; optional -p <port>)
cargo test --lib --bins --tests  # full suite (unit + integration)
cargo test <name-substring>      # single test, any target, e.g. `cargo test maps_reasoning_budget_to_effort`
cargo test --test server <name>  # integration test in tests/server.rs
cargo llvm-cov --lib --bins --tests   # coverage (project target is >97% regions)
```

- Build output is pinned to `/tmp/llmproxy-target` by `.cargo/config.toml` — the repo tree stays source-only. Tests and binaries live there, not under `target/`.
- **No Rust toolchain on the host? Use the container:** `tools/cargo-in-container.sh` runs cargo inside the *same* `rust:1-alpine` digest the Dockerfile pins, with the repository mounted **read-only** and the registry cache / target dir on the host. It exists because compiling needs room: the toolchain, the registry cache and the build output are several gigabytes together, and a host without a Rust toolchain of its own has neither the toolchain nor the disk.

  ```bash
  tools/cargo-in-container.sh fetch --locked
  tools/cargo-in-container.sh build --release --locked
  tools/cargo-in-container.sh test --lib --bins --tests
  tools/cargo-in-container.sh -- <command>      # anything else
  ```

  Override `RUST_IMAGE`, `CARGO_HOME_DIR` (`/var/tmp/llmproxy-cargo`), `CARGO_TARGET_DIR` (`/var/tmp/llmproxy-target`) as needed; `HTTPS_PROXY` is passed through when set.
- Runtime requires `--config <path>`. Config files use `${ENV_VAR}` expansion; `config.example.yaml` is the field reference. Secrets live in `config.yaml` (gitignored) / env vars, never commit them.
- A git pre-commit hook runs `tools/scan-secrets.sh` (API-key leak audit). Install once with `tools/install-hooks.sh`.
- Log level via `RUST_LOG` (default `llmproxy=info`).

### Where the scripts live

Two directories, one rule each — there is no third place for a script:

- **`tools/`** — build-, check- and development-time helpers, run on a developer machine or in CI: `cargo-in-container.sh` (cargo inside the pinned toolchain container), `build-image.sh`, `scan-image.sh`, `check-base-digests.py`, `check-tool-versions.py`, `lock-drift.py`, `policy-selftest.sh`, `scan-secrets.sh`, `install-hooks.sh` + `hooks/pre-commit`, and the `sandbox-canary/` probe crate. See `tools/README.md`.
- **`deploy/`** — runtime: `entrypoint.sh` (copied into the image), `seal.sh` and `verify-image.sh` (run by an operator), `secrets/` (the sealed blob and the fallback plaintext, gitignored). See `deploy/README.md`. `docker-compose.yaml` bind-mounts `./deploy/secrets/seal`, so this layout is part of the deployment contract.

### Where working notes live

- **`plans/`** — design notes, plan documents, API-spec snapshots and research scratchpads. The directory is gitignored and has no place in git history: never commit plan docs, API reference dumps or spec snapshots to the repository. Product documentation belongs under `docs/`, in English.

## Architecture

### Request flow

```
POST /v1/messages (Anthropic shape)
 → auth middleware (shared bearer token, optional via server.api_key)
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

The response carries `x-llmproxy-failed-providers` (e.g. `copilot:429,deepseek:500`; a transport failure has no HTTP status and appears as `provider:0`) when fallback happened, and `server.rs` emits an Anthropic `event: error` SSE chunk on mid-stream upstream failure so clients don't see a truncated 200.

The other three routes (`/v1/responses`, `/v1/chat/completions`, `/v1/systemone`) run the same chain walk with per-route dispatch and skip rules. Their flows, error envelopes and skip reasons are in `docs/architecture.md` §2 (`/v1/responses`), §3 (`/v1/chat/completions`) and §4 (`/v1/systemone`). `ChatMappedStream` owns the Chat streaming lifecycle (`ChatUsageScanner` in `src/usage.rs`): it records usage, settles the rate-limit ticket, and on a mid-stream transport failure appends one `data: {"error":…}` chunk (no `[DONE]`); a transport error after `[DONE]` ends cleanly. `PassthroughErrorScrub` (shared with the Responses passthrough) hides upstream error wording when `expose_upstream_details=false`.

### Layers

- **`src/anthropic.rs`, `src/openai.rs`, `src/responses.rs`, `src/chat.rs`, `src/systemone.rs`** — wire types + the inbound view. `anthropic.rs` = Messages request/response/ContentBlock/StreamEvent; `openai.rs` = Chat Completions request/response/chunk; `responses.rs` = Responses API request/response/SSE events; `chat.rs` = `ChatInbound` (the `/v1/chat/completions` request view: `raw` + `model` + `stream` + `client_session`, with model/messages/stream validation); `systemone.rs` = `SystemOneInbound` (the `/v1/systemone` view: `raw` + required `model` + `client_session` + the two Danger-Zone capability flags, with model/state/questions validation). No conversion logic here, and neither inbound view deserializes the protocol's typed request.
- **`src/conversion/`** — all format translation:
  - `request.rs` — Messages → Chat Completions
  - `response.rs` — Chat Completions → Messages
  - `responses.rs` — Messages → Responses request, and Responses → Messages (non-streaming)
  - `responses_stream.rs` — Responses SSE → Anthropic SSE events
  - `stream.rs` — Chat Completions SSE → Anthropic SSE (`StreamTranslator`)
  - `responses_to_chat.rs` — Responses → Chat Completions request (the inbound-Responses conversion path)
  - `chat_to_responses.rs` — Chat Completions → Responses response (non-streaming)
  - `chat_stream_to_responses.rs` — Chat Completions SSE → Responses SSE (`ResponsesFromChatTranslator`)
  - `chat_to_anthropic.rs` — Chat Completions → Messages request (from the tolerant `ChatInboundBody`)
  - `responses_to_anthropic.rs` — Responses → Messages request
  - `anthropic_to_chat.rs` — Messages → Chat response and SSE (`AnthropicToChatTranslator`)
  - `cache_hint.rs` — `cache_control` → `prompt_cache_key`/`prompt_cache_retention`
  - `util.rs` — `strictify_schema`, web-search-tool detection, etc.
- **`src/providers/`** — `Provider` trait (`complete`, `stream`, `responses_complete`, `responses_stream`, `chat_complete`, `chat_stream`, `systemone_complete`, `list_models`, `can_serve_model`, `spawn_background`) with six impls. The `responses_*` pair is **defaulted** to `ProxyError::ResponsesProtocolUnsupported`, the `chat_*` pair to `ProxyError::ChatProtocolUnsupported`, and `systemone_complete` to `ProxyError::SystemOneProtocolUnsupported`, which is how a provider that speaks another dialect gets a free protocol skip. `ChatOutput` is a third output enum, separate from `ProviderOutput`/`ResponsesOutput`; `systemone_complete` returns a plain `serde_json::Value` because the protocol has no stream to mix up.
  - `anthropic.rs` — native Messages passthrough (body verbatim, only `model`+`stream` rewritten); also serves `/v1/responses` and `/v1/chat/completions` by converting to and from Messages
  - `openai_compat.rs` — `/chat/completions` + `OpenAiSseToAnthropic` SSE adapter; the client-facing Chat route is a raw passthrough (model/stream/`stream_options.include_usage` patched, OpenRouter `provider` injected, identity applied), not a conversion.
  - `openai_responses.rs` — `/responses` + `ResponsesSseToAnthropic`; also serves the Chat route by converting Chat↔Responses
  - `systemone.rs` — `/systemone` passthrough: patches only `model` (rewrite) and the two Danger-Zone capability headers (`Images` auto-injected when the body has `assets`/a `box` question, `Long-Context` forwarded only), returns the upstream JSON unmodified, and normalizes the official `GET /models` catalog. The Messages entry points return a clear 400 (there is no LLM dialect to convert to).
  - `copilot.rs` — OAuth device flow, token persistence, `/models` cache (in-memory + disk-persisted to `copilot_models.json` next to the token store), and **endpoint routing**. Decision order: (1) `gpt-5*` EnterWorktree whitelist **and** the catalog advertises chat → `/chat/completions`; (2) learned map (an endpoint negotiation previously proved); (3) catalog (`chat`-only → chat, `responses`-only → responses, both → chat for the whitelist / responses otherwise); (4) heuristic for undescribed models (`gemini*` → chat, everything else → responses). A 400/404 that names the endpoint just used is a **negotiation trigger, not a provider failure**: the same provider retries once on the alternate endpoint, and only a success is recorded in the in-process learned map (cap 256). The `responses_complete`/`responses_stream` overrides used by `/v1/responses` bypass negotiation: a client that asked for Responses is posted to `/responses` and nothing else; the `chat_complete`/`chat_stream` overrides used by `/v1/chat/completions` are posted to `/chat/completions` only (raw high-risk field strip applied). Both normalize Copilot's HTTP-200-with-`{"error":…}` envelope to `Upstream{400}` so negotiation sees it. Details: §11.
  - `gateway.rs` — **composition, not a new protocol**: one provider name owns up to four endpoint wrappers (`AnthropicProvider`, `OpenAiCompatProvider` for `openai_chat`, `OpenaiResponsesProvider` for `openai_responses`, `SystemOneProvider`), and every method delegates to the wrapper that speaks the target dialect. Every LLM route is served by every configured LLM dialect, encode-first (`/v1/messages`: anthropic→responses→chat; `/v1/responses`: responses→chat→anthropic; `/v1/chat/completions`: chat→responses→anthropic); a structurally unrepresentable request is `RequestNotConvertible` and advances with a `not_convertible` skip, while a missing dialect is never a protocol skip. `/v1/systemone` is served only by the `systemone:` endpoint, which is **strictly additive** (a systemone-only gateway is a config error). There is **no provider-internal cross-endpoint failover** once bytes are sent (Copilot's 400/404 negotiation stays inside its transport). All endpoints share one cooldown entry, one rate-limit window, one `model_rewrite` table and one `OutboundIdentity`; `list_models` is the deduplicated union. Details: §5.
- **`src/router.rs`** — fallback chain, `CooldownCache`, retry accounting, `is_model_unsupported` 400 detection (skips provider instead of erroring), `/admin/status` health snapshot. The per-provider rate-limit gate (`acquire_rate_ticket`, with `token_estimate_if_needed` caching the optional step) sits at **all five** dispatch points, immediately before each provider call.
- **`src/rate_limit.rs`** — client-side per-provider pacing (`rate_limit:` block): sliding-window RPM + TPM logs plus an in-flight semaphore. See §6.
- **`src/server.rs`** — axum routes: `/v1/messages`, `/v1/responses`, `/v1/chat/completions`, `/v1/systemone`, `/v1/messages/count_tokens`, `/v1/models`, `/admin/models`, `/admin/usage`, `/health`, `/admin/copilot/auth`, `/admin/status`.
- **`src/auto_mode.rs` + `AutoModeReviewStream` / `inject_nonstreaming_verdicts`** — server-side auto mode review. Details: §12.
- **`src/oauth/`** — Copilot GitHub device flow + token store (`~/.local/share/llmproxy/github_token.json`).
- **`src/proxy_client.rs`** — exactly two shared reqwest pools: proxied (SOCKS/HTTP, `use_proxy: true`) and direct. Providers pick one at build time.
- **`src/identity.rs`** — outbound client identity. Details: §7.
- **`src/config.rs`** — `Config` (server/providers/models), `ModelConfig.chain()` iterator, env expansion, YAML parsing (`yaml_options()`).
- **`src/main.rs`** — CLI, `build_state`, tracing init. `AppState` (`src/state.rs`) holds config, router, cooldown, and an optional `CopilotProvider` handle for the admin endpoint.

### Load-bearing invariants

The map. Grep the keyword; the full reasoning for each lives in `docs/architecture.md` (section in parentheses).

- **Field-omission is correctness.** Optional fields carry `skip_serializing_if = "Option::is_none"`; tests assert presence AND absence (`body_partial_json` + `JsonFieldAbsent`). (§8)
- **Unmodelled content blocks round-trip verbatim** through `Unknown(Value)` / `ContentBlockWire`/`ResponseBlockWire`. (§10)
- **Chat dialect tool-call invariants**: completed turns force `stop_reason: tool_use`; truncated/filtered turns keep their reason; unrepresentable `tool_result` content becomes an explicit placeholder, never silently dropped. (§10)
- **YAML parsing semantics are pinned** (`serde-saphyr`, `yaml_options()`: last duplicate wins, `<<` stays an ordinary key, `with_snippet = false` keeps secrets out of error logs). (§8)
- **effort propagation**: `output_config.effort` or `thinking.budget_tokens` (≥8000→high, ≥2000→medium, else low) → `reasoning_effort` / `reasoning: {type:"enabled", effort}`. (§8)
- **Anthropic passthrough thinking retry**: `complete()` strips thinking and retries once on the cross-model 400; `stream()` never retries and surfaces `ProxyError::ThinkingNotSupported` (400, no cooldown, not `is_model_unsupported`). (§8)
- **`thinking_when_absent`** (anthropic only, default `disabled`): injects `thinking:{type:"disabled"}` when absent; `omit` restores byte-identical legacy; `effort_low` injects `output_config:{effort:"low"}` only when both `thinking` and `output_config` are absent; strict absence trigger — `adaptive` passes through. (§8)
- **Fallback semantics**: cooldownable = 429/401/408/404/5xx/402 plus **transport failures** (`ProxyError::Http`, recorded as status `0`, short 5 s base TTL, 502 on every route); cooldown is **deferred** (`PendingCooldown`); 413/415/422 abort locally on all five dispatch paths; `is_model_unsupported` is restricted to 400/404 and requires the phrase to name the model; retry caps `max_retries_per_provider`/`max_retries_total`; no retry once streaming starts. A **quota-class failure** (402/429, the route-local sticky set, or any error carrying an explicit recovery hint) and the `is_model_unsupported` rule are **not retried in place** — the router benches the provider and advances the chain instead of burning the request's latency on an identical retry. (§1)
- **Recovery-aware cooldown** (`src/cooldown_hints.rs`, `CooldownCache`): `extract_recovery_hint_for_status` reads explicit recovery times from headers (`retry-after-ms`, `retry-after`, `*ratelimit*reset*` — relative, Unix, RFC 3339/IMF-fixdate, compound duration — with `*-status` gating) and error bodies (JSON keys, plus free text only from message-like JSON fields or a non-JSON prefix, capped at 7 days; quota-class statuses 402/403/429/451 only, except generic Retry-After); valid hints (delay > 0, absolute ≤ 31 days, latest candidate wins) are used verbatim and never truncated by the backoff cap. Without a hint the delay is `base_ttl * 2^(consecutive_failures - 1)` capped at global `cooldown_max_backoff_seconds` (default 14400, never below `base_ttl`); 402/429 and System One 403/451 use `model.cooldown_seconds`, other errors 5 s. Expired entries keep the failure count, `mark_success` zeroes it, a failure during an active bench does not advance the counter, active `until` is only extended and `status` changes only with it, fixed model-unsupported 60 s cooldowns do not advance the backoff counter, and an in-place retry that eventually succeeds leaves no cooldown. (§1)
- **OpenRouter provider-side errors retry inside the provider, then advance the chain** (exact message match + `gen-` id; `provider_routing.only` removes the failed provider and re-sends; `OpenRouterProvidersExhausted` → 502 and deferred cooldown; neither shape is retried in place by the router). (§1)
- **`/v1/responses` routes by dialect, not through one hub**: `openai_responses`/`github_copilot` pass raw, `openai_compat` converts Responses↔Chat, `anthropic` converts Responses↔Messages, `systemone` is the only protocol skip. Local skips (`not_convertible`/`protocol_skip`/`throttled`) cool nothing and spend no retry budget; an all-skip chain is `RouterBadRequest`; a mixed log stays `AllProvidersCoolingDown`. (§2)
- **`/v1/chat/completions` is native-first, converting for other dialects**: `openai_compat`/`github_copilot` forward the raw body (patch `model`, `stream`, streaming `stream_options.include_usage`); `openai_responses` converts Chat↔Responses and `anthropic` converts Chat↔Messages; a gateway selects encode-first (`openai_chat` → `openai_responses` → `anthropic`); `systemone` is the only protocol skip; `ChatInbound` does not deserialize `ChatRequest` (conversion decodes a tolerant `ChatInboundBody`); `ChatMappedStream` synthesizes one `data: {"error":…}` chunk (no `[DONE]`) on mid-stream transport failure. (§3)
- **`/v1/systemone` is a pure passthrough with no streaming**: raw body to `{api_base}/systemone`, patches only `model` and the `TypeSafe-Danger-Zone-*` headers; response JSON unmodified (no model echo); schema failures are 422 `{"detail":[…]}`; 403/451 are cooldownable **on this route only** (via `record_attempt_error`); multipart and compressed bodies are rejected; Qwen serves the same protocol. (§4)
- **Every LLM route is served by every LLM dialect** (gateway): encode-first endpoint selection with `not_convertible` advancing and no dialect-absence skip; one name = one cooldown/rate-limit budget; flat endpoint fields (`anthropic`/`openai_chat`/`openai_responses`/`systemone` URLs plus `<endpoint>_api_key`); config validation rules in §5 and §8. (§5)
- **Two body views, one source of truth** (`/v1/responses`): raw `Value` for passthrough, typed `ResponsesRequest` for conversion; response is upstream JSON with `model` patched; `expose_upstream_details: false` scrubs passthrough streams via `PassthroughErrorScrub`. (§2)
- **A 200 JSON body on a streaming call is an upstream error, not a stream**: `providers::reject_json_stream` turns explicit `application/json` 200 into `ProxyError::Upstream` (400 for a non-null `error` envelope, 502 otherwise); non-streaming twins share the rule. (§1)
- **Responses wire tolerance and converted bodies**: optional `input`/`status`, `stream: null` = false, `{role, content}` type inference, `function_call_output.output` flattening, `ResponsesResponse::extra` required fields, unique output item ids sorted by `output_index`. (§2)
- **Responses SSE bookkeeping**: `ResponsesMappedStream` + `ResponsesUsageScanner`; one `event: error` frame with `sequence_number = max_seen + 1` on a transport error before the terminal event; after it, end cleanly. (§2)
- **Client-side rate limiting** (`rate_limit:`): `rpm`/`tpm` rolling 60 s windows + `max_concurrency` semaphore; exhausted wait = local skip `Throttled`, never a cooldown; special estimate/settle rules per route; `RateTicket::refund` on a dispatch that never happens. (§6)
- **Client-controlled strings are bounded before they are retained**: `model` ≤ 256 bytes (`util::MAX_MODEL_NAME_LEN`), `MAX_OUTPUT_RESERVE_TOKENS` = 1M tokens, saturating window arithmetic. (§6)
- **Copilot specifics**: 402 cooldownable; token lifecycle (`bootstrap_in_progress` flag, 403 throttling distinction, transient failure → `Upstream{502}`); endpoint negotiation is provider-internal and recorded in an in-process learned map; EnterWorktree-whitelisted `gpt-5*` is never overridden by the learned map. (§11)
- **Client identity simulation**: default UA `claude-cli/2.1.224 (external, claude-vscode, agent-sdk/0.3.224)`; `anthropic-version: 2023-06-01` + `x-app: cli` on the anthropic provider; Copilot keeps `GitHubCopilotChat/<version>`. (§7)
- **The client identity is two levels, and only two** (global default UA + per-provider `user_agent`/`referer`/`headers` with sentinels `auto`/`auto-request`/`client-session`); best-effort, a bad value is dropped with a warning that names the field, never the value. (§7)
- **The token store enforces its own encryption**: with `token_store_key`, an envelope is the only accepted shape (legacy plaintext migrated but not trusted); without a key only plaintext; no silent downgrade. (§11)
- **`server.expose_upstream_details`** (default `true`) gates upstream wording in bodies, synthesized SSE error frames (adapters and the Anthropic passthrough stream) and `x-llmproxy-failed-providers`; `ProxyError::Other` stays readable. (§8)
- **Provider names are header-safe**: ASCII letters, digits, `.`, `_`, `-` only. (§8)
- **`/admin/status` contract**: `ProviderHealth` is binary and in-memory cooldown state only; keep shape backwards-compatible. (§8)
- **`/v1/models` is the routing view; `/admin/models` is the catalog view**; `/v1/models` drops every id the router cannot dispatch. (§8)
- **Auto mode review** (`src/auto_mode.rs` + `AutoModeReviewStream`): stand-in for the upstream `safeguards` protocol; strips `dangerous_tool_use` entries; classifies pending `tool_use` on `auto_mode_model` (**not** through `model_rewrite`); `batched` (default) or `per_action`; fail-safe verdict vocabulary (the only `unavailable` reason is `error`); upstream verdicts win when well-formed; single `timeout_ms` deadline (WARN skip reason says `:deadline` / `:deadline_wait` / `:deadline_call`); classifier request pins its own reasoning posture — Anthropic-dialect providers keep their `thinking_when_absent` policy, OpenAI-dialect providers get proxy-pinned `effort: "low"` (never `none`) stripped and retried once on a matching 400. Operator reference: `docs/auto-mode-review.md`; full invariants §12.
- **Supply-chain invariants**: `--offline` is not a sandbox (only the container's `--network=none` is); `--locked` does not catch a downgrade (`tools/lock-drift.py` does); the Dockerfile compiles in four stages with `tools/sandbox-canary/`; literal digest-pinned `FROM` lines; the pin moves only for a fixed HIGH/CRITICAL CVE via the `base-image-cve` job; `docs/build-integrity.md` is the reference. (§9)

## Config quick reference

`config.yaml` → `server` (listen, api_key, expose_upstream_details, max_request_bytes), `proxy` (url + timeout), `user_agent` (the **global** client identity, default `claude-cli/2.1.224 (external, claude-vscode, agent-sdk/0.3.224)`), `providers` (typed: `github_copilot`/`anthropic`/`openai_compat`/`openai_responses`/`systemone`/`gateway`, each with `model_rewrite` and `use_proxy`; the non-Copilot types also take an optional `user_agent` / `referer` / `headers` for **that provider only**), `models` (client-facing `name` → `primary` + `fallback_chain` + cooldown/retry knobs), `auto_mode_review` (see `docs/auto-mode-review.md`).

- `cooldown_max_backoff_seconds`: optional top-level global setting, default 14400 (4 hours), must be > 0. It caps only the no-hint exponential backoff; a valid explicit recovery time is never truncated (up to 31 days). Details: §1, §8.
- `max_request_bytes`: maximum **inbound** request body, default 32 MiB. Over the limit → **413** (`ProxyError::PayloadTooLarge`), auth still runs first (401). **`0` is not "unlimited"** — it is a startup config error. Details: §8.
- `model_rewrite`: maps incoming Claude names → upstream names. **Non-empty table = explicit allow-list** (`can_serve_model`); empty table = pass any name verbatim. `model` is patched verbatim only where documented (e.g. `auto_mode_model`).
- `rate_limit`: optional per-provider pacing block (all six provider types): `rpm` / `tpm` rolling 60 s windows, `max_concurrency`, `max_wait_ms` (default 2000, `0` = never wait, ceiling 600000). At least one knob required; `0` on any knob is a config error. A throttled request is a local skip, never a cooldown. Accounting: §6.
- `provider_routing`: OpenRouter routing block (`only` / `ignore` / `sort` / `order` / `allow_fallbacks` / `require_parameters` / `data_collection` / `zdr` / `enforce_distillable_text` / `quantizations` / `max_price` / `preferred_min_throughput` / `preferred_max_latency`), serialized verbatim into the upstream `provider` object, only when `api_base` resolves to `openrouter.ai` (otherwise ignored with a startup warning). A client-supplied `provider` object is overridden by the config one. Invalid values are startup errors. Details: §8.
- `thinking_when_absent`: `anthropic` provider only; `disabled` (default) | `omit` | `effort_low`. See the invariant above and §8; OpenAI-family providers have a different vocabulary (`reasoning_effort:"none"` / `reasoning:{effort:"none"}`).
- `type: systemone`: Jev / TypeSafe System One endpoint (`POST {api_base}/systemone`); `api_key` required, `api_base` defaults to `https://api.typesafe.ai/v1`; serves `/v1/systemone` only; its Messages entry points return a clear 400. See §4.
- `type: gateway`: flat endpoint URLs `anthropic:` / `openai_chat:` / `openai_responses:` (at least one) plus optional additive `systemone:`, each with `<endpoint>_api_key` falling back to the provider-level `api_key`; `anthropic_thinking_when_absent`, `openai_chat_reasoning_echo`; `provider_routing` ignored with a startup warning on `openai_responses`; old nested blocks are rejected with migration guidance. See §5.
- Claude Code client setup: `ANTHROPIC_BASE_URL=http://127.0.0.1:<listen>` + `ANTHROPIC_AUTH_TOKEN=<server.api_key>`.

## Testing conventions

- **>97% region coverage** is the standing bar (`cargo llvm-cov --lib --bins --tests`), tracked in `docs/TEST_PLAN.md`. New code is expected to keep it; unit tests live next to the module, integration tests in `tests/` (`server.rs`, `integration_router.rs`, `auth.rs`, `secrets_file.rs`, `subprocess.rs`, `verify_deepseek_thinking.rs`). Subprocess tests that spawn the binary belong in `tests/`, not in `src/main.rs`'s own `tests` module: only an integration test gets `CARGO_BIN_EXE_llmproxy`, and only then does `cargo test` build the binary target — a clean `cargo test --lib --bins --tests` run produces no `<profile>/llmproxy` for a unit test to find, and cargo 1.100 moved the unit-test harness under `<profile>/build/<pkg>/<hash>/out/` as well.
- HTTP behavior is tested with `wiremock` (`body_partial_json` for presence, a custom `JsonFieldAbsent` matcher for absence); handlers via `axum::Router` + `tower::ServiceExt::oneshot`.
- Tests isolate env: `XDG_DATA_HOME` → tempdir for token-store tests; `LLMPROXY_TEST_GITHUB_BASE_URL` to redirect device-flow endpoints to wiremock. Every test that reads or writes a process-global env var must hold `test_support::env_lock()` (the RAII `EnvGuard`): it serializes the access, restores every variable it touched on drop — including during panic unwinding — and tolerates a poisoned mutex, so one failing test cannot cascade into the rest of the suite. The guard is **not reentrant**: helpers take `&mut EnvGuard` instead of locking again, and it must be bound to a name (`let mut env = env_lock();`) — `let _ = env_lock();` releases the lock immediately.
- Use the `expect_variant!` macro (`src/lib.rs`) for match-style assertions — it centralizes the panic string, which coverage treats as unreachable.
- Issues and the rationale for past fixes live on the GitHub issue tracker (https://github.com/zhouqt/llmproxy/issues).
