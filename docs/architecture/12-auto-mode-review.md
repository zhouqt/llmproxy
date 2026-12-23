# 12. Auto mode review

Part of the [architecture index](../architecture.md).


The Chinese operator reference is `docs/auto-mode-review.md`; this section is the
invariant record.

Auto mode review is a server-side stand-in for the upstream `safeguards`
protocol (`src/auto_mode.rs` + `AutoModeReviewStream` /
`inject_nonstreaming_verdicts` in `src/server.rs`). Claude Code's auto mode
reviews tool calls remotely: the `/v1/messages` request carries a top-level
`safeguards: [{"type":"dangerous_tool_use","classifier_context":{…}}]` and the
client reads the verdict back in the same turn — `message_delta.delta.safeguard_results`
(streaming) or a top-level `safeguard_results` (non-streaming).

### Request stripping

With `auto_mode_review.enabled` the proxy strips the `dangerous_tool_use`
entries from the outbound main request (`strip_review_request`) whenever the
`safeguards` field is present — even when no usable review entry was captured,
so a compat backend never 400s on it and retires the beta; other safeguard kinds
are retained, and the key is removed when nothing remains.

### Dispatch: batched (default) and per_action

The proxy classifies the pending `tool_use` blocks on a provider's
`auto_mode_model` and injects the result. Dispatch is `auto_mode_review.mode`
(default `batched`):

- `batched` — one classifier call lists every proposed call under a
  request-local id (`t0`, `t1`, …) in a `<proposed-tool-calls>` tail that
  instructs the classifier to judge each independently (the others have not
  executed — background, not part of the action under evaluation), and the reply
  is one JSON object `{"verdicts":{"t0":{"flagged":bool,"reason":…}}}`
  (`parse_batch_verdicts`; markdown fences and prose around the JSON are
  salvaged, with the last balanced `verdicts` object winning, and a
  missing/invalid per-id entry degrades only that action to `unavailable`). The
  incomplete-reply WARN records the real `provider`/`classifier_model`,
  upstream `stop_reason`, a redacted/truncated `reply_preview`, and a `reason`
  taxonomy (`non_json`/`wrong_top_level_key`/`invalid_entries`/`id_mismatch`/
  `missing_id`); the verdict logic itself is unchanged. The
  batched `max_tokens` scales per action (`4096` each, floor = stage-2 10240,
  ceiling 32768) so a backend that spends its budget on reasoning does not
  truncate the verdicts.
- `per_action` — keeps the client's harvested two-stage protocol per block
  instead: stage 1 asks "does any rule apply?" with `max_tokens: 2112` +
  `stop_sequences: ["</block>"]`, so the answer arrives deliberately truncated
  as `<block>yes` / `<block>no` (the parser must accept the missing close tag
  and ignores `<block>` mentions inside complete `<thinking>` spans; an unclosed
  `<thinking>` is `Unparsable`); stage 2 runs only on `yes` with
  `max_tokens: 10240`, no stop sequence; each block gets its own run with
  earlier pending calls riding along as context lines (the template judges only
  the last transcript entry). Up to `PER_ACTION_CLASSIFIER_CONCURRENCY` (4)
  eligible actions run concurrently; each action finishes stage 1 before
  deciding whether to run stage 2, and all share one absolute `timeout_ms`
  deadline. Verdicts fill indexed slots, so output order stays the original
  action order regardless of completion order, while usage rows and DEBUG logs
  can interleave in completion order.

Real-log replay (155 actions, 56 responses) measured batched recognition on par
with per-action at one round trip per response.

### Prompt safety

Untrusted data in the classifier prompt (transcript lines and the proposed-call
listing) is escaped (`<`/`>` become the six-character text backslash-u003c /
backslash-u003e) so it cannot close the wrapper tags; `session_context` renders
only whitelisted fields and is capped at 16 KiB; `tail_lines` truncates an
over-budget final line on a char boundary; duplicate tool-use ids in the result
map are emitted as `unavailable`.

### Verdict vocabulary is fail-safe by construction

- allow → `{"type":"evaluated","outcome":"not_flagged"}`
- deny → the same plus `explanation`
- every failure (classifier error, `timeout_ms` spent, unparseable answer,
  `max_verdicts` exhausted, no provider with `auto_mode_model`, gate closed) →
  `{"type":"unavailable","reason":"error"}` — the only `unavailable` reason ever
  emitted, because `refused`/`truncated` make the client hard-deny the call and
  a result-level `unavailable` (or an absent field) pins the whole session to
  the local classifier for good

Upstream verdicts win only when well-formed: a non-empty `safeguard_results`
array on the upstream's own `message_delta` (or top-level when non-streaming) is
forwarded verbatim and no classifier work is dispatched; a null / non-array /
empty placeholder counts as absent and is synthesized over. Only the first
interceptable `message_delta` synthesizes — later deltas pass through verbatim.

The non-streaming path always injects the well-formed entry, even with an empty
`tool_uses` map (a text-only answer still needs the result-level `available`
status).

### Streaming injection

Streaming injection is owned by `AutoModeReviewStream`, which holds the
`message_delta` frame until the review resolves — settling the `RateTicket`
early from `UsageScanner::finalize` so the stream's usage is recorded exactly
once — then keeps the patched delta parked until a `message_stop` event or
stream end proves the stream completed; a transport error releases the held
frame **unpatched** (it drains one inner item before patching, so an error that
arrived while parked wins the race), and after an inner error the wrapper never
polls the inner stream again: a failed stream never earns a synthesized verdict
(the client then falls back to its local classifier).

### Classifier calls

Classifier calls run through `Router::auto_mode_classify`: same chain walk,
retry accounting and cooldown as a client request; the model is patched verbatim
from `auto_mode_model` (**not** through `model_rewrite`), so it must be an
upstream id (`/admin/models`); the provider's own outbound fixes apply unchanged
(thinking injection, identity headers, OpenRouter provider block); the whole
review runs against a single absolute `timeout_ms` deadline set when the review
starts (in `per_action` mode up to four actions are in flight concurrently
against it, and actions unfinished or unstarted when it expires are
`unavailable`; in `batched` mode the one call either lands before the deadline
or every eligible action is `unavailable`). Concurrent per-action calls share
the existing provider rate-limit and cooldown state: every ticket settles or
releases independently, and cooldown writes stay extend-only: an active `until`
is only pushed out, never shortened, and `status` only changes together with
the deadline, with no new shared mutable state in the review. A cooldown the classifier earns benches the
provider for the parent request too (cooldown is keyed by provider name).

The classifier request is our own template, so an upstream `Advance`/`Abort`
outcome just ends the attempt — there is no client-facing error path and never a
fabricated verdict.

Its reasoning posture is pinned and never inherited: the client's `thinking` /
`output_config` belong to the main model and are absent from the classifier
template, and the backend's default reasoning level must not apply either.
Providers on the Anthropic dialect (`type: anthropic`, or a gateway with an
`anthropic:` endpoint) keep their own `thinking_when_absent` policy: `disabled`
switches thinking off, `effort_low` pins the cheapest effort the backend
accepts (MiniMax forces thinking on and rejects
`thinking:{"type":"disabled"}`), `omit` sends neither field. Providers that
speak only the OpenAI dialect (`github_copilot`, `openai_compat`,
`openai_responses`, a gateway with no `anthropic:` endpoint) have no such policy,
so the proxy pins `output_config.effort = "low"` → `reasoning_effort: "low"` —
never `none`, which o-series / gpt-5 / Kimi K3 reject. A 400 that names the
pinned effort strips exactly that field and retries once, mirroring the
provider's injected-parameter fallback.

The review deadline is reported by where it bit: the WARN's `skipped` entries
read `name:deadline` (budget already spent when the provider was reached —
nothing dispatched), `name:deadline_wait` (budget spent while waiting for a
rate-limit ticket — the upstream was never called) or `name:deadline_call`
(the upstream call was in flight and got cut off).
