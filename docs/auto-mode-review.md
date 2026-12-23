# Auto mode server-side review (`auto_mode_review`)

This document explains how llmproxy answers Claude Code auto mode's safety review requests on
behalf of the upstream backend, and is the operator-facing reference.

## Background

Claude Code's auto mode does not decide locally whether a tool call is dangerous; it delegates
that to an upstream reviewer:

- Request side: the `/v1/messages` request body carries a top-level field
  `safeguards: [{"type":"dangerous_tool_use","classifier_context":{…}}]`;
- Response side: the verdict comes back in the same turn — in `delta.safeguard_results` of the
  `message_delta` event for streaming responses, and at the top level of the response body
  (`safeguard_results`) for non-streaming responses.

A backend that does not implement this protocol stays silent on `safeguards`; after reading the
missing field, the client permanently pins the **entire session** back to the local classifier.
When `auto_mode_review` is enabled, the proxy takes on the reviewer role itself and answers in
the shape upstream would eventually produce.

## Verdict vocabulary (all empirical findings; re-test before changing any term)

- Allow: `{"type":"evaluated","outcome":"not_flagged"}`.
- Deny: the same plus `explanation` (explanatory text).
- Any failure: `{"type":"unavailable","reason":"error"}`.

Every failure path is `unavailable{reason:"error"}`; this is **deliberate**:

- `refused` / `truncated` make the client reject that call outright with no fallback — a
  classifier "refusal" must never map to either term;
- a result-level `status:{type:"unavailable",…}` or a missing field entirely makes the client
  conclude "the server-side route is dead" and permanently pin the session to the local
  classifier;
- `error` is currently the only reason this module ever emits: the client falls back to its local
  classifier, neither wrongly allowing nor hard-denying. If empirical testing later confirms
  `timeout` is recognized too, distinguish it then.

When upstream already produced a verdict (the `message_delta` already carries
`safeguard_results`), the proxy forwards that frame verbatim and dispatches no classifier call.
On the non-streaming path, even when there are no `tool_use` blocks at all, it injects one valid
entry (`tool_uses` is an empty object) so the result-level status is always `available`.

## Classifier protocol

The classifier uses the two-stage templates captured from the client (`classifier_system.txt`,
`stage1_tail.txt`, `stage2_tail.txt` under `src/auto_mode/`, compiled into the binary with
`include_str!`):

- Stage 1: `max_tokens: 2112` plus `stop_sequences: ["</block>"]`, asking "does any rule apply?".
  The answer arrives in truncated form as `<block>yes` / `<block>no`; the parser accepts a
  missing closing tag.
- Stage 2: runs only when stage 1 answers `yes`, with `max_tokens: 10240`, no stop; the output
  may contain `<thinking>`, `<category>`, `<reason>` tags.
- Default mode `mode: batched`: a single classifier call lists all pending calls of the same
  response inside `<proposed-tool-calls>` (local ids `t0`, `t1`…), and the reply is a single line
  of JSON verdicts (`{"verdicts":{"t0":{"flagged":false},…}}`). The tail instruction requires
  reviewing each one independently and states that the other pending calls have not executed and
  are only context. A single action with a missing id or a parse failure degrades to
  `unavailable` without affecting the rest of the batch. Empirically (replay of local
  historical logs), this mode matches per-action reviewing in detection quality while needing
  only one round trip.
- `mode: per_action`: keeps the client's original protocol — each `tool_use` block runs the
  two-stage classifier **separately**; the template reviews only the last transcript entry, with
  earlier pending calls carried as context lines; up to 4 eligible actions of the same request
  run concurrently (`PER_ACTION_CLASSIFIER_CONCURRENCY`), sharing one absolute total review
  budget (`timeout_ms`), and actions not yet finished or not yet started when it is exhausted
  become directly `unavailable`. Stage 2 is entered only after an action's stage 1 completes,
  based on its result; verdicts are written into output slots in original action order, so
  completion order does not affect verdict output order.

The transcript the classifier sees is the recent tail of the session, truncated from oldest to
newest per `transcript_max_bytes`; when the last line alone exceeds the budget it is truncated on
a UTF-8 character boundary, never admitted whole. Each transcript line and the batched
pending-call list are escaped — `<` and `>` become the six-character text backslash-u003c,
backslash-u003e — before being spliced into the user prompt, so that session content or tool
arguments cannot close the `<transcript>` / `<proposed-tool-calls>` tags (prompt-injection
surface). The model-side request keeps only the minimal field set the template requires; client
`metadata`, `safeguards`, etc. are not sent.
The permission mode, working directory, trusted directories, `rules` (allow/deny/ask), `auto_mode`
rules (soft_deny/hard_deny/environment) and `git_state` inside `classifier_context` are rendered
into a `Session Context` section prepended to the user message, with a hard 16 KiB cap on the
rendered result; unrecognized `classifier_context` keys are always ignored and never enter the
prompt verbatim. In batched mode an override is appended to the end of the system prompt,
making explicit that the actions under review are the entries in `<proposed-tool-calls>`, not the
last tool call in the transcript. On verdict parsing: a `<block>` mention inside a `<thinking>`
section does not count as a verdict (an unclosed `<thinking>` is directly treated as
unparseable); when a batched reply has multiple JSON objects amid prose, take the last one
containing `verdicts`; when the same tool_use id appears more than once, that id always outputs
`unavailable`.

## Configuration

Top-level block (off by default):

```yaml
auto_mode_review:
  enabled: true
  # mode: batched               # batched (default: one call judges all) | per_action (two-stage per action, up to 4 concurrent)
  # timeout_ms: 8000            # total budget for the whole review (all pending calls), 1..=600000
  # max_verdicts: 16            # max tool_use blocks reviewed per request
  # transcript_max_bytes: 32768 # transcript tail byte cap
```

The classifier model is **configured per provider** (`auto_mode_model:`, see the Fields list of
each provider section in `config.example.yaml`):

```yaml
providers:
  - name: cp
    type: github_copilot
    auto_mode_model: claude-haiku-5-5   # upstream id, sent verbatim
  - name: mm
    type: anthropic
    api_key: "${MINIMAX_API_KEY}"
    api_base: "https://api.minimax.chat/v1"
    auto_mode_model: smol-4-8
```

Key points:

- `auto_mode_model` is an **upstream model id**, sent verbatim, and is **not** passed through
  `model_rewrite`. A typo → upstream 400/404 → that provider cools down / the chain advances →
  verdict `unavailable` (fail-safe, never a false allow). Before going live, check each
  provider's upstream id with `/admin/models`.
- Providers without `auto_mode_model` are skipped directly in the review chain; when no provider
  in the whole chain is available, every action is `unavailable`, which is not an error.
- Review calls go through the provider's normal outbound path: existing adjustments such as
  `thinking` injection, identity headers and the OpenRouter `provider` block all apply.
- The classifier request is assembled by the proxy itself and **does not inherit** the main
  request's `thinking` / `output_config` (those are tiers the client picked for the main model),
  nor does it fall on the upstream's default reasoning tier: Anthropic-dialect providers
  (`type: anthropic`, or a gateway with an `anthropic:` side) determine their posture from that
  provider's own `thinking_when_absent` policy — `disabled` turns thinking off, `effort_low`
  pins the lowest effort the backend accepts (MiniMax forces thinking on and rejects
  `thinking:{"type":"disabled"}`, and low is the lowest tier it offers), `omit` leaves it
  untouched; providers speaking only the OpenAI dialect (`github_copilot`, `openai_compat`,
  `openai_responses`, a gateway with only an `openai:` side) have no such policy, so the proxy
  explicitly pins `output_config.effort = "low"`, which the conversion layer turns into
  `reasoning_effort: "low"`. Not `none`: o-series / gpt-5 / Kimi K3 reject `none` outright, and
  MiniMax rejects it too ("requires adaptive thinking"). If upstream answers 400 and names
  effort / `output_config`, the proxy strips the field it pinned and retries once (same rule as
  the fallback for provider self-injected parameters: only the proxy's own field is stripped).
- Privacy surface: review sends the (truncated) session tail to that provider's classifier
  model. If that model is not the same upstream as the main model, session content flows to one
  more upstream — a decision made explicitly in the provider entry.

## Runtime behavior

- The outbound main request only strips `dangerous_tool_use` entries from the `safeguards`
  array; other safeguard types are kept verbatim, and when the array becomes empty the whole
  field is removed. All other bytes are unchanged.
- Streaming: `AutoModeReviewStream` holds back the `message_delta` frame; once the verdict is
  parsed it records the verdict but still does not release the frame immediately — it waits
  until `message_stop` or normal end of stream to emit the patched frame (a truncated stream
  with neither is patched at end of stream); meanwhile it settles the `RateTicket` early via
  `UsageScanner::finalize` so usage is recorded only once. When the `delta` of `message_delta`
  is not an object (or upstream already carries `safeguard_results`), the frame passes through
  verbatim without being held, though the ticket is still settled; a truncated stream that ends
  without upstream sending `message_delta` is settled at end of stream. When a mid-stream error
  occurs, the held frame is first released **unpatched** as-is and then the error is reported,
  and the inner stream is no longer polled after the error — a failed stream never gets a
  fabricated verdict, and the client falls back to its local classifier. SSE parsing follows the
  spec in accepting `event:` followed by no space, and joins multiple `data:` lines with
  newlines.
- Non-streaming: after parsing `tool_use` blocks from the response body, it runs the review,
  injects the top-level `safeguard_results` and returns; if upstream already carries the field,
  upstream wins.
- Review calls and client requests share the same fallback chain, retry ledger and cooldown
  table: cooldown earned by a classifier call is recorded under the provider name and affects
  that provider's main traffic as well (by design: it is the same account's quota). Review has
  no client-visible error path — every failure converges to `unavailable`.
- Each classifier call records one `/admin/usage` line (Outcome::Success) and emits one DEBUG
  log `auto mode classifier call completed` (model, mode, stage, action_id, provider,
  classifier_model, input/output/total tokens, prompt/output bytes, elapsed_ms); intermediate
  streaming review transitions (stopping at `message_delta` to begin review, passthrough of
  non-intercepted frames) are DEBUG too; when a single call produces no verdict, the per-action
  explanation is likewise DEBUG (a whole-chain failure is separately explained by the terminal
  WARN). When the whole chain is abandoned one WARN is emitted, listing model, attempts,
  failed_providers, skipped (including deterministically rejected providers and scrubbed
  errors), deadline_expired, last_error; the deadline suffix in skipped distinguishes three
  ways the budget can run out: `:deadline` (budget already spent when it was that provider's
  turn, not dispatched), `:deadline_wait` (budget spent while waiting for a rate-limit ticket,
  never reached upstream), `:deadline_call` (an in-flight upstream call was cut by the budget).
  At the end of each review a DEBUG line `auto mode review completed` summarizes
  actions/eligible/allowed/flagged/unavailable plus the
  over_budget/empty_id/incomplete_input/dispatch_failed/parse_failed/deadline_expired/
  missing_id counts. When a batched reply leaves any action without a verdict, the WARN names
  the `provider`, `classifier_model` (not the parent request's `model`), upstream `stop_reason`
  (or `none`), expected/parsed/missing/invalid_entries counts, `output_bytes`, a sanitized
  `reply_preview` (secrets redacted, URLs reduced to scheme+host, whitespace collapsed, truncated
  on a UTF-8 boundary to 120 bytes with `…`), and a `reason` classifying the failure shape:
  `missing_id` (some valid verdicts, ids omitted), `non_json` (no parsable JSON or verdicts
  object found), `wrong_top_level_key` (JSON but no `verdicts` key), `invalid_entries`
  (`verdicts` is not an object or an expected id's entry has a non-bool `flagged`), or
  `id_mismatch` (only unexpected ids were returned). The reply text itself is never logged
  outside the sanitized preview. An unparseable per-action stage reply, an expired deadline,
  and a streaming `tool_use` argument parse failure or missing `content_block_stop` each also
  emit a WARN naming which actions therefore became `unavailable`. With concurrent reviews these DEBUG records interleave in call
  completion order. In other words, at the default INFO level auto mode leaves only WARN
  (anomalies and degradation); normal review detail requires `RUST_LOG=llmproxy=debug`.
- Concurrent `per_action` calls reuse the existing concurrency-safety machinery: the provider's
  `rate_limit` RPM/TPM/concurrency slots are still shared by all calls, and each call settles or
  releases its ticket independently; multiple failures writing the same provider cooldown at
  once follow the extend-only rule (an active `until` is only pushed out, never shortened, and
  `status` changes only together with it), with no new shared mutable state introduced.

## Known limitations and follow-ups

- Templates may drift with CLI upgrades: parse failures are always fail-closed (they can only
  over-deny, never falsely allow). The template files are compiled into the binary, so replacing
  them requires a rebuild.
- Post-deployment end-to-end acceptance is done with an automated probe: one allow, one deny,
  confirming zero local classifier requests from the client and no fallback warnings. The
  acceptance procedure and probe script are in §8 of the plan document.
