# 6. Client-side rate limiting

Part of the [architecture index](../architecture.md).


`src/rate_limit.rs`, the `rate_limit:` provider block. Three knobs:

- `rpm` / `tpm` — rolling 60 s sliding-window logs, strictly stronger than any
  upstream fixed-minute window, so exact documented values are safe
- `max_concurrency` — tokio `Semaphore` for GLM/DeepSeek-style in-flight caps

`acquire` waits up to `max_wait_ms` (default 2000, `0` = never wait) and on
timeout the router records a `LocalSkipReason::Throttled` and moves to the next
chain entry — **never a cooldown**: pacing exhaustion is transient local state,
not an upstream fault (throttle skips stay out of `x-llmproxy-failed-providers`,
same third-party policy as cooldown skips).

### Where the gate sits

In the Router's chain walk at all five dispatch points (`complete`, `stream`, the
Responses pair, the Chat pair and `systemone_complete`), fully pre-first-byte;
every retry re-acquires.

### Token estimates and settles

- Messages — estimate `estimate_typed_tokens` (input heuristic + `max_tokens`
  reserve); settle to the upstream's input+output+cache_creation
- Responses — estimate `Router::responses_text_estimate` from the raw client
  body; settle to `usage.total_tokens` (fallback input+output) on JSON, or the
  terminal SSE event via `ResponsesUsageScanner` on stream
- Chat — estimate `Router::chat_text_estimate` (reserve =
  `max_completion_tokens` else `max_tokens`); settle to the JSON `usage` or the
  `include_usage` chunk via `ChatUsageScanner`
- System One — estimate `Router::systemone_text_estimate` — the string-leaf
  heuristic over the raw body with the image-bearing subtrees (`assets`,
  `image`, `images`) removed, no output reserve; settle to `usage.input_tokens`
  only (the billable figure; output is free)

Token accounting: charge at admit, `settle` to the upstream-reported figures
afterwards — drift self-corrects; a zero total keeps the estimate (conservative).

The System One estimate removes the image-bearing subtrees because a base64
image would otherwise be counted as text at chars/3.5, off by 100–1000×.

Because the pre-dispatch charge includes the `max_tokens` reserve, the window is
stricter than the upstream's own input+output accounting: `tpm` must hold
`typical input + max_tokens` per concurrent request, and a `tpm` below one
request's estimate skips that request outright (logged once per minute as
`rate_limit.tpm is below the estimated request size`).

### Release is ownership-driven

The `RateTicket` carries the semaphore permit, so a client disconnect mid-stream
drops the ticket with the body and the slot returns — no leak path.

A dispatch that never happens (a protocol/conversion skip) calls
`RateTicket::refund` instead of `settle`: the rpm/tpm capacity goes back
untouched, so a provider that cannot serve a request is not throttled by it
afterwards. The same applies when the `acquire` future is cancelled at the
concurrency-semaphore await (client disconnect while queued): a `WindowCharge`
RAII guard refunds the window charge because no ticket exists yet to carry it.

`Router::new` builds the limiter map from the config it already holds, so no
construction site threads anything.

### Client-controlled strings are bounded before they are retained

`model` is capped at 256 bytes (`util::MAX_MODEL_NAME_LEN`) in every inbound
view — `AppMessages`, the typed `/v1/responses` parse, `ChatInbound::from_raw`,
`SystemOneInbound::from_raw` (422 `string_too_long`) — because the name is
copied into the usage ring (100 000 rows by default) and every request log line,
so a body-limit-sized name (32 MiB) would be retained per request.

The tpm estimate also clamps the client-supplied output reserve (`max_tokens` /
`max_completion_tokens` / `max_output_tokens`) at `MAX_OUTPUT_RESERVE_TOKENS` (1M
tokens) and the window arithmetic is saturating throughout (`try_admit`, the
charge, `token_eta`), so a `max_tokens` of `u64::MAX` is throttled as "never
fits" instead of overflowing the window.
