# Functional Test — Bug Report

> Generated during `func-test-round` branch testing using debug-env
> (`debug-env/docker-compose.perf.yaml`) and the shared `config.dev.yaml`
> with `mock_anthropic`, `mock_chat`, `mock_responses`, and `mock_flaky`
> providers.
>
> The proxy is run from the perf image `localhost/debug-env_llmproxy:latest`,
> mock from `debug-env/mock-upstream/mock_server.py`. No production code
> was modified during these tests.

| ID | Round | Severity | Status | Title |
|---|---|---|---|---|
| BUG-R3-1 | 3 | High (correctness) | Open | Responses SSE: missing `content_index` on `response.output_text.delta` discards entire text stream |
| BUG-R32-1 | 32 | Medium (input validation) | Open | Empty `messages` array accepted; should be 400 per Anthropic schema `minItems: 1` |
| OBS-R40-1 | 40 | Low (spec drift) | Open | `role: "system"` inside `messages[]` accepted and forwarded verbatim; Anthropic spec forbids system role in messages |

---

## BUG-R3-1 — Responses SSE: missing `content_index` on `response.output_text.delta` discards the entire text stream

**Round 3 — streaming**

### Symptom

A streaming request to a model served by the `openai_responses` provider
that emits per-character `response.output_text.delta` events without
`content_index` produces an Anthropic SSE stream with **zero
`content_block_delta` frames**. The client receives
`message_start → content_block_start → content_block_stop →
message_delta → message_stop` and an empty assistant message.

### Reproduction

```bash
# Pre-reqs: mock upstream on :9000, llmproxy perf on :1025 (perf stack)
curl -sS -N -X POST http://127.0.0.1:1025/v1/messages \
  -H "authorization: Bearer sk-llmproxy-1234" \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"mock-responses","max_tokens":128,"stream":true,
       "messages":[{"role":"user","content":"stream responses"}]}'
```

Observed output (truncated):

```
event: message_start\n
data: {...}\n
event: content_block_start\n
data: {...}\n
event: content_block_stop\n
data: {"type":"content_block_stop","index":0}\n
event: message_delta\n
data: {"type":"message_delta","delta":{},"usage":{...}}\n
event: message_stop\n
data: {"type":"message_stop"}\n
```

(No `content_block_delta` between `content_block_start` and
`content_block_stop`; the assistant text is empty.)

### Root cause

`debug-env/mock-upstream/mock_server.py:327-333` constructs
`response.output_text.delta` frames with only
`{type, item_id, output_index, delta}` — `content_index` is omitted.

`src/responses.rs:388-393` declares:

```rust
#[serde(rename = "response.output_text.delta")]
ResponseOutputTextDelta {
    item_id: String,
    output_index: u32,
    content_index: u32,   // <-- required, no #[serde(default)]
    delta: String,
},
```

`src/providers/openai_responses.rs` logs
`skipping malformed Responses SSE line: {...} (missing field content_index)`
for every delta, dropping them.

Proxy debug logs (verbatim from the test run):

```
DEBUG skipping malformed Responses SSE line:
      {"type":"response.output_text.delta","item_id":"msg_x",
       "output_index":0,"delta":"M"} (missing field `content_index`)
DEBUG skipping malformed Responses SSE line:
      {"type":"response.output_text.delta","item_id":"msg_x",
       "output_index":0,"delta":"o"} (missing field `content_index`)
... (one per character)
```

### Impact

- The test mock (and any provider that legitimately omits
  `content_index` from the delta event — e.g. Copilot per the code's own
  comments on `ResponseReasoningTextDelta` at `src/responses.rs:399-407`
  where `#[serde(default)]` IS applied) loses **all** incremental text.
- The non-streaming path (`response.completed` with snapshot text) is
  not affected (the snapshot is parsed via `output[].content[]`).
- The non-streaming `mock-responses` request in Round 1 worked because
  it goes through `src/conversion/responses.rs`, not the SSE translator.

### Suggested fix

Mark `content_index: u32` with `#[serde(default)]` on
`ResponseOutputTextDelta`, `ResponseOutputTextDone`, and any sibling
event that the OpenAI Responses / Copilot implementations are known to
omit `content_index` on. The structural reasoning mirrors the
`sequence_number` / `content_index` defaults already applied to the
reasoning variants immediately below it in the same enum
(`src/responses.rs:399-410`, `405-417`).

### Evidence

- Mock stats confirm 283 upstream `openai_responses` requests, all
  receiving the same delta event shape.
- Proxy debug log lines (`podman logs llmperf-llmproxy`) show 32+
  `skipping malformed Responses SSE line` entries per request, matching
  the 64-token stream rendered by `mock_server.render_responses_sse()`.
- Equivalent Anthropic-passthrough (`mock-anthropic`) and OpenAI-Chat
  (`mock-chat`) streams produce correct `content_block_delta` frames
  in the same run, isolating the bug to the Responses SSE translator.

---

## BUG-R32-1 — Empty `messages` array accepted; should be 400 per Anthropic schema `minItems: 1`

**Round 32 — empty messages**

### Symptom

`POST /v1/messages` accepts `{"model": "...", "messages": []}` and returns
a successful response (with the mock upstream's default `"Hello from
mock."` echo). The Anthropic Messages API spec requires at least one
message in the array (`minItems: 1`); Claude Code and other real
clients always send ≥1 message, but a misbehaving / exploratory client
should be rejected with `400 invalid_request_error`, not silently
"completed" with a synthetic-looking assistant turn.

### Reproduction

```bash
curl -sS -i -X POST http://127.0.0.1:1025/v1/messages \
  -H "authorization: Bearer sk-llmproxy-1234" \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"mock-anthropic","max_tokens":16,"messages":[]}'
```

Observed:

```
HTTP/1.1 200 OK
content-type: application/json
{"id":"msg_...","type":"message","role":"assistant",
 "content":[{"type":"text","text":"Mock reply: Hello from mock."}],
 "model":"mock-anthropic","stop_reason":"end_turn","usage":{...}}
```

Expected (per Anthropic reference):

```
HTTP/1.1 400 Bad Request
{"type":"error","error":{"type":"invalid_request_error",
 "message":"messages: must contain at least 1 item"}}
```

### Root cause

`src/anthropic.rs:13-15` declares:

```rust
pub struct MessagesRequest {
    ...
    pub messages: Vec<Message>,
```

`Vec<Message>` with no `#[serde(...)]` constraints and no constructor
check accepts a zero-length array. There is no `minItems`-equivalent
in the Rust extractor (`src/extractor.rs`) or request handler
(`src/server.rs`). A defensive test exists for the non-streaming
Responses path (`src/conversion/responses.rs:1375`), confirming
"empty messages must serialize cleanly" — but no test asserts that
empty messages are *rejected* at the HTTP boundary.

### Impact

- Anthropic-API-compatible clients can submit a degenerate request and
  receive a 200 + a synthetic assistant turn, masking upstream routing
  bugs.
- For the `openai_responses` provider, the empty messages list is
  serialized as `input: []` upstream, which the OpenAI Responses API
  rejects with its own 400 — so the proxy "forwards the validation
  responsibility" to the upstream. For the Anthropic passthrough and
  OpenAI Chat dialects, the empty message array travels verbatim and
  the upstream's response (mock echo) is what the client sees.
- Latent: this bug also affects `count_tokens` indirectly (since
  `count_tokens_handler` does not check `messages.len()` either, but
  `estimate_request_tokens` is robust).

### Suggested fix

Add a length check in the `messages_handler` (or in a custom
extractor / `MessagesRequest::validate()`):

```rust
if req.messages.is_empty() {
    return Err(ProxyError::BadRequest(
        "messages: must contain at least 1 item".into(),
    ));
}
```

This matches the Anthropic reference schema's `minItems: 1` and is
consistent with the existing 400 responses for other malformed
requests (`"bad request: invalid request body: ..."`).

---

## OBS-R40-1 — `role: "system"` inside `messages[]` accepted and forwarded verbatim

**Round 40 — unknown body fields**

### Observation

`POST /v1/messages` accepts `messages: [{"role":"system", ...}]` and
forwards the request to the upstream (mock or real provider) without
normalising. The Anthropic Messages API explicitly disallows the
`system` role inside `messages[]` (the system prompt must be passed
via the top-level `system` field). Sending it is a client bug; the
proxy silently forwards it, deferring the error to the upstream —
which in our test stack happens to be the mock, which echoes back
unconditionally, masking the misconfiguration.

### Reproduction

```bash
curl -sS -i -X POST http://127.0.0.1:1025/v1/messages \
  -H "authorization: Bearer sk-llmproxy-1234" \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"mock-anthropic","max_tokens":16,
       "messages":[{"role":"system","content":"a"}]}'
```

Observed: HTTP 200, `"Mock reply: a"`. Expected (per Anthropic spec):
HTTP 400 `invalid_request_error: messages: role "system" is not
allowed; use the top-level system field`.

### Why this is filed as `OBS` not `BUG`

The proxy is intentionally permissive — `MessagesRequest` has no
`deny_unknown_fields` so it can forward new fields Anthropic ships
(`output_config`, `service_tier`, `container`, etc.) without code
changes. The same permissiveness is what lets `"role":"system"` pass
through. Whether that should be tightened is a policy choice (vs.
catching the error at the upstream and surfacing it there). Operators
running against a real Anthropic upstream do get a 400 eventually; the
cost of this observation is the upstream request and the misleading
"success" log line, not data corruption.

### Suggested follow-up

Either accept this as a documented permissiveness trade-off, or add a
`validate()` on `MessagesRequest` that rejects `role` values outside
`{"user", "assistant"}` for non-streaming entry — noting that
`redacted_thinking` and `thinking` blocks are now permitted in
messages, so the validator must allow those block shapes too.