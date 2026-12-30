# 2. The `/v1/responses` route

Part of the [architecture index](../architecture.md).


```
POST /v1/responses (OpenAI Responses shape, raw JSON)
 → auth middleware (same bearer token; 401/429 rendered in the OpenAI envelope)
 → OpenAiJson<serde_json::Value> extractor (same body limit; rejections in the OpenAI envelope)
 → responses_handler → responses_inner (src/server.rs)
    → typed ResponsesRequest parse off the SAME Value (conversion path) + raw Value (passthrough path)
    → Router::responses_stream : Router::responses_complete (src/router.rs)
       → same chain walk as the Messages route, plus local-skip reasons
          (not_convertible / protocol_skip / throttled); none of them cools a
          provider down
          → openai_responses → raw passthrough to {api_base}/responses (model patched; identity applied)
          → github_copilot   → raw passthrough to its /responses (endpoint negotiation stays inside Copilot)
          → openai_compat    → Responses→Chat request, Chat→Responses response / SSE
          → gateway          → encode-first: openai_responses → openai_chat → anthropic
          → anthropic        → Responses→Messages request, Messages→Responses response / SSE
          → systemone        → trait default → protocol_skip
    → JSON (upstream body with `model` echoed back) or Responses SSE
```

Errors on this route are rendered as `{"error":{message,type,code,param}}`
(`OpenAiError` in `src/error.rs`), never in the Anthropic envelope.

### Every LLM dialect serves the route

Everything above `/v1/messages` is protocol-neutral (auth, body limit,
cooldown, chain walk, usage records). What differs is how each provider
dialect encodes a Responses request:

- `openai_responses` and `github_copilot` **pass it through raw** (the client
  body is a `serde_json::Value`; only `model` — and `stream` on the streaming
  call — is patched, plus the provider's existing outbound fixes: identity
  headers, Copilot's high-risk field strip and token refresh)
- `openai_compat` **converts** (Responses→Chat request, Chat→Responses
  response / SSE)
- `anthropic` **converts** (Responses→Messages request, Messages→Responses
  response / SSE)
- a `gateway` selects encode-first among its configured LLM endpoints:
  `openai_responses` → `openai_chat` → `anthropic`
- `systemone` inherits the trait default and is **skipped** (it is not an LLM
  message dialect)

A structurally unrepresentable request is `not_convertible` and advances to
the next endpoint; a missing dialect is never reported as a protocol skip.
"Passthrough" means the request body is not reshaped by conversion — it does
not mean the provider's outbound layer is bypassed.

### Skip semantics

Three skip reasons exist solely for this route: `InboundProtocol`
(`protocol_skip`), `NotConvertible` (`not_convertible`) and the shared
`Throttled`. A skip **cools nothing down and spends no retry budget** (it is not
an upstream fault), and a chain that is entirely skips terminates in
`RouterBadRequest` naming every provider's reason rather than
`AllProvidersCoolingDown`. A mixed log — a real cooldown plus skips — stays
`AllProvidersCoolingDown`, decided by inspecting the attempt log rather than an
"all skipped" counter.

### Two body views, one source of truth

The handler extracts a raw `serde_json::Value` and parses a typed
`ResponsesRequest` from the same value. The raw view is what passthrough
providers forward (byte-level field fidelity); the typed view is what the
converter and the router read. The non-streaming response returned to the client
is likewise the **upstream's own JSON with `model` patched** — the typed
`ResponsesResponse` parse exists only as a contract check (a mismatch is a 500
`Internal` and an `errored` usage row), never as a re-serialization.

An `expose_upstream_details: false` deployment must not leak upstream wording
through this route either: passthrough streams run through
`PassthroughErrorScrub`, converted streams through the translator's error branch,
and the synthesised terminal frame is built by `format_responses_stream_error`.

### Wire tolerance and converted bodies

The wire types are tolerant where the spec is loose: `input` is optional (a
`{model, previous_response_id}` continuation is valid), `stream: null` reads as
`false`, a message item without `type` is inferred from `{role, content}`, a
`function_call_output.output` array is flattened for the Chat path, and
`Response.status` / a `function_call` item's `id`/`status` parse as optional
(they are not in the spec's `required` lists).

Converted Responses bodies (`chat_to_responses`, `chat_stream_to_responses`)
emit the spec's required `Response` fields (`error`, `incomplete_details`,
`instructions`, `tools`, `parallel_tool_calls`, `metadata`, `tool_choice`,
`temperature`, `top_p`, `access_programs`) through `ResponsesResponse::extra` —
strict SDK models decode those keys as required — while the Messages→Responses
translator's own bodies keep their existing shape.

Output item ids are unique even when a stream closes and reopens a
reasoning/message segment, and `response.output` is sorted by `output_index` (a
reopened prose item can close after a still-open call).

### Responses SSE bookkeeping

`ResponsesMappedStream` (src/server.rs) wraps every streaming Responses body. It
feeds the bytes to `ResponsesUsageScanner` (usage from
`response.completed`/`response.incomplete`, `saw_error` from
`response.failed`/inline error frames, monotonic `sequence_number` for the
synthesised frame), settles the `RateTicket` at the terminal event, records the
usage row (`errored` when the stream failed), and on a transport error **before
any terminal event** appends one `event: error` frame carrying
`sequence_number = max_seen + 1` so the client sees a well-formed end rather
than a truncated 200.

A transport error *after* the terminal event ends the stream cleanly —
synthesizing a second terminal frame would hand the client two and mark a
successful response as errored. A `Json` output on the streaming path (and vice
versa) is a contract violation: recorded, then a 500 — never forwarded.
