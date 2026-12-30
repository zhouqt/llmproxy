# 3. The `/v1/chat/completions` route

Part of the [architecture index](../architecture.md).


```
POST /v1/chat/completions (OpenAI Chat Completions shape, raw JSON)
 → auth middleware (same bearer token; 401/429 rendered in the OpenAI envelope)
 → OpenAiJson<serde_json::Value> extractor (same body limit; rejections in the OpenAI envelope)
 → chat_completions_handler → chat_completions_inner (src/server.rs)
    → ChatInbound::from_raw (src/chat.rs): model/messages/stream validation only,
      no typed ChatRequest — the raw Value is what providers forward
    → Router::chat_stream : Router::chat_complete (src/router.rs)
       → same chain walk as the Responses route (local-skip reasons
         not_convertible / protocol_skip / throttled, none cools a provider
         down); native passthrough where the dialect matches, conversion
         otherwise:
          → openai_compat  → raw body to {api_base}/chat/completions
          → github_copilot → raw body to its /chat/completions (endpoint negotiation stays inside Copilot)
          → gateway        → encode-first: openai_chat → openai_responses → anthropic
          → openai_responses → Chat→Responses request, Responses→Chat response / SSE
          → anthropic      → Chat→Messages request, Messages→Chat response / SSE
          → systemone      → trait default → protocol_skip
    → JSON (upstream body with `model` echoed back) or Chat SSE
```

### Native passthrough first, conversion for the other dialects

`openai_compat` and `github_copilot` forward the client's raw JSON body
(patched only for `model` via `model_rewrite`, `stream`, and — streaming only
— `stream_options.include_usage` when the client did not specify it), plus
provider-owned outbound fixes: OpenRouter `provider` injection, Copilot's raw
high-risk field strip, identity headers and Copilot's token refresh.

`openai_responses` converts Chat→Responses for the request and
Responses→Chat for the response/SSE, and `anthropic` converts Chat→Messages
and Messages→Chat. A gateway selects encode-first among
`openai_chat` → `openai_responses` → `anthropic`; a structurally
unrepresentable request is `not_convertible` and advances to the next
endpoint. `systemone` is the only provider type that is skipped on this
route.

Copilot **never consults `endpoint_for_model`** on this route: the client
asked for Chat, so the request goes to `/chat/completions` and nothing else;
a responses-only model surfaces its own 400 and the client should call
`/v1/responses`.

The inbound view (`ChatInbound` in `src/chat.rs`) deliberately does **not**
deserialize `ChatRequest`: validation is limited to `model`/`messages`/
`stream`, everything else is the upstream's 400, and the raw body carries
unmodelled/vendor fields through untouched. The conversion path decodes a
tolerant `ChatInboundBody` from that same raw value; it is not a typed
`ChatRequest` either.


The streaming-only `include_usage` injection is observability, not
compatibility: the final `choices: []` usage chunk is the only source for
`/admin/usage` and the `tpm` settle, the spec does not guarantee it on an
interrupted stream (the estimate then stays charged), and an explicit
`stream_options: {"include_usage": false}` is respected.

Skips behave exactly as on the Responses route (ticket refund, no cooldown, no
retry budget; an all-skip chain is a 400 naming "OpenAI Chat Completions API");
`ChatMappedStream` synthesizes one `data: {"error":…}` chunk (and no `[DONE]`)
on a mid-stream transport failure, and ends cleanly after `[DONE]`.
