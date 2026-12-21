# 4. The `/v1/systemone` route

Part of the [architecture index](../architecture.md).


```
POST /v1/systemone (Jev / TypeSafe System One shape, raw JSON)
 → auth middleware (same bearer token; 401/429 rendered as {"detail": …})
 → SystemOneJson<serde_json::Value> extractor (same body limit; rejections as {"detail": …})
 → systemone_handler → systemone_inner (src/server.rs)
    → SystemOneInbound::from_raw (src/systemone.rs): model/state/questions validation
      (schema failures are 422 with the official loc/msg/type array), plus the two
      Danger-Zone capability headers; no typed request
    → Router::systemone_complete (src/router.rs)
       → same chain walk as the Chat route (same skip reasons, none cools a provider):
          → systemone      → raw body to {api_base}/systemone (model rewritten only)
          → gateway        → systemone: side only, else protocol_skip
          → every other type → trait default → protocol_skip
       → 403/451 are route-local cooldownable statuses (region/entitlement), so they
         advance the chain instead of aborting
    → the upstream's JSON body, unmodified (no model echo — `model` is provenance)
```

A pure passthrough for Jev / TypeSafe decision models, with no streaming mode.

### Passthrough details

The client body is a raw `serde_json::Value`; a `systemone` provider (or a
gateway's `systemone:` side) forwards it to `{api_base}/systemone`, patching only
`model` through `model_rewrite` and adding the two `TypeSafe-Danger-Zone-*`
capability headers:

- `Images` is auto-injected when the body has a non-empty `assets` object, a
  non-null `image`, a non-empty `images` array, or a `box` question — the
  client's `false` cannot suppress it.
- `Long-Context` is forwarded only when the client sent it.

Everything else, including `assets` and vendor fields, is the client's own
bytes.

The response body is the upstream's JSON **unmodified**: unlike the other
routes, `model` is *not* echoed back as the client-facing name, because the
System One field is the model that answered (documented as the resolved
versioned id) and clients log it.

### Errors

Local schema failures use the upstream's 422 shape
(`{"detail":[{loc,msg,type}]}`) via `ProxyError::SystemOneValidation`; other
local errors use `{"detail": "<message>"}` via `SystemOneError` (the
OpenAI-style 502 mapping for `UpstreamText`/`Http` applies). Skips behave as on
the other client-facing routes; an all-skip chain is a 400 naming "Jev System
One API".

### 403/451 are cooldownable here, and only here

Implemented by threading an extra status list through `record_attempt_error`,
never by widening the global `is_cooldownable` (the Messages route pins "403
surfaces without cooldown"). OpenCode Go answers 403 for region/entitlement
restrictions; the official API answers 451 in some regions.

Because the cooldown is keyed by provider name, a per-model region block on a
multi-protocol gateway (e.g. `oc_go`) also skips that gateway's LLM routes
starting at `cooldown_seconds` (the recovery hint when one is present,
otherwise exponential backoff up to `cooldown_max_backoff_seconds`); deploy a
systemone-only provider entry when
that blast radius matters.

### Compatibility limits

- Multipart image requests are rejected (base64 `assets` only) — both official
  SDKs send multipart when attaching images.
- A gzip/zstd-compressed body is rejected — the SDKs may compress by default;
  disable it client-side.

### Other upstreams

The same protocol is served by Qwen (`POST /compatible-mode/v1/systemone`,
models `decision-model` / `decision-model-preview`, image fields
`image`/`images`/`assets`, input-only `usage`), so a `systemone` provider works
against non-Jev upstreams too.
