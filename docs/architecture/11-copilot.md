# 11. Copilot provider

Part of the [architecture index](../architecture.md).


### 402 and the `/models` cache

402 → cooldownable. The `/models` cache drives `can_serve_model`-style routing
and endpoint choice; token refresh runs as a background task.

### Token lifecycle

Bootstrap ownership is a dedicated `bootstrap_in_progress` flag, not the refresh
lock — the device-flow poll (up to the device code's 900 s lifetime) runs
without it, `refresh_lock` is held only for the final store mutation (so a
refresh during a bootstrap waits at most that mutation; an empty store still
answers 401 immediately, while a manual re-auth over live credentials refreshes
normally), and the flag itself only de-duplicates bootstraps.

A 403 from the token endpoint rejects credentials only when it does not look
like throttling (`x-ratelimit-remaining: 0`, or a rate-limit/abuse body) —
GitHub uses 403 for both; wiping the store on a temporary rate limit would force
a manual device-flow authorization.

A transient refresh failure (network, 5xx, throttling) surfaces as
`Upstream{502}` so the chain advances and the provider gets the short cooldown,
instead of `UpstreamText` aborting the request.

### Endpoint choice is provider-internal

A `400/404` whose body names the endpoint just used (`does not support Responses
API`, `is not accessible via the /responses endpoint`, chat equivalents) retries
the alternate endpoint once and records the winner in an in-process learned map
— it never cools the provider down or reaches the fallback chain.

An EnterWorktree-whitelisted `gpt-5*` model is never served by the learned map
over a catalog entry that advertises chat, and a `/responses` success for it is
deliberately not learned.

If both endpoints reject, the last error surfaces unchanged (this can still match
`is_model_unsupported` and cooldown — pre-existing behaviour, not widened here).

### The token store enforces its own encryption

`src/oauth/token_store.rs` only accepts the format its key implies: with
`provider.token_store_key` set, an **envelope** is the only accepted shape — a
legacy plaintext store is migrated (re-written as an envelope, so the host disk
stops holding cleartext) but **not trusted**, because plaintext carried no
authentication. Without a key, only plaintext is accepted.

A plaintext write over an encrypted store is refused, so a vanished `${VAR}`
cannot silently downgrade the disk. The migrated envelope is marked
(`TokenEnvelope::migrated`) and bound into the AAD, so it cannot be flipped into
a trusted one.
