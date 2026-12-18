# Deployment secrets

The container ships with an entrypoint that materialises the proxy's
secrets **inside the container only**. The host disk holds a TPM-sealed
blob (ciphertext); the entrypoint unseals it into a tmpfs at
`/run/llmproxy/llmproxy.env`; llmproxy reads that file through its
`secrets:` config block. No key ever reaches the container environment,
`podman inspect`, or the host filesystem.

The cost of that property is a one-time seal step, and a re-seal
whenever the firmware or Secure Boot policy changes. If you would
rather not pay it, see [Fallback mode](#fallback-mode).

```
host                                    container (tmpfs)
deploy/secrets/seal/llmproxy.NNNN.* ┐
  (one .pub/.priv pair per chunk)   ┴─► tpm2_load + tpm2_unseal ─► /run/llmproxy/llmproxy.env
                                        (parent 0x81000001)              │
                                                                         ▼
                                                    llmproxy --config /etc/llmproxy/config.yaml
```

## Layout

- `deploy/entrypoint.sh`: unseals (or copies) the secrets, then `exec`s the proxy.
- `deploy/seal.sh`: host-side; seals a plaintext `.env` into the chunked blob, then verifies the round trip.
- `deploy/secrets/seal/llmproxy.NNNN.{pub,priv}`: the sealed chunks — **ciphertext only**, gitignored.
- `deploy/secrets/seal/llmproxy.env.sha256`: the digest of the sealed plaintext; the entrypoint verifies the unsealed payload against it.
- `deploy/secrets/llmproxy.env`: fallback plaintext — **empty in normal operation**, gitignored.
- `deploy/secrets/llmproxy.env.example`: template for the fallback file (tracked).

### Why the blob is chunked

A sealed object stores its payload in `TPM2B_SENSITIVE_DATA`, which
Infineon parts cap at **128 bytes** (measured on this host: a 128-byte
payload seals, 129 bytes fails with a TPM error). A real `.env` is
~1.7 kB, so it does not fit in one object.

`deploy/seal.sh` therefore splits the file into 128-byte pieces and
seals each one as its own object under the same persistent parent. The
entrypoint unseals the pieces in index order and concatenates them; the
resulting byte stream is identical to the input file. The host still
holds ciphertext only — chunking changes the file count, not the
security property.

### Why the seal directory carries a digest

`deploy/seal.sh` records the sha256 of the plaintext it sealed as
`llmproxy.env.sha256` next to the chunks. A successful unseal only
proves that the TPM released the blobs — it says nothing about whether
the blob *set* is complete, in order, or unmodified. The entrypoint
therefore compares the digest of the unsealed payload with the recorded
one and refuses to start on a mismatch.

A seal directory produced before this check existed has no digest file.
The entrypoint then only warns (it does not refuse to start), so an old
deployment keeps working; re-running `deploy/seal.sh` adds the digest.

## Host prerequisites (once)

Needs root for package installation and group membership.

```bash
# Debian / Ubuntu. Note: there is no `tpm2-tss` metapackage on trixie;
# the udev rule comes from `tpm-udev`.
apt-get install -y tpm2-tools libtss2-tcti-device0 tpm-udev
# Alpine host: apk add tpm2-tools tpm2-tss-tcti-device

ls -l /dev/tpmrm0                  # crw-rw---- tss tss
getent group tss
usermod -aG tss "$USER"            # log out and back in afterwards
tpm2_getrandom 16 --hex            # as the normal user, not with sudo
podman info --format '{{.Host.OCIRuntime.Name}}'   # keep-groups needs crun
```

The container reaches the TPM through the compose `devices:` entry for
`/dev/tpmrm0` plus `group_add: keep-groups` (crun carries the host's
supplementary groups — including `tss` — into the container; a numeric
gid would be re-mapped to a subgid instead).

## One-time: seal

Keep a copy of the plaintext `.env` in your password manager first.
**That copy is the root backup** — if the vTPM state is ever lost, it is
the only way back.

```bash
cd deploy
./seal.sh /path/to/plaintext.env deploy/secrets/seal
```

The script creates the persistent parent if it is missing, seals the
file chunk by chunk, and then unseals it again to compare digests — it
fails loudly rather than leaving a half-sealed directory behind. The
plaintext is piped, never copied: it is never written to a temporary
file, never put on a command line, and never enters the shell history.

<details>
<summary>The manual equivalent (what the script runs)</summary>

```bash
mkdir -p deploy/secrets/seal && chmod 700 deploy/secrets deploy/secrets/seal
cd deploy/secrets/seal

# Create the persistent parent once. On later runs the handle already
# exists and `tpm2_evictcontrol` fails with 0x14C ("persistent object
# already defined"), so check first instead of re-creating it.
if tpm2_getcap handles-persistent | grep -q 0x81000001; then
    echo "persistent parent 0x81000001 already present; reusing"
else
    tpm2_createprimary -c primary.ctx
    tpm2_evictcontrol -C o -c primary.ctx 0x81000001
    tpm2_flushcontext -t
    rm -f primary.ctx
fi

tpm2_createpolicy --policy-pcr -l sha256:0,7 -L pcr.policy

# Seal the file in 128-byte chunks (the TPM's TPM2B_SENSITIVE_DATA cap).
# `dd` feeds each chunk straight into `tpm2_create`, so the plaintext
# never reaches the filesystem. The index is zero-padded because the
# entrypoint concatenates the chunks in byte order.
size=$(wc -c < "$PLAINTEXT_ENV")
nchunks=$(( (size + 127) / 128 ))
i=0
while [ "$i" -lt "$nchunks" ]; do
    idx=$(printf '%04d' "$i")
    dd if="$PLAINTEXT_ENV" bs=128 skip="$i" count=1 2>/dev/null \
      | tpm2_create -C 0x81000001 -g sha256 \
                    -a "fixedtpm|fixedparent|adminwithpolicy|noda" \
                    -u "llmproxy.$idx.pub" -r "llmproxy.$idx.priv" \
                    -L pcr.policy -i- > /dev/null
    tpm2_flushcontext -t
    i=$((i + 1))
done

tpm2_flushcontext -t
rm -f pcr.policy
chmod 600 llmproxy.*.pub llmproxy.*.priv
```

</details>

Two details that are easy to get wrong:

- **The parent must be the persistent handle.** `tpm2_createprimary`
  derives a different sensitive seed on every run: its public key is
  stable but the object is not, so a primary created at container start
  cannot unseal a blob sealed under an earlier one.
- **Flush transient slots.** `tpm2_flushcontext -t` after every command.
  The TPM has very few transient slots (swtpm has three); a leak makes
  the third container start fail with `0x902` while the first two look
  fine. The entrypoint flushes on every exit path for the same reason.

A third one is worth spelling out even though the current tool version
happens to get it right: **the object attributes must make the policy
mandatory.** `tpm2_create` documents a default set that includes
`userwithauth`; tpm2-tools 5.7 clears it when `-L`/`-i` are given (the
sealed object comes out as `fixedtpm|fixedparent`), so a seal made by
the old script refuses a policy-less unseal on this host. That clearing
is tool behaviour, not part of the interface: on a version that keeps
`userwithauth`, the empty authValue would let anyone who can load the
blob unseal it with no policy session at all, and the PCR binding would
protect nothing. Passing `-a "fixedtpm|fixedparent|adminwithpolicy|noda"`
makes the policy session the only authorization, independent of the
tool version. `sensitivedataorigin` is deliberately absent: the payload
comes from `-i` (outside the TPM), and the TPM rejects that
combination with `TPM_RC_ATTRIBUTES` (`0x2C2`, "inconsistent
attributes"). Both `deploy/seal.sh` and `deploy/seal-check.sh` assert
the negative case (a policy-less `tpm2_unseal` with the empty authValue
must fail), because the ordinary round trip presents the policy and
cannot tell the two cases apart.

Verify the round trip before starting the container:

```bash
# Unseal the chunks again and compare digests. The unsealed bytes go
# into a pipe, never into a file.
unseal_stream() {
    for pub in llmproxy.*.pub; do
        tpm2_load -C 0x81000001 -u "$pub" -r "${pub%.pub}.priv" -c /tmp/seal.ctx > /dev/null
        tpm2_unseal -c /tmp/seal.ctx -p pcr:sha256:0,7
        tpm2_flushcontext -t
        rm -f /tmp/seal.ctx
    done
}
[ "$(unseal_stream | sha256sum)" = "$(sha256sum < "$PLAINTEXT_ENV")" ] \
    && echo "OK: seal/unseal round trip matches" || echo "MISMATCH"

# And the negative: the policy must be *required*, not merely present.
# A policy-less unseal with the empty authValue has to fail.
tpm2_load -C 0x81000001 -u llmproxy.0000.pub -r llmproxy.0000.priv -c /tmp/seal.ctx > /dev/null
tpm2_unseal -c /tmp/seal.ctx -p '' > /dev/null 2>&1 \
    && echo "ERROR: unseals without the policy" || echo "OK: policy enforced"
tpm2_flushcontext -t
rm -f /tmp/seal.ctx
```

The same checks are what `deploy/seal.sh` runs automatically after
sealing, and what `deploy/seal-check.sh` re-runs before a container
start.

### Which PCRs

The policy is bound to PCR 0 and 7:

- **PCR 0**: firmware code; changes on BIOS/UEFI update.
- **PCR 7**: Secure Boot policy; changes on Secure Boot mode / key change.

Deliberately **not** bound to PCR 2/4 (kernel, initramfs), so ordinary
kernel upgrades keep working. The trade-off: an unseal fails after a
firmware upgrade or a Secure Boot policy change, and those are exactly
the events a re-seal should follow. On a machine with Secure Boot off,
PCR 7 is constant zero and the policy reduces to "PCR 0 unchanged".

### The seal belongs to one machine and one boot state

A seal is bound to two independent things:

* **the TPM** — the chunks live under the persistent primary
  `0x81000001` on the machine that sealed them, and
* **the boot state** — the PCR 0/7 values that were current when the
  policy was written.

Break either one and the unseal fails. The TPM's own error for the
second case is `TPM_RC_POLICY_FAIL` (`0x99D`), which in the log looks
like this and says nothing about the cause:

```
ERROR:esys:src/tss2-esys/api/Esys_Unseal.c:98:Esys_Unseal() Esys Finish ErrorCode (0x0000099d)
ERROR: Esys_Unseal(0x99D) - tpm:session(1):a policy check failed
ERROR: Unable to run tpm2_unseal
```

The usual cause is a **boot state that moved after the seal was
made**: a firmware update, a Secure Boot policy or dbx change, or a
seal directory that was carried over from another machine (or from a
cloned vTPM state). The remedy is the same in all three cases: **re-seal
on the host that will run the container**.

To make that diagnosis possible instead of guesswork, `seal.sh` records
two extra files next to the chunks:

- `llmproxy.pcrs`: the PCR 0/7 values the policy is bound to, one `sha256:<index>=<hex>` line each.
- `llmproxy.host`: the SHA-256 of `/etc/machine-id`, a fingerprint of the machine that made the seal.

A seal made by an older `seal.sh` has neither file; the checks are
skipped for it (with a warning) and the unseal is attempted as before.
Re-sealing once adds them.

The entrypoint compares `llmproxy.pcrs` against the machine's current
PCR values before it unseals, and refuses to start with the sealed and
current values side by side when they differ. The values are normalized
on both sides, because `tpm2_pcrread` prints a different layout in
different `tpm2-tools` releases and the seal is made with the host's
tools while the unseal runs with the image's.

The same comparison is available on the host, before the container is
started at all:

```bash
# read-only: the unsealed bytes go to /dev/null
deploy/seal-check.sh deploy/secrets/seal
```

It reports which binding broke — the TPM, the boot state, or the
machine — and exits non-zero when the seal cannot be used here. Exit
code `2` means the seal directory or the tooling is missing, `1` means
the seal is unusable on this machine.

When the check fails, re-seal and recreate the container:

```bash
deploy/seal.sh /path/to/plaintext.env deploy/secrets/seal
podman compose up -d --force-recreate
```

## Configure llmproxy

`config.yaml` uses `${VAR}` references as before; point the `secrets:`
block at the tmpfs file:

```yaml
secrets:
  provider: file
  file:
    path: /run/llmproxy/llmproxy.env
    required: true      # default: refuse to start without it
```

`required: true` is what makes a broken unseal a startup failure rather
than a proxy that starts with empty keys. See `config.example.yaml` for
the parsing rules (same `.env` dialect as the fallback file).

`server.api_key: "${LLMPROXY_API_KEY}"` must resolve to a non-empty
value: the proxy rejects an empty key at startup rather than treating it
as "auth disabled" (a misspelled variable must not silently open the
endpoint).

## Container hardening

The compose service runs with a read-only root filesystem, every Linux
capability dropped, and `no-new-privileges` set:

```yaml
read_only: true
cap_drop: [ALL]
security_opt: [no-new-privileges]
tmpfs:
  - /run:rw,noexec,nosuid,nodev,size=4m
  - /tmp:rw,noexec,nosuid,nodev,size=4m
```

The writable surfaces are exactly the ones the design already needs:
`/run` (the unsealed plaintext, tmpfs — never on disk) and the
`llmproxy-data` volume (Copilot token store). The entrypoint's scratch
file `/run/llmproxy/seal.ctx` (the loaded TPM policy session, removed on
exit) sits on the same `/run` tmpfs, so the read-only rootfs gives it
somewhere to load the session. An
exploited proxy process therefore cannot modify the image, persist a
payload, or escalate; TPM access comes from `keep-groups` (the `tss`
group on `/dev/tpmrm0`), not from any capability, so `cap_drop ALL`
does not affect the unseal path.

### Why `/run/llmproxy/` and not `/run/secrets/`

podman mounts its own per-container directories at `/run/secrets` and
`/run/.containerenv`. With `read_only: true` podman forces those
mounts **read-only** (libpod/container_internal_common.go: `if
c.IsReadOnly() { ... "ro" ... }`), so they shadow the writable `/run`
tmpfs the compose file declares. Writing the unsealed payload to
`/run/secrets/llmproxy.env` then fails with `EROFS` even though `/run`
itself is writable — and a tmpfs check that only looks at `/run`'s
filesystem type would pass, because `/run` really is a tmpfs. Nothing
under `/run/llmproxy/` is reserved by podman, so it stays writable. The
compose file sets `LLMPROXY_KEYS=/run/llmproxy/llmproxy.env` and
`config.yaml`'s `secrets.file.path` must name the same path.

The entrypoint's checks are about the **target directory**, not about
`/run`: it looks up the mount that actually contains that directory
(the deepest one whose path is a prefix of it) and requires that mount
to be a tmpfs and not read-only. A tmpfs somewhere other than `/run`
is just as good, so an operator who moves the payload elsewhere does not
have to keep `/run` in the picture; and a misconfiguration fails loudly
— with the reason named — instead of with `EROFS`.

## Normal operation

```bash
podman-compose up -d
podman-compose logs -f          # expect no key material, ever
```

The unsealed file is `0400`, owned by root in the container's user
namespace.

### Rotating a key

```bash
# 1. Issue the new key and update the master copy in your password manager.
# 2. Re-seal. The persistent parent is reused as-is; only the policy and
#    the chunks are written again. seal.sh clears the old chunks first,
#    so a shorter file cannot leave stale ones behind.
./deploy/seal.sh /path/to/plaintext.env deploy/secrets/seal
# 3. Recreate the container so the entrypoint unseals again.
podman-compose up -d --force-recreate llmproxy
```

If you changed the source rather than the secrets, add `--build` (with a
local `build:` in the compose file), otherwise the existing image is
reused.

Rotating a leaked LLM key takes about a minute and is almost always a
better first response than investigating how it leaked.

## Encrypting the token store

The sealed `.env` protects the *provider* keys, but the Copilot OAuth
token does not live there: it is written to
`github_token.json` inside the `llmproxy-data` named volume, which sits
on the **unencrypted** host disk. So the volume still holds a live
GitHub access token and a live Copilot API token in the clear.

Close that half of the story with `token_store_key`:

```bash
# 1. Generate a key and put it in the plaintext .env next to the others.
openssl rand -hex 32
# -> 64 hex characters, e.g. 9f2c...  (32 bytes)

# 2. Add it to the source .env, then re-seal:
#      LLMPROXY_TOKEN_STORE_KEY=<64 hex chars>
./deploy/seal.sh /path/to/plaintext.env deploy/secrets/seal

# 3. Point the provider at it in config.yaml:
#      providers:
#        - name: copilot
#          type: github_copilot
#          token_store_key: "${LLMPROXY_TOKEN_STORE_KEY}"

# 4. Recreate the container so it re-unseals and re-encrypts.
podman-compose up -d --force-recreate llmproxy
```

From then on the volume holds only ciphertext: the store is sealed with
AES-256-GCM under that key, with a fresh nonce per write. A store
written *before* the key was configured is still read as-is (plaintext
is accepted on load) and is rewritten encrypted on the next successful
authentication.

**Back up the key in the same password manager as the `.env` backup.**
Losing it means losing the stored tokens — which costs one device-flow
re-authentication (`POST /admin/copilot/auth`), nothing more. The
proxy never fails to start over a missing key: an encrypted store with
no configured key is treated as empty, with a warning in the log.

## Fallback mode

Fill `deploy/secrets/llmproxy.env` and recreate the container; the
entrypoint detects a non-empty file, logs a WARN on every start, and
skips the TPM entirely. Empty the file again to return to TPM mode.

```bash
cp deploy/secrets/llmproxy.env.example deploy/secrets/llmproxy.env
chmod 600 deploy/secrets/llmproxy.env
$EDITOR deploy/secrets/llmproxy.env
podman-compose up -d --force-recreate llmproxy
```

**In this mode the plaintext is on the host disk**, so the property this
whole mechanism exists to provide does not hold. Use it to keep the
service up while you diagnose a TPM problem, not as a permanent
configuration.

The fallback copy is only safe while the target directory is on a
tmpfs — otherwise it also lands in the container's writable layer. The
entrypoint therefore refuses to start in fallback mode when the target
is not on a tmpfs, exactly as it does in TPM mode. If you knowingly
accept the plaintext on disk (a temporary diagnosis, not a
configuration), opt out explicitly:

```yaml
environment:
  - ALLOW_PLAINTEXT_FALLBACK=1
```

## `LLMPROXY_MOUNTS` is a test knob — never set it in production

The entrypoint reads the mount table it checks the target directory
against from `$LLMPROXY_MOUNTS`, which defaults to `/proc/mounts`:

```sh
MOUNTS=${LLMPROXY_MOUNTS:-/proc/mounts}
```

**Production must not set this variable.** It exists for exactly one
purpose: letting the tmpfs check's behaviour be *exercised* on a host
where the target directory may or may not be on a tmpfs — i.e. so the
refusal path can be rehearsed without a container.

It is not a configuration knob, and setting it in a deployment is a way
to turn the tmpfs check off. Pointing it at a mount table that does not
put the target on a tmpfs makes the entrypoint believe the target is
not a tmpfs; pointing it at a *forged* table that does makes the
entrypoint believe the opposite — and the unsealed plaintext then lands
on the host disk, which is the one thing this whole mechanism exists to
prevent. Either way the check has stopped meaning what it says.

If you need to rehearse the refusal path, do it on the host with an
explicit, temporary value, and never in the compose file:

```bash
LLMPROXY_MOUNTS=/path/to/a/fake-mounts sh deploy/entrypoint.sh true
```

A deployment that sets `LLMPROXY_MOUNTS` should be treated as a
misconfiguration.

## Verification

Run through this after the first deploy and after any seal change.

- `podman inspect <c> | grep -i 'sk-'` — empty.
- `podman inspect <c>` → `Config.Env` — `RUST_LOG=...` only.
- `podman inspect <c>` → `Mounts` — seal dir + empty placeholder, no `.env`.
- `podman exec <c> ls -l /run/llmproxy/` — `llmproxy.env`, `0400`.
- `podman exec <c> env | grep -i key` — empty (nothing came via the environment).
- `podman logs <c>` — no key material; at most `from=file` source markers, plus `OK: the unsealed payload matches the sealed digest`.
- `podman exec <c> mount | grep ' /run '` — **`tmpfs on /run`** — see below.
- `podman diff <c>` — no `/run/llmproxy/llmproxy.env`.
- `grep -rl 'sk-' ~/.local/share/containers/storage/overlay/` — empty.
- `podman-compose restart llmproxy` (twice in a row) — both starts succeed.
- `tpm2_getcap handles-persistent` (host) — `0x81000001` present.
- `ls deploy/secrets/seal/llmproxy.*.pub | wc -l` (host) — the chunk count (a 1.7 kB `.env` → 14).

The `tmpfs` check is not optional, even though podman gives the container
a tmpfs at `/run` anyway (measured on podman 5.4.2, rootless): the
compose entry is what pins that tmpfs's options — `noexec`, `nosuid`,
`nodev` and a 4 MB ceiling — instead of leaving them to a runtime
default a version bump could change. The guarantee itself does not rest
on that line: the entrypoint refuses to unseal when the target
directory is not on a tmpfs, so a runtime that does not provide one
fails loudly instead of writing the plaintext into the container's
writable layer (i.e. onto the host disk, at
`~/.local/share/containers/storage/overlay/<id>/diff/run/`).

## Troubleshooting

- `Could not load tcti, got: "(null)"` — **Cause:** device TCTI package missing. **Fix:** install the TCTI package (`tpm2-tss-tcti-device` on Alpine, `libtss2-tcti-device0` on Debian).
- `tpm2_load` fails, handle invalid — **Cause:** persistent `0x81000001` gone (vTPM state lost). **Fix:** re-seal, then recreate the container.
- `tpm2_unseal` fails, policy check — **Cause:** PCR 0/7 changed (firmware or Secure Boot update). **Fix:** confirm with `tpm2_pcrread sha256:0,7`, re-seal.
- `Esys_Unseal(0x99D) - a policy check failed` — **Cause:** the boot state moved after the seal (firmware update, Secure Boot/dbx change), or the seal directory came from another machine. **Fix:** run `deploy/seal-check.sh deploy/secrets/seal`; it prints the sealed and the current PCR values. Re-seal on this host and recreate the container.
- `deploy/seal-check.sh` reports `NOT enforced` — **Cause:** the sealed objects accept a policy-less unseal (the tool version that sealed them kept `userwithauth`), so the PCR binding is advisory only. **Fix:** re-seal on this host with the current `deploy/seal.sh`, which passes the policy-only attribute set explicitly.
- Third consecutive start fails, `0x902` — **Cause:** transient slots leaked. **Fix:** the entrypoint flushes on exit; if it recurs, check for other `tpm2_*` users on the host.
- `ERROR: /run/llmproxy is not on a tmpfs` — **Cause:** `tmpfs:` missing from the compose service. **Fix:** restore it; do not "fix" this by disabling the check.
- `ERROR: /run/llmproxy is on a read-only mount` — **Cause:** the payload path sits under a mount podman reserves (`/run/secrets`, `/run/.containerenv`). **Fix:** move the payload to a directory of your own (`/run/llmproxy`) and point `LLMPROXY_KEYS` and `secrets.file.path` at it.
- `ERROR: tpm2_load failed for ...` — **Cause:** the private half is unreadable, or the scratch file's directory is not writable. **Fix:** check the seal directory's permissions and that `LLMPROXY_SCRATCH` points at a writable directory.
- Container restart-loops every second, log shows only `name: ...` — **Cause:** the compose file sets `entrypoint:` (podman-compose 1.3 then drops the image CMD, leaving the entrypoint nothing to exec). **Fix:** remove the `entrypoint:` override; keep `command:`.
- `ERROR: ... is empty or contains no NAME=VALUE lines` — **Cause:** unseal or copy produced nothing. **Fix:** check the seal with the round-trip command above, then re-seal.
- Container restarts with empty API keys — **Cause:** `secrets.file.required: false`. **Fix:** set it back to `true`.
- `Permission denied` on `/dev/tpmrm0` — **Cause:** `keep-groups` unsupported (runc) or user not in `tss`. **Fix:** use crun; re-login after `usermod -aG tss`.
- `ERROR: no sealed blob ... and no fallback` — **Cause:** neither mode is provisioned. **Fix:** run the seal step, or fill the fallback file.
- `File "..." size is larger than buffer, got 1704 expected less than or equal to 256` — **Cause:** the whole `.env` was handed to one `tpm2_create`. **Fix:** seal it in chunks — `deploy/seal.sh` does that; a single object holds at most 128 bytes.
- The TPM rejects a payload of 129 bytes — **Cause:** `TPM2B_SENSITIVE_DATA` is 128 bytes on Infineon parts. **Fix:** same as above: chunk the file.
- `ERROR: <file>.priv is missing (private half of <file>.pub)` — **Cause:** a chunk pair was deleted. **Fix:** re-seal; the pairs are useless on their own.
- The unsealed file is one key too long / truncated — **Cause:** a chunk is missing or the index order is broken. **Fix:** re-seal; `seal.sh` verifies the round trip by digest.

A plain restart does **not** lose the seal: the persistent handle lives
in the vTPM's NV state, which survives VM reboots. Rebuilding the vTPM
(or its swtpm state directory on the PVE host) does lose it — that is
the vTPM trust boundary, not a bug. Restore from the password-manager
copy and re-seal.