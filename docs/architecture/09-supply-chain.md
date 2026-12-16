# 9. Supply chain

Part of the [architecture index](../architecture.md).


See `plans/harden-cargo-deps.md` for the experiments behind these and
`docs/build-integrity.md` for what is enforced vs. what only reports.

Three facts that are easy to get wrong, so they are written down:

- `cargo build --offline` is **not** a sandbox. `build.rs` still runs, still
  reaches the network, still reads every environment variable. The only real
  egress block in this repo is the container's `--network=none`.
- `cargo build --locked` only asserts the manifest agrees with `Cargo.lock`. A
  **downgrade** is a perfectly consistent lock file, so `--locked` does not
  catch it — `tools/lock-drift.py` (CI job `lock-drift`) does.
- The `Dockerfile` compiles in four stages on purpose: `tools` (network, installs
  `cargo-auditable`/`cargo-cyclonedx`), `fetch` (network, `cargo fetch --locked`
  only, runs no build script), `builder`
  (`RUN --network=none cargo auditable build --release --offline --locked`),
  `runtime` (alpine + the binary + the CycloneDX SBOM).

`tools/sandbox-canary/` is a probe crate whose `build.rs` fails the build if the
compile environment can reach the network or holds credential-shaped env vars.
Keep it wired into the image build **and** the CI job that proves it fails with
the network reachable and passes without it.

The base images are pinned by digest on `docker.io`. The build host cannot reach
`docker.io` directly, so it goes through a proxy (`tools/build-image.sh`) — the
same registry CI uses, not a mirror. Keep the `FROM` lines **literal**:
`tools/check-base-digests.py` parses them and cannot follow a build ARG.

**The base image pin does not follow the tag.** A rebuilt tag is not a reason to
move a digest pin — `rust:1-alpine` is rebuilt constantly, and a PR per rebuild
is noise. The pin moves for exactly one reason: the pinned image has a
HIGH/CRITICAL CVE with a fix that the current build of the same tag does not
have. The `base-image-cve` job in `.github/workflows/refresh-pins.yml`
(monthly, Trivy) decides and opens the PR; there is deliberately no `docker`
ecosystem in `dependabot.yml`. To move a pin by hand:
`tools/check-base-digests.py --resolve` then `--set <image>@<digest>`.

`docs/build-integrity.md` is the reference for what is enforced vs. what only
reports, and for how the pinned inputs (crates, base images, RustSec advisories,
CI tool versions) are kept current. Read it before changing anything in
`deny.toml`, `.cargo/vet/`, or the CI audit job.
