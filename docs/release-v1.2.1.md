# MEMBRANE v1.2.1 — stability and packaging fixes

Patch release over v1.2.0. No new features, no API or `--json` shape removed,
registries, `server.json` and data locations unchanged. Found and fixed by the
[2026-12 stability audit](audits/stability-and-product-review.md) (PR #100).

## Who should upgrade

Everyone. Linux `.deb` users get a large CPU speedup (see below). Anyone who
has visited untrusted web pages while `membrane serve` was running was exposed
to the browser issues fixed here.

## Fixes

- **Non-streaming requests stop when the client disconnects.** Before, an
  abandoned non-streaming request kept decoding until EOG or `max_tokens`
  (measured: 20.1 s after the client left). Now it stops within one decode
  step (measured: 0.11 s). Prompt prefill is still not interruptible.
- **Browser pages can no longer reach the server.** Requests whose `Host` is
  not `localhost`/`127.0.0.1`/`[::1]` get `421 MISDIRECTED_HOST` while bound to
  loopback (DNS rebinding). Non-GET requests with a foreign `Origin` and a body
  that is not `application/json` get `403 CROSS_ORIGIN_REFUSED` (blind
  cross-site POSTs could run inference or unload models). Request bodies are
  capped at 8 MiB (`413`). SDKs, curl and extensions are unaffected.
- **Linux packages use AVX2.** The v1.2.0 `.deb` files contain SSE2-only CPU
  kernels (`scripts/build-release.sh` sets `SOURCE_DATE_EPOCH`, which made ggml
  disable every x86 extension). Packages are now pinned to AVX2/FMA/F16C.
- **Windows ZIP no longer depends on the CI machine's CPU.** A CI build could
  pick up AVX-512 (`/arch:AVX512`) from the hosted runner and crash on CPUs
  without it. Pinned to AVX2 like Linux. (v1.2.0's ZIP was AVX2-only by luck.)
- **macOS: `membrane service start` works after `service install`.** It
  reported "not installed" until the job was loaded. The CI launchd test now
  gates (it was `continue-on-error`, and the CI macOS image had been retired).
- **Windows: `doctor` no longer claims Task Scheduler is unavailable** on
  machines that simply have no MEMBRANE task yet.
- **`plan` and `observe` use the GPU inference actually uses** (discrete
  before integrated). On an iGPU + dGPU laptop they described the iGPU.
- **`plan <installed model>`** no longer says "not installed" when it suggests
  a different variant; it names the installed one.
- **Output is never silently cut short.** `membrane` flushes its output before
  exiting and exits with code 4 if writing it failed. A Windows CI run once
  got `observe --json` truncated after 4 KiB with exit code 0; the cause was
  not reproduced, but such a failure can no longer look like success.

## Upgrading from v1.2.0

Drop-in: install the new `.deb` or extract the new archive over the old one.
Registry, `server.json`, models and data locations are unchanged and need no
migration. From v1.1, follow [upgrade-v1.1-to-v1.2.md](upgrade-v1.1-to-v1.2.md).

## New requirement

x86-64 packages need a CPU with **AVX2, FMA and F16C** (Intel Haswell / 2013+,
AMD Zen / 2017+). Atom-class CPUs without AVX: build from source.

## Packages

Same set as v1.2.0, built by CI from the release commit: `membrane_1.2.1_amd64.deb`
(Vulkan-enabled, CPU fallback), `membrane-cpu_1.2.1_amd64.deb`, SBOMs,
`membrane_1.2.1_macos_arm64.tar.gz`, `membrane_1.2.1_windows_x86_64.zip`,
`SHA256SUMS`. Windows/macOS archives are unsigned and not notarized.

## Not in this release

- Windows GPU (Vulkan) package: a short real run on one RTX 5060 laptop put
  all 28 layers on the GPU (see the audit, §7). One laptop is not enough to
  call it supported, so it is not part of this release yet.
- External contributions #68–#71 (trace-file hardening, streaming
  stop-sequence leak, macOS source build) await the contributor-agreement
  decision.
