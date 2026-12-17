# Stability and product review (2026-12)

Audit of MEMBRANE v1.2.0 (tag `v1.2.0`, commit `5989121`) and `main`
(`61880cd`), plus the translate.js bridge v0.1.0, on 2026-12-17. Fixes land in
PR #100. Commands and evidence references are given inline; nothing below is
a benchmark.

Evidence labels: **real** (ran on real hardware here), **CI** (GitHub-hosted
runner), **source** (code inspection only), **not tested**.

## 1. Executive summary

MEMBRANE's core path works: on a real Windows laptop the official v1.2.0 ZIP
installs without admin rights, downloads a model with checksum verification,
answers chat, streaming, multi-turn and Turkish prompts correctly, and works
with the official Python (3.72) and Node (7.77) OpenAI SDKs.

The audit found and fixed **eight confirmed defects**, of which five matter to
users of the published packages:

| # | Sev | Defect | Status |
|---|---|---|---|
| D1 | P1 | Non-streaming requests kept decoding after the client disconnected (20.1 s after disconnect, real) | fixed, 0.11 s after (real) |
| D2 | P1 | Server accepted any `Host` (DNS rebinding) and blind cross-site `text/plain` POSTs (real) | fixed (421 / 403), tested in `test_server` |
| D3 | P1 | Linux `.deb` v1.2.0 ships SSE2-only CPU code: 0 AVX/AVX2 instructions in `libggml-cpu.so` (real, machine-code scan) | fixed: packages pinned to AVX2, CI gate |
| D4 | P1 | Windows ZIP ISA depends on the CI runner: a CI build of the same source contains 15,115 AVX-512 instructions (crash on non-AVX-512 CPUs). v1.2.0's ZIP happened to be AVX2-only | fixed with D3 |
| D5 | P1 | macOS: `membrane service start` refused to run after a fresh `service install`; CI masked it with `continue-on-error` | fixed; CI gate restored (macOS job also moved off retired `macos-14`) |
| D6 | P2 | Windows: `doctor` warns "schtasks is not available" on every machine without a MEMBRANE task (exit 1 = "task not found") | fixed |
| D7 | P2 | `plan`/`observe` size models against the first-enumerated GPU (an iGPU's shared memory), while inference runs on the discrete GPU | fixed: one shared "discrete first" rule (real: RTX 5060 chosen) |
| D8 | P2 | `plan <installed model>` prints "not installed: catalog metadata only" when it suggests another variant | fixed |

Four further defects were found by an external contributor (PRs #68–#71:
attntrace2 heap over-read on crafted files, uninitialised trace header bytes,
streaming stop-sequence leak, macOS source build). They are real by source
inspection but are **not merged here**: the contributor has no signed
contributor agreement or maintainer waiver (`contributor-agreement-check.yml`).
That is a maintainer decision.

**Not reproduced:** the historical Release-only `test_quant_simd_parity`
failure. It passes on current code in three Release configurations (native
`-march=native`, `SOURCE_DATE_EPOCH`/SSE2-only, `-ffp-contract=off`; audit CI
runs 49955173024 and 49955620362). A gating Release job now runs it in the
shipping configuration.

Verdict: **reliable for single-user local use on the packaged platforms after
these fixes**; not production infrastructure (no auth, greedy decoding only,
one model family validated here).

## 2. Current product state

| Item | Value |
|---|---|
| Latest release | v1.2.0 (2026-10-11): Linux `.deb` ×2 + SBOMs, macOS arm64 tarball, Windows x86_64 ZIP, `SHA256SUMS` |
| Windows ZIP checksum | `0af9323a…f793ef`, matches `SHA256SUMS` (real) |
| Tags | v1.0.0, v1.1.0, v1.2.0 untouched |
| Open issues | none |
| Open PRs | #68–#71 (external, CLA pending), #100 (this audit) |
| llama.cpp pin | `c0bc8591` (2026-07-23), vendored cpp-httplib 0.50.1 |
| CI | 38 jobs; before this audit `macos-metal-smoke` was cancelled on every run (runner image retired) and its launchd step was `continue-on-error` |
| Research repo | `kadireren7/membrane-research` is not accessible (404); nothing audited there |

Test machine (real): AMD Ryzen 7 260 + Radeon 780M iGPU, NVIDIA RTX 5060
Laptop (8 GiB, driver 621.47, compute 12.0), 15.3 GiB RAM, Windows 11. No
C/C++ toolchain locally; all builds came from CI.

## 3. Confirmed defects (detail)

**D1 — non-streaming cancellation.** `handle_chat_completions` ran
non-streaming generation synchronously without ever looking at the socket.
Fix (`tools/membrane/server.cpp`): the per-token callback, on the same handler
thread, polls `httplib::Request::is_connection_closed()` (zero-timeout
non-consuming probe) and sets the request's existing cancel flag, which the
decode loop checks before each step; a request whose client left while it
waited for a decode slot is not decoded at all. Admission and slot accounting
are unchanged (same RAII ticket; `decode_slot_exit` still runs). Limits:
prompt prefill is not interruptible (a 12-paragraph prompt on CPU kept the
model busy ~3 s); a client that half-closes its socket is treated as gone.
Regression check: `scripts/client-compat/check-nonstream-disconnect.py`, run by
`package-acceptance.sh` on every packaged OS.

**D2 — browser exposure.** Real requests against v1.2.0: `Host:
evil.example` → 200; `Origin: http://evil.example` + `text/plain` POST →
inference ran (200). Fix: a pre-routing guard — non-loopback `Host` while bound
to loopback → `421 MISDIRECTED_HOST`; non-GET with non-loopback `Origin` and a
non-JSON body → `403 CROSS_ORIGIN_REFUSED`; body cap 8 MiB (was 100 MiB). SDKs,
curl and extensions are unaffected (they send JSON; pages cannot without a
preflight, which is never answered). Not a breaking API change for any
documented client.

**D3/D4 — package CPU instruction set.** Scanned with capstone
(`EVEX`=AVX-512, `VEX`=AVX/AVX2 instruction prefixes):

| Artifact | EVEX | VEX |
|---|---|---|
| v1.2.0 `membrane-cpu_1.2.0_amd64.deb` `libggml-cpu.so` | 0 | **0** |
| v1.2.0 Windows ZIP `ggml-cpu.dll` | 0 | 30,180 |
| CI build 2026-12-17 (Windows, Vulkan job) `ggml-cpu.dll` | **15,115** | 25,161 |

Cause: `scripts/build-release.sh` exports `SOURCE_DATE_EPOCH` before CMake;
ggml then sets `GGML_NATIVE_DEFAULT=OFF` **and** disables every x86 extension.
Windows jobs keep `GGML_NATIVE=ON`, so the ISA follows whatever CPU the hosted
runner has (`Adding CPU backend variant ggml-cpu: /arch:AVX512` in today's
log). Fix: `MEMBRANE_PORTABLE_CPU=ON` for all package builds pins
AVX2/FMA/F16C/BMI2 and forces AVX-512/AMX off; `packaging-smoke` fails if the
packaged library has no AVX2 code or any AVX-512 code. New documented
requirement: x86-64 CPU with AVX2 (Haswell/Zen or newer).

**D5 — macOS service.** `membrane_probe_service()` decided "installed" from
`launchctl print`, which only succeeds once the job is loaded; right after
`service install` the job is not loaded, so `service start` refused with
"not installed" (CI log run 38127916413). Fix: a MEMBRANE plist on disk means
installed; `status` says "not loaded yet".

**D6–D8** are described in the table above; each has a commit message with the
exact cause.

## 4. Fixes completed (PR #100)

**D9 (P2, found during the v1.2.1 release prep).** One Windows CI run got
`membrane observe --json` cut off after the first 4 KiB stdio buffer while
the process exited 0 (job 154033338260). Not reproduced in 21 local runs, with
and without a running server. Fix in the release-prep PR: `main` flushes
stdout itself and exits 4 if that fails (a reader closing the pipe early is
not a failure); the acceptance script prints the size and end of invalid JSON.
Root cause still unknown.

Commits: `1543bd6` (D1, D5, CI), `b98dc70` (D6, macOS runner), `e56a990` (D2),
`8de9e26` (D7, D8), `f17c0b1` (D3/D4, parity job; reverts an unproven
`-ffp-contract=off` change from `1543bd6`), `0d4ba4f` (disconnect check
reports INCONCLUSIVE instead of timing out on very slow hosts). No public API removed; new error
codes are documented in `docs/server.md`.

## 5. Test results

CI on `0d4ba4f` (run 49960507250): **38/38 jobs passed**, including ASan,
TSan, server-TSan, stream-queue-TSan, Debug, `quant-parity-release`,
packaging-smoke with the new AVX2 machine-code gate, both Windows jobs, the
CUDA compile smoke and `macos-metal-smoke` on macos-15. In that macOS job the
launchd lifecycle step (install, start, status, stop, uninstall) ran **without**
`continue-on-error` and passed, so D5 is validated in CI. The non-streaming
disconnect check reported INCONCLUSIVE there (the paravirtual Metal device is
too slow to test cancellation in bounded time); it PASSed on Windows CI and on
real hardware below. The required CodeQL check had been auto-disabled by GitHub
for inactivity and was re-enabled for this PR.

Machine-code scan of the CPU library (capstone; EVEX = AVX-512, VEX = AVX/AVX2):

| Artifact | EVEX | VEX |
|---|---|---|
| v1.2.0 Windows `ggml-cpu.dll` | 0 | 30,180 |
| v1.2.0 `membrane-cpu` `.deb` `libggml-cpu.so` | 0 | **0** (SSE2 only) |
| CI Vulkan build before the fix | **15,115** | 25,161 |
| CI build after the fix | 0 | 30,343 |

Real checks on this machine:

| Check | v1.2.0 | Fixed build (CI artifact) |
|---|---|---|
| Disconnect 0.5 s into a 250–400-token non-streaming request | kept decoding 20.1 s | stopped 0.11 s after |
| Next request after cancel | — | 200 in 0.32 s |
| Python OpenAI SDK 3.72: chat, system, multi-turn, Turkish, JSON text, stop, `max_tokens`→`length`, streaming, errors | pass | — |
| Node OpenAI SDK 7.77: chat, stream, 404 code, SDK abort → server idle 0.8 s later | — | pass |
| Streaming stop `"seven"` (PR #71 scenario) | no leak in this one case | — |

Sanitizers: ASan, TSan, server-TSan and stream-queue-TSan passed in CI on
PR #100. No local sanitizer runs (no C/C++ toolchain on this machine).

## 6. Platform support (after this audit)

| Platform | Package | Evidence |
|---|---|---|
| Windows x86_64 CPU | ZIP | **real** (this laptop) + CI |
| Windows x86_64 Vulkan | CI-built ZIP | **real**: one RTX 5060 laptop, short run (§7) |
| Linux amd64 CPU/Vulkan | `.deb` | CI (+ earlier real Vulkan host) |
| macOS arm64 CPU/Metal | tarball | CI (paravirtual GPU) |
| Service lifecycle | Windows Task Scheduler CI; Linux systemd CI; macOS launchd CI (gating again) | CI |

Unchanged limits: artifacts unsigned; no Windows CUDA; adaptive runtime and
Ollama/vLLM adapters validated mainly synthetically or against mocks (Ollama is
not installed here; not installed for this audit).

## 7. GPU validation

The Windows Vulkan build (new CI job `windows-vulkan-package`, LunarG SDK
1.4.313.2, same method as llama.cpp's own CI) enumerates both GPUs on real
hardware:

```
0  Vulkan  igpu  8086 MiB  AMD Radeon 780M Graphics
1  Vulkan  gpu   7899 MiB  NVIDIA GeForce RTX 5060 Laptop GPU
2  CPU     cpu   15661 MiB AMD Ryzen 7 260
```

This exposed D7 (plan targeted the iGPU). After the fix, a short real GPU run
with the PR #100 Vulkan artifact (Qwen2.5-1.5B Q4_K_M, `membrane serve`,
automatic plan, GPU otherwise idle):

| Check | Result |
|---|---|
| Plan applied by the server | backend `Vulkan`, **28/28 layers** on GPU, KV q8 (`/v1/status`) |
| Device actually used | `membrane.exe` listed as a process on the RTX 5060 (`nvidia-smi`) |
| GPU activity (0.5 s samples) | VRAM 0 → 1,125 MiB, utilization up to 90 % (28 samples ≥ 50 %), up to 40 W |
| Answers | Paris / Ankara / multi-turn recall correct; repeated 104-token generation identical |
| Non-streaming disconnect | stopped 0.08 s after disconnect (1,500-token request took 13.8 s connected) |
| Shutdown | process gone, VRAM back to 0 MiB, port closed (process terminated; no graceful-signal test on Windows) |
| Same prompts, CPU build of the same commit | same short answers; 128-token text diverges after ~30 words (different kernels and KV precision) |

Observed end-to-end speed for the same 128-token request: ~87–98 tok/s
(Vulkan) vs ~15 tok/s (CPU). The two plans differ (q8 vs native KV), so this
is an observation on one laptop, not a benchmark. The first GPU request took
6.7 s (model load + Vulkan pipeline setup) vs 3.1 s on CPU.

Scope of the claim: one NVIDIA laptop GPU through Vulkan. Not tested: AMD or
Intel GPUs on Windows, multi-GPU, long-running use. CUDA was not attempted (no
toolkit; not installed without approval); Vulkan needs only the GPU driver.
Remaining issue: Vulkan's free-VRAM figure on Windows ignored ~3.8 GB used by
another application during the audit, so plans can be optimistic when other
programs use the GPU.

## 8. Inference correctness

Greedy decoding (custom `argmax`, `decode_loop.cpp`); `temperature`/`top_p`/
`seed` are accepted and ignored, as documented. With Qwen2.5-1.5B Q4_K_M
(CPU): correct one-word answers (EN/TR), system prompt obeyed, multi-turn
recall correct, stop sequence cut before `5`, `finish_reason` `stop`/`length`
correct, JSON requested in prose came back fenced in Markdown (model
behaviour, not an engine bug), identical output on repeated identical
requests. Error contract: 404 `MODEL_NOT_FOUND`, 400 `INVALID_REQUEST`.

## 9. Security review

Loopback bind by default with explicit opt-in (unchanged); no CORS headers;
D2 closes DNS rebinding and blind CSRF; 8 MiB body cap; `apply` is dry-run by
default and refuses non-loopback targets (unchanged). Not changed: no
authentication (by design, loopback only).

## 10. Real-user experience (Windows ZIP, as a newcomer)

Worked well: `membrane` home screen with next steps; `models`,
`models recommend` (hardware-measured), interactive picker, fuzzy
"Did you mean" for `qwn2.5-1.5b`; `status`, `observe` (unknown values shown as
unknown, never 0), `advise`, `apply` dry-run ("nothing to apply").
Problems found and fixed: D6 (false WARNING on every Windows `doctor`), D7,
D8. Remaining friction: `doctor` suggests `membrane service install` as the
next step even when a foreground `serve` is the simpler path; the binary is
not on PATH in the portable ZIP (documented in `docs/install.md`).

## 11. Translation bridge readiness

Bridge v0.1.0 unchanged; re-run against the fixed MEMBRANE build:

| Case (Qwen2.5-1.5B, CPU) | Result |
|---|---|
| EN→TR navigation (5 strings) | valid; "About us" → "Üyelik Bilgilerimiz" (**wrong**) |
| TR→EN (2) | correct |
| EN→DE product sentence | valid structure, **wrong words** ("Weste", "Schnallen") |
| EN→FR (2), EN→JA (2) | correct |
| Placeholders `{name}`, `%d` | **refused** by validation (model dropped them) |
| `<b>here</b>` | tags preserved |
| URL sentence | URL preserved; bare `garden-guide` translated |
| Repeat | cache hit, 3 ms |
| Abandon after 1.5 s | drain held until MEMBRANE idle (~3 s, prefill) |
| Logs | no key, no page text |

The bridge's conservative drain stays: prefill is still uninterruptible and
older MEMBRANE versions do not cancel at all. Validation catches structural
failures, not wrong-but-valid translations.

## 12. Competitive analysis (documented capabilities, checked 2026-12-17)

| Project | What it already does better | Source |
|---|---|---|
| llama.cpp `llama-server` | `--fit` (default on) shrinks context and moves layers to fit free device memory at load time; grammar/JSON-schema constrained output; full sampling | [server man page](https://manpages.debian.org/unstable/llama.cpp-tools/llama-server.1.en.html), [fit-params README](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/fit-params/README.md) |
| Ollama (v0.40.17, 2026-11-22) | Huge model library and install base; scheduler measures exact memory needs before loading; MLX on Apple Silicon | [releases.sh](https://releases.sh/ollama/overview.md), [new model scheduling](https://ollama.com/blog/new-model-scheduling), [GPU docs](https://docs.ollama.com/gpu) |
| LM Studio (0.4.x) | GUI with hardware-fit filter in model search, load-time memory estimate with offload/context, multi-GPU tensor parallel | [changelog](https://lmstudio.ai/changelog), [v0.3.27](https://lmstudio.ai/blog/lmstudio-v0.3.27) |
| LocalAI (4.11) | Many backends from a gallery; gallery variants install "the largest build your host can run"; cluster mode with VRAM-aware routing | [v4.11.0](https://newreleases.io/project/github/mudler/LocalAI/release/v4.11.0), [backends](https://localai.io/docs/backends/) |
| vLLM | High-throughput serving; officially no native Windows (WSL or community forks) | [install docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |

Some sources are third-party release aggregators; nothing here was
independently benchmarked. What MEMBRANE adds that these do not document in
the same form: explicit provenance on every number (measured / estimated /
unknown, never a silent 0), a read-only `observe → advise → apply` loop with
dry-run, audit log and rollback, and one CLI that inspects native, Ollama and
vLLM runtimes. "Will it fit" alone is no longer distinctive: llama.cpp,
LM Studio, Ollama and LocalAI all do a form of it.

## 13. Recommended direction

Scores 1–5 (higher is better; for validation cost and maintenance, 5 = cheap):

| Direction | Value | Differ. | Ready | Feasible | Valid. cost | Maint. | Adoption | Total |
|---|---|---|---|---|---|---|---|---|
| A. Hardware-aware control plane | 4 | 3 | 4 | 4 | 3 | 3 | 3 | **24** |
| B. Lightweight developer platform | 4 | 2 | 3 | 4 | 4 | 3 | 3 | 23 |
| C. Universal runtime manager | 3 | 3 | 2 | 3 | 2 | 2 | 2 | 17 |
| D. Memory optimization runtime | 3 | 3 | 2 | 2 | 1 | 2 | 2 | 15 |
| E. Research platform | 2 | 4 | 3 | 2 | 1 | 2 | 1 | 15 |

Reasons in one line each: **A** is what is already built and tested
(provenance, plan/observe/advise/apply) and is what users of constrained
laptops need, but "fit" itself is now table stakes, so the value has to come
from explanations and safe control. **B** is useful (structured output would
help the bridge) but competes head-on with llama-server and Ollama. **C**
needs real Ollama/vLLM validation that does not exist yet. **D** needs
measured benefit evidence the project does not have; adaptive actions are
estimate-driven. **E** has no accessible research repo and no hardware.

**Primary: A.** **Secondary: B, limited to grammar-constrained JSON output**
(see §14).

## 14. Deferred and not-to-build

Structured output (design note only, not implemented): llama.cpp at the pinned
commit exposes `llama_sampler_init_grammar` (GBNF) in libllama and a JSON
Schema→GBNF converter in `common/json-schema-to-grammar.cpp`. MEMBRANE uses no
llama sampler at all (own greedy argmax), so the change is: build a grammar
sampler per request, apply it to the logits before `argmax`, `accept` the
chosen token. Scope estimate ~400–600 lines plus tests, per-token cost of
applying a grammar over a ~150k vocab (mitigation: check the unconstrained
argmax first). Generic beyond translation (any JSON tool/app). Would allow an
honest `response_format: json_schema`. Decision deferred to the maintainer.

Stop investing in, or do not build: more adaptive actions without measured
benefit; vLLM control (read-only is enough); FPGA/CXL work in the product
repo; a GUI; per-feature mega-phases with release-specific verifier scripts
(seven scripts pin the live version number, which makes every patch release
expensive).

## 15. Remaining risks

- External-contributor defects #68–#71 unmerged pending CLA decision.
- Prompt prefill not cancellable; large prompts keep the model busy.
- Packages now require AVX2 (previously Linux ran on any x86-64, slowly).
- Unsigned Windows/macOS artifacts.
- Ollama/vLLM adapters and adaptive runtime not validated against real
  runtimes in this audit.
- Small-model translation quality is poor for some languages; the bridge
  cannot detect valid-but-wrong output.
