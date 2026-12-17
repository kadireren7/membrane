# MEMBRANE v1.3.0 — sharing local inference within limits

Minor release over v1.2.1. Everything is additive: the OpenAI-compatible API
v1, existing `--json` shapes, `server.json`, registries and data locations
are unchanged. One behavior change is listed under **Upgrading**.

v1.3 adds one pipeline on top of the existing planner and server:

```
app request -> identity & profile -> budget check -> scheduler -> (routing)
            -> grammar-constrained generation -> validation -> observation
```

Design: [design/workload-engine.md](design/workload-engine.md).

## What is new

**Inference**
- **Grammar-enforced JSON output.** `response_format` of type `json_object`,
  or `json_schema` within a documented subset, is enforced token by token by
  llama.cpp's grammar sampler and re-validated afterwards. Unsupported schema
  keywords are rejected, never ignored, and never silently replaced by
  unconstrained output. Limits on schema size, depth and grammar size apply.
  See [structured-output.md](structured-output.md).
- **Sampling is real.** `temperature`, `top_p`, `top_k` and `seed` now use
  llama.cpp's samplers, with range checks and one sampler chain per request.
  Absent or `0` temperature is greedy, as before.
- **CPU baseline check.** x86-64 builds stop with a clear message on a CPU
  without AVX2/FMA/F16C, instead of crashing with an illegal instruction.
- **NVIDIA free VRAM.** Where the NVIDIA driver is present, free VRAM comes
  from NVML (system-wide) instead of the Vulkan figure, which on Windows
  ignores other processes.

**Sharing one MEMBRANE between apps**
- **Resource budgets** (`membrane budget`): caps on the RAM and VRAM
  MEMBRANE plans to use, plus reserved headroom, a context limit, maximum
  concurrent requests and resident models. Planner v2 plans within the budget;
  `membrane plan MODEL --ram-budget 4GB` shows the effect. These are
  admission limits on MEMBRANE's own estimates, not operating-system limits.
  See [resource-budgets.md](resource-budgets.md).
- **Reservation ledger and admission.** Model weights are reserved once per
  loaded model and each request's KV estimate per request. Every request is
  `admitted`, `queued` or `rejected_*` with a reason, and reservations are
  released on success, error, timeout, disconnect and shutdown.
- **Workload profiles and client keys** (`membrane profile`): built-in
  `interactive`, `default`, `translation`, `background` and `batch` presets
  plus your own; per-profile priority, concurrency, queue limit, `max_tokens`
  cap and default deadline. A client key (`Authorization: Bearer`) selects
  a profile. Without one, a request may only lower its priority. See
  [workload-profiles.md](workload-profiles.md).
- **Scheduler.** Priority with aging, so higher-priority requests go first
  and background work is not starved. It never interrupts a running
  request. Deadlines apply while queued and while generating
  (`X-Membrane-Deadline-Ms`).
- **`membrane workloads`**: what the running server is doing — running,
  queued, reserved, and why. It never shows prompts or generated text.

**Predictability**
- **Opt-in calibration** (`membrane calibrate MODEL`): a short local
  measurement (about 8 s for a 1.5B model on CPU) of model memory, context
  memory and throughput. Admission then uses it, never estimating below the
  theoretical value. Measurements become stale when hardware, backend or
  model change. See [calibration.md](calibration.md).

**Execution**
- **`"model": "auto"`** routes to the first eligible model in the profile's
  own ordered list (installed, enough context, fits the budget), and the
  response explains the choice. **Fallback** to the next candidate is opt-in
  (at most 3), only for model-specific failures, and stays within one
  deadline. It never uses the cloud and never downloads. **Output contracts**
  (`--require-json`) make a profile's requests carry a JSON
  `response_format`. See [model-routing.md](model-routing.md).
- **GPU-aware background deferral** (`budget set --defer-background-vram`):
  while NVML reports less free VRAM than the threshold, background profiles
  wait (bounded by their deadline). It never unloads a model and never
  pauses another process.

**Release pipeline**
- One verifier, `scripts/verify-release.py`, now checks every release
  against the version declared in the source, replacing the
  `verify-release-vX.Y.Z.py` series (kept as history).

## Evidence

All real runs were bounded, on one Windows 11 laptop, CPU build,
Qwen2.5-1.5B-Instruct Q4_K_M. They are not benchmarks.

| What | Result |
|---|---|
| Budget, 1.5 GB | uncalibrated: admitted, and the server peaked 162 MiB over the budget; calibrated: refused with the measured numbers |
| Budget queue | second request queued 5.3 s, then ran; afterwards only the model's reservation remained |
| Priority (1 decode slot) | equal priority: first in, first out; a default-priority request sent last overtook a queued background request |
| Calibration | held-out memory error 44% (theoretical) vs 11% (calibrated), no underestimation in either; three runs within 0.6 MiB |
| Structured output | valid JSON under concurrent independent grammars; truncation reported as `length`, never as valid |
| Routing / fallback | a truncated GGUF failed (`CHAT_TEMPLATE_UNAVAILABLE`) and the next candidate answered with valid JSON in 2.5 s |
| GPU deferral | NVML read 7.7 GiB free on an RTX 5060 Laptop GPU; background deferred above that threshold, served below it |
| Disconnect | generating → idle 0.08 s after the client left; the request's reservation was released |
| Upgrade | 15 read-only commands of the new build left a real v1.2 registry, `server.json` and model file byte-identical |
| translate.js bridge 0.2.0 | 8/8 valid translations with and without grammar enforcement; grammar ~35% slower on CPU; two fluent mistranslations by the small model |

Details: [results/workload-engine/](../results/workload-engine/) and
[support-matrix.md](support-matrix.md#workload-engine-v13-evidence).
CI runs the unit, server, sanitizer (ASan/UBSan, TSan for the server and
scheduler), package-acceptance and API-contract jobs on Linux, macOS and
Windows for the release commit.

## Upgrading

Replace the binary or package. There is no migration step: without
`budget.json`, `workloads.json` or a calibration file, the server behaves as
before, except for these changes:

- **`temperature` > 0 now samples.** v1.2 accepted and ignored it, always
  decoding greedily. Clients that send a non-zero temperature now get sampled
  output. Send `0`, or leave it out, for the previous behavior.
- **`response_format` json_object/json_schema** used to return
  `400 UNSUPPORTED_RESPONSE_FORMAT`; it is now honored.
- **Request scheduling.** Requests are now ordered by priority (all equal by
  default, so first in, first out as before). A full queue answers
  `429 WORKLOAD_QUEUE_FULL` with `Retry-After`.
- **Startup on older CPUs.** An x86-64 CPU without AVX2 now gets a clear
  message at startup. Such CPUs could not run v1.2.1 packages either.

## Not in this release

- The Windows Vulkan (GPU) build is **not shipped**. It ran on one RTX 5060
  laptop only.
- No preemption of running requests, no live migration of weights or KV
  cache, no real-time GPU isolation, and no hard operating-system memory
  limits.
- Ollama and vLLM adapters are still validated only against mock servers.
- Calibration measures RAM only, on the machine where it runs.
- Fallback is format-level: MEMBRANE cannot detect a fluent wrong answer.

Known limitations are listed in
[results/release-v1.3.0/readiness.json](../results/release-v1.3.0/readiness.json).
