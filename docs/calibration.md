# Calibration (v1.3, opt-in)

Resource budgets ([resource-budgets.md](resource-budgets.md)) work from
estimates. `membrane calibrate` replaces two of them with measurements
taken on your computer. Calibration is optional: everything works without it.

```bash
membrane calibrate qwen2.5-1.5b-instruct   # explains, asks, ~10 s on a laptop CPU
membrane calibrate status                  # what is stored, and whether it still applies
membrane calibrate clear [MODEL]
```

## What it measures

It loads the model once, in the `membrane` process, with the same automatic
plan `membrane serve` would use. Then it runs:

| Step | Measures |
|---|---|
| load + one 4-token warm-up | load time; **process memory of the loaded model** (now − before load) |
| one 8-token request at contexts 512, 1024, 2048, 4096 | **extra process memory per request context** (KV cache + compute buffers) |
| one ~300-token prompt, 48 generated tokens | prompt and generation tokens/s |

Process memory is the working set on Windows, `VmRSS` on Linux and the mach
resident size on macOS. **GPU memory is not measured**: llama.cpp reports no
per-context device figure, so VRAM estimates stay theoretical.

Context memory is fitted as `base + per_token × context`. The base is then
raised until no measured point lies above the line, and a 10% margin is
added. Calibration also runs a held-out check: it fits on contexts 512 and
2048, predicts 1024 and 4096, and reports the errors of that prediction next
to the errors of the old estimate.

Ctrl+C stops it; nothing is saved unless every step finishes.

## How the server uses it

The results are stored in `<config dir>/calibration.json` (local only,
never uploaded). A running server reads it within a second and uses an entry
only while all of these still match:

- the model file (path, size, modification time)
- the MEMBRANE version
- the backend and the number of GPU layers it was loaded with
- the CPU model (brand string)
- the GPU device names
- total RAM, in GiB

No serial numbers or other identifiers are stored. Anything changed: the
entry is reported stale by `calibrate status` and ignored.

With a matching entry:

- **Model reservation** = max(tensor bytes, measured model memory).
- **Request reservation** = max(theoretical KV, calibrated fit for the request's context).

The `membrane.admission` block and `membrane workloads` then show the
provenance as `calibrated <date>`, so measured and estimated figures are
never mixed up. An unreadable calibration file is ignored: the theoretical
estimates stay in force.

## Accuracy: measured, one laptop, one model

Windows 11, Ryzen 7 260, 15.3 GB RAM, CPU build, Qwen2.5-1.5B-Instruct
Q4_K_M. Raw data: [results/workload-engine/calibration-qwen2.5-1.5b-q4km-cpu.json](../results/workload-engine/calibration-qwen2.5-1.5b-q4km-cpu.json).

Repeatability: three runs gave model memory 1,570.1 / 1,570.1 / 1,570.0 MiB,
and every context point agreed within 0.6 MiB. Each run took 7.8 s.

| | Old estimate | Measured | Error of old estimate |
|---|---|---|---|
| model in RAM | 1,059.9 MiB (tensor bytes) | 1,570 MiB | **32% low (dangerous)** |
| context 512 | 14.0 MiB (f16 KV) | 15.7 MiB | 11% low (dangerous) |
| context 1024 | 28.0 MiB | 23.2 MiB | 21% high |
| context 2048 | 56.0 MiB | 38.1 MiB | 47% high |
| context 4096 | 112.0 MiB | 67.9 MiB | 65% high |

Held-out check (fit on 512 and 2048, predict 1024 and 4096):

| | Mean relative error | Underestimates |
|---|---|---|
| old estimate | 44% | 0 of 2 |
| calibrated | 11% (essentially the 10% margin) | 0 of 2 |

Why the old figures are off, as far as the data shows:

- **Model memory is high.** The CPU build keeps repacked weight copies, and
  the working set also counts the touched pages of the memory-mapped file
  and llama.cpp's own allocations. Tensor bytes alone miss all of that.
- **Context memory is low for long contexts.** The adaptive KV precision
  used a smaller cache type than f16.
- **Context memory is high for very short contexts.** Compute buffers,
  roughly 8 MiB here, are not counted.

### Did it change a decision? (same server, same request, only the calibration file differs)

| RAM budget | Without calibration | With calibration | Real server peak working set |
|---|---|---|---|
| 1.5 GB (1,430.5 MiB) | admitted (reserved 1,060 MiB) | **refused at load**, with the numbers | 1,593 MiB when admitted: **budget exceeded by 162 MiB** |
| 1.7 GB (1,621 MiB) | admitted | admitted (reserved 1,570 + 10.3 MiB) | 1,593 MiB: within budget |
| 2 GB | admitted | admitted | 1,592 MiB |

So on this machine the uncalibrated budget let MEMBRANE exceed a budget
it had accepted; the calibrated one did not. About 14 MiB of process
baseline (the HTTP server itself) is still not reserved.

### Limits of this evidence

- One computer, one model, one quantization, CPU only. GPU offload was not
  calibrated: on a GPU build only the RAM part is measured.
- Process memory includes everything the process does; another request
  running at the same time, or memory the allocator keeps, would distort a
  measurement. Calibrate while the model is not busy.
- The fit is linear in context; contexts beyond 4096 are extrapolated.
- Because of this, calibration stays **opt-in**: it is used only after you
  run it, and only for the exact configuration it measured.

## Not implemented

There is no shared or community calibration format. A profile from another
computer would not be trustworthy local evidence, and nothing here needs one
yet.
