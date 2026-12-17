# Resource budgets (v1.3)

A resource budget tells MEMBRANE how much of your computer it may plan to
use. It is useful when the machine also runs other things (a game, a
browser, an IDE) and you would rather have a request wait or be refused
than push the system into swap or out of VRAM.

```bash
membrane budget set --ram 6GB --vram 3GB --keep-free-ram 1GB
membrane budget status
membrane plan qwen2.5-1.5b-instruct            # plans inside the budget
membrane plan qwen2.5-1.5b-instruct --vram-budget 2GiB   # try a different one
membrane budget clear
```

Sizes accept `B`, `KB`/`MB`/`GB`/`TB` (powers of 1000) and
`KiB`/`MiB`/`GiB`/`TiB` (powers of 1024), or plain bytes.

| Setting | Flag | Meaning |
|---|---|---|
| `max_host_ram` | `--ram` | RAM MEMBRANE may plan to use |
| `max_device_memory` | `--vram` | GPU memory MEMBRANE may plan to use |
| `reserved_host_ram` | `--keep-free-ram` | part of `--ram` never handed out (headroom) |
| `reserved_device_memory` | `--keep-free-vram` | same for VRAM |
| `max_concurrent_requests` | `--concurrency` | at most N requests generate at once (never above the server's own limit, default 2) |
| `context_limit` | `--context` | largest context a model is loaded with |
| `defer_background_below_free_vram` | `--defer-background-vram` | background work (priority < 50) waits while the NVIDIA driver reports less free VRAM than this ([model-routing.md](model-routing.md#cooperative-gpu-use-background-work-waits-for-a-busy-gpu)) |

Pass `none` to drop one setting. The file is `budget.json` in MEMBRANE's
config directory; a running server picks up changes within a second.

## What a budget is, and is not

**It is an admission limit on MEMBRANE's own estimated usage.** MEMBRANE
does not, and on a normal desktop cannot, enforce a hard memory limit on
itself or anyone else: the operating system and GPU driver own memory.
Other programs are never limited, paused or closed.

What MEMBRANE does with it:

1. **Planning.** `membrane plan` and every model load give Planner v2
   `min(real available RAM, RAM budget − already reserved)` and the same
   for free VRAM. The planner itself is unchanged, so it chooses fewer GPU
   layers, a smaller variant (in `plan`) or a smaller context, or reports
   that nothing fits. It never silently picks a smaller variant for a model
   you already chose to run.
2. **Model loads.** After loading, the model's weights are reserved once
   (shared by all its requests). If they do not fit (for example the
   CPU-resident part is larger than the RAM budget), the model is unloaded
   again and the request gets `503 RESOURCE_BUDGET_EXCEEDED` with the
   numbers.
3. **Requests.** Each request reserves its own context memory before it
   generates and releases it when it finishes, fails, is cancelled, times
   out or the server shuts down. The check and the reservation are one
   atomic step, so two requests cannot both take the last free megabytes.

| Outcome | When | HTTP |
|---|---|---|
| admitted | fits now | 200 |
| queued | does not fit now, would fit once running requests finish | waits (bounded by the deadline, else 120 s) |
| rejected_budget | would not fit even if nothing else ran | 503 `RESOURCE_BUDGET_EXCEEDED` |
| rejected_deadline | deadline passed while waiting | 503 `DEADLINE_EXCEEDED` |
| rejected_unavailable | profile queue full / shutting down | 429 / 503 |

`membrane workloads` and `GET /membrane/v1/workloads` show the latest
decisions.

## Estimates and their limits

| Reserved item | How it is estimated | Provenance label |
|---|---|---|
| model weights | `llama_model_size()` of the loaded model, split between RAM and VRAM by the share of layers offloaded; with a matching calibration, the measured RAM figure if larger | `estimated: loaded tensor bytes, split by offloaded layers` / `calibrated <date>: ...` |
| one request | f16 KV cache for (prompt bytes + `max_tokens` + 8) tokens, capped at the model's context; a token is never shorter than a byte, so this is an upper bound for the KV cache. With a matching calibration, the measured fit (KV + compute buffers) +10% if larger | `estimated upper bound: f16 KV cache ...; compute buffers not included` / `calibrated <date>: ...` |

Known gaps, stated plainly:

- **Tensor bytes are not process memory.** On the one machine measured
  (CPU build, Qwen2.5-1.5B Q4_K_M), the loaded model took 1,570 MiB of
  process memory against 1,060 MiB of tensor bytes, so an uncalibrated
  1.5 GB budget was exceeded by 162 MiB. Run `membrane calibrate MODEL`
  to reserve the measured figure ([calibration.md](calibration.md)), or
  keep generous `--keep-free-ram` headroom.
- **Compute buffers are not counted** (llama.cpp's scratch memory per
  context, often tens to hundreds of MiB). That is why `--keep-free-ram` /
  `--keep-free-vram` exist; keep some headroom.
- **Unknown estimates are refused** when a memory budget is set, rather
  than admitted on a guess.
- **Other programs' usage is not reserved.** The planner still reads real
  available RAM and (on NVIDIA, via NVML) system-wide free VRAM at load
  time, but a game started later is not seen by requests already admitted.
- Measured comparisons of these estimates against real usage are in
  [calibration.md](calibration.md).

## Evidence (bounded, Windows, Qwen2.5-1.5B-Instruct Q4_K_M, CPU)

- Model reservation recorded as 1,111,370,240 bytes (RAM, CPU build).
- RAM budget = model + 40 MiB: a 16-token request was admitted; a request
  with `max_tokens` 4000 (121.9 MiB estimate) was rejected with the numbers.
- RAM budget = model + 1.5 requests, two concurrent decode slots, two
  requests: the second waited 5.3 s for the first to finish, then ran.
  Afterwards only the model reservation remained.
- An invalid `budget.json` refused requests (`WORKLOAD_CONFIG_INVALID`);
  fixing it within the same second was picked up on the next request.
- `membrane plan` with `--ram-budget 4GB` chose Q8_0 instead of FP16;
  with `--ram-budget 900MB` it reported no fit, limited by host memory.

Unit tests: `tools/membrane/test_workload_engine.cpp` (sizes, budgets, exact
boundaries, overflow, unknown estimates, shared weights, 16-thread
check-and-reserve race, release on every path).
