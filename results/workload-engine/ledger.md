# v1.3 workload-engine task ledger

One row per milestone. Updated as work lands; the source of truth for resuming.

| Milestone | Implemented | Tests | Evidence | Remaining limitations | PR | Merge SHA |
|---|---|---|---|---|---|---|
| N inference & platform | response_format json_object + JSON Schema subset (grammar + post-validation); temperature/top_p/top_k/seed; NVML free VRAM; AVX2 startup check; doctor path fix (Windows) | test_structured_output, test_decode_loop (sampler), test_server (HTTP rejections/ranges) | real Qwen2.5-1.5B CPU run: structured, concurrent grammars, truncation, disconnect 0.23 s, seed repeat | NVML path to verify on RTX 5060 via CI Vulkan artifact; AVX2 refusal untested on old CPU; Windows GPU package still a release decision | #102 | (pending) |
| O resource budgets | budget.json + `membrane budget`; budget caps Planner v2 inputs (plan, model load); reservation ledger (shared weights once, per-request KV); atomic check-and-reserve; queued/rejected outcomes; `plan --ram-budget/--vram-budget` | test_workload_engine (sizes, boundaries, overflow, unknown, 16-thread race, leaks), test_server (config fail-closed, /membrane/v1/workloads) | real Qwen 1.5B CPU: budget reject with numbers, budget queue 5.3 s then run, no leaked reservations, plan picks Q8_0 at 4 GB / no-fit at 900 MB | estimates exclude compute buffers; other programs not reserved; device split approximate | (pending) | |
| P workloads & scheduling | 6 built-in profiles + custom; client keys (SHA-256 stored); header may only lower priority; priority+aging scheduler replaces FIFO gate; per-profile concurrency/queue; deadlines (queue, budget wait, generation); `membrane profile`, `membrane workloads` | test_workload_engine (pick, aging, limits, deadline/cancel/shutdown, 24-thread cap), test_server (403/400, key, unknown key) | real: interactive overtook 2 queued background requests (1 slot); deadline queued 0.31 s, during generation 1.6 s | no preemption of running requests (by design); keys are local convenience, not a security perimeter | (pending) | |
| Q calibration | | | | | | |
| R routing & fallback | | | | | | |
| S integration & release | | | | | | |
