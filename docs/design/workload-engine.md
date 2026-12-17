# Design: MEMBRANE as a resource-aware local workload engine (v1.3)

Status: implemented incrementally in v1.3 (milestones N–S). The ledger of what
landed, with evidence, is [results/workload-engine/ledger.md](../../results/workload-engine/ledger.md).

## Target user

A developer or PC user who runs one or more local AI workloads (a chat
window, an editor assistant, a page translator, a batch job) on one machine
with limited RAM/VRAM, often next to other GPU users such as games. They
want those workloads to share one local model server without one of them
starving the others or pushing the machine into swap or VRAM exhaustion.

## What already exists elsewhere (Phase 0 check, December 2026)

From the cited competitive audit in
[docs/audits/stability-and-product-review.md](../audits/stability-and-product-review.md) §12:

| Capability | llama.cpp server | Ollama | LM Studio | vLLM | LocalAI |
|---|---|---|---|---|---|
| Fit/offload estimate | `--fit` (auto-fit) | automatic layer split | GPU offload estimate in UI | KV-cache sizing from `gpu_memory_utilization` | delegates to backends |
| Grammar / JSON Schema output | yes (GBNF, JSON Schema) | `format` JSON / schema | structured output | guided decoding | yes (grammars) |
| Parallel request slots | `--parallel` | `OLLAMA_NUM_PARALLEL` | yes | continuous batching | per backend |
| Request priority classes / per-app budgets | no documented per-client priority | no | no | priority scheduling (`--scheduling-policy priority`) | no |

So grammar-constrained output and memory fitting are **table stakes**, not
differentiators. What none of the desktop runtimes document is: an explicit,
user-set resource budget that admission respects, named application
profiles with authenticated priority, and an explanation of every
admit/queue/reject decision. vLLM has priority scheduling but targets
datacenter GPUs, not a shared desktop. This is the narrow gap v1.3 aims at;
it is not a claim of uniqueness for any single feature.

## Pipeline

```
request ─► identity (client key → profile) ─► validation (schema, sampling, budget fields)
        ─► admission (ledger: budget + reservations) ─► scheduler (priority + aging, bounded queues)
        ─► execution (existing runtime session, one sampler chain per request)
        ─► output validation (grammar + post-check) ─► release reservation ─► observe/explain
```

Every stage reuses the existing implementation:

| Stage | Built on |
|---|---|
| identity, profiles | new `workload_engine.*`, configured in `config/workloads.json` |
| admission | existing `request_admission_gate_t` (global cap) + new budget ledger |
| scheduler | replaces the FIFO `decode_concurrency_gate_t` wait with priority + aging; capacity unchanged (default 2) |
| execution | existing `membrane_session_generate()`; no second runtime |
| validation | `structured_output.*` (milestone N) |
| planning | existing Planner v2 / `membrane plan`, gaining `--ram-budget`/`--vram-budget` |

## Semantics

**Resource budget.** Explicit, optional limits: `max_host_ram_bytes`,
`max_device_memory_bytes`, `reserved_*` headroom, `max_concurrent_requests`,
`max_resident_models`, `context_limit`. A budget is an **admission limit
on MEMBRANE's own estimated usage**. MEMBRANE does not and cannot enforce a
hard system-wide RAM/VRAM cap: the OS and drivers own allocation, and other
processes are outside MEMBRANE's control. Each number in a decision says
whether it is estimated, measured or calibrated.

**Reservations.** Model weights are reserved once per resident model and
shared by its requests; each active request reserves its own context/KV
estimate. Acquire and release happen under one lock, together with the
budget check, so two requests cannot both pass a check that only one fits.
Reservations are RAII tickets: released on success, failure, cancel,
timeout and shutdown.

**Unknown is conservative.** If a budget is set and an estimate is
unavailable, the request is rejected with the reason, never admitted on a
guess.

**Admission outcomes.** `admitted`, `queued`, `rejected_budget`,
`rejected_capability`, `rejected_deadline`, `rejected_unavailable`.

**Scheduling.** Bounded per-profile queues; the next request to run is the
one with the highest `priority + waited_ms / aging_ms`, so background work
cannot starve forever. Active inference is never preempted; priority only
applies at admission boundaries.

**Identity.** Priority is never taken from an unauthenticated header.
Anonymous clients get the `default` profile and may only *lower* their
priority (e.g. ask for `background`). A higher profile needs a configured
client key, sent as `Authorization: Bearer <key>` and stored only as a
SHA-256 hash. Loopback binding and the browser guard (421/403) are
unchanged.

**Deadlines.** `X-Membrane-Deadline-Ms`: if it passes while queued, the
request is rejected (`rejected_deadline`) and its reservation released;
during generation it cancels generation. Completion time is never promised.

## Safety properties

1. No silent fallback: unsupported schema, sampling or capability → explicit error.
2. No knowingly infeasible admission against a configured budget.
3. Reservations cannot leak: every path releases via RAII.
4. No privilege from headers: profile escalation needs a configured key.
5. Defaults unchanged: with no budget and no profiles configured, behaviour
   matches v1.2.1 except that greedy requests keep FIFO order.

## Compatibility

All additions are optional request fields/headers, new endpoints and new
CLI commands. Existing OpenAI-compatible requests and responses stay valid;
v1.3 is a minor release.
