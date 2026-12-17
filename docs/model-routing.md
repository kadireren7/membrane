# Model routing, fallback and output contracts (v1.3)

An app can ask for `"model": "auto"` and let its workload profile decide
which installed model serves it. This is opt-in per profile; naming a model
works exactly as before.

```bash
membrane profile add pages --priority 30 \
    --models qwen2.5-3b-instruct,qwen2.5-1.5b-instruct \
    --fallbacks 1 --require-json
membrane profile add-client translator --profile pages   # prints a key once
membrane profile show pages
```

## Routing (deterministic)

The candidates are tried **in the order you listed them**. The first one
that passes all of these checks is used:

1. it is installed (registered, and the file exists)
2. its context is at least the request's `max_tokens`, when both are known
3. if it is not loaded yet and a memory budget is set: its file size fits the
   budget headroom (a model whose size is unknown is not chosen under a budget)

Nothing is ranked by guessed quality, and nothing is downloaded. The order
is your preference. The same request in the same state always picks the
same model.

The response says what happened:

```json
"membrane": {"routing": {
  "requested": "auto", "profile": "pages", "selected": "qwen2.5-1.5b-instruct",
  "fallback": true,
  "candidates": [
    {"model": "broken-model", "eligible": false, "reason": "not installed"},
    {"model": "truncated-model", "eligible": false,
     "reason": "failed in this request: CHAT_TEMPLATE_UNAVAILABLE"},
    {"model": "qwen2.5-1.5b-instruct", "eligible": true, "reason": "first eligible candidate"}],
  "attempts": [
    {"model": "truncated-model", "status": 500, "error_code": "CHAT_TEMPLATE_UNAVAILABLE"},
    {"model": "qwen2.5-1.5b-instruct", "status": 200, "error_code": null}]}}
```

It also sets the `X-Membrane-Model` header. When no candidate is eligible,
the reply is `503 NO_ELIGIBLE_MODEL` with the same per-candidate reasons.

## Fallback (opt-in, bounded)

`--fallbacks N` (0–3, default 0) allows up to N further models after a
failure **specific to the chosen model**:

| Triggers fallback | Never triggers fallback |
|---|---|
| `MODEL_LOAD_FAILED`, `NO_FEASIBLE_CONTEXT`, `CTX_TOO_SMALL_FOR_PROMPT`, `RESOURCE_BUDGET_EXCEEDED`, `RESIDENCY_EXHAUSTED`, `CHAT_TEMPLATE_UNAVAILABLE`/`_FAILED`, `MODEL_NOT_FOUND`, `STRUCTURED_OUTPUT_INVALID` | invalid requests (4xx), `DEADLINE_EXCEEDED`, `WORKLOAD_QUEUE_FULL`, `SERVER_BUSY`, `GENERATION_FAILED`, a disconnected client |

Limits on every request:

- **At most 1 + N attempts.** A model that failed is not tried again in the
  same request.
- **One deadline.** `X-Membrane-Deadline-Ms` (or the profile's default)
  covers all attempts, and each attempt gets only the time that is left.
- **Each attempt goes through the normal path:** identity, scheduler, budget,
  grammar enforcement and validation.
- **Never a cloud service, never a download, never a different profile.**
- **Streaming requests:** routing only, no fallback, because bytes may
  already be on the wire.
- **Failures are not remembered.** A broken model listed first is tried, and
  fails, again on the next request (measured: about 1 s extra). Remove it
  from the list.

`STRUCTURED_OUTPUT_INVALID` means the output did not satisfy the JSON
contract: it was truncated, or failed post-validation. Fallback on it checks
format only. MEMBRANE does not detect wrong but well-formed answers.

## Output contracts

`--require-json` makes every request of that profile carry a
`response_format` of type `json_object` or `json_schema`. A request without
one gets `400 OUTPUT_CONTRACT_REQUIRED`. The contract is never added
silently. Those formats are enforced token by token with a grammar and
validated afterwards ([structured-output.md](structured-output.md)). That
guarantees the structure, not the meaning: checks such as "the translation
kept the placeholders" belong in the application.

## Cooperative GPU use (background work waits for a busy GPU)

```bash
membrane budget set --defer-background-vram 2GB
```

While the NVIDIA driver (NVML, system-wide) reports less free VRAM than
this, requests of profiles with priority below 50 (`translation`,
`background`, `batch`, or your own) wait before starting. A game or other
GPU-heavy app can then keep its memory. Requests at priority 50 and above
are not delayed.

- **Measured, never guessed.** Without an NVIDIA driver the rule is inactive,
  and `membrane workloads --json` (`gpu_policy`) says so. AMD and Intel
  GPUs are not covered.
- **Read at most once a second.** NVML is loaded from the system location
  only.
- **Bounded waiting.** A deferred request waits for its deadline, or at most
  120 s, then gets `503 DEADLINE_EXCEEDED` with the reason. It is never
  started half-way.
- **Nothing else is touched.** Running requests are not interrupted, models
  are not unloaded, and other processes are never paused. This is not GPU
  isolation and does not promise frame rates.

## Adaptation and budgets

The opt-in adaptive runtime ([adaptive-runtime.md](adaptive-runtime.md)) is
unchanged. Its actions take effect through a model reload, and every load
is planned under the budget (`apply_device_budget`, `budget_headroom`), so an
adaptive change is never *planned* beyond it. That rests on MEMBRANE's
estimates, like every budget decision; it is not a measured upper bound.
Manual settings remain authoritative.
Budget pressure is **not** an input to the adaptive controller: there is no
evidence it would help, so it was not added.

## Evidence (Windows laptop, RTX 5060 present, CPU build, Qwen2.5-1.5B-Instruct)

The scratch registry held a model with a deliberately truncated GGUF
(`truncated-model`: the first 64 MB of the real file), listed before the
real model:

- **Fallback on.** Attempt 1 failed with `CHAT_TEMPLATE_UNAVAILABLE` (500),
  attempt 2 returned valid JSON (200) in 2.5 s total. The not-installed first
  candidate was skipped with its reason.
- **Fallback off.** The first failure was returned, with
  `fallback_exhausted` and the routing explanation.
- **No candidates:** `400 NO_MODEL_CANDIDATES`. **No `response_format` under
  `--require-json`:** `400 OUTPUT_CONTRACT_REQUIRED`.
- **GPU rule,** with NVML reporting 7.7 GiB free:
  - threshold 1 TB: a background request (deadline 1.5 s) was deferred and
    got 503 after 1.58 s; a default-profile request was served at once
  - threshold 1 MB: the background request was served

The GPU was not loaded for this test, so this shows the gate works, not
that a game runs better.
