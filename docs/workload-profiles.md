# Workload profiles and scheduling (v1.3)

Several local apps can share one `membrane serve`. A **profile** says how
an app's requests are treated: priority, how many may run at once, how
many may wait, a cap on `max_tokens` and a default deadline. Profiles are
policy only; every profile uses the same models and the same inference
code.

```bash
membrane profile list
membrane profile show translation
membrane profile add-client editor --profile interactive   # prints a key once
membrane profile add nightly --priority 1 --concurrency 1 --queue 64
membrane profile use background        # what clients without a key get
membrane workloads                     # what the server is doing now
```

A profile can also list candidate models for `"model": "auto"`, allow a
bounded fallback and require a JSON output contract (`--models`,
`--fallbacks`, `--require-json`): see [model-routing.md](model-routing.md).

## Built-in profiles

| Profile | Priority | At once | Queue | Max tokens | For |
|---|---|---|---|---|---|
| `default` | 50 | shared | 16 | – | clients without a key (v1.2 behaviour) |
| `interactive` | 100 | shared | 8 | – | a person waiting for the reply |
| `coding` | 80 | shared | 8 | – | editor assistants |
| `translation` | 30 | 1 | 32 | 2048 | page translation: short structured replies |
| `background` | 10 | 1 | 8 | – | work nobody is waiting for |
| `batch` | 5 | 1 | 64 | – | bulk jobs |

"Shared" means only the server-wide limit applies (default 2 generating
at once, `MEMBRANE_MAX_CONCURRENT_DECODE`).

## Who gets which profile

Priority is never taken from a request header on trust.

- **No key** (or a key MEMBRANE does not know, such as the `sk-...` an
  OpenAI SDK always sends): the default profile.
- **A configured client key** (`membrane profile add-client`), sent as
  `Authorization: Bearer <key>`: that client's profile. Only the key's
  SHA-256 is stored in `workloads.json`; the key is shown once.
- **`X-Membrane-Profile: NAME`** may only pick a profile whose priority is
  **not higher** than the caller's own. Asking for more is
  `403 PROFILE_NOT_ALLOWED`. So any app may volunteer to be background
  work, but only a configured client can be interactive.

The keys are a local convenience boundary, not a security perimeter:
anyone who can read your config directory or run commands as you can
also edit `workloads.json`. The server stays loopback-only and keeps its
browser guard; none of this opens it to web pages.

## Scheduling

At most N requests generate at once (default 2). When a slot frees, the
waiting request with the highest **priority + waited_ms / 500** runs next;
ties go to the earliest arrival.

- Interactive work overtakes waiting background work.
- Background work is delayed, not starved: after 45 s of waiting a
  background request (10) outranks a brand-new interactive one (100).
- A profile's `max_concurrency` and `queue_limit` are enforced separately.
  A full queue answers `429 WORKLOAD_QUEUE_FULL` with `Retry-After: 1`.
- **Running requests are never interrupted** for a higher-priority one:
  llama.cpp generation cannot be paused safely, so priority applies only
  when a slot frees.

### Deadlines

`X-Membrane-Deadline-Ms: N` (or a profile's `default_deadline_ms`):

| When it passes | Result |
|---|---|
| while queued for a slot | `503 DEADLINE_EXCEEDED`, never started |
| while waiting for budget headroom | `503 DEADLINE_EXCEEDED` |
| during generation | stopped at the next token; non-streaming `503 DEADLINE_EXCEEDED`, streaming an SSE error event |

A deadline is a limit, not a promise: MEMBRANE does not predict how long
a reply will take.

## Evidence (bounded, Windows, Qwen2.5-1.5B-Instruct Q4_K_M, CPU, one decode slot)

- Three background requests were sent, then an interactive request 0.6 s
  later. While the first background request ran, the scheduler showed the
  other two background requests and the interactive one queued. Completion
  order: background 1 (already running), **interactive**, background 2,
  background 3.
- Anonymous `X-Membrane-Profile: interactive` → 403. Anonymous
  `background` → allowed. Client key → `interactive`. `Bearer sk-anything`
  → anonymous `default`.
- Deadline 300 ms while the slot was busy → 503 after 0.31 s. Deadline
  1500 ms on a 200-token reply (9.1 s without a deadline) → stopped, 503
  after 1.6 s.

Unit tests (fake clock, no sleeps for correctness): priority order, aging,
profile concurrency limits, ties, bounded queues, deadline, cancellation and
shutdown while queued, and 24 threads never exceeding the global cap of 2
or the background cap of 1. Escalation, unknown keys and config validation
are tested in `test_workload_engine` and over HTTP in `test_server`.
