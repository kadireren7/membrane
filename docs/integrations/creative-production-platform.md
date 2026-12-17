# Integration note: an external creative production platform

This note describes how a separate creative production platform could use
MEMBRANE, and how far that goes today. The platform might have a Game
Studio, a 3D Studio, an Animation Studio, a Video Studio and an Audio
Studio. **None of those studios belongs in MEMBRANE, and none is
implemented here.** MEMBRANE stays a local inference and resource layer the
platform calls over HTTP on loopback.

```
creative platform (its own process, UI, assets, render/encode pipelines)
   │  HTTP on 127.0.0.1, one MEMBRANE client key per studio
   ▼
membrane serve ── budgets · profiles · scheduler · routing · validation
   │
   ▼
llama.cpp (text LLMs in GGUF)
```

## What it can use today (v1.3.0)

Everything below works with **text** models only. MEMBRANE has no image,
video, audio or 3D model backend.

| MEMBRANE feature | How a studio would use it |
|---|---|
| **Inference API** (`POST /v1/chat/completions`, OpenAI-compatible subset, streaming) | Text work: dialogue and quest drafts (Game), shot lists and storyboard text (Animation/Video), scene descriptions, naming, prompts for other tools, script notes (Audio). |
| **Structured output** (`response_format`: `json_object`, JSON Schema subset; grammar-enforced, then validated) | Machine-readable results the platform can apply directly: a shot list `{shots:[{id, duration_s, camera, description}]}`, an asset manifest, NPC stat blocks, a scene graph *description*, a timeline of cues. The shape is guaranteed; the content still needs the platform's own checks, for example that durations add up. See [structured-output.md](../structured-output.md). |
| **Resource budgets** (`membrane budget`) | Cap the RAM/VRAM MEMBRANE plans to use, so the platform's own GPU work (viewport, renders, encodes) keeps room. These are admission limits on MEMBRANE's estimates, not operating-system limits. The platform's own memory is not counted. See [resource-budgets.md](../resource-budgets.md). |
| **Workload profiles + client keys** (`membrane profile`) | One key per studio. Interactive assistants (for example inline suggestions in the editor) on a high-priority profile; batch jobs (for example drafting descriptions for 500 assets) on `batch`/`background` with their own queue limit and `max_tokens` cap. A studio cannot raise its own priority. See [workload-profiles.md](../workload-profiles.md). |
| **Scheduling + deadlines** (`X-Membrane-Deadline-Ms`) | Editor requests overtake queued batch work; batch work is not starved (aging). A request that cannot start or finish in time ends with `503 DEADLINE_EXCEEDED` instead of arriving late. Running requests are never preempted. |
| **GPU-aware deferral** (`budget set --defer-background-vram`) | While the NVIDIA driver reports little free VRAM (for example during a render), background-priority text jobs wait. Nothing is unloaded and no other process is paused. NVIDIA only. |
| **Calibration** (`membrane calibrate MODEL`) | Measure the chosen model's real memory on the artist's machine once, so budget decisions use measured numbers rather than theory. RAM only, opt-in. See [calibration.md](../calibration.md). |
| **Model routing** (`"model": "auto"`, opt-in fallback, `--require-json`) | A studio profile lists its preferred local models in order. MEMBRANE uses the first one that is installed and fits the budget, says why, and can fall back to the next on model-specific failures. It never downloads anything and never uses the cloud. See [model-routing.md](../model-routing.md). |
| **Cancellation** | When the artist closes a panel or changes the request, the platform closes the HTTP request. Generation stops at the next token and the reservation is released (measured: 0.08 s). Prompt prefill cannot be interrupted. |
| **Capability discovery** (`GET /membrane/v1/capabilities`, `GET /v1/models`, `GET /membrane/v1/workloads`) | Before enabling a feature, check what this MEMBRANE supports: response formats, sampling, workload headers, backends. Show the artist what is queued and why. Never assume. |

Recommended client behavior:
- send one key per studio;
- send a deadline;
- treat `429 WORKLOAD_QUEUE_FULL` as "retry later";
- treat `RESOURCE_BUDGET_EXCEEDED` as "ask the user", not as something to retry;
- validate the meaning of every structured result before applying it to a
  project.

## What is not available (proposals, not commitments)

These would each need design, evidence and a separate decision. None is
started.

| Studio need | Status in MEMBRANE | Possible shape, if ever pursued |
|---|---|---|
| Image generation (concept art, textures) | **not available** | An external image runtime (for example a diffusion server) inspected like Ollama: MEMBRANE would see it and count it in budgets, not run it. |
| Video generation or understanding | **not available** | Same: external runtime, budget and queue visibility only. |
| Audio (speech, music, sound effects) | **not available** | Same; speech-to-text could be a separate, narrowly scoped runtime adapter. |
| 3D asset generation | **not available** | Out of scope for MEMBRANE; belongs to the platform or a dedicated tool. |
| Vision-language input (images in prompts) | **not available** in the API | Would depend on llama.cpp multimodal support and a deliberate API extension. |
| Budgeting the platform's own GPU jobs (renders, encodes) | **not available** | The platform would have to report its jobs; MEMBRANE cannot see or limit other processes today. |
| Launching or supervising external processes | **not available**; MEMBRANE does not launch Ollama or vLLM either | Would be a new trust boundary; needs its own security review. |
| Guaranteed real-time behavior (viewport frame rate) | **not available**, not promised | GPU deferral only delays MEMBRANE's own background work. |

## Boundaries to keep

- **Studio logic stays in the platform.** That means prompts, schemas,
  asset formats, meaning checks and UI. MEMBRANE gets no game, 3D, animation,
  video or audio endpoints, in the same way it has no translation code (see
  the [translate.js bridge](../integrations.md#reference-integration-translatejs)).
- **Loopback only.** If the platform has a web UI, its own backend calls
  MEMBRANE. Browsers cannot call MEMBRANE directly, by design.
- **Estimates are labeled as estimates.** Any resource numbers the platform
  shows the artist should carry MEMBRANE's provenance labels: measured,
  calibrated or estimated.
