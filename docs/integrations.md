# Integrating an application

MEMBRANE's application interface is deliberately **generic**: the
OpenAI-compatible `POST /v1/chat/completions` (and `GET /v1/models`) on
`http://127.0.0.1:8642`. There are no application-specific endpoints and there
will not be: a translator, a coding assistant and a chatbot all call the same
route with a different prompt.

```
your app  --HTTP (loopback)-->  membrane serve  -->  llama.cpp
```

* Use any OpenAI-compatible SDK with `base_url = http://127.0.0.1:8642/v1` and
  a placeholder API key (or your MEMBRANE client key, below). Streaming,
  `stop` sequences and switching `"model"` per request work. See
  [client-compatibility.md](client-compatibility.md) for exactly what was run.
* **Structured output (v1.3):** `response_format` of type `json_object`, or
  `json_schema` within a documented subset, is enforced token by token and
  re-validated ([structured-output.md](structured-output.md)). Check
  `GET /membrane/v1/capabilities` before sending it: MEMBRANE 1.2.x rejects
  it with `400 UNSUPPORTED_RESPONSE_FORMAT`.
* **Sampling (v1.3):** `temperature`, `top_p`, `top_k` and `seed` are used,
  not ignored. Absent or `0` means greedy.
* Not supported, and rejected explicitly: tool calling and embeddings.
* Build your task-specific behavior in your application, not in MEMBRANE:
  prompts, meaning checks (for example "the placeholders survived") and
  retries.

## Sharing MEMBRANE with other apps (v1.3)

Give each app its own identity and profile, so MEMBRANE can queue it fairly
and keep it within a budget:

```bash
membrane profile add-client my-indexer --profile background   # prints a key once
membrane budget set --ram 6GB                                  # optional
membrane workloads                                             # what is running and queued
```

The app sends the key as `Authorization: Bearer <key>`, and optionally
`X-Membrane-Deadline-Ms`. Built-in profiles: `interactive`, `default`,
`translation`, `background`, `batch`
([workload-profiles.md](workload-profiles.md)). Expect `429
WORKLOAD_QUEUE_FULL` (retry after `Retry-After`) and `503 DEADLINE_EXCEEDED`
or `RESOURCE_BUDGET_EXCEEDED` (do not retry blindly) when sharing is tight.

## From a web page

The server sets **no CORS headers**, refuses foreign `Host` names and
cross-site non-JSON posts, and listens on loopback. A page on another origin
cannot call it, and that is intentional. Put a small backend in between that
holds its own allowlist and credentials. The translation bridge below is an
example.

## Reference integration: translate.js

[`kadireren7/membrane-translate-bridge`](https://github.com/kadireren7/membrane-translate-bridge)
is a separate, small service that speaks translate.js's own translation
protocol and calls MEMBRANE's generic API. All the translation-specific
parts live in the bridge: prompts, languages, batching, cache, placeholder
checks, browser authentication and origin allowlist. MEMBRANE has no
translation code. With MEMBRANE v1.3 the bridge detects grammar-enforced
JSON and uses it, and runs under the low-priority `translation` profile when
given a client key. It is **not** an official translate.js integration; the
translate.js maintainer has not yet validated it.

An architecture note for a larger external application, a creative
production platform with game, 3D, animation, video and audio studios, is in
[integrations/creative-production-platform.md](integrations/creative-production-platform.md).
It separates what MEMBRANE offers today (text models) from proposals.

A feasibility note on serving a dedicated translation model (translate100,
an M2M100-family encoder–decoder) is in
[design/translate100-feasibility.md](design/translate100-feasibility.md).
