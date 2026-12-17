# Security model

What MEMBRANE does and does not protect, in one page. (Vulnerability reports:
[../SECURITY.md](../SECURITY.md).)

## The boundary

* **Loopback only.** `membrane serve` binds `127.0.0.1` by default. Binding
  elsewhere needs an explicit `--allow-non-loopback`, which warns loudly.
* **No authentication for inference.** The inference API and the admin
  routes do not require credentials; the loopback boundary is the protection.
  Anyone who can reach the port can use the model and change what is loaded.
* **Client keys select workload profiles (v1.3), they do not lock the
  server.** `membrane profile add-client` prints a key once and stores only
  its SHA-256 (`workloads.json`). A request with that key as
  `Authorization: Bearer` runs under the client's profile. Without one, a
  request runs at the default profile, and its `X-Membrane-Profile` header
  may only **lower** its priority, never raise it (`403
  PROFILE_NOT_ALLOWED`). An unrecognized key, such as the placeholder an
  OpenAI SDK sends, is treated as anonymous: it can never gain a profile it
  was not given. Keys are compared by hash in constant time and never logged. See
  [workload-profiles.md](workload-profiles.md).
* **No CORS.** No `Access-Control-*` headers are sent, so other web origins
  cannot read responses. No wildcard origin is, or may be, added. A browser
  integration would need an origin allowlist **and** a token, explicitly
  opted into.
* **Browser pages are refused** (since the 2026-12 stability audit). "No CORS"
  stops a page from *reading* replies, but two paths still let a web page
  *reach* the server, and both were confirmed against v1.2.0:
  * *DNS rebinding.* A page re-resolves its own host name to 127.0.0.1 and
    becomes same-origin. While bound to loopback, the server now answers only
    requests whose `Host` is `localhost`, `127.0.0.1` or `[::1]` (any port);
    any other name gets **421 `MISDIRECTED_HOST`**. After
    `--allow-non-loopback` this check is off, because LAN clients use other
    names.
  * *Blind cross-site POSTs.* A page can send a "simple" request (`text/plain`,
    form or multipart body) with no preflight and so could run inference or
    activate/unload models without seeing the reply. A non-GET request whose
    `Origin` is not a loopback origin and whose body is not
    `application/json` now gets **403 `CROSS_ORIGIN_REFUSED`**. Pages cannot
    send `application/json` cross-origin without a preflight, which this
    server never answers. SDKs, curl and browser extensions with host
    permissions send JSON and are unaffected.
* **Request bodies are capped at 8 MiB** (`413` above that, before parsing);
  cpp-httplib's own default was 100 MiB.
* **No cloud, no credentials.** MEMBRANE never sends prompts or data to a
  remote service and stores no secrets. Downloads are HTTPS-only with SHA-256
  verification against the catalog.

## Resource limits and untrusted input (v1.3)

* **Budgets are admission limits, not isolation.** MEMBRANE refuses or queues
  work it estimates would exceed the budget. It cannot stop other programs,
  or allocations it cannot observe, from using memory.
  [resource-budgets.md](resource-budgets.md) lists what is and is not counted.
* **Bounded queues.** Every profile has a queue limit (`429
  WORKLOAD_QUEUE_FULL`) and a maximum concurrency. Deadlines are capped at one
  hour, and a request waiting for a busy GPU gives up after its deadline
  (at most 120 s). Reservations are released on success, error, timeout,
  client disconnect and shutdown (tested).
* **Schemas are untrusted input.** `response_format` schemas are limited in
  size, depth, node count, enum size and generated grammar size. Anything
  outside the documented subset is a `400`
  ([structured-output.md](structured-output.md)). No schema can run code.
* **Routing never reaches out.** `"model": "auto"` picks only from the
  profile's list of local, registered models. It never downloads anything and
  never contacts a cloud service. NVML is loaded only from the system
  location.
* **Workloads endpoint.** `GET /membrane/v1/workloads` shows profile names,
  client names, counts, reservations and recent decisions. It never shows
  prompts, generated text or keys.

## Admin (mutating) surfaces

The loopback-only `/membrane/v1/...` routes (activate, pin, unpin, unload;
read-only adaptive status) are not part of the OpenAI surface. Mutations are
reached through `membrane apply`, which is **dry-run by default**, needs
`--yes` or a terminal confirmation, re-checks live state before changing
anything, rolls back on failure and writes a local audit log. `apply` refuses
to act on a non-loopback `listen_address` or a non-loopback Ollama endpoint.

## External runtimes

Ollama and vLLM are contacted only when a command asks, on loopback by
default, with GET-only allowlists (plus Ollama's single documented
`keep_alive=0` unload used by an explicit `membrane apply --unload`). Cloud
model references are refused.

## Adaptive control

Off by default. `recommend` never mutates. `apply` mode needs explicit
consent, acts only within the classes you allowed, and has no mutation path of
its own (it uses `membrane apply`'s pipeline). It records no prompts or
generated text -- the controller never sees them.

## What is logged

`~/.local/state/membrane/actions.jsonl` (mode 0600, rotated at 1 MiB) records
applied changes: time, runtime, action, before/after, outcome, reason codes.
Never prompt text, generated content or secrets.
