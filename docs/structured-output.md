# Structured output and sampling (v1.3)

`POST /v1/chat/completions` can constrain the reply to JSON. MEMBRANE does
this with **token-level grammar enforcement** (llama.cpp's grammar sampler)
and then **re-validates** the finished text independently. It never asks
the model to "please answer in JSON" and calls that enforcement.

## Request

```json
{
  "model": "qwen2.5-1.5b-instruct",
  "messages": [{"role": "user", "content": "Name three colors."}],
  "max_tokens": 80,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "colors",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "colors": {"type": "array", "minItems": 3, "maxItems": 3,
                     "items": {"enum": ["red", "green", "blue", "yellow"]}}
        },
        "required": ["colors"],
        "additionalProperties": false
      }
    }
  }
}
```

| `response_format.type` | What is enforced |
|---|---|
| `text` (or absent) | nothing (unchanged behaviour) |
| `json_object` | one JSON object, nesting depth ≤ 12, no duplicate keys |
| `json_schema` | the schema subset below |

The response carries the result of both steps:

```json
"membrane": {"structured_output": {"mode": "json_schema",
  "enforcement": "grammar", "validated": true}}
```

## Supported JSON Schema subset

| Keyword | Rule |
|---|---|
| `type` | one of `object`, `array`, `string`, `integer`, `number`, `boolean`, `null` (a single string). The root must be `object`. |
| `properties`, `required` | up to 64 properties; **every property must be in `required`** (as in OpenAI strict mode). Output lists them in `required` order. Names: 1–128 printable ASCII characters, no `"` or `\`. |
| `additionalProperties` | absent or `false` |
| `items`, `minItems`, `maxItems` | `items` required for arrays; bounds ≤ 256 |
| `minLength`, `maxLength` | strings, bounds ≤ 512 characters |
| `enum`, `const` | 1–256 scalar values (string, number, boolean, null) |
| `title`, `description`, `$schema`, `$comment` | accepted, ignored |

Anything else is a `400`: `$ref`/`$defs`, `anyOf`/`oneOf`/`allOf`/`not`,
`pattern`, `format`, `minimum`/`maximum`, type arrays, optional
properties, `patternProperties`, unknown keywords (`UNSUPPORTED_SCHEMA`).
Limits: schema ≤ 32 KiB, depth ≤ 10, ≤ 256 nodes, total length/item bounds
≤ 4096, grammar ≤ 64 KiB (`SCHEMA_TOO_COMPLEX`). Whitespace between JSON
tokens is capped at 32 characters so a model cannot stall in whitespace.

## What is and is not guaranteed

- **Format, not meaning.** A validated reply has the right shape. Whether
  the text inside is correct (a good translation, a true fact) depends on
  the model. MEMBRANE cannot check that.
- **Truncation.** If `max_tokens` runs out first, the reply is returned
  with `finish_reason: "length"` and `"validated": false`. Clients must
  check `finish_reason`, as with any OpenAI-compatible server.
- **No silent fallback.** If a grammar cannot be compiled the request fails
  (`GRAMMAR_COMPILE_FAILED`); it never runs unconstrained.
- **Not with streaming or `stop`.** Both are rejected with structured output,
  because the whole reply is validated before it is returned.
- **Cost.** Grammar checking adds work per token. In one bounded CPU run
  (Qwen2.5-1.5B Q4_K_M, Ryzen 7 260) a 69-token schema-constrained reply
  took 5.3 s; plain replies on the same machine ran at roughly 15–20
  tokens/s. That is one observation, not a benchmark.
- **Residual risk.** If a grammar ever reaches a state with no legal next
  token, llama.cpp raises an error; MEMBRANE ends that request with an
  error instead of crashing. The generated grammars are tested to compile,
  but token-level behaviour is only exercised against real models.

## Sampling

| Field | Range | Notes |
|---|---|---|
| `temperature` | 0–2 | absent or 0 = greedy (MEMBRANE's default; OpenAI's is 1.0) |
| `top_p` | >0–1 | used only when `temperature > 0` |
| `top_k` | 0–1000 | 0 = off; used only when `temperature > 0` |
| `seed` | 0–4294967294 | used only when `temperature > 0`; absent = random |
| `n` | 1 | anything else is rejected |

Each request gets its own sampler chain: `[grammar] → greedy`, or
`[grammar] → top_k → top_p → temperature → seeded draw`. The response's
`membrane.sampling` reports what was actually used. With the same seed,
build and hardware, the reply repeats (observed on CPU); this is not
promised across backends, GPU drivers or builds.

## Evidence

- `tools/membrane/test_structured_output.cpp`: schema parsing, every
  rejection rule, validation (missing/extra/duplicate keys, wrong types,
  enum/const, bounds, truncation, prose around JSON, invalid UTF-8), and
  llama.cpp compiling every generated grammar (with a negative control).
- `tools/membrane-llama-runtime/test_decode_loop.cpp`: sampler-chain shape,
  argmax default, uncompilable grammar fails loudly.
- `tools/membrane/test_server.cpp`: HTTP-level rejections and range checks.
- Bounded real inference (Qwen2.5-1.5B-Instruct Q4_K_M, CPU, Windows):
  `json_object`, `json_schema` with nested arrays and enums, two concurrent
  requests with different schemas, truncation, a client disconnect during
  constrained generation (idle again 0.23 s later), seeded sampling
  repeat, and all rejections.
