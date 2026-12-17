# translate100 in MEMBRANE: feasibility note (S4)

Checked 2026-12-17. Nothing was downloaded or run; this note is based on the
published model metadata and MEMBRANE's own llama.cpp dependency.

## What translate100 is

| | Evidence |
|---|---|
| Source | Hugging Face `xnx3/translate100`, commit `abda2123`, last modified 2025-08-16 |
| Architecture | `M2M100ForConditionalGeneration` (`model_type: m2m_100`): encoder–decoder, 12 encoder and 3 decoder layers, d_model 1024, vocabulary 128,112. The checkpoint path and `tokenization_small100.py` point to SMaLL-100 (a distilled M2M-100). The model card lists `facebook/m2m100_1.2B` as its base. |
| Size | `pytorch_model.bin`: 1.33 GB (float32); a separate packaged `translate100.exe` is 4.2 GB |
| Runtime | PyTorch + Transformers (`translate100.py`), its own HTTP server, settings via environment variables; the author advises greedy decoding |
| Languages | card lists en and zh; the M2M/SMaLL-100 family covers about 100 languages |
| License | MIT (model card) |

## Can MEMBRANE run it today?

**No.** MEMBRANE runs GGUF models through its pinned llama.cpp (`c0bc859`,
2026-07-23):

- That llama.cpp has T5-style encoder–decoder support (`LLM_ARCH_T5`,
  `llama_encode`) but **no M2M100 architecture**. Its
  `convert_hf_to_gguf.py` has no M2M100/SMaLL-100 converter.
- M2M100 differs from T5 in ways a GGUF converter and graph would have to
  handle: sinusoidal positions instead of relative bias, a different
  normalization layout, language tokens forced at the start of the
  decoder, and a SentencePiece vocabulary of 128k with a custom tokenizer
  class. Loading it as "t5" would not be correct.
- MEMBRANE's server is chat-shaped (`/v1/chat/completions` with a chat
  template). A translation model has no chat template; it needs source and
  target language codes, not messages.

## Possible integration shapes

1. **External runtime, MEMBRANE-managed admission (smallest).** Run
   translate100's own server and have the bridge call it directly, or
   later describe it to MEMBRANE as an external runtime the way Ollama is
   inspected. MEMBRANE would add budget and admission visibility, not
   inference. No PyTorch inside MEMBRANE.
2. **GGUF port (largest).** Add M2M100 to llama.cpp (converter, tokenizer,
   graph), upstream it, then add a non-chat translation request path to
   MEMBRANE. This means a significant amount of C++ in a third-party
   project, plus quality checks against the PyTorch reference.
3. **Bundled Python worker.** Rejected: adds PyTorch (gigabytes) and a
   second inference stack to a C++ product.

## Recommendation

**Defer.** The cheapest useful step is shape 1, done in the translation
bridge as an optional second backend, once Guan confirms that translate100
is the model he wants local users to run. Memory per request is not known
from measurement. The float32 weights are 1.33 GB, so roughly 1.4–1.6 GB
resident on CPU is a reasonable guess before any quantization. Do not treat
that as a measurement.
