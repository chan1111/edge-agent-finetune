# Model selection

Decision (2026-12-14): **Gemma 4 E4B** (`google/gemma-4-E4B-it`) as the primary model.

## Why

The project's story is the full loop — fine-tune, quantize, deploy on-device,
measure — done by one person with limited time. The model must make every
step actually executable and measurable:

- 4.5B effective parameters, Apache 2.0, 128K context, native function calling
- Text + image + audio input (multimodal deployment is realistic edge work)
- Official QAT (quantization-aware training) checkpoints: 4-bit quality loss
  is smaller than post-training quantization, and comparing QAT vs. PTQ is
  itself a good experiment
- GGUF / ONNX / LiteRT / MLX builds available; QLoRA fine-tuning fits on a
  6–12GB consumer GPU

## Alternatives considered

| Model | Verdict |
|---|---|
| Qwen3-4B-Instruct-2507 | Strong tool calling and Chinese, clean non-thinking mode. Close second; Gemma 4 won on QAT checkpoints and multimodal edge story. |
| Meta Muse Glimmer 30B | Purpose-built for on-device agents, Apache 2.0, speculative decoding. But 24GB memory floor and 30B fine-tuning cost break the "complete loop by one person" premise. Kept as a stretch comparison: same external benchmarks, success rate vs. cost. |
| Phi-4-mini-instruct | MIT, strong per-parameter reasoning, ONNX-native. English-first; documented risk of hallucinating function names. |
| Ministral 3 3B/8B | Native function calling, Apache 2.0. 8B weakens the edge story; 3B unlikely to beat Gemma 4 E4B. |
| SmolLM3-3B | Lightest footprint, fully open training recipe. No Chinese support; thinking mode on by default. |

## Interview angle

- Performance: QAT vs. PTQ quality/latency trade-off, TTFT and tokens/s
  across quantization levels, KV-cache memory at edge context lengths.
- Applications: multimodal model conversion pitfalls (separate encoder
  graphs in ONNX), LiteRT vs. llama.cpp runtime choice, deploying under
  phone/laptop memory budgets.
