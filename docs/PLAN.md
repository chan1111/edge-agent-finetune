# Execution plan

Compute: RunPod for fine-tuning and external evaluation sessions.
Share pod sessions with other GPU work when possible to avoid idle
billing; download results before terminating. Every spend has a hard
cap agreed before the session starts.

Evaluation policy: **external benchmarks only** (BFCL, When2Call).
No self-made eval suite is used for headline numbers, so training
data can never be tuned against the test.

## Done

- Agent runtime: schema-validated tool calls, repair loop, sandboxed
  tools (`src/edge_agent/agent.py`, `tools.py`).
- Phone-assistant tool API + synthetic training-data generator with
  replay verification (`src/edge_agent/phone_api.py`, `phone_gen.py`).
- LoRA SFT: 4,000 private synthetic + 2,000 external examples;
  adapter public on Hugging Face. Recipe: `docs/TRAINING.md`.
- External BFCL v4 AST subsets: base 350/480 → LoRA 409/480, with an
  `irrelevance` regression. Record:
  `docs/BFCL_RESULTS_2026-12-17.md`.

## In progress

- When2Call official test (ask-vs-act decision; train/test overlap
  checked first, since 200 When2Call train examples are in the
  training mix) + BFCL safety subsets (`irrelevance`,
  `live_irrelevance`, `multi_turn_miss_param`,
  `multi_turn_miss_func`), Base vs LoRA, same prompt both groups.

## Next

- GGUF Q8/Q4 quantization sweep measured on external benchmarks
  (success vs. size vs. tokens/s), not on a home-made suite.
- ONNX export + runtime comparison notes (Qualcomm AI SDK/QNN
  relevance).
- Merged model on Hugging Face; real-device latency/power/memory.

## Interview mapping (Qualcomm)

- Performance role: quantization sweep, TTFT/throughput trade-offs,
  profiling.
- Applications role: end-to-end deployment story, external-benchmark
  evaluation discipline, edge constraints (memory, latency, offline).
