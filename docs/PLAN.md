# Execution plan (employed-friendly: ~3 hrs/week)

## Phase 0 — Baseline first (week 1)
- Base model: Gemma 4 E4B (`google/gemma-4-E4B-it`), decided 2026-12-14. See `docs/MODEL_SELECTION.md`.
- Serve locally with llama.cpp (GGUF Q8), run eval suite expanded to 30 tasks.
- Record: success rate, tool-call validity rate, TTFT, tokens/s, peak RAM.
- Deliverable: `results/baseline.json` + failure taxonomy. This alone is interview material.

## Phase 1 — SFT data (week 2)
- Synthetic trajectories from templates + verified self-generated trajectories
  (keep only runs whose end-state checks pass — rejection sampling).
- Target 3–5k examples, chat format, tool calls as strict JSON.

## Phase 2 — LoRA fine-tune (week 3, one cloud GPU session)
- LoRA r=16, lr 1e-4, 2–3 epochs on a single rented GPU (or AMD credit MI300X).
- Merge adapter, export GGUF Q8 and Q4_K_M.
- Deliverable: training config + loss curve + merged model card.

## Phase 3 — Quantization sweep (week 4)
- Same 30-task eval at FP16 / Q8 / Q4: success rate vs. size vs. tokens/s vs. RAM.
- This table is the resume bullet and the Qualcomm interview story:
  "quantization cost me X points of task success for Y× speedup — here's why."

## Phase 4 — ONNX path (week 5, optional but Qualcomm-relevant)
- Export to ONNX, run with ONNX Runtime, document operator gaps and
  dynamic-shape pitfalls. This is the bridge to Qualcomm AI SDK/QNN workflows.

## Resume bullets (fill only with measured numbers)
- Fine-tuned a 4B open-source LLM (LoRA SFT on verified tool-calling
  trajectories) for on-device agent execution; task success [A]% → [B]%
  on a deterministic 30-task suite.
- Quantized to 4-bit GGUF for local llama.cpp serving: [X] tokens/s,
  [Y] GB peak RAM, success-rate cost of [Z] points vs. FP16.
- Built schema-validated agent runtime with repair loop and sandboxed
  tools; published raw traces and failure taxonomy.

## Interview mapping (Qualcomm)
- Performance role: quantization sweep, TTFT/throughput trade-offs, profiling.
- Applications role: end-to-end deployment story, customer-style task suite,
  ONNX conversion pitfalls, edge constraints (memory, latency, offline).
