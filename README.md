# Edge Agent Fine-Tune

Fine-tune a small open-source LLM for **on-device agent task execution**, then measure the full trade-off that matters at the edge: task success rate vs. latency, memory, and model size after quantization.

> Status: baseline + LoRA measured. Gemma 4 E4B-it Q8_0 baseline scores 26/30 tasks (86.7%), 124 tok/s; all 4 failures are output-format (unparseable JSON), not task understanding ([`docs/BASELINE_FAILURES.md`](docs/BASELINE_FAILURES.md)). On the expanded 12-task suite (core / error-recovery / state-tracking), bf16 baseline 10/12 → LoRA (3,000 replay-verified trajectories, 1 epoch, r16) **12/12**. See [`docs/LORA_RESULTS_2026-12-17.md`](docs/LORA_RESULTS_2026-12-17.md).

## Why this project

Cloud agents can afford a frontier model. Edge agents cannot. This project asks a concrete question:

**How far can Gemma 4 E4B, LoRA fine-tuned for structured tool calling and quantized to 4-bit, get on real multi-step agent tasks running locally?** Model choice rationale: [`docs/MODEL_SELECTION.md`](docs/MODEL_SELECTION.md).

It exercises the whole stack an AI applications / performance engineer touches:

- **Post-training**: LoRA SFT on synthetic tool-calling trajectories with schema-validated structured outputs
- **Model conversion**: merge → GGUF quantization (Q8/Q4) for llama.cpp; ONNX export path documented for accelerator SDKs
- **Edge inference**: local serving, TTFT / tokens-per-second / peak-memory measurement
- **Agent runtime**: sandboxed tool execution with strict JSON schema validation and repair loop
- **Evaluation**: deterministic task suite with success rate, tool-call accuracy, and failure taxonomy

## Architecture

```
user task ──► agent loop ──► local LLM (llama.cpp, GGUF Q4/Q8)
                 │  ▲              │ structured tool call (JSON schema)
                 ▼  │              ▼
            sandboxed tools   validator ──► repair prompt on schema failure
            (files, calc,     │
             notes, search)   ▼
                        task result + trace log
```

## Task suite (v1)

Deterministic, verifiable tasks — no LLM judge needed:

| Category | Example | Verification |
|---|---|---|
| File ops | "Summarize notes/*.md into summary.txt" | file exists, contains key facts |
| Calculation | multi-step arithmetic with tool use | exact numeric match |
| Structured extraction | extract fields from a document to JSON | schema + field accuracy |
| Multi-step planning | read config, compute, write report | end-state checks |

## Results

Expanded 12-task suite, Gemma 4 E4B-it bf16, greedy decoding
(2026-12-17). Full record: [`docs/LORA_RESULTS_2026-12-17.md`](docs/LORA_RESULTS_2026-12-17.md),
raw data in `results/lora_2026-12-17.json`.

| Axis | Baseline | LoRA (3,000 trajectories, 1 epoch, r16) |
|---|---|---|
| core | 2/2 | 2/2 |
| error_recovery | 4/5 | **5/5** |
| state_tracking | 4/5 | **5/5** |
| **total** | **10/12 (83.3%)** | **12/12 (100%)** |

Honest caveats: n=12, so a 2-task delta is statistically weak and the
suite is now saturated — a harder eval is needed before claiming a real
improvement margin. This bf16/12-task result is **not directly
comparable** to the earlier GGUF Q8_0 30-task baseline (26/30, 86.7%,
124 tok/s); different suite, different precision, different runtime.
Baseline failures here were tool-argument schema errors, which LoRA
fixed; the Phase 0 long-write JSON failure mode did not appear under
bf16, and its cause was not isolated.

## Roadmap

- [x] Agent loop with schema-validated tool calls + repair loop
- [x] Deterministic eval harness (success rate, tool accuracy, latency)
- [x] Synthetic trajectory generator for SFT data
- [x] Baseline: 26/30 tasks (86.7%), failure analysis in `docs/BASELINE_FAILURES.md`
- [x] LoRA SFT run (12/12 on expanded suite; see Results)
- [ ] GGUF Q8/Q4 quantization sweep: size vs. success rate vs. tokens/s
- [ ] ONNX export + runtime comparison notes
- [ ] Results write-up with failure taxonomy

## Quick start

```bash
pip install -e .

# run the eval harness against the mock model (no GPU needed)
python -m edge_agent.eval --mock

# generate synthetic SFT trajectories
python scripts/gen_data.py --out data/sft.jsonl --n 2000

# serve a quantized model locally (llama.cpp required)
./scripts/serve.sh models/model-q4.gguf
```

## Design decisions

- **Structured outputs over free text**: every tool call is validated against a JSON schema; invalid calls trigger one repair round, then fail loudly. Silent guessing is how agents corrupt state.
- **Deterministic evals**: end-state verification instead of LLM-as-judge, so results are reproducible and comparable across quantization levels.
- **Honest reporting**: raw traces and failures are published alongside headline metrics.

## License

MIT
