# Edge Agent Fine-Tune

Fine-tune a small open-source LLM for **on-device agent task execution**, then measure the full trade-off that matters at the edge: task success rate vs. latency, memory, and model size after quantization.

> Status: baseline measured — Gemma 4 E4B-it Q8_0 scores 26/30 tasks (86.7%), 124 tok/s; all 4 failures are output-format (unparseable JSON), not task understanding. See [`docs/BASELINE_FAILURES.md`](docs/BASELINE_FAILURES.md). Fine-tuning next.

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

## Roadmap

- [x] Agent loop with schema-validated tool calls + repair loop
- [x] Deterministic eval harness (success rate, tool accuracy, latency)
- [x] Synthetic trajectory generator for SFT data
- [x] Baseline: 26/30 tasks (86.7%), failure analysis in `docs/BASELINE_FAILURES.md`
- [ ] LoRA SFT run + merged model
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
