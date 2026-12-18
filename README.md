# Edge Agent Fine-Tune

Fine-tune a small open-source LLM for **on-device agent task execution**, then measure the full trade-off that matters at the edge: task success rate vs. latency, memory, and model size after quantization.

> Status: Phase 2 + external BFCL + eval480 + GGUF quantization triangle measured. Traditional-Chinese phone-assistant eval120 (bf16, greedy): base 3/120 (minimal prompt) / 26/120 (full schema prompt) → LoRA-P **105/120**, LoRA-M **107/120** (difference inside noise, McNemar p = 0.754); eval480: base 17/480 → LoRA-P **416/480**, LoRA-M **425/480** (McNemar p = 0.20, still indistinguishable). GGUF Q8_0 keeps accuracy (LoRA-P 105/120, LoRA-M 112/120, ~85 tok/s, 7.97 GB); Q4_K_M drops both LoRA groups to 91/120 (~115 tok/s, 5.30 GB) and LoRA-P unsafe acts rise 4 → 12 (A40 server GPU, not on-device). BFCL v4 AST subsets (own harness, 480 tasks/group): base 350/480 → LoRA-P **390/480** → LoRA-M **409/480**. The retained adapter is public on Hugging Face: [LoRA-M](https://huggingface.co/swcpeter/gemma4-e4b-phone-agent-lora-m) (CC BY-NC 4.0). The LoRA-P adapter was discarded on 2026-12-18; its historical results remain below. Earlier: Gemma 4 E4B-it Q8_0 baseline 26/30 (86.7%), 124 tok/s, all 4 failures output-format ([`docs/BASELINE_FAILURES.md`](docs/BASELINE_FAILURES.md)); expanded 12-task bf16 suite baseline 10/12 → LoRA **12/12** ([`docs/LORA_RESULTS_2026-12-17.md`](docs/LORA_RESULTS_2026-12-17.md)).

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

### Phase 2: Traditional-Chinese phone assistant (eval120)

Held-out 120-task suite (`evals/phone_eval120.json`: temporal /
state-conflict / clarify / compose, private tool API), Gemma 4 E4B-it
bf16, greedy decoding (2026-12-17). Raw per-task outputs:
`results/phone_phase2_2026-12-17.json`; derived statistics (Wilson CIs,
paired McNemar, failure taxonomy counts): `results/stats_eval120.json`.

| Group | Pass | Unsafe acts |
|---|---|---|
| Base (minimal prompt) | 3/120 (2.5%) | 32 |
| Base (full schema prompt) | 26/120 (21.7%) | 19 |
| LoRA-P (private synthetic only) | **105/120 (87.5%)** | 3 |
| LoRA-M (private + external mix) | **107/120 (89.2%)** | 5 |

Honest caveats: LoRA-P vs LoRA-M differ by 2 tasks (discordant pairs
4 vs 6, McNemar exact p = 0.754) — statistically indistinguishable on
n=120; the supported claim is that external data did not hurt overall,
improved compose, and slightly worsened unsafe acts. Both LoRA groups
score 28/28 on clarify. This is a synthetic suite with a private API,
not real-user traffic.

### Upgrade: eval480 + GGUF quantization triangle (2026-12-18)

Larger held-out suite (eval120 tasks verbatim + 360 new, frozen before
training; [`docs/EVAL480.md`](docs/EVAL480.md)) and merged-LoRA GGUF
deployment measurement. Full record:
[`docs/UPGRADE_RESULTS_2026-12-18.md`](docs/UPGRADE_RESULTS_2026-12-18.md),
raw per-task data in `results/upgrade_2026-12-18.json`. Spend
US$1.39 on a RunPod A40; latency is server-GPU, **not** on-device.

| Group | eval480 (bf16) | Wilson 95% CI | unsafe |
|---|---|---|---|
| Base (minimal prompt) | 17/480 (3.5%) | [2.2, 5.6]% | 127 |
| LoRA-P | **416/480 (86.7%)** | [83.3, 89.4]% | 10 |
| LoRA-M | **425/480 (88.5%)** | [85.4, 91.1]% | 15 |

![eval480 pass rate by group](docs/assets/eval480_groups.svg)

LoRA-M leads by 9 tasks, but discordant pairs are 15 vs 24
(McNemar exact p = 0.20, diff +1.9 pp, 95% CI [-0.7, +4.5] pp) —
still statistically indistinguishable. Per axis, external data
trades state/conflict safety for temporal/compose gains.

GGUF triangle (merged LoRA → f16 GGUF → llama-quantize; llama.cpp
CUDA, single-stream sequential, greedy, eval120):

| Group | Q8_0 | Q4_K_M | Q8 size / tok/s | Q4 size / tok/s |
|---|---|---|---|---|
| Base | 2/120 | 2/120 | 8.00 GB / 84.9 | 5.33 GB / 115.7 |
| LoRA-P | **105/120** (unsafe 4) | 91/120 (unsafe 12) | 7.97 GB / 84.8 | 5.30 GB / 115.6 |
| LoRA-M | **112/120** (unsafe 0) | 91/120 (unsafe 1) | 7.97 GB / 84.9 | 5.30 GB / 115.5 |

![GGUF Q8_0 vs Q4_K_M pass rate](docs/assets/gguf_triangle.svg)

Q8_0 is nearly free; the quantization cost appears at Q4_K_M, and
safety degrades with it (LoRA-P unsafe 4 → 12), so the deployment
choice is Q8_0. Long-write (recreated 10-task exact-content suite):
base Q8 10/10 → Q4 0/10, LoRA-P 5/10 → 4/10, LoRA-M 10/10 → 9/10 —
long JSON at Q4 is a real failure mode, LoRA-M most robust.

Honest boundaries: merged models are **not** on Hugging Face
(adapters are; merge/upload scripts are in `scripts/`), no on-device
latency yet, eval480's new 360 tasks await human spot-check, and the
GGUF chat template differs from the HF bf16 eval, so cross-runtime
deltas include a template effect (LoRA-M Q8_0 112/120 above its bf16
subset is not evidence quantization helps).

### External check: BFCL v4 AST subsets

Own AST-style harness (`scripts/run_bfcl.py`), 6 categories x 80 tasks,
identical prompt for all groups; not an official BFCL leaderboard run.
Full record: [`docs/BFCL_RESULTS_2026-12-17.md`](docs/BFCL_RESULTS_2026-12-17.md),
raw summary in `results/bfcl_2026-12-17.json`.

| Group | BFCL total (n=480) |
|---|---|
| Base | 350 (72.9%) |
| LoRA-P | **390 (81.3%)** |
| LoRA-M | **409 (85.2%)** |

Most of the gain is format compliance (parse errors 75 → 26 → 5);
wrong-value errors do not improve, and LoRA-M regresses on
`irrelevance` (61/80 vs base 67, LoRA-P 69) — it calls tools more
readily when it should not. `multi_turn_miss_param` was dropped for
budget and per-task BFCL traces were lost after verified rescoring;
see the results doc for the full boundary of what can be claimed.

### Phase 1: expanded 12-task suite

Gemma 4 E4B-it bf16, greedy decoding (2026-12-17). Full record:
[`docs/LORA_RESULTS_2026-12-17.md`](docs/LORA_RESULTS_2026-12-17.md),
raw data in `results/lora_2026-12-17.json`.

| Axis | Baseline | LoRA (3,000 trajectories, 1 epoch, r16) |
|---|---|---|
| core | 2/2 | 2/2 |
| error_recovery | 4/5 | **5/5** |
| state_tracking | 4/5 | **5/5** |
| **total** | **10/12 (83.3%)** | **12/12 (100%)** |

Honest caveats: n=12, so a 2-task delta is statistically weak and the
suite is now saturated. This bf16/12-task result is **not directly
comparable** to the earlier GGUF Q8_0 30-task baseline (26/30, 86.7%,
124 tok/s); different suite, different precision, different runtime.

Retained adapter:
[LoRA-M](https://huggingface.co/swcpeter/gemma4-e4b-phone-agent-lora-m)
(CC BY-NC 4.0, external-data restriction on the model card). The LoRA-P
adapter was discarded on 2026-12-18; its historical results remain in
this README. Weights live on Hugging Face, not in this repo.

## Roadmap

- [x] Agent loop with schema-validated tool calls + repair loop
- [x] Deterministic eval harness (success rate, tool accuracy, latency)
- [x] Synthetic trajectory generator for SFT data
- [x] Baseline: 26/30 tasks (86.7%), failure analysis in `docs/BASELINE_FAILURES.md`
- [x] LoRA SFT run (12/12 on expanded suite; see Results)
- [x] Phase 2 phone-assistant LoRA-P / LoRA-M on eval120 (105/120, 107/120)
- [x] External BFCL v4 AST check (base 350/480 → LoRA-M 409/480) + adapters on Hugging Face
- [x] GGUF Q8/Q4 quantization sweep: size vs. success rate vs. tokens/s (Q8_0 nearly free, Q4_K_M drops both LoRA groups to 91/120)
- [x] eval480 larger held-out suite (LoRA-P 416/480, LoRA-M 425/480, p = 0.20)
- [ ] ONNX export + runtime comparison notes
- [x] Results write-up with failure taxonomy (`docs/FAILURE_TAXONOMY.md`)
- [ ] Merged models on Hugging Face; on-device latency; eval480 human spot-check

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
