# LoRA run results (2026-12-17, local only — not pushed)

Raw results: `results/lora_2026-12-17.json` (includes every raw model reply).
Runner: `scripts/train_lora_eval.py` (local, not pushed yet).

## Conditions (read before comparing anything)

- Model: `google/gemma-4-E4B-it` HF weights, **bf16, transformers 5.27.1,
  eager attention, greedy decoding**, max 768 new tokens/turn.
  This is NOT the Phase 0 setup (GGUF Q8_0 via llama.cpp).
- Task set: expanded suite in repo = **12 tasks** (2 core + 5
  error_recovery + 5 state_tracking), tolerant JSON parser, 1 repair round.
  Phase 0 was 30 different tasks at 26/30 = 86.7%. The two numbers are
  **not directly comparable** (different tasks, precision, runtime, parser).
- Baseline and LoRA evals ran back-to-back on the same loaded bf16 weights;
  the only variable is the adapter. Baseline reproduced identically in two
  runs (10/12 both times, greedy).
- Training: 3,000 replay-verified trajectories (`data/sft.jsonl`, seed 42,
  regenerated on-pod byte-identical), 1 epoch, 375 steps, effective batch 8,
  lr 1e-4 cosine, LoRA r=16/alpha=32/dropout 0.05 on language-model
  q/k/v/o/gate/up/down (vision/audio towers excluded), assistant-only loss
  (37.1% of tokens), 34.9M trainable params (0.44%).
- Hardware/cost: RunPod RTX 4090 Community, US$0.34/hr, pod alive ~42 min
  incl. install + one OOM restart (batch 4 OOMed ~step 40 on 24 GB; batch 2
  x accum 4 peaked 19.7 GB). Attributable cost ~US$0.24 by rate x duration;
  account balance fell US$8.68 -> US$8.32 over the window, but another
  project's pod was running concurrently, so the US$0.36 delta is not all
  this run. Train wall time 1,038 s; full runner 1,277 s.
- Adapter (136 MB) was **not retained** — pod terminated after eval.
  Reproducible from the runner script + seed 42 data.

## Results

| Axis | Baseline | LoRA |
|---|---|---|
| core | 2/2 | 2/2 |
| error_recovery | 4/5 | 5/5 |
| state_tracking | 4/5 | 5/5 |
| **total** | **10/12 (83.3%)** | **12/12 (100%)** |

Strict-JSON validity: baseline 45/45 replies, LoRA 46/46; zero repair
rounds in both. So in bf16 the Phase 0 failure mode (unparseable long-write
JSON under GGUF Q8_0) did not appear at all — whether that gap was
quantization, llama.cpp templating, or the old parser is still unseparated.

## The 2 baseline failures LoRA fixed

Both were tool-argument **schema** errors, not JSON syntax:

- `recover-003`: passed `args` as a string (`"sqrt(144) + 8"`) twice, then
  finished with the wrong number (16). After LoRA it recovers to `12+8`.
  Caveat: this exact pattern (sqrt -> simplify) is a training-data category
  with disjoint values, so this is near-transfer, not proof of general
  recovery.
- `state-001`: invented calculate args (`{"operation":"add","numbers":[...]}`),
  then gave up with a prose finish and never wrote total.txt. After LoRA it
  uses `{"expression":"10+32"}` and completes.

## Honest caveats

- n=12, delta = 2 tasks. Directionally good, statistically weak. The suite
  is now saturated (12/12); it can no longer measure improvement. Next eval
  needs harder tasks (long-write under quantization is the original target
  and is not in this suite).
- Training loss fell to ~0.0000 by mid-epoch: trajectories are
  copy/deterministic given context, so the data teaches schema + recovery
  patterns, not reasoning. That matches what improved.
- state-003 secret inconsistency was fixed before this run (setup now
  `secret=99`, matching mock/check); baseline already passed it.
- Not yet measured: merged model, GGUF Q8/Q4 quantization sweep, latency /
  tok/s, ONNX path. Those remain the open roadmap items; the adapter would
  need a re-run (or retention next time) to merge.
