# BFCL external evaluation results (2026-12-17)

Raw summary data: `results/bfcl_2026-12-17.json`.
Harness: `scripts/run_bfcl.py` (own AST-style scorer over BFCL v4 subsets
from the gorilla repo; this is **not** an official BFCL leaderboard run).

The adapter evaluated here is public on Hugging Face:

- LoRA-M (private + external mix):
  <https://huggingface.co/swcpeter/gemma4-e4b-phone-agent-lora-m>
  (CC BY-NC 4.0; external training data carries a non-commercial
  restriction, see the model card)

## Conditions

- Model: `google/gemma-4-E4B-it`, bf16, greedy decoding, identical prompt
  for both groups (JSON calls format specified; `tool`/`args` key
  spelling also accepted by the scorer).
- Benchmark: BFCL v4 AST subsets, 6 categories x 80 tasks = 480 tasks per
  group (`simple_python`, `multiple`, `parallel`, `parallel_multiple`,
  `irrelevance`, `live_simple`). Sample is the first 80 of a seeded
  (seed 42) shuffle per category, trimmed from 100 for budget.
- `multi_turn_miss_param` was dropped: its stateful execution harness was
  too heavy for the budget; `simple_python` + `live_simple` were
  substituted. Scores are therefore not comparable to published BFCL
  numbers that use the full category set.
- LoRA-M was retrained for this run with the same data, seed and config
  as the original Phase 2 run. Before BFCL, eval120 was reproduced
  exactly: base 3/120, LoRA-M 107/120, with identical per-axis
  breakdown, so the retrained adapter matches the original
  behaviourally on that suite.
- Hardware/cost: NVIDIA RTX A6000 (Secure, US$0.69/hr), total spend
  approx. US$1.77 against a US$2 cap (detail in the raw JSON).
- Raw per-task BFCL outputs were downloaded from the pod and locally
  rescored with identical totals, but the raw per-task file was lost in a
  runtime restart before merging. What is published here is the verified
  summary: per-category totals, failure-reason counts and paired counts.
  Per-task BFCL traces are **not** available; do not claim otherwise.

## Results

| Category (n=80 each) | Base | LoRA-M |
|---|---|---|
| simple_python | 59 | 78 |
| multiple | 61 | 74 |
| parallel | 51 | 67 |
| parallel_multiple | 62 | 70 |
| irrelevance | 67 | 61 |
| live_simple | 50 | 59 |
| **total (n=480)** | **350 (72.9%)** | **409 (85.2%)** |

Paired counts on the same 480 tasks: LoRA-M-only vs base 73, base-only
vs LoRA-M 14.

Failure reasons (counts can overlap per task): parse errors drop from 75
(base) to 5 (LoRA-M) — most of the gain is output-format compliance,
consistent with the Phase 1/2 finding. Wrong-value errors do not
improve (33 base / 36 M).

## Honest caveats

- LoRA-M improves over base on this BFCL subsample (409 vs 350,
  discordant 73 vs 14), but this is one run, one seed, an
  80-per-category subsample, and an own-harness scorer — treat the
  margin as indicative, not precise.
- LoRA-M regresses on `irrelevance` (61 vs base 67;
  irrelevance-called 19): it is more willing to call a tool when it
  should not. That trade-off is real and matches the residual unsafe
  count on eval120 (5/120, all schedule-conflict cases).
- BFCL here measures single-turn AST function calling in English. It
  does not measure the Traditional-Chinese phone-assistant behaviour,
  clarification policy, or on-device latency/quantization; those are
  eval120 and the (not yet done) GGUF sweep respectively.
- Adapter weights are not in this repo; they are on Hugging Face (link
  above) with sha256 recorded in `results/bfcl_2026-12-17.json`.
