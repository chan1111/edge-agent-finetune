# Training recipe: LoRA phone assistant

The adapter public on Hugging Face
([swcpeter/gemma4-e4b-phone-agent-lora](https://huggingface.co/swcpeter/gemma4-e4b-phone-agent-lora),
CC BY-NC 4.0) was trained from `google/gemma-4-E4B-it` (bf16) on
6,000 examples: 4,000 private synthetic + 2,000 external. Evaluation
is external only (BFCL, When2Call); this document covers training
data and configuration, not scores.

## Configuration

| | LoRA |
|---|---|
| Training examples | 4,000 private synthetic + 2,000 external |
| Epochs | 1 |
| LoRA config | r16, alpha 32, dropout 0.05, lr 1e-4 cosine, warmup 3%, effective batch 8, bf16, assistant-only loss, max length 1024 |
| Prompt format | tool names + JSON envelope only (no schema in prompt) |
| Runner | `scripts/train_lora.py` (GPU) |

## Private synthetic data (4,000)

Generator: `scripts/gen_phone_sft.py` + `src/edge_agent/phone_gen.py`.
Seeded, every example replay-verified with the phone API
validator/executor (`edge_agent.phone_api.evaluate` on the oracle
output) before being kept; failures are dropped and counted. This is
training data, not an evaluation set.

Coverage: temporal / state_conflict / clarify / compose, including
relative-to-event times, free-slot and fallback-if-conflict,
mid-instruction corrections, attendee exceptions,
back-to-back-is-not-a-conflict (must act), same-name disambiguated by
note (must act), workday arithmetic, cross-midnight, non-round
reminder offsets, multi-call compose, and genuine clarify asks
(same-name, missing date/time/recipient, ambiguous event, past time,
unknown attendee, two missing essentials). Ask-first examples are
~30% of the mix.

```bash
python3 scripts/gen_phone_sft.py --n 6000 --seed 42 --out data/phone_sft_pool6000.jsonl
head -n 4000 data/phone_sft_pool6000.jsonl > data/phone_sft_private4000.jsonl
```

(`data/*.jsonl` is gitignored.)

## External mix (2,000)

Converter: `scripts/convert_external.py`. Common format: same JSON
envelope, but external examples carry their tool schema in the user
prompt because the APIs are unseen and numerous — unlike private
data, whose prompt has tool names only. External data therefore
teaches schema-reading and ask/act policy, not private-schema
memorization. This format difference is a real confound to state when
reporting results.

| Source | Quota | License | Conversion notes |
|---|---|---|---|
| SGD (schema-guided dialogue) | 800 | CC BY-SA 4.0 | Filter Calendar/Events; dialogue acts → one envelope is lossy. Share-alike: do not publish converted rows without checking obligations. |
| Salesforce/APIGen-MT-5k | 600 | CC BY-NC 4.0 | Non-commercial only; this is why the adapter card is CC BY-NC. Tools compacted to signatures to fit the 1,024-token training length. |
| tw-function-call | 400 | CC BY 4.0 | Traditional-Chinese xLAM-derived data; CoT stripped, no-call rows dropped. |
| nvidia/When2Call | 200 | CC BY 4.0 | **Train split only**; the official test split is reserved for external evaluation and was never trained on. Balanced act/ask/decline sampling. |

## What is not claimed

Training-data replay verification proves the synthetic examples are
internally consistent; it says nothing about model quality. Quality
claims come only from external benchmarks — see
`docs/BFCL_RESULTS_2026-12-17.md` and the README.
