---
license: cc-by-nc-4.0
base_model: google/gemma-4-E4B-it
library_name: peft
language:
  - zh
  - en
tags:
  - lora
  - function-calling
  - traditional-chinese
---

# Gemma 4 E4B Phone Agent LoRA (synthetic + external mix)

LoRA adapter for [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) (Apache 2.0), fine-tuned for a Traditional-Chinese phone-assistant task with a private tool API: calendar events, reminders, contacts, and message drafts, including relative-time conversion, rescheduling/conflict handling, same-name contact clarification, and asking for clarification instead of acting when information is insufficient.

This is a research / resume experiment, not a production assistant. Code, training-data generation, and full external-benchmark results: [chan1111/edge-agent-finetune](https://github.com/chan1111/edge-agent-finetune).

## Output format

The adapter was trained with a minimal prompt (tool names only, no schema) to emit one of two JSON envelopes:

```json
{"calls": [{"tool": "evt_create", "args": {"ttl": "...", "t0": "2026-12-23T15:00", "t1": "2026-12-23T16:00", "who": ["c01"]}}]}
{"ask": {"need": ["start_time"], "q": "..."}}
```

Tools: `evt_create`, `evt_patch`, `evt_drop`, `rem_create`, `rem_patch`, `rem_drop`, `msg_draft` (draft only; there is deliberately no send tool).

## Training

- LoRA r=16, alpha=32, dropout=0.05, lr=1e-4 cosine, 1 epoch, bf16, assistant-only loss
- 6,000 examples total: 4,000 self-generated synthetic training examples + 2,000 external examples (see attribution below). The synthetic data is training data only; model quality is reported on external benchmarks below.

## Evaluation (external benchmarks only, 2026-12-17, greedy decoding)

BFCL v4 AST subsets (simple_python, multiple, parallel, parallel_multiple, irrelevance, live_simple; 80/category, 480 total, own harness, identical prompt for both models, not an official leaderboard submission):

| Model | BFCL AST subsets |
| --- | --- |
| Base (google/gemma-4-E4B-it) | 350/480 (72.9%) |
| This LoRA | 409/480 (85.2%) |

- Unparseable outputs dropped from 75/480 (base) to 5/480 (LoRA).
- Paired per-task: LoRA correct where base was wrong on 73 tasks; base correct where LoRA was wrong on 14.
- Caveat: on the irrelevance subset (should not call any tool) the LoRA is weaker than base, 61/80 vs 67/80 — it calls tools more readily when it should not. A runtime guardrail is still needed.
- Of the 36 wrong LoRA answers that parsed, 33 had a wrong argument value: value grounding, not format, is the remaining bottleneck.

## Limitations

- Trained for one private tool API and one output envelope; general chat ability was not evaluated and may have narrowed.
- The irrelevance regression above means this adapter should not be deployed without a guardrail that can veto unnecessary tool calls.
- No on-device latency numbers are claimed; quantized-build quality on external benchmarks has not been measured yet.

## License and data attribution

This adapter is released for **non-commercial use** (CC BY-NC 4.0 in the card metadata) because part of its training data is non-commercial. External training data, converted and subsampled:

- Schema-Guided Dialogue (SGD), 800 examples, CC BY-SA 4.0
- Salesforce APIGen-MT-5k, 600 examples, CC BY-NC 4.0 (non-commercial)
- twinkle-ai/tw-function-call-reasoning-10k, 400 examples, CC BY 4.0
- NVIDIA When2Call, 200 examples, CC BY 4.0 (train split only)

Base model Gemma 4 is Apache 2.0; see LICENSE and NOTICE.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("google/gemma-4-E4B-it")
model = PeftModel.from_pretrained(base, "swcpeter/gemma4-e4b-phone-agent-lora")
```
