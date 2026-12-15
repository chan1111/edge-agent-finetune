# Baseline results and failure analysis (2026-12-15)

Model: Gemma 4 E4B-it GGUF Q8_0 via llama.cpp (CUDA, RTX 4090, temp 0).
30 deterministic tasks: **26 passed (86.7%)**, tool-call validity 89.9%,
124 tok/s. Raw results: `results/baseline.json`.

## The 4 failures are one failure mode

`file-read-005`, `file-write-001`, `file-write-005`, `multi-005` all ended
with `FAILED: unparseable model output` after consuming the single repair
round. In every case the tools chosen before the failure were correct
(e.g. file-read-005 read the file three times; multi-005 started with the
right read). Calculation tasks (short numeric args) all passed; failures
cluster where long text content must be embedded in JSON.

Conclusion: the bottleneck is **output-format stability**, not task
understanding. Caveat: that run did not save raw model outputs, so this is
inferred from traces; the harness now records every raw reply verbatim to
verify on the next run.

## Response, two tracks

1. **Harness**: tolerant JSON extraction (bare / fenced / prose-wrapped),
   raw-output logging in every trace. Strictness is still measured via
   tool-call validity, but the loop no longer dies on prose wrapping.
   Grammar-constrained decoding (llama.cpp GBNF / JSON schema) is the
   next lever to test.
2. **Fine-tuning data**: weight SFT trajectories toward long-content
   write_file calls, multi-step completion, and strict-JSON `finish`
   turns (no prose answers).

Next baseline rerun will separate how much of the 13.3-point gap was
harness vs. model.
