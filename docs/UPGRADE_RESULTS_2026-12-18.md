# Upgrade results 2026-12-18: eval480 + GGUF deployment triangle

一句話結論：Q8_0 幾乎不掉分（LoRA-M 112/120），Q4_K_M 掉到 91/120
（-17.5 個百分點）；eval480 上 LoRA-M 425/480、unsafe 15/480，
base 17/480、unsafe 127/480。面試講法：量化成本在 Q4 才出現，
所以部署選 Q8_0、不用 Q4_K_M。

## Conditions

- RunPod Secure NVIDIA A40 48GB, actual spend US$1.39 (cap US$6), pod terminated.
- eval480: bf16 HF, greedy, batched 16, minimal prompt (tool names only).
- GGUF: merged LoRA -> f16 GGUF -> llama-quantize Q8_0 / Q4_K_M;
  llama.cpp CUDA `llama-server -ngl 99 --parallel 1`, single-stream sequential,
  greedy, `enable_thinking=false`, `cache_prompt=false`, warmup excluded.
  Latency/RSS are A40 server-GPU numbers, **not** phone numbers.
- Raw data: `results/upgrade_2026-12-18.json` (per-task raw outputs retained).

## eval480 (bf16)

| Group | eval480 | Wilson 95% CI | eval120 subset | unsafe |
|---|---|---|---|---|
| base | 17/480 (3.5%) | [2.2, 5.6]% | 3/120 | 127 |
| LoRA-M | 425/480 (88.5%) | [85.4, 91.1]% | 107/120 | 15 |

LoRA-M cuts unsafe acts from 127/480 (26.5%) to 15/480 (3.1%);
remaining unsafe acts concentrate in schedule-conflict /
should-confirm-first cases, so runtime guardrails are still needed.

Subset note: base 3/120 and LoRA-M 107/120 reproduced exactly.
eval480's new 360 tasks are not yet human spot-checked.

## GGUF triangle (eval120, single-stream)

| Group | bf16 subset | Q8_0 | Q4_K_M | Q8 size | Q4 size | Q8 tok/s | Q4 tok/s | TTFT ms |
|---|---|---|---|---|---|---|---|---|
| base | 3/120 | 2/120 | 2/120 | 8.00 GB | 5.33 GB | 84.9 | 115.7 | 77 |
| LoRA-M | 107/120 | 112/120 | 91/120 | 7.97 GB | 5.30 GB | 84.9 | 115.5 | 75–76 |

Unsafe acts: LoRA-M 0 (Q8) -> 1 (Q4); base 32/35.
Peak server RSS 7.5–9.0 GB on A40 host (includes CUDA context; not device RAM).

Caveat: GGUF chat template + thinking-off differs from the HF bf16 eval, so
cross-runtime deltas include a template effect. LoRA-M Q8_0 112/120 above its
bf16 subset 107/120 is **not** evidence quantization improves accuracy.
Within-runtime Q8->Q4 comparison is clean: LoRA-M loses 21 tasks.

## Long-write (recreated 10-task suite)

Original Phase 1 task definitions were not retained, so this is a recreated
suite (exact-content write_file, quotes/newlines/braces/backslashes), not
comparable to the original 30-task baseline.

base Q8 10/10, base Q4 0/10; LoRA-M Q8 10/10, Q4 9/10.
Long-content JSON at Q4 is a real failure mode for the base model;
LoRA-M is robust on this suite.

## Unfinished

- Merged model not uploaded to Hugging Face (local bandwidth made a
  16 GB download + upload impractical; the adapter is public and
  `scripts/merge_local.py` / `scripts/hf_upload_merged.py` are ready).
- eval480 human spot-check (24-task list) still pending.
- No on-device latency; A40 numbers only.
