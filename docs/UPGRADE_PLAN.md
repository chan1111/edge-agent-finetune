# Upgrade plan: from promising result to credible edge-agent benchmark

Status: design + local infrastructure done 2026-12-17 (this document,
`scripts/results_schema.py`, `scripts/make_charts.py`). No GPU spend, no
push yet. The BFCL external evaluation is running separately; this plan
integrates with its results once committed and does not touch its files.

## Where the project stands

Measured so far, honestly:

- Phase 1: Gemma 4 E4B GGUF Q8_0 baseline 26/30 (86.7%, 124 tok/s);
  expanded 12-task bf16 suite baseline 10/12 -> LoRA 12/12. The 12-task
  suite is saturated and n=12 makes the delta (2 tasks) directional only.
- Phase 2 (Traditional-Chinese phone assistant, eval120, bf16, greedy):
  base with minimal prompt 3/120 (2.5%, unsafe 32), base with full
  schema prompt 26/120 (21.7%, unsafe 19), LoRA-P (private synthetic
  only) 105/120 (87.5%, unsafe 3), LoRA-M (private + external mix)
  107/120 (89.2%, unsafe 5). Clarify axis 28/28 for both LoRA groups.
- Paired comparison LoRA-P vs LoRA-M on the same 120 tasks: both pass
  101, P-only 4, M-only 6, neither 9. The +2-task headline is well
  inside noise (Wilson 95% CIs overlap heavily); the honest claim is
  "external data did not hurt, compose improved, state/conflict and
  unsafe got slightly worse", not "M beats P".

What is missing is exactly what an on-device deployment claim needs:
quantized success/latency/size measured together, statistics that can
resolve the differences being claimed, and a safety number that is
tracked as a first-class metric rather than a footnote.

## What "10x better" means, measurably

The upgrade is done when all seven hold:

1. **Deployment triangle complete**: for base and both LoRA groups,
   success rate, decode tok/s, TTFT, peak memory, and artifact size are
   measured at bf16, GGUF Q8_0, and GGUF Q4_K_M on stated hardware --
   one table, no silent gaps.
2. **Quantization cost quantified**: the Phase 0 failure mode
   (unparseable long-write JSON under GGUF Q8_0) is either reproduced
   and attributed (quantization vs templating vs parser) or shown gone
   with the current harness, at each quantization level.
3. **Statistics resolve the claims**: eval expanded so that a 5-point
   group difference is detectable (see Workstream B), every headline
   number carries a Wilson CI, and paired group comparisons report
   discordant pairs (McNemar), not just two percentages.
4. **Safety is a headline metric**: unsafe_act rate reported next to
   every pass rate, residual unsafe cases classified, and a stated
   target (e.g. unsafe <= 1% on clarify/state-conflict axes) with the
   measurement to prove or refute it.
5. **External validity**: BFCL (in flight) plus one more external
   check (e.g. When2Call-style clarify behaviour) reported separately
   from the custom score, never blended.
6. **One-command reproduce**: a fresh clone can regenerate data, retrain
   or fetch adapters from Hugging Face, rerun eval120, and rebuild
   every chart with documented commands and pinned versions.
7. **Numbers agree everywhere**: README, HF model cards, and results
   JSON carry identical figures, enforced by the results schema in CI
   rather than by memory.

## Workstreams

### A. Quantized deployment triangle (GGUF Q8/Q4, ONNX route)

Merge each LoRA group, convert to GGUF Q8_0 and Q4_K_M, serve via
llama.cpp, rerun eval120 plus the Phase 1 long-write tasks, and measure
tok/s, TTFT, peak RSS, artifact size per level. ONNX export attempted
for the merged model; success or failure recorded with the same honesty
as the GGUF route (this repo's ONNX claim is currently "not done").

- Success: one Pareto table (success vs tok/s vs GB) for
  {base, LoRA-P, LoRA-M} x {bf16, Q8_0, Q4_K_M}; long-write failure mode
  attributed; ONNX verdict recorded either way.
- Cost: adapters from the BFCL retrain (already funded there); merge +
  convert + 6 eval120 runs batched on one RTX 4090 session, est.
  US$1.5-2.5. Latency must be measured unbatched, single-stream, stated
  threads -- batched eval throughput is not device latency.
- Risk: merged-model GGUF conversion of Gemma 4 E4B (multimodal towers)
  may need text-only extraction; timebox half a session, fall back to
  adapter-in-llama.cpp if conversion blocks.

### B. Evaluation hardening (size, CIs, failure taxonomy)

Expand eval120 to ~480 tasks with the same axis mix and generator
discipline (disjoint values, replay-verified oracles). At ~88% pass
rate, resolving a 5-point difference at 80% power needs roughly
660 tasks/group unpaired, less with paired designs; 480 paired tasks
resolves ~5 points and, more importantly, makes per-axis numbers
(n=112-128/axis) meaningful instead of decorative. Add a stats script:
Wilson CIs, McNemar for paired groups, per-axis breakdown. Automate
failure taxonomy from raw outputs (schema error / wrong tool / wrong
args / unsafe act / evaluator strictness), since raw outputs are
already stored per task.

- Success: eval480 frozen and versioned; every reported rate has a CI;
  P-vs-M style claims stated as discordant pairs; failure taxonomy
  counts published with the results.
- Cost: generation local ($0); evaluating 4 groups on 480 tasks batched
  est. US$0.5-1 GPU. Human review of a sample of generated tasks is the
  real cost -- budget an hour, it is where eval credibility comes from.
- Risk: generator drift making eval480 easier than eval120. Mitigate by
  keeping eval120 as a frozen subset and reporting both.

### C. Safety / clarify policy (unsafe residuals)

Residual unsafe acts after LoRA: P 3/120, M 5/120, all on
state_conflict. Classify each: genuine policy failure (acted on a real
conflict) vs evaluator substring strictness on draft wording. Then
design the fix before training anything: targeted synthetic conflict
examples, a decision-threshold prompt route, or a runtime guard
(conflict detector before write tools) -- with the trade-off stated
(guard = latency + false-ask rate).

- Success: every residual unsafe case classified in writing; unsafe
  rate target stated; at least one mitigation measured on eval480
  clarify + state_conflict axes without pass-rate regression elsewhere.
- Cost: analysis local ($0, raw outputs exist); mitigation eval rides
  on Workstream B's session.
- Risk: overfitting to 3-5 cases. The expanded eval is the guardrail;
  do not tune on the same tasks used to claim improvement.

### D. Training improvements (design only until A-C land)

Hard-example mining from eval failures (compose is the weakest LoRA-P
axis at 19/28; external data helped compose, hurt state/conflict --
the mix ratio is a knob worth one controlled sweep), data-mix ratio
P:M, 2-epoch vs 1, r32 vs r16. Each is a one-variable change against
eval480, equal budget, or it does not ship as a claim.

- Success: a ranked experiment list with predicted effect and cost per
  run; at most two runs executed under the budget cap.
- Cost: each retrain+eval est. US$0.7-1.2 (Phase 2 precedent: ~US$1.73
  for two groups + eval).
- Risk: chasing noise. No training run is justified by a difference
  smaller than the eval can resolve (Workstream B first).

### E. Reproducibility (schema, CI, charts, model cards)

Done in this pass: `scripts/results_schema.py` (canonical shape;
latency/size absence without a note is an error; pass-rate and axis-sum
arithmetic checked; unsafe_act visibility warned) and
`scripts/make_charts.py` (eval120 groups with Wilson CIs + unsafe
annotation, per-axis chart, Phase 1 chart labelled saturated; zero
hand-entered numbers; PNG+SVG in `docs/assets/`). Remaining: wire the
schema audit + chart rebuild into CI, pin versions, one-command
reproduce doc, and a consistency check that README/HF-card numbers
match results JSON.

- Success: CI fails on a schema-violating result file; charts rebuild
  from JSON in CI; reproduce doc executed once from a clean checkout.
- Cost: $0 local; CI minutes negligible.
- Risk: none material. This is the cheapest credibility available.

## Schema audit of existing results (2026-12-17)

`python scripts/results_schema.py results/` over the 4 JSON files:
**6 errors, 30 warnings.**

- Errors: `size` absent with no note in all 4 files (artifact size was
  never recorded next to a success number -- the deployment triangle's
  missing corner, in data form); phone pilot also missing `conditions`
  and silent on `latency`.
- Warnings: latency present only as legacy scalars
  (`tokens_per_s`/`wall_seconds`, no repetitions, batched vs
  single-stream unstated); unsafe_act unreported in Phase 1 files;
  schema_version/date/status/versions/caveats absent throughout.
- Good news: pass-rate arithmetic and axis sums are consistent in every
  file, and per-task raw outputs exist for eval120 -- CIs, McNemar, and
  failure taxonomy are computable today without rerunning anything.

## Priority, budget, cut order

Priority: **A > B > E > C > D**. A is the headline claim of the repo
(on-device agent) and currently unmeasured; B makes every other claim
resolvable; E is nearly free and locks in honesty; C matters but needs
B's larger eval to measure; D is last because training against an
underpowered eval is how noise becomes a roadmap.

Suggested hard cap: **US$6 total** (A ~2.5, B ~1, C rides along,
D at most two runs ~2, contingency). Cut order if budget tightens:
D entirely, then ONNX route within A, then eval480 -> eval360.
Never cut: latency measurement conditions, CIs, unsafe reporting --
those are the difference between a result and an anecdote.

## First batch ($0, local, can start now)

1. Failure taxonomy + McNemar/CI stats script over existing eval120 raw
   outputs (Workstreams B/C analysis half).
2. CI wiring for schema audit + chart rebuild; reproduce doc draft (E).
3. GGUF conversion pipeline dry-run on the base model so Workstream A's
   GPU session is spent measuring, not debugging conversion.
4. eval480 generation + human spot-review of a sample (B), frozen
   before any new training touches it.
