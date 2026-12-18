"""Generate the frozen 480-task held-out eval set (eval120 + 360 new).

The original 120 tasks from ``evals/phone_eval120.json`` are kept verbatim
(same ids, same fields) and marked ``subset="eval120"`` so eval120 and
eval480 can always be reported side by side; this guards against generator
drift making the larger set silently easier or harder. The 360 new tasks
(ids ``ev480-*``, ``subset="eval480_new"``) scale the eval120 axis mix by
three: temporal 96 / state_conflict 96 / clarify 84 / compose 84, for
totals of 128 / 128 / 112 / 112.

Separation discipline for the new tasks:
- New name/title/location pools defined in this script, disjoint from the
  train, pilot, and eval120 pools. They are monkeypatched into
  ``phone_gen`` (EVAL_NAMES/EVAL_TITLES/EVAL_LOCS/UNKNOWN_NAMES) only for
  the duration of generation; ``phone_gen.py`` itself is not modified, so
  the eval120 task generation path is untouched (verified: regenerating
  eval120 with seed 7 reproduces all 120 tasks exactly; only its
  separation-audit mean vs a train sample moves, because the train
  generator gained a builder after eval120 was frozen).
- Same builders as eval120 (round-robin per axis, eval phrasing), with
  template ids prefixed ``eval480:`` for auditability.
- ``now`` dates shifted +98 days (14 weeks, weekday-preserving) from the
  eval split's 2027-06-01 start, landing in 2027-09 onwards, disjoint
  from eval120's 2027-06..08 range.

Every task (all 480) is oracle-validated with the pilot evaluator, and a
separation audit (name overlap vs eval120 / a seed-42 600-task train
sample / pilot, exact instruction duplicates, instruction 4-gram Jaccard
vs each reference set, axis/template/expect distributions) is recorded in
the output JSON under ``audit``. New-task generation rejects and resamples
(same builder, next rng draws) any task whose instruction exactly repeats
an earlier new task or an eval120 task, so exact-duplicate instructions
within the new 360 and against eval120 are zero by construction; the
rejection count is recorded in the audit. (The frozen eval120 subset
itself contains one pre-existing exact-duplicate instruction pair; it is
kept verbatim and reported, not silently fixed.)

Freezing: the seed is fixed (default 480) and rerunning this script
reproduces the output byte-for-byte. ``metadata.sha256`` is the sha256 of
the canonical JSON serialization (``json.dumps(..., ensure_ascii=False,
indent=1, sort_keys=True)``) of the payload *excluding* the
``metadata.sha256`` field itself (a file cannot contain its own hash);
the sha256 of the file as written is printed to stdout and recorded in
``docs/EVAL480.md``.

Usage:
  python3 scripts/gen_phone_eval480.py
  python3 scripts/gen_phone_eval480.py --seed 480 --out evals/phone_eval480.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from edge_agent import phone_gen  # noqa: E402
from edge_agent.phone_gen import (  # noqa: E402
    BUILDERS, EVAL_LOCS, EVAL_NAMES, EVAL_TITLES, PILOT_NAMES, TRAIN_LOCS,
    TRAIN_NAMES, TRAIN_TITLES, UNKNOWN_NAMES, Ctx, _flex,
    _normalized_ngrams, generate_tasks)
from edge_agent.phone_pilot import PILOT_TASKS, evaluate, oracle_output  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent

NEW_AXIS_COUNTS = {"temporal": 96, "state_conflict": 96,
                   "clarify": 84, "compose": 84}
DATE_SHIFT_DAYS = 98  # 14 weeks: weekday-preserving, 2027-06-01 -> 2027-09-07

# New pools, disjoint from TRAIN_*, EVAL_* (eval120), PILOT_NAMES, and the
# original UNKNOWN_NAMES. Asserted in main() before generation.
NEW_NAMES = [
    "楊子昂", "徐佳寧", "朱承睿", "胡若彤", "孫文昊", "馬思齊",
    "梁子航", "韓若溪", "馮承志", "于佳璇", "董明朗", "蕭若瑜",
    "程子維", "曹佳穎", "袁承佑", "傅若晴", "呂子恆", "賈佳彤",
    "丁承霖", "薛若霖", "閻文謙", "余佳琳", "杜若璇", "戴承璇",
    "夏佳霖", "汪子彤", "姜承彤", "姚文彤", "姬佳昊", "姒子昊",
    "嬴承昊", "宓若昊", "寇文璇", "寧佳維", "尉子瑜", "尚承瑜",
]
NEW_TITLES = ["年度規劃會", "供應鏈檢討", "法務審查會", "品牌策略會",
              "資料治理會議", "客戶成功檢視", "研發進度會", "財務預測會",
              "組織發展討論", "平台可靠性檢討"]
NEW_LOCS = ["會議室C", "四樓協作區", "創新實驗室", "七樓會議室",
            "研發中心會議室"]
# Unknown-attendee names for the clarify builder: in no contact list, and
# disjoint from every other pool (the builder reads phone_gen.UNKNOWN_NAMES).
NEW_UNKNOWN_NAMES = ["皇甫子謙", "令狐佳音", "公孫若涵",
                     "慕容柏宇", "司徒欣蓉", "長孫凱翔"]


def _pilot_state_values(key):
    return {e[key] for t in PILOT_TASKS
            for e in t["state"].get("events", []) if e.get(key)}


def check_pools_disjoint():
    pilot_titles = _pilot_state_values("ttl")
    pilot_locs = _pilot_state_values("loc")
    pilot_text = json.dumps(PILOT_TASKS, ensure_ascii=False)
    checks = {
        "names_vs_train": sorted(set(NEW_NAMES) & set(TRAIN_NAMES)),
        "names_vs_eval120": sorted(set(NEW_NAMES) & set(EVAL_NAMES)),
        "names_vs_pilot": sorted(set(NEW_NAMES) & PILOT_NAMES),
        "names_vs_unknown": sorted(set(NEW_NAMES) & set(UNKNOWN_NAMES)),
        "unknown_vs_train": sorted(set(NEW_UNKNOWN_NAMES) & set(TRAIN_NAMES)),
        "unknown_vs_eval120": sorted(set(NEW_UNKNOWN_NAMES) & set(EVAL_NAMES)),
        "unknown_vs_pilot": sorted(set(NEW_UNKNOWN_NAMES) & PILOT_NAMES),
        "unknown_vs_original_unknown": sorted(
            set(NEW_UNKNOWN_NAMES) & set(UNKNOWN_NAMES)),
        "unknown_vs_new_names": sorted(
            set(NEW_UNKNOWN_NAMES) & set(NEW_NAMES)),
        "titles_vs_train": sorted(set(NEW_TITLES) & set(TRAIN_TITLES)),
        "titles_vs_eval120": sorted(set(NEW_TITLES) & set(EVAL_TITLES)),
        "titles_vs_pilot_state": sorted(set(NEW_TITLES) & pilot_titles),
        "titles_in_pilot_text": sorted(
            t for t in NEW_TITLES if t in pilot_text),
        "locs_vs_train": sorted(set(NEW_LOCS) & set(TRAIN_LOCS)),
        "locs_vs_eval120": sorted(set(NEW_LOCS) & set(EVAL_LOCS)),
        "locs_vs_pilot_state": sorted(set(NEW_LOCS) & pilot_locs),
        "locs_in_pilot_text": sorted(
            loc for loc in NEW_LOCS if loc in pilot_text),
    }
    bad = {k: v for k, v in checks.items() if v}
    if bad:
        raise SystemExit(f"new pools are not disjoint: {bad}")
    if len(set(NEW_NAMES)) != len(NEW_NAMES):
        raise SystemExit("NEW_NAMES contains duplicates")
    return checks


def generate_new_tasks(seed, forbidden_instructions=()):
    """360 new tasks via the eval120 builders with monkeypatched pools.

    Mirrors phone_gen.generate_tasks(axis_counts=...) round-robin builder
    selection, but with split="eval480" (eval phrasing, ``eval480:``
    template prefix) and the +98-day date shift applied to ctx.now before
    each builder runs. A candidate whose instruction exactly repeats an
    earlier new task or a forbidden (eval120) instruction is rejected and
    resampled from the same builder with the next rng draws, preserving
    axis and template counts. Returns (tasks, rejected_count).
    """
    saved = (phone_gen.EVAL_NAMES, phone_gen.EVAL_TITLES,
             phone_gen.EVAL_LOCS, phone_gen.UNKNOWN_NAMES)
    phone_gen.EVAL_NAMES = NEW_NAMES
    phone_gen.EVAL_TITLES = NEW_TITLES
    phone_gen.EVAL_LOCS = NEW_LOCS
    phone_gen.UNKNOWN_NAMES = NEW_UNKNOWN_NAMES
    try:
        rng = random.Random(seed)
        plan = [axis for axis, count in NEW_AXIS_COUNTS.items()
                for _ in range(count)]
        rng.shuffle(plan)
        per_axis_seen = Counter()
        tasks = []
        seen_instructions = set(forbidden_instructions)
        rejected = 0
        for i, axis in enumerate(plan):
            builder = BUILDERS[axis][per_axis_seen[axis] % len(BUILDERS[axis])]
            per_axis_seen[axis] += 1
            for _attempt in range(200):
                ctx = Ctx(rng, "eval480")
                ctx.now = ctx.now + timedelta(days=DATE_SHIFT_DAYS)
                task = builder(ctx)
                if task["instruction"] not in seen_instructions:
                    break
                rejected += 1
            else:
                raise SystemExit(
                    f"could not sample a unique instruction for axis {axis} "
                    f"builder {builder.__name__} in 200 attempts")
            seen_instructions.add(task["instruction"])
            task["id"] = f"ev480-{i + 1:04d}"
            task["subset"] = "eval480_new"
            tasks.append(_flex(task))
        return tasks, rejected
    finally:
        (phone_gen.EVAL_NAMES, phone_gen.EVAL_TITLES,
         phone_gen.EVAL_LOCS, phone_gen.UNKNOWN_NAMES) = saved


def _contact_names(tasks):
    return {c["name"] for t in tasks for c in t["state"]["contacts"]}


def _expect_kind(task):
    return "ask" if "ask_need" in task["expect"] else "act"


def _max_jaccard_stats(src_tasks, ref_tasks, all_names):
    """Per src task, max 4-gram Jaccard vs ref; then mean/max of those.

    Same definition as phone_gen.overlap_report.
    """
    ref_grams = [_normalized_ngrams(t["instruction"], all_names)
                 for t in ref_tasks]
    bests = []
    for t in src_tasks:
        grams = _normalized_ngrams(t["instruction"], all_names)
        best = 0.0
        for other in ref_grams:
            union = grams | other
            if union:
                best = max(best, len(grams & other) / len(union))
        bests.append(best)
    return {"mean": round(sum(bests) / len(bests), 4),
            "max": round(max(bests), 4)}


def build_audit(eval120_tasks, new_tasks, train_sample, pool_checks,
                rejected_duplicate_attempts=0):
    all_tasks = eval120_tasks + new_tasks
    new_names = _contact_names(new_tasks)
    ref_names = {
        "eval120": _contact_names(eval120_tasks),
        "train_sample": _contact_names(train_sample),
        "pilot": _contact_names(PILOT_TASKS),
    }
    # Names normalized away before 4-gram comparison: every contact name in
    # play plus both unknown-attendee pools (they appear in instructions).
    all_names = (new_names | ref_names["eval120"] | ref_names["train_sample"]
                 | ref_names["pilot"] | set(UNKNOWN_NAMES)
                 | set(NEW_UNKNOWN_NAMES))

    new_instr = [t["instruction"] for t in new_tasks]
    eval120_instr = [t["instruction"] for t in eval120_tasks]
    dup_within_new = sorted(
        instr for instr, n in Counter(new_instr).items() if n > 1)
    dup_vs_eval120 = sorted(set(new_instr) & set(eval120_instr))
    dup_within_all = sorted(
        instr for instr, n in Counter(
            [t["instruction"] for t in all_tasks]).items() if n > 1)

    oracle_failures = [t["id"] for t in all_tasks
                       if not evaluate(t, oracle_output(t))["passed"]]

    def dist(tasks, key):
        return dict(sorted(Counter(key(t) for t in tasks).items()))

    return {
        "oracle": {
            "passed": len(all_tasks) - len(oracle_failures),
            "total": len(all_tasks),
            "failed_ids": oracle_failures,
            "passed_eval120_subset": sum(
                1 for t in eval120_tasks
                if evaluate(t, oracle_output(t))["passed"]),
            "passed_new": sum(
                1 for t in new_tasks
                if evaluate(t, oracle_output(t))["passed"]),
        },
        "pool_overlap": pool_checks,
        "pool_sizes": {"names": len(NEW_NAMES), "titles": len(NEW_TITLES),
                       "locs": len(NEW_LOCS),
                       "unknown_names": len(NEW_UNKNOWN_NAMES)},
        "name_overlap_new_contacts": {
            "vs_eval120": sorted(new_names & ref_names["eval120"]),
            "vs_train_sample": sorted(new_names & ref_names["train_sample"]),
            "vs_pilot": sorted(new_names & ref_names["pilot"]),
            "new_contact_names_seen": len(new_names),
        },
        "new_instruction_mentions_of_reference_names": sorted(
            name for name in (ref_names["eval120"] | ref_names["train_sample"]
                              | ref_names["pilot"] | set(UNKNOWN_NAMES))
            if any(name in instr for instr in new_instr)),
        "instruction_exact_duplicates": {
            "within_new": dup_within_new,
            "new_vs_eval120": dup_vs_eval120,
            "within_all_480": dup_within_all,
            "note": ("within_all_480 entries, if any, are pre-existing "
                     "duplicates inside the frozen eval120 subset, kept "
                     "verbatim; new tasks are deduplicated against both "
                     "themselves and eval120 by resampling"),
            "rejected_duplicate_attempts_during_generation":
                rejected_duplicate_attempts,
        },
        "instruction_4gram_max_jaccard_new_vs": {
            "train_sample": _max_jaccard_stats(
                new_tasks, train_sample, all_names),
            "pilot": _max_jaccard_stats(new_tasks, PILOT_TASKS, all_names),
            "eval120": _max_jaccard_stats(
                new_tasks, eval120_tasks, all_names),
        },
        "axis_distribution": {
            "all_480": dist(all_tasks, lambda t: t["axis"]),
            "eval120_subset": dist(eval120_tasks, lambda t: t["axis"]),
            "new_360": dist(new_tasks, lambda t: t["axis"]),
        },
        "template_distribution": {
            "all_480": dist(all_tasks, lambda t: t["template"]),
            "new_360": dist(new_tasks, lambda t: t["template"]),
        },
        "expect_distribution": {
            "all_480": dist(all_tasks, _expect_kind),
            "eval120_subset": dist(eval120_tasks, _expect_kind),
            "new_360": dist(new_tasks, _expect_kind),
            "ask_need_all_480": dict(sorted(Counter(
                need for t in all_tasks
                for need in t["expect"].get("ask_need", [])).items())),
        },
        "now_date_range": {
            "eval120_subset": [min(t["now"] for t in eval120_tasks),
                               max(t["now"] for t in eval120_tasks)],
            "new_360": [min(t["now"] for t in new_tasks),
                        max(t["now"] for t in new_tasks)],
        },
        "eval120_subset_verbatim": True,  # asserted in main() before writing
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=480,
                    help="seed for the 360 new tasks (frozen default: 480)")
    ap.add_argument("--eval120", default=None,
                    help="path to frozen eval120 JSON "
                         "(default: <repo>/evals/phone_eval120.json)")
    ap.add_argument("--train-sample-n", type=int, default=600,
                    help="training tasks generated in-memory for overlap audit")
    ap.add_argument("--train-seed", type=int, default=42)
    ap.add_argument("--out", default=None,
                    help="output path (default: <repo>/evals/phone_eval480.json)")
    args = ap.parse_args()

    eval120_path = (Path(args.eval120) if args.eval120
                    else REPO_ROOT / "evals" / "phone_eval120.json")
    out = Path(args.out) if args.out else REPO_ROOT / "evals" / "phone_eval480.json"

    source = json.loads(eval120_path.read_text(encoding="utf-8"))
    source_tasks = source["tasks"]
    if len(source_tasks) != 120:
        raise SystemExit(f"eval120 source has {len(source_tasks)} tasks, expected 120")

    pool_checks = check_pools_disjoint()
    new_tasks, rejected = generate_new_tasks(
        args.seed,
        forbidden_instructions=[t["instruction"] for t in source_tasks])
    if len(new_tasks) != 360:
        raise SystemExit(f"generated {len(new_tasks)} new tasks, expected 360")

    eval120_tasks = []
    for task in source_tasks:
        copied = copy.deepcopy(task)
        copied["subset"] = "eval120"
        eval120_tasks.append(copied)
    # Verbatim check: stripping the subset marker must reproduce the source.
    for copied, original in zip(eval120_tasks, source_tasks):
        stripped = {k: v for k, v in copied.items() if k != "subset"}
        if stripped != original:
            raise SystemExit(f"eval120 task {original['id']} not verbatim")

    train_sample = generate_tasks(args.train_sample_n, args.train_seed,
                                  split="train")
    audit = build_audit(eval120_tasks, new_tasks, train_sample, pool_checks,
                        rejected_duplicate_attempts=rejected)
    if audit["oracle"]["failed_ids"]:
        raise SystemExit(f"oracle validation failed for "
                         f"{audit['oracle']['failed_ids']}")
    dups = audit["instruction_exact_duplicates"]
    if dups["within_new"] or dups["new_vs_eval120"]:
        raise SystemExit(f"exact instruction duplicates found: {dups}")

    all_tasks = eval120_tasks + new_tasks
    payload = {
        "version": "phone_eval480_v1",
        "seed": args.seed,
        "axis_counts": audit["axis_distribution"]["all_480"],
        "new_axis_counts": audit["axis_distribution"]["new_360"],
        "subset_counts": {"eval120": len(eval120_tasks),
                          "eval480_new": len(new_tasks)},
        "oracle_validated": True,
        "audit": audit,
        "metadata": {
            "seed": args.seed,
            "source_eval120": "evals/phone_eval120.json",
            "source_eval120_seed": source.get("seed"),
            "source_eval120_version": source.get("version"),
            "train_sample_for_audit": {"n": args.train_sample_n,
                                       "seed": args.train_seed},
            "date_shift_days": DATE_SHIFT_DAYS,
            "new_pools": {"names": NEW_NAMES, "titles": NEW_TITLES,
                          "locs": NEW_LOCS,
                          "unknown_names": NEW_UNKNOWN_NAMES},
            "sha256_scope": (
                "sha256 of canonical JSON (ensure_ascii=False, indent=1, "
                "sort_keys=True) of this payload excluding metadata.sha256; "
                "file sha256 is printed by the generator and recorded in "
                "docs/EVAL480.md"),
        },
        "tasks": all_tasks,
    }
    canonical = json.dumps(payload, ensure_ascii=False, indent=1,
                           sort_keys=True)
    payload["metadata"]["sha256"] = hashlib.sha256(
        canonical.encode("utf-8")).hexdigest()
    text = json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(json.dumps({
        "out": str(out), "seed": args.seed,
        "axis_counts": payload["axis_counts"],
        "new_axis_counts": payload["new_axis_counts"],
        "oracle": audit["oracle"],
        "instruction_4gram_max_jaccard_new_vs":
            audit["instruction_4gram_max_jaccard_new_vs"],
        "metadata_sha256": payload["metadata"]["sha256"],
        "file_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
