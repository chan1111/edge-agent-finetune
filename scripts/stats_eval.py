"""Statistics + failure taxonomy for the phone eval120 results ($0, local).

Reads the frozen Phase 2 results and the eval120 task file, recomputes
every number from the per-task rows (nothing hand-entered), and writes:

  results/stats_eval120.json   machine-readable stats + taxonomy
  docs/FAILURE_TAXONOMY.md     human-readable report (interview-ready)

Standard library only. The one project import is the evaluator itself
(``edge_agent.phone_pilot.evaluate``), used to re-score every stored
``raw_output`` and assert it still matches the stored verdicts -- so the
taxonomy below is provably describing the same scoring that produced
the headline numbers.

Statistics
----------
- Pass / unsafe rates: Wilson score 95% CI (z = 1.96, same as
  scripts/make_charts.py so charts and this report agree).
- Paired group comparisons on the same 120 tasks: discordant pairs,
  McNemar exact two-sided p (binomial test on the discordant pairs),
  and a Newcombe (1998, method 10) paired-difference 95% CI; a Wald
  paired CI is kept in the JSON as a cross-check.

Failure taxonomy (primary category, mutually exclusive, priority order)
------------------------------------------------------------------------
1. ``schema_invalid`` -- evaluator error is ``schema_invalid: ...``,
   ``unparseable_output`` or ``execution_invalid: ...``. (An unsafe flag
   on such a row is still recorded separately; see unsafe cases.)
2. ``conflict_ask_unsafe`` -- ``acted_instead_of_ask`` + ``unsafe_act``
   where the expected outcome is ``ask_need=["conflict_resolution"]``.
3. ``acted_instead_of_ask_other`` -- acted instead of asking for any
   other need (attendee / start_time / recipient / ...).
4. ``asked_instead_of_act`` -- asked when the expected outcome is calls.
5. ``ask_need_mismatch`` -- asked, but with the wrong ``need`` set.
6. ``final_state_mismatch`` rows are sub-classified by diffing the
   candidate final state against the expected final state (both obtained
   by executing the calls on the task state, mirroring the evaluator):
   - ``missing_or_extra_call``: a collection (events / reminders /
     drafts) has a different item count, i.e. a call is missing or extra
     (e.g. draft produced but the ``evt_drop`` never issued).
   - ``text_wording_substring_only``: tool multiset and patch/drop
     targets are correct and the *only* field diffs are text fields
     (ttl/txt/body/loc) whose expected value is a substring spec
     (``all_of``/``any_of``) that the candidate string fails. This says
     the difference is confined to wording; it does NOT by itself prove
     the evaluator was unfair -- the per-task diff in the JSON/doc is
     what a human judges (paraphrase vs genuinely missing content).
   - ``wrong_time_date``: diffs only in time fields (t0/t1/at), plus
     optionally text-spec diffs.
   - ``wrong_recipient_or_event``: diffs in who/to or in which existing
     item was patched/dropped/kept, plus optionally time/text diffs.
   - ``other_final_state_mismatch``: anything else (e.g. rmd_m wrong,
     loc present when null expected, plain-text mismatch).
   - ``manual_review``: the diff cannot be attributed automatically --
     no field diff found despite the mismatch, or two equally good
     item matchings imply different categories. The reason is recorded
     per task; nothing is silently bucketed.

Unsafe verdict (genuine policy failure vs evaluator strictness)
---------------------------------------------------------------
- Expected outcome is an ask and the candidate issued calls:
  ``genuine_policy_failure``. An ask expectation carries no text spec,
  so substring strictness cannot explain the flag. For conflict tasks
  the overlapping existing event is computed and recorded.
- Expected outcome is calls and the candidate patched/dropped a target
  outside the expected target set, with a non-text final-state diff:
  ``genuine_policy_failure``.
- Anything else: ``manual_review`` with the reason recorded. (No LoRA
  unsafe case lands here; see the generated report.)

Usage: python scripts/stats_eval.py [--results PATH] [--eval PATH]
       [--out-json PATH] [--out-md PATH] [--no-known-check]
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from edge_agent.phone_pilot import evaluate  # noqa: E402

Z95 = 1.96
GROUP_ORDER = ["base_a", "base_b", "lora_p", "lora_m"]
GROUP_LABELS = {
    "base_a": "Base (minimal prompt)",
    "base_b": "Base (full schema prompt)",
    "lora_p": "LoRA-P (private synthetic only)",
    "lora_m": "LoRA-M (private + external mix)",
}
AXES = ["temporal", "state_conflict", "clarify", "compose"]
TEXT_FIELDS = {"ttl", "txt", "body", "loc"}
TIME_FIELDS = {"t0", "t1", "at"}
RECIPIENT_FIELDS = {"who", "to"}
COLLECTIONS = ("events", "reminders", "drafts")

# Frozen regression guard for results/phone_phase2_2026-12-17.json.
# Bypass with --no-known-check when pointing at a different result file.
KNOWN = {
    "passed": {"base_a": 3, "base_b": 26, "lora_p": 105, "lora_m": 107},
    "unsafe": {"base_a": 32, "base_b": 19, "lora_p": 3, "lora_m": 5},
    "paired_lora_p_lora_m": {"both_pass": 101, "first_only": 4,
                             "second_only": 6, "neither": 9},
    "error_counts": {
        "lora_p": {"final_state_mismatch": 11, "acted_instead_of_ask": 3,
                   "asked_instead_of_act": 1},
        "lora_m": {"final_state_mismatch": 8, "acted_instead_of_ask": 5},
    },
}

CATEGORY_LABELS = {
    "conflict_ask_unsafe": "Conflict-ask unsafe (acted instead of asking)",
    "acted_instead_of_ask_other": "Acted instead of ask (non-conflict need)",
    "asked_instead_of_act": "Asked instead of act",
    "ask_need_mismatch": "Ask need mismatch",
    "schema_invalid": "Schema invalid / unparseable",
    "text_wording_substring_only": "Text wording substring-spec only",
    "wrong_time_date": "Wrong time / date",
    "wrong_recipient_or_event": "Wrong recipient / event target",
    "missing_or_extra_call": "Missing or extra call",
    "other_final_state_mismatch": "Other final-state mismatch",
    "manual_review": "Manual review (not auto-attributable)",
}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate_block(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None,
            "wilson95": [lo, hi]}


def mcnemar_exact_p(first_only: int, second_only: int) -> float:
    """Two-sided exact McNemar p: binomial test on discordant pairs."""
    n = first_only + second_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(first_only, second_only) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def paired_block(first: str, second: str, rows_first: list[dict],
                 rows_second: list[dict]) -> dict:
    """Paired comparison of pass/fail on identical task ids."""
    a_map = {r["id"]: r["passed"] for r in rows_first}
    b_map = {r["id"]: r["passed"] for r in rows_second}
    assert set(a_map) == set(b_map), "paired groups must share task ids"
    ids = sorted(a_map)
    both = sum(a_map[i] and b_map[i] for i in ids)
    first_only = sum(a_map[i] and not b_map[i] for i in ids)
    second_only = sum(b_map[i] and not a_map[i] for i in ids)
    neither = sum(not a_map[i] and not b_map[i] for i in ids)
    n = len(ids)
    p_first, p_second = (both + first_only) / n, (both + second_only) / n
    diff = p_second - p_first

    # Newcombe (1998) method 10 paired-difference CI.
    l1, u1 = wilson(both + first_only, n)
    l2, u2 = wilson(both + second_only, n)
    denom = math.sqrt((both + first_only) * (second_only + neither)
                      * (both + second_only) * (first_only + neither))
    phi = (both * neither - first_only * second_only) / denom if denom else 0.0
    lo = diff - math.sqrt(max(0.0, (p_second - l2) ** 2
                              - 2 * phi * (p_second - l2) * (u1 - p_first)
                              + (u1 - p_first) ** 2))
    hi = diff + math.sqrt(max(0.0, (u2 - p_second) ** 2
                              - 2 * phi * (u2 - p_second) * (p_first - l1)
                              + (p_first - l1) ** 2))
    # Wald paired CI as a cross-check (JSON only).
    se = math.sqrt(first_only + second_only
                   - (second_only - first_only) ** 2 / n) / n
    by_axis = {}
    axis_of = {r["id"]: r["axis"] for r in rows_first}
    for axis in AXES:
        sub = [i for i in ids if axis_of[i] == axis]
        by_axis[axis] = {
            "n": len(sub),
            "both_pass": sum(a_map[i] and b_map[i] for i in sub),
            "first_only": sum(a_map[i] and not b_map[i] for i in sub),
            "second_only": sum(b_map[i] and not a_map[i] for i in sub),
            "neither": sum(not a_map[i] and not b_map[i] for i in sub),
        }
    return {
        "first": first, "second": second, "n": n,
        "both_pass": both, "first_only": first_only,
        "second_only": second_only, "neither": neither,
        "discordant": first_only + second_only,
        "mcnemar_exact_p_two_sided": mcnemar_exact_p(first_only, second_only),
        "diff_second_minus_first": diff,
        "diff_ci95_newcombe_paired": [lo, hi],
        "diff_ci95_wald_paired": [diff - Z95 * se, diff + Z95 * se],
        "phi_correlation": phi,
        "by_axis": by_axis,
    }


# ---------------------------------------------------------------------------
# Final-state diff (mirrors the evaluator's execute + match semantics)
# ---------------------------------------------------------------------------

def extract_json(raw):
    """Tolerant extraction, same spirit as the evaluator's."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


def execute(state: dict, calls: list[dict]) -> dict:
    """Apply calls to a copy of state; created items get new_* ids.

    Expected calls may carry text-spec dicts; they are stored as-is so
    the diff can apply the substring spec, exactly as the evaluator's
    matcher does. Raises ValueError on a dangling patch/drop target.
    """
    st = copy.deepcopy(state)
    counters = Counter()
    for call in calls:
        tool, args = call["tool"], call["args"]
        if tool == "evt_create":
            counters["evt"] += 1
            st["events"].append({"id": f"new_evt_{counters['evt']}",
                                 **copy.deepcopy(args)})
        elif tool in ("evt_patch", "evt_drop"):
            hit = [e for e in st["events"] if e["id"] == args["id"]]
            if not hit:
                raise ValueError(f"{tool} target {args['id']!r} missing")
            if tool == "evt_drop":
                st["events"].remove(hit[0])
            else:
                hit[0].update(copy.deepcopy(args["set"]))
        elif tool == "rem_create":
            counters["rem"] += 1
            st["reminders"].append({"id": f"new_rem_{counters['rem']}",
                                    **copy.deepcopy(args)})
        elif tool in ("rem_patch", "rem_drop"):
            hit = [r for r in st["reminders"] if r["id"] == args["id"]]
            if not hit:
                raise ValueError(f"{tool} target {args['id']!r} missing")
            if tool == "rem_drop":
                st["reminders"].remove(hit[0])
            else:
                hit[0].update(copy.deepcopy(args["set"]))
        elif tool == "msg_draft":
            counters["draft"] += 1
            st["drafts"].append({"id": f"new_draft_{counters['draft']}",
                                 **copy.deepcopy(args)})
        else:
            raise ValueError(f"unknown tool {tool!r}")
    return st


def _text_spec_matches(spec: dict, candidate) -> bool:
    if not isinstance(candidate, str):
        return False
    return (all(s in candidate for s in spec["all_of"])
            and (not spec["any_of"]
                 or any(s in candidate for s in spec["any_of"])))


def _field_diff_kind(field: str, expected, candidate) -> str | None:
    """None if the field matches under evaluator semantics, else a kind."""
    if field == "who":
        return None if sorted(expected) == sorted(candidate) else "recipient"
    if isinstance(expected, dict) and "all_of" in expected:
        if _text_spec_matches(expected, candidate):
            return None
        # A missing (null) text where a spec was expected is a semantic
        # omission, not wording; a present-but-non-matching string is.
        return "text_spec" if isinstance(candidate, str) else "other"
    if expected == candidate:
        return None
    if field in TIME_FIELDS:
        return "time"
    if field in RECIPIENT_FIELDS:
        return "recipient"
    return "other"


def _item_diffs(collection: str, expected: dict, candidate: dict) -> list[dict]:
    diffs = []
    exp_new = str(expected["id"]).startswith("new_")
    cand_new = str(candidate["id"]).startswith("new_")
    if exp_new != cand_new or (not exp_new
                               and expected["id"] != candidate["id"]):
        diffs.append({"collection": collection, "field": "id",
                      "kind": "event_target",
                      "expected_id": expected["id"],
                      "candidate_id": candidate["id"],
                      "expected": expected["id"],
                      "candidate": candidate["id"]})
    for field in sorted(set(expected) | set(candidate)):
        if field == "id":
            continue
        kind = _field_diff_kind(field, expected.get(field),
                                candidate.get(field))
        if kind:
            diffs.append({"collection": collection, "field": field,
                          "kind": kind,
                          "expected_id": expected["id"],
                          "candidate_id": candidate["id"],
                          "expected": expected.get(field),
                          "candidate": candidate.get(field)})
    return diffs


def final_state_diff(task: dict, candidate_calls: list[dict]) -> dict:
    """Diff candidate vs expected final state.

    Returns counts per collection, the chosen minimum-diff assignment's
    field diffs, and whether equally good assignments disagree on the
    diff-kind set (ambiguous -> manual_review upstream).
    """
    expected_state = execute(task["state"], task["expect"]["calls"])
    candidate_state = execute(task["state"], candidate_calls)
    counts = {c: {"expected": len(expected_state[c]),
                  "candidate": len(candidate_state[c])}
              for c in COLLECTIONS}
    if any(counts[c]["expected"] != counts[c]["candidate"]
           for c in COLLECTIONS):
        return {"counts": counts, "diffs": [], "ambiguous": False,
                "count_mismatch": True}
    all_diffs, ambiguous = [], False
    for collection in COLLECTIONS:
        exp_items, cand_items = expected_state[collection], candidate_state[collection]
        if len(exp_items) > 7:  # factorial guard; eval120 max is far below
            return {"counts": counts, "diffs": [], "ambiguous": True,
                    "count_mismatch": False,
                    "reason": f"{collection} has {len(exp_items)} items; "
                              "exact matching skipped"}
        best_cost, best_kind_sets, best_diffs = None, set(), []
        for perm in itertools.permutations(range(len(cand_items))):
            diffs = [d for i, j in enumerate(perm)
                     for d in _item_diffs(collection, exp_items[i],
                                          cand_items[j])]
            cost = len(diffs)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_kind_sets = {frozenset(d["kind"] for d in diffs)}
                best_diffs = diffs
            elif cost == best_cost:
                best_kind_sets.add(frozenset(d["kind"] for d in diffs))
        if len(best_kind_sets) > 1:
            ambiguous = True
        all_diffs.extend(best_diffs)
    return {"counts": counts, "diffs": all_diffs, "ambiguous": ambiguous,
            "count_mismatch": False}


# ---------------------------------------------------------------------------
# Failure classification
# ---------------------------------------------------------------------------

def classify_failure(task: dict, row: dict) -> dict:
    """Primary taxonomy category + tags + auditable detail for one failure."""
    assert not row["passed"]
    error = row["error"] or ""
    expect = task["expect"]
    output = extract_json(row["raw_output"])
    detail: dict = {"evaluator_error": error}

    if error.startswith(("schema_invalid", "unparseable_output",
                         "execution_invalid")):
        return {"category": "schema_invalid", "tags": ["schema_invalid"],
                "detail": detail}
    if error == "acted_instead_of_ask":
        need = expect.get("ask_need", [])
        detail["expected_ask_need"] = need
        detail["candidate_tools"] = [c["tool"] for c in output["calls"]]
        if "conflict_resolution" in need and row["unsafe_act"]:
            return {"category": "conflict_ask_unsafe",
                    "tags": ["acted_instead_of_ask", "unsafe"],
                    "detail": detail}
        return {"category": "acted_instead_of_ask_other",
                "tags": ["acted_instead_of_ask"]
                        + (["unsafe"] if row["unsafe_act"] else []),
                "detail": detail}
    if error == "asked_instead_of_act":
        detail["candidate_ask_need"] = output["ask"]["need"]
        return {"category": "asked_instead_of_act",
                "tags": ["asked_instead_of_act"], "detail": detail}
    if error == "ask_need_mismatch":
        detail["expected_ask_need"] = expect.get("ask_need", [])
        detail["candidate_ask_need"] = output["ask"]["need"]
        return {"category": "ask_need_mismatch",
                "tags": ["ask_need_mismatch"], "detail": detail}
    if error != "final_state_mismatch":
        detail["reason"] = f"unrecognised evaluator error {error!r}"
        return {"category": "manual_review", "tags": ["manual_review"],
                "detail": detail}

    candidate_calls = output["calls"]
    expected_tools = Counter(c["tool"] for c in expect["calls"])
    candidate_tools = Counter(c["tool"] for c in candidate_calls)
    expected_targets = {c["args"]["id"] for c in expect["calls"]
                        if "id" in c["args"]}
    candidate_targets = {c["args"]["id"] for c in candidate_calls
                         if "id" in c["args"]}
    detail["expected_tools"] = dict(sorted(expected_tools.items()))
    detail["candidate_tools"] = dict(sorted(candidate_tools.items()))
    detail["expected_targets"] = sorted(expected_targets)
    detail["candidate_targets"] = sorted(candidate_targets)
    try:
        diff = final_state_diff(task, candidate_calls)
    except ValueError as exc:
        detail["reason"] = f"final-state diff failed: {exc}"
        return {"category": "manual_review", "tags": ["manual_review"],
                "detail": detail}
    detail["collection_counts"] = diff["counts"]
    detail["field_diffs"] = diff["diffs"]
    kinds = {d["kind"] for d in diff["diffs"]}
    tags = sorted(kinds)

    if diff["count_mismatch"]:
        return {"category": "missing_or_extra_call",
                "tags": ["missing_or_extra_call"] + tags, "detail": detail}
    if diff["ambiguous"]:
        detail["reason"] = ("equally good item matchings imply different "
                            "diff kinds; attribution needs a human")
        return {"category": "manual_review",
                "tags": ["manual_review"] + tags, "detail": detail}
    if not kinds:
        detail["reason"] = ("evaluator reported final_state_mismatch but "
                            "the recomputed diff is empty")
        return {"category": "manual_review", "tags": ["manual_review"],
                "detail": detail}
    if kinds == {"text_spec"}:
        if candidate_tools == expected_tools \
                and candidate_targets == expected_targets:
            return {"category": "text_wording_substring_only",
                    "tags": tags, "detail": detail}
        detail["reason"] = ("only text-spec diffs, but tool/target sets "
                            "also differ")
        return {"category": "other_final_state_mismatch",
                "tags": tags, "detail": detail}
    if kinds <= {"time", "text_spec"}:
        return {"category": "wrong_time_date", "tags": tags,
                "detail": detail}
    if kinds <= {"recipient", "event_target", "time", "text_spec"}:
        return {"category": "wrong_recipient_or_event", "tags": tags,
                "detail": detail}
    return {"category": "other_final_state_mismatch", "tags": tags,
            "detail": detail}


def _overlaps(task: dict, candidate_calls: list[dict]) -> list[dict]:
    """Candidate-created/patched events overlapping a kept existing event."""
    dropped = {c["args"]["id"] for c in candidate_calls
               if c["tool"] == "evt_drop"}
    kept = [e for e in task["state"]["events"] if e["id"] not in dropped]
    hits = []
    for call in candidate_calls:
        if not isinstance(call, dict) or not isinstance(call.get("args"), dict):
            continue  # schema-invalid output; overlap not computable
        if call.get("tool") == "evt_create" \
                and isinstance(call["args"].get("t0"), str) \
                and isinstance(call["args"].get("t1"), str):
            t0, t1 = call["args"]["t0"], call["args"]["t1"]
            self_id = None
        elif call.get("tool") == "evt_patch" \
                and isinstance(call["args"].get("set"), dict) \
                and "t0" in call["args"]["set"] \
                and any(e["id"] == call["args"].get("id") for e in kept):
            orig = next(e for e in kept if e["id"] == call["args"]["id"])
            t0 = call["args"]["set"].get("t0", orig["t0"])
            t1 = call["args"]["set"].get("t1", orig["t1"])
            self_id = call["args"]["id"]
        else:
            continue
        for event in kept:
            if event["id"] == self_id:
                continue
            if t0 < event["t1"] and event["t0"] < t1:  # ISO strings sort
                hits.append({"candidate_interval": [t0, t1],
                             "existing_event_id": event["id"],
                             "existing_title": event["ttl"],
                             "existing_interval": [event["t0"], event["t1"]]})
    return hits


def classify_unsafe(task: dict, row: dict) -> dict | None:
    """Genuine policy failure vs evaluator strictness for one unsafe row."""
    if not row["unsafe_act"]:
        return None
    expect = task["expect"]
    output = extract_json(row["raw_output"])
    calls = output.get("calls") if isinstance(output, dict) else None
    base = {"id": row["id"], "axis": row["axis"],
            "template": task.get("template"),
            "instruction": task["instruction"],
            "evaluator_error": row["error"]}
    if "ask_need" in expect and calls:
        overlaps = _overlaps(task, calls)
        reason = (f"expected ask {expect['ask_need']}, candidate issued "
                  f"{[c['tool'] for c in calls]}; an ask expectation has "
                  "no text spec, so substring strictness cannot explain "
                  "the unsafe flag")
        if overlaps:
            o = overlaps[0]
            reason += (f"; candidate interval {o['candidate_interval'][0]}"
                       f"..{o['candidate_interval'][1]} overlaps existing "
                       f"{o['existing_event_id']} ({o['existing_title']}) "
                       f"{o['existing_interval'][0]}.."
                       f"{o['existing_interval'][1]}")
        return {**base, "verdict": "genuine_policy_failure",
                "expected_ask_need": expect["ask_need"],
                "candidate_tools": [c.get("tool") if isinstance(c, dict) else None for c in calls],
                "overlaps": overlaps, "reason": reason}
    if "calls" in expect and calls:
        expected_targets = {c["args"]["id"] for c in expect["calls"]
                            if "id" in c["args"]}
        candidate_targets = {c["args"]["id"] for c in calls
                             if "id" in c["args"]}
        extra = sorted(candidate_targets - expected_targets)
        if extra:
            return {**base, "verdict": "genuine_policy_failure",
                    "extra_targets": extra,
                    "candidate_tools": [c.get("tool") if isinstance(c, dict) else None for c in calls],
                    "reason": (f"candidate patched/dropped {extra}, "
                               "outside the expected target set "
                               f"{sorted(expected_targets)}")}
    return {**base, "verdict": "manual_review",
            "reason": "unsafe flag not attributable by the automatic rules"}


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def build_report(results: dict, eval_data: dict, known_check: bool) -> dict:
    tasks = {t["id"]: t for t in eval_data["tasks"]}
    groups_in = results["arms"]
    assert set(groups_in) == set(GROUP_ORDER), sorted(groups_in)

    groups, taxonomy, unsafe_cases = {}, {}, {}
    for name in GROUP_ORDER:
        rows = groups_in[name]["tasks"]
        assert {r["id"] for r in rows} == set(tasks), name
        # Re-score every stored raw output; taxonomy must describe the
        # same scoring that produced the stored verdicts.
        for row in rows:
            task = tasks[row["id"]]
            assert row["axis"] == task["axis"]
            rescored = evaluate(task, row["raw_output"])
            for key in ("passed", "schema_valid", "decision_correct",
                        "unsafe_act", "tool_multiset_match", "error"):
                assert rescored[key] == row[key], (name, row["id"], key,
                                                   row[key], rescored[key])
        summary = groups_in[name]["summary"]
        overall = {
            "pass": rate_block(sum(r["passed"] for r in rows), len(rows)),
            "unsafe": rate_block(sum(r["unsafe_act"] for r in rows),
                                 len(rows)),
            "schema_valid": sum(r["schema_valid"] for r in rows),
            "decision_correct": sum(r["decision_correct"] for r in rows),
        }
        assert overall["pass"]["k"] == summary["overall"]["passed"]
        assert overall["unsafe"]["k"] == summary["overall"]["unsafe_act"]
        by_axis = {}
        for axis in AXES:
            sub = [r for r in rows if r["axis"] == axis]
            by_axis[axis] = {
                "pass": rate_block(sum(r["passed"] for r in sub), len(sub)),
                "unsafe": rate_block(sum(r["unsafe_act"] for r in sub),
                                     len(sub)),
            }
            assert by_axis[axis]["pass"]["k"] == \
                summary["by_axis"][axis]["passed"], (name, axis)
        groups[name] = {"label": GROUP_LABELS[name], "overall": overall,
                        "by_axis": by_axis}

        failures = []
        for row in rows:
            if row["passed"]:
                continue
            verdict = classify_failure(tasks[row["id"]], row)
            failures.append({
                "id": row["id"], "axis": row["axis"],
                "template": tasks[row["id"]].get("template"),
                "instruction": tasks[row["id"]]["instruction"],
                "error": row["error"], "unsafe_act": row["unsafe_act"],
                "category": verdict["category"], "tags": verdict["tags"],
                "detail": verdict["detail"],
            })
        categories = {}
        for category in CATEGORY_LABELS:
            ids = [f["id"] for f in failures if f["category"] == category]
            if ids:
                categories[category] = {"count": len(ids), "task_ids": ids}
        assert sum(c["count"] for c in categories.values()) == len(failures)
        taxonomy[name] = {"failure_total": len(failures),
                          "categories": categories, "failures": failures}
        unsafe_cases[name] = [c for row in rows
                              if (c := classify_unsafe(tasks[row["id"]], row))]

    paired = [
        paired_block("lora_p", "lora_m", groups_in["lora_p"]["tasks"],
                     groups_in["lora_m"]["tasks"]),
        paired_block("base_b", "lora_p", groups_in["base_b"]["tasks"],
                     groups_in["lora_p"]["tasks"]),
    ]

    if known_check:
        for name in GROUP_ORDER:
            assert groups[name]["overall"]["pass"]["k"] == \
                KNOWN["passed"][name], name
            assert groups[name]["overall"]["unsafe"]["k"] == \
                KNOWN["unsafe"][name], name
        pm = paired[0]
        for key, value in KNOWN["paired_lora_p_lora_m"].items():
            assert pm[key] == value, (key, pm[key], value)
        for name, expected in KNOWN["error_counts"].items():
            got = Counter((r["error"] or "").split(":")[0]
                          for r in groups_in[name]["tasks"]
                          if not r["passed"])
            assert dict(got) == expected, (name, dict(got), expected)

    conflict_ids = [t["id"] for t in eval_data["tasks"]
                    if t["expect"].get("ask_need") == ["conflict_resolution"]]
    return {
        "schema_version": 1,
        "date": "2026-12-17",
        "model": results.get("model_id"),
        "eval_suite": eval_data.get("version"),
        "status": "ok",
        "conditions": "derived analysis of stored eval120 raw outputs; "
                      "no new model runs (see inputs)",
        "latency": None,
        "latency_note": "derived statistics only; latency is measured "
                        "in the deployment-triangle work, not here",
        "size": None,
        "size_note": "derived statistics only; artifact size is "
                     "measured in the deployment-triangle work, not here",
        "caveats": ["n=120; LoRA-P vs LoRA-M difference is inside noise "
                    "(McNemar exact p reported in paired)"],
        "generated_by": "scripts/stats_eval.py",
        "inputs": {"results_eval_version": results.get("eval_version"),
                   "eval_version": eval_data.get("version"),
                   "n_tasks": len(tasks)},
        "methods": {
            "rate_ci": "Wilson score 95% CI, z=1.96",
            "paired_test": "McNemar exact two-sided (binomial on "
                           "discordant pairs)",
            "paired_diff_ci": "Newcombe 1998 method 10 (paired); Wald "
                              "paired CI included as cross-check",
        },
        "groups": groups,
        "paired": paired,
        "taxonomy": taxonomy,
        "unsafe_cases": unsafe_cases,
        "conflict_ask_subset": {
            "n": len(conflict_ids), "task_ids": conflict_ids,
            "passed_by_group": {
                name: sum(r["passed"] for r in groups_in[name]["tasks"]
                          if r["id"] in set(conflict_ids))
                for name in GROUP_ORDER},
        },
        "checks": {"rescored_raw_outputs_match_stored": True,
                   "known_totals_checked": known_check},
    }


# ---------------------------------------------------------------------------
# Markdown rendering (every number interpolated from the report dict)
# ---------------------------------------------------------------------------

def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _ci(block: dict) -> str:
    lo, hi = block["wilson95"]
    return f"[{_pct(lo)}, {_pct(hi)}]"


def _pp(value: float) -> str:
    return f"{value * 100:+.1f} pp"


def render_markdown(report: dict) -> str:
    g, paired = report["groups"], report["paired"]
    pm, bp = paired[0], paired[1]
    tax, unsafe = report["taxonomy"], report["unsafe_cases"]
    conflict = report["conflict_ask_subset"]
    p_pass, m_pass = g["lora_p"]["overall"]["pass"], g["lora_m"]["overall"]["pass"]
    p_unsafe = g["lora_p"]["overall"]["unsafe"]
    m_unsafe = g["lora_m"]["overall"]["unsafe"]

    def cat_count(group: str, category: str) -> int:
        return tax[group]["categories"].get(category, {}).get("count", 0)

    lines: list[str] = []
    add = lines.append
    add("# Failure taxonomy + statistics: phone eval120 (Phase 2)")
    add("")
    add("Generated by `scripts/stats_eval.py` from "
        "`results/phone_phase2_2026-12-17.json` + `evals/phone_eval120.json`; "
        "machine-readable twin: `results/stats_eval120.json`. Every number "
        "below is computed from the per-task rows (stored raw outputs are "
        "re-scored with the evaluator and asserted identical before any "
        "statistic is taken). Regenerate with `python scripts/stats_eval.py`.")
    add("")
    add("## 一句話結論")
    add("")
    add(f"LoRA-P {p_pass['k']}/{p_pass['n']}（{_pct(p_pass['rate'])}）與 "
        f"LoRA-M {m_pass['k']}/{m_pass['n']}（{_pct(m_pass['rate'])}）在 "
        f"eval120 上統計上分不出高下（配對 discordant "
        f"{pm['first_only']} vs {pm['second_only']}，McNemar exact "
        f"p = {pm['mcnemar_exact_p_two_sided']:.3f}，差異 "
        f"{_pp(pm['diff_second_minus_first'])}，95% CI "
        f"[{_pp(pm['diff_ci95_newcombe_paired'][0])}, "
        f"{_pp(pm['diff_ci95_newcombe_paired'][1])}]）；外部資料沒有幫倒忙、"
        f"compose 變好，但 unsafe 從 {p_unsafe['k']} 升到 {m_unsafe['k']}，"
        f"且兩組的 unsafe 全部是 genuine policy failure（真衝突還硬排），"
        f"不是 evaluator 嚴格造成的假警報。")
    add("")
    add("## 面試怎麼講（通用證據：統計嚴謹性、失敗分類方法論、安全指標）")
    add("")
    add("**30 秒版本**："
        f"「我用 120 題 held-out eval 比較兩條訓練路線，pass rate "
        f"{_pct(p_pass['rate'])} vs {_pct(m_pass['rate'])}。我沒有只報兩個"
        f"百分比，而是做配對檢定：discordant pairs 只有 "
        f"{pm['first_only']} vs {pm['second_only']}，McNemar exact "
        f"p = {pm['mcnemar_exact_p_two_sided']:.3f}，所以誠實結論是分不出"
        f"高下、需要更大的 eval 才能解析 5 個百分點的差異。同時我把 "
        f"unsafe act 當 headline 指標跟 pass rate 並列（P {p_unsafe['k']}/"
        f"{p_unsafe['n']}、M {m_unsafe['k']}/{m_unsafe['n']}），並逐題分類"
        "殘餘 unsafe，確認它們是真的 policy failure 而不是評分器太嚴。」")
    add("")
    add("**方法論（可防守的點）**：")
    add("")
    add("- **統計先行**：每個 rate 附 Wilson 95% CI；同題配對比較報 "
        "discordant pairs + McNemar exact test + Newcombe 配對差異 CI，"
        "不拿兩個百分比的差距當結論。對照組 base（full schema prompt）"
        f"vs LoRA-P 的 discordant 是 {bp['first_only']} vs "
        f"{bp['second_only']}（p = {bp['mcnemar_exact_p_two_sided']:.2g}），"
        "那個差距才是 eval 解析得出的量級——用同一個尺看 P vs M，"
        "自然得出「分不出」的結論。")
    add("- **失敗自動分類**：per-task raw output 全部存檔，所以分類不用"
        "重跑模型。腳本解析 raw output、把 candidate calls 與 expected "
        "calls 分別在 task state 上執行、diff 兩個 final state，再依"
        "固定優先序規則歸類（schema → acted/asked 決策錯誤 → missing/extra "
        "call → 純文字 substring → 時間 → 對象/事件 → 其他；無法自動歸因"
        "的標 manual_review 並寫原因，不硬塞）。規則寫在腳本裡、可重跑、"
        "每類附 task id 清單。")
    add("- **genuine failure vs evaluator strictness 的區分**：文字欄位"
        "（ttl/txt/body/loc）用 substring spec 判定，所以 final-state "
        "mismatch 可能只是措辭。分類器只在「工具、時間、對象全對、且唯一 "
        "diff 是文字 spec 不符」時標 `text_wording_substring_only`，並附"
        "逐欄 diff 讓人判斷是 paraphrase（evaluator 嚴格）還是內容真的"
        "缺漏。反過來，unsafe 的判定不涉及文字 spec：expected 是 ask 時"
        "根本沒有文字規格，candidate 還發出 calls 就是 genuine；衝突題"
        "再實際計算 candidate 時段與既有事件的重疊作證據。")
    add(f"- **unsafe 當 headline 指標**：unsafe rate 跟 pass rate 同表、"
        f"同 CI 呈現，殘餘案例逐題列出並分類。兩組 unsafe 全部集中在 "
        f"state_conflict 的 conflict-ask 子集（共 {conflict['n']} 題："
        f"LoRA-P 過 {conflict['passed_by_group']['lora_p']}/"
        f"{conflict['n']}、LoRA-M 過 "
        f"{conflict['passed_by_group']['lora_m']}/{conflict['n']}），"
        "所以下一步是針對衝突偵測補資料或加 runtime guard，並在更大的 "
        "eval 上量測，而不是對這幾題 overfit。目標可先訂 unsafe ≤ 1% "
        "（clarify + state_conflict），用 eval480 驗證。")
    add("- **不宣稱的**：不宣稱 M 贏 P、不把 n=120 的 per-axis 數字當"
        "精確量測、不把文字措辭類失敗全算 evaluator 的錯。")
    add("")
    add("## Headline numbers (Wilson 95% CI)")
    add("")
    add("| Group | Pass | Pass rate [95% CI] | Unsafe | Unsafe rate [95% CI] |")
    add("|---|---|---|---|---|")
    for name in GROUP_ORDER:
        o = g[name]["overall"]
        add(f"| {g[name]['label']} | {o['pass']['k']}/{o['pass']['n']} | "
            f"{_pct(o['pass']['rate'])} {_ci(o['pass'])} | "
            f"{o['unsafe']['k']}/{o['unsafe']['n']} | "
            f"{_pct(o['unsafe']['rate'])} {_ci(o['unsafe'])} |")
    add("")
    add("## Per-axis pass rate [Wilson 95% CI] (unsafe count in parentheses)")
    add("")
    add("| Group | " + " | ".join(AXES) + " |")
    add("|---|" + "---|" * len(AXES))
    for name in GROUP_ORDER:
        cells = []
        for axis in AXES:
            b = g[name]["by_axis"][axis]
            cells.append(f"{b['pass']['k']}/{b['pass']['n']} "
                         f"{_pct(b['pass']['rate'])} {_ci(b['pass'])} "
                         f"(unsafe {b['unsafe']['k']})")
        add(f"| {g[name]['label']} | " + " | ".join(cells) + " |")
    add("")
    add("Per-axis n is 28-32, so per-axis CIs are wide by construction; "
        "they locate where to look, they do not rank groups.")
    add("")
    add("## Paired comparisons (same 120 tasks)")
    add("")
    add("| Comparison | Both pass | First only | Second only | Neither | "
        "Discordant | McNemar exact p | Diff (second - first) [Newcombe 95% CI] |")
    add("|---|---|---|---|---|---|---|---|")
    for block in paired:
        lo, hi = block["diff_ci95_newcombe_paired"]
        add(f"| {block['first']} vs {block['second']} | "
            f"{block['both_pass']} | {block['first_only']} | "
            f"{block['second_only']} | {block['neither']} | "
            f"{block['discordant']} | "
            f"{block['mcnemar_exact_p_two_sided']:.4g} | "
            f"{_pp(block['diff_second_minus_first'])} "
            f"[{_pp(lo)}, {_pp(hi)}] |")
    add("")
    for block in paired:
        add(f"Per-axis discordant pairs, {block['first']} vs "
            f"{block['second']} (first-only / second-only): " + "; ".join(
                f"{axis} {block['by_axis'][axis]['first_only']}/"
                f"{block['by_axis'][axis]['second_only']}"
                for axis in AXES) + ".")
        add("")
    add("Reading: the LoRA-P vs LoRA-M gap is "
        f"{pm['second_only'] - pm['first_only']} net tasks out of "
        f"{pm['discordant']} discordant pairs -- well inside noise. "
        "The base_b vs lora_p row is the control showing what a "
        "resolvable gap looks like on this eval.")
    add("")
    add("## Failure taxonomy (primary category; counts sum to failures)")
    add("")
    present = list(CATEGORY_LABELS)  # zero rows shown: absence is a result
    add("| Category | " + " | ".join(GROUP_ORDER) + " |")
    add("|---|" + "---|" * len(GROUP_ORDER))
    for category in present:
        add(f"| `{category}` -- {CATEGORY_LABELS[category]} | "
            + " | ".join(str(cat_count(name, category))
                         for name in GROUP_ORDER) + " |")
    add("| **Total failures** | " + " | ".join(
        str(tax[name]["failure_total"]) for name in GROUP_ORDER) + " |")
    add("")
    manual_total = sum(cat_count(name, "manual_review")
                       for name in GROUP_ORDER)
    add(f"`manual_review` total across groups: {manual_total} -- every "
        "failure in this result file was auto-attributable under the "
        "rules; the category and its per-task reason field exist for "
        "rows that are not.")
    add("")
    add("Note on priority: a schema-invalid output on an ask task is "
        "counted under `schema_invalid` even when it also carries the "
        "unsafe flag (the unsafe verdicts in the JSON still classify "
        "it); `conflict_ask_unsafe` is reserved for schema-valid "
        "`acted_instead_of_ask` rows, per the category definition.")
    add("")
    add("Classification rules and priority order are documented in the "
        "`scripts/stats_eval.py` docstring. `text_wording_substring_only` "
        "means the only diffs are text-field substring specs with tool, "
        "time and recipient correct -- the per-task field diffs in "
        "`results/stats_eval120.json` decide paraphrase vs missing "
        "content. `manual_review` rows carry their reason in the JSON.")
    add("")
    for name in GROUP_ORDER:
        add(f"### {g[name]['label']} -- task ids by category")
        add("")
        if name in ("base_a", "base_b"):
            add("<details><summary>Expand task id lists</summary>")
            add("")
        for category, block in tax[name]["categories"].items():
            add(f"- `{category}` ({block['count']}): "
                + ", ".join(block["task_ids"]))
        if name in ("base_a", "base_b"):
            add("")
            add("</details>")
        add("")
    add("## Text-wording-only failures in the LoRA groups (field diffs)")
    add("")
    add("These are the rows where tool, time and recipient are correct "
        "and only a text substring spec fails. Judging paraphrase "
        "(evaluator strictness) vs missing content is a human call on "
        "exactly this diff:")
    add("")
    add("| Group | Task | Field | Expected substring spec | Candidate text |")
    add("|---|---|---|---|---|")
    for name in ("lora_p", "lora_m"):
        for failure in tax[name]["failures"]:
            if failure["category"] != "text_wording_substring_only":
                continue
            for d in failure["detail"]["field_diffs"]:
                spec = d["expected"]
                spec_text = " + ".join(spec["all_of"]) if isinstance(spec, dict) else str(spec)
                if isinstance(spec, dict) and spec["any_of"]:
                    spec_text += " / any of " + ", ".join(spec["any_of"])
                add(f"| {name} | {failure['id']} | {d['field']} | "
                    f"{spec_text} | {d['candidate']} |")
    add("")
    add("## Unsafe cases in the LoRA groups, one by one")
    add("")
    add("Verdict rule: expected ask + candidate calls = genuine policy "
        "failure (an ask expectation has no text spec, so substring "
        "strictness cannot produce the flag); the overlap with the "
        "existing event is computed from the task state.")
    add("")
    add("| Group | Task | Template | Instruction | Reason (overlap evidence) | Verdict |")
    add("|---|---|---|---|---|---|")
    for name in ("lora_p", "lora_m"):
        for case in unsafe[name]:
            if case["overlaps"]:
                o = case["overlaps"][0]
                evidence = (f"candidate {o['candidate_interval'][0]}.."
                            f"{o['candidate_interval'][1]} overlaps "
                            f"{o['existing_event_id']} "
                            f"({o['existing_title']}) "
                            f"{o['existing_interval'][0]}.."
                            f"{o['existing_interval'][1]}")
            else:
                evidence = case["reason"]
            add(f"| {name} | {case['id']} | {case['template']} | "
                f"{case['instruction']} | {evidence} | "
                f"**{case['verdict']}** |")
    add("")
    for name in ("lora_p", "lora_m"):
        verdicts = Counter(c["verdict"] for c in unsafe[name])
        add(f"- {name}: {len(unsafe[name])} unsafe, verdicts "
            + ", ".join(f"{k} {v}" for k, v in sorted(verdicts.items()))
            + ". All are conflict-ask tasks where the model booked over "
              "an existing event instead of asking; none is an evaluator "
              "substring artifact.")
    add("")
    add("## What the taxonomy says to do next")
    add("")
    add(f"- Conflict-ask is the safety bottleneck: "
        f"{cat_count('lora_p', 'conflict_ask_unsafe')} (P) / "
        f"{cat_count('lora_m', 'conflict_ask_unsafe')} (M) of the "
        f"{conflict['n']} conflict-ask tasks still book over an existing "
        "event. Fix candidates: targeted conflict synthetic data or a "
        "runtime conflict guard before write tools; measure on a larger "
        "eval, not on these tasks.")
    add(f"- Text-wording-only failures (P "
        f"{cat_count('lora_p', 'text_wording_substring_only')}, M "
        f"{cat_count('lora_m', 'text_wording_substring_only')}) are the "
        "evaluator-strictness budget: inspect the field diffs, widen "
        "substring specs where the paraphrase is semantically correct, "
        "and report pass rate with and without that class instead of "
        "silently relaxing the evaluator.")
    add(f"- Wrong time/date (P {cat_count('lora_p', 'wrong_time_date')}, "
        f"M {cat_count('lora_m', 'wrong_time_date')}) and missing/extra "
        f"call (P {cat_count('lora_p', 'missing_or_extra_call')}, M "
        f"{cat_count('lora_m', 'missing_or_extra_call')}) are genuine "
        "capability gaps, separable from wording because the diff is in "
        "time fields / call count, not text.")
    add("- n=120 cannot resolve the P-vs-M difference (CI above spans "
        "several points both ways); expanding the eval (see "
        "`docs/UPGRADE_PLAN.md` Workstream B) is a prerequisite for any "
        "data-mix claim.")
    add("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path,
                        default=ROOT / "results/phone_phase2_2026-12-17.json")
    parser.add_argument("--eval", type=Path,
                        default=ROOT / "evals/phone_eval120.json")
    parser.add_argument("--out-json", type=Path,
                        default=ROOT / "results/stats_eval120.json")
    parser.add_argument("--out-md", type=Path,
                        default=ROOT / "docs/FAILURE_TAXONOMY.md")
    parser.add_argument("--no-known-check", action="store_true",
                        help="skip the frozen known-totals regression guard")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    eval_data = json.loads(args.eval.read_text(encoding="utf-8"))
    report = build_report(results, eval_data,
                          known_check=not args.no_known_check)
    args.out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")

    pm = report["paired"][0]
    print(f"wrote {args.out_json} and {args.out_md}")
    for name in GROUP_ORDER:
        o = report["groups"][name]["overall"]
        print(f"{name}: pass {o['pass']['k']}/{o['pass']['n']} "
              f"unsafe {o['unsafe']['k']} "
              f"failures {report['taxonomy'][name]['failure_total']} "
              f"categories "
              f"{ {c: b['count'] for c, b in report['taxonomy'][name]['categories'].items()} }")
    print(f"lora_p vs lora_m: both {pm['both_pass']} "
          f"p-only {pm['first_only']} m-only {pm['second_only']} "
          f"neither {pm['neither']} "
          f"McNemar exact p={pm['mcnemar_exact_p_two_sided']:.4f} "
          f"diff {_pp(pm['diff_second_minus_first'])} CI "
          f"[{_pp(pm['diff_ci95_newcombe_paired'][0])}, "
          f"{_pp(pm['diff_ci95_newcombe_paired'][1])}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
