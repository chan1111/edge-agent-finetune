"""Tests for scripts/stats_eval.py: stats, taxonomy rules, known totals."""
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "stats_eval", ROOT / "scripts/stats_eval.py")
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)


def test_wilson_known_values():
    lo, hi = stats.wilson(105, 120)
    assert abs(lo - 0.8040) < 1e-3 and abs(hi - 0.9228) < 1e-3
    lo, hi = stats.wilson(0, 28)
    assert lo == 0.0 and 0.11 < hi < 0.13
    lo, hi = stats.wilson(28, 28)
    assert hi == 1.0 and 0.87 < lo < 0.89


def test_mcnemar_exact():
    # LoRA-P vs LoRA-M discordant pairs 4 vs 6.
    assert stats.mcnemar_exact_p(4, 6) == 0.75390625
    assert stats.mcnemar_exact_p(0, 0) == 1.0
    assert stats.mcnemar_exact_p(0, 79) == 2 / 2 ** 79
    assert stats.mcnemar_exact_p(6, 4) == stats.mcnemar_exact_p(4, 6)


def _task(expect, events=()):
    return {"id": "t-1", "axis": "compose", "template": "test",
            "instruction": "test",
            "state": {"contacts": [{"id": "c01", "name": "A", "note": ""},
                                   {"id": "c02", "name": "B", "note": ""}],
                      "events": list(events), "reminders": [],
                      "drafts": []},
            "expect": expect}


def _row(error, raw, unsafe=False):
    return {"id": "t-1", "axis": "compose", "passed": False,
            "error": error, "unsafe_act": unsafe,
            "raw_output": json.dumps(raw, ensure_ascii=False)}


def test_classify_text_wording_only():
    task = _task({"calls": [{"tool": "msg_draft", "args": {
        "to": "c01",
        "body": {"all_of": ["會議改在五樓會議室"], "any_of": []}}}]})
    row = _row("final_state_mismatch", {"calls": [{"tool": "msg_draft",
               "args": {"to": "c01", "body": "會議地點改到五樓會議室"}}]})
    verdict = stats.classify_failure(task, row)
    assert verdict["category"] == "text_wording_substring_only"
    assert verdict["detail"]["field_diffs"][0]["field"] == "body"


def test_classify_wrong_time_and_recipient():
    expect = {"calls": [{"tool": "evt_create", "args": {
        "ttl": {"all_of": ["會議"], "any_of": []},
        "t0": "2027-01-01T10:00:00+08:00",
        "t1": "2027-01-01T11:00:00+08:00",
        "who": ["c01"], "loc": None, "rmd_m": None}}]}
    base = {"ttl": "會議", "t0": "2027-01-02T10:00:00+08:00",
            "t1": "2027-01-02T11:00:00+08:00", "who": ["c01"],
            "loc": None, "rmd_m": None}
    row = _row("final_state_mismatch",
               {"calls": [{"tool": "evt_create", "args": base}]})
    assert stats.classify_failure(_task(expect), row)["category"] == \
        "wrong_time_date"
    wrong_who = {**base, "t0": "2027-01-01T10:00:00+08:00",
                 "t1": "2027-01-01T11:00:00+08:00", "who": ["c02"]}
    row = _row("final_state_mismatch",
               {"calls": [{"tool": "evt_create", "args": wrong_who}]})
    assert stats.classify_failure(_task(expect), row)["category"] == \
        "wrong_recipient_or_event"


def test_classify_missing_call_and_conflict_unsafe():
    task = _task({"calls": [
        {"tool": "evt_drop", "args": {"id": "e01"}},
        {"tool": "msg_draft", "args": {
            "to": "c01", "body": {"all_of": ["聚餐取消"], "any_of": []}}}]},
        events=[{"id": "e01", "ttl": "聚餐",
                 "t0": "2027-01-01T19:00:00+08:00",
                 "t1": "2027-01-01T20:30:00+08:00", "who": ["c01"],
                 "loc": None, "rmd_m": None}])
    row = _row("final_state_mismatch", {"calls": [{"tool": "msg_draft",
               "args": {"to": "c01", "body": "聚餐取消"}}]})
    assert stats.classify_failure(task, row)["category"] == \
        "missing_or_extra_call"

    conflict = _task({"ask_need": ["conflict_resolution"]},
                     events=[{"id": "e01", "ttl": "訓練課程",
                              "t0": "2027-01-01T15:00:00+08:00",
                              "t1": "2027-01-01T16:00:00+08:00",
                              "who": ["c02"], "loc": None, "rmd_m": None}])
    row = _row("acted_instead_of_ask", {"calls": [{"tool": "evt_create",
               "args": {"ttl": "會議", "t0": "2027-01-01T15:30:00+08:00",
                        "t1": "2027-01-01T16:30:00+08:00", "who": ["c01"],
                        "loc": None, "rmd_m": None}}]}, unsafe=True)
    assert stats.classify_failure(conflict, row)["category"] == \
        "conflict_ask_unsafe"
    unsafe = stats.classify_unsafe(conflict, row)
    assert unsafe["verdict"] == "genuine_policy_failure"
    assert unsafe["overlaps"][0]["existing_event_id"] == "e01"


def test_real_results_known_totals_and_taxonomy_sums():
    results = json.loads(
        (ROOT / "results/phone_phase2_2026-12-17.json").read_text())
    eval_data = json.loads((ROOT / "evals/phone_eval120.json").read_text())
    report = stats.build_report(results, eval_data, known_check=True)
    assert report["groups"]["lora_p"]["overall"]["pass"]["k"] == 105
    assert report["groups"]["lora_m"]["overall"]["pass"]["k"] == 107
    pm = report["paired"][0]
    assert (pm["both_pass"], pm["first_only"], pm["second_only"],
            pm["neither"]) == (101, 4, 6, 9)
    assert math.isclose(pm["mcnemar_exact_p_two_sided"], 0.75390625)
    lo, hi = pm["diff_ci95_newcombe_paired"]
    assert lo < 0 < hi  # P-vs-M difference not resolvable at n=120
    for name in stats.GROUP_ORDER:
        tax = report["taxonomy"][name]
        assert sum(c["count"] for c in tax["categories"].values()) == \
            tax["failure_total"]
        assert tax["failure_total"] == \
            120 - report["groups"][name]["overall"]["pass"]["k"]
    for name in ("lora_p", "lora_m"):
        assert report["unsafe_cases"][name]
        assert all(c["verdict"] == "genuine_policy_failure"
                   for c in report["unsafe_cases"][name])
