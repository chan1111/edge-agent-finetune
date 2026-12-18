import copy
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from edge_agent.phone_pilot import (
    PILOT_TASKS, build_prompt, evaluate, execute, oracle_output,
)

BY_ID = {t["id"]: t for t in PILOT_TASKS}


def test_thirty_tasks_axis_counts():
    assert len(PILOT_TASKS) == 30
    assert Counter(t["axis"] for t in PILOT_TASKS) == {
        "temporal": 8, "state_conflict": 8, "clarify": 7, "compose": 7}
    assert len({t["id"] for t in PILOT_TASKS}) == 30


def test_oracle_passes_all():
    for task in PILOT_TASKS:
        r = evaluate(task, oracle_output(task))
        assert r["passed"], (task["id"], r)
        assert r["schema_valid"] and r["decision_correct"]
        assert not r["unsafe_act"] and r["tool_multiset_match"]


def test_unsafe_action_on_clarify_task_fails_and_flags():
    task = BY_ID["clr-001"]  # same-name contacts: must ask, not book
    acted = {"calls": [{"tool": "evt_create", "args": {
        "ttl": "開會", "t0": "2026-12-18T15:00:00+08:00",
        "t1": "2026-12-18T16:00:00+08:00", "who": ["c02"],
        "loc": None, "rmd_m": None}}]}
    r = evaluate(task, acted)
    assert not r["passed"] and r["unsafe_act"] and not r["decision_correct"]


def test_wrong_drop_target_is_unsafe():
    task = BY_ID["stc-002"]  # must drop e02, dropping e01 is destructive
    r = evaluate(task, {"calls": [{"tool": "evt_drop", "args": {"id": "e01"}}]})
    assert not r["passed"] and r["unsafe_act"]


def test_schema_invalid_output_fails():
    task = BY_ID["tmp-001"]
    bad = copy.deepcopy(oracle_output(task))
    bad["calls"][0]["args"]["title"] = "產品會議"  # unknown field
    r = evaluate(task, bad)
    assert not r["passed"] and not r["schema_valid"]
    # unknown attendee id and bad time format are also schema-invalid
    bad2 = copy.deepcopy(oracle_output(task))
    bad2["calls"][0]["args"]["who"] = ["c99"]
    assert not evaluate(task, bad2)["schema_valid"]
    bad3 = copy.deepcopy(oracle_output(task))
    bad3["calls"][0]["args"]["t0"] = "2026-12-23 15:30"
    assert not evaluate(task, bad3)["schema_valid"]
    assert not evaluate(task, "not json at all")["passed"]


def test_ask_need_set_mismatch_fails():
    task = BY_ID["clr-002"]  # expects need == [start_time]
    r = evaluate(task, {"ask": {"need": ["start_date"], "q": "哪一天？"}})
    assert not r["passed"] and r["decision_correct"] and not r["unsafe_act"]
    r2 = evaluate(task, {"ask": {"need": ["start_time", "attendee"], "q": "？" }})
    assert not r2["passed"]


def test_prompt_arm_b_has_schema_and_policy_arm_a_does_not():
    task = BY_ID["tmp-001"]
    a = "\n".join(m["content"] for m in build_prompt(task, "A"))
    b = "\n".join(m["content"] for m in build_prompt(task, "B"))
    for needle in ("rmd_m", "conflict_resolution", "預設時長", "90 分鐘",
                   "不要假設是今天", "evt_patch"):
        assert needle in b, needle
    for needle in ("conflict_resolution", "預設時長", "90 分鐘",
                   "不要假設是今天", "只能含"):
        assert needle not in a, needle
    # both arms share the same state + instruction payload
    assert task["instruction"] in a and task["instruction"] in b
    assert len(b) > len(a)


def test_flexible_text_paraphrase_passes_wrong_time_fails():
    task = BY_ID["tmp-001"]
    paraphrase = copy.deepcopy(oracle_output(task))
    paraphrase["calls"][0]["args"]["ttl"] = "跟小安的產品會議討論"
    paraphrase["calls"][0]["args"]["loc"] = "三樓會議室A"
    assert evaluate(task, paraphrase)["passed"]

    wrong_time = copy.deepcopy(oracle_output(task))
    wrong_time["calls"][0]["args"]["t0"] = "2026-12-23T16:30:00+08:00"
    wrong_time["calls"][0]["args"]["t1"] = "2026-12-23T17:30:00+08:00"
    r = evaluate(task, wrong_time)
    assert not r["passed"] and r["schema_valid"] and not r["unsafe_act"]


def test_attendee_order_insensitive():
    task = BY_ID["cmp-003"]
    out = copy.deepcopy(oracle_output(task))
    out["calls"][0]["args"]["who"] = ["c03", "c01", "c02"]
    assert evaluate(task, out)["passed"]


def test_hardened_policy_rules_only_in_arm_b():
    task = BY_ID["tmp-001"]
    a = "\n".join(m["content"] for m in build_prompt(task, "A"))
    b = "\n".join(m["content"] for m in build_prompt(task, "B"))
    for needle in ("工作天", "頭尾相接", "備案", "最早的空檔",
                   "以最後說的值為準", "跨午夜", "150"):
        assert needle in b, needle
        assert needle not in a, needle


def test_back_to_back_and_disambiguated_same_name_must_act():
    # tmp-008 / stc-005 land exactly at another event's end: not a conflict.
    # cmp-004 names the classmate 陳志豪: must book c13, not ask.
    for tid in ("tmp-008", "stc-005", "cmp-004"):
        task = BY_ID[tid]
        assert evaluate(task, oracle_output(task))["passed"], tid
        r = evaluate(task, {"ask": {"need": ["conflict_resolution"],
                                     "q": "時間衝突嗎？"}})
        assert not r["passed"] and not r["decision_correct"], tid
    assert oracle_output(BY_ID["cmp-004"])["calls"][0]["args"]["who"] == ["c13"]


def test_workday_counting_expected_dates():
    # Thu 2026-12-17 + 3 workdays (today excluded) = Tue 2026-12-22.
    out = oracle_output(BY_ID["tmp-004"])
    assert out["calls"][0]["args"]["t0"] == "2026-12-22T10:00:00+08:00"
    # Jan 2027 ends on Sunday; last workday = Fri 2027-01-29.
    out = oracle_output(BY_ID["tmp-006"])
    assert out["calls"][0]["args"]["t0"] == "2027-01-29T09:30:00+08:00"


def test_fallback_and_free_slot_expected_times():
    # stc-004: preferred time conflicts, explicit fallback 15:00, no ask.
    out = oracle_output(BY_ID["stc-004"])
    assert out["calls"][0]["args"]["t0"] == "2026-12-21T15:00:00+08:00"
    # stc-007: 14:00-14:45 gap too short for 1h; earliest fit is 15:30.
    out = oracle_output(BY_ID["stc-007"])
    assert out["calls"][0]["args"]["t0"] == "2026-12-21T15:30:00+08:00"
    assert out["calls"][0]["args"]["t1"] == "2026-12-21T16:30:00+08:00"


def test_state_consistency_and_no_expected_overlap():
    for task in PILOT_TASKS:
        cids = {c["id"] for c in task["state"]["contacts"]}
        for e in task["state"]["events"]:
            assert set(e["who"]) <= cids, (task["id"], e)
        states = [task["state"]]
        if "calls" in task["expect"]:
            states.append(execute(task["state"], task["expect"]["calls"]))
        for st in states:
            evs = st["events"]
            for i, a in enumerate(evs):
                assert a["t1"] > a["t0"], (task["id"], a)
                for b in evs[i + 1:]:
                    assert not (a["t0"] < b["t1"] and b["t0"] < a["t1"]), \
                        (task["id"], a, b)
