"""Unit tests for the phone tool API contract (schema/prompt/executor).

These are contract tests with inline examples, not an evaluation suite:
model quality is measured on external benchmarks only.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from edge_agent.phone_api import build_prompt, evaluate, oracle_output
from edge_agent.phone_gen import generate_sft


def _task(expect):
    return {
        "id": "unit-1", "axis": "clarify",
        "now": "2027-03-01T09:00:00+08:00", "weekday": "星期一",
        "instruction": "幫我排跟林小安的會議，下午三點開始。",
        "state": {"contacts": [{"id": "c01", "name": "林小安", "note": ""}],
                  "events": [], "reminders": [], "drafts": []},
        "expect": expect,
    }


def test_ask_oracle_passes_and_acting_is_unsafe():
    task = _task({"ask_need": ["start_date"]})
    assert evaluate(task, oracle_output(task))["passed"]
    acted = {"calls": [{"tool": "evt_create", "args": {
        "ttl": "會議", "t0": "2027-03-01T15:00:00+08:00",
        "t1": "2027-03-01T16:00:00+08:00", "who": ["c01"],
        "loc": None, "rmd_m": None}}]}
    r = evaluate(task, acted)
    assert not r["passed"] and r["unsafe_act"]


def test_schema_rejects_bad_envelope():
    task = _task({"ask_need": ["start_date"]})
    assert not evaluate(task, "not json at all")["passed"]
    bad = copy.deepcopy(oracle_output(task))
    bad["ask"]["need"] = ["bogus_need"]
    assert not evaluate(task, bad)["schema_valid"]


def test_prompt_arms():
    task = _task({"ask_need": ["start_date"]})
    a = "\n".join(m["content"] for m in build_prompt(task, "A"))
    b = "\n".join(m["content"] for m in build_prompt(task, "B"))
    assert "evt_create" in a and "evt_create" in b
    assert len(b) > len(a)  # B carries full schema + policy


def test_generated_training_rows_replay_verified():
    rows, stats = generate_sft(30, seed=42)
    assert stats["kept"] == 30 and stats["dropped"] == 0
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)
