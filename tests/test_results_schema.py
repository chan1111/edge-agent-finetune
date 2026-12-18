import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from results_schema import validate  # noqa: E402


def _canonical(**over):
    d = {
        "schema_version": 1,
        "date": "2026-12-17",
        "model": "google/gemma-4-E4B-it",
        "group": "lora",
        "eval_suite": "bfcl_v4_ast_subsets",
        "status": "ok",
        "config": {"precision": "bf16", "decoding": "greedy", "seed": 42},
        "versions": {"transformers": "5.27.1"},
        "conditions": "RTX 4090, batch 16, greedy",
        "summary": {
            "overall": {"passed": 409, "total": 480, "pass_rate": 0.8521,
                        "unsafe_act": 19},
            "by_axis": {
                "irrelevance": {"passed": 61, "total": 80,
                                "pass_rate": 0.7625, "unsafe_act": 19},
                "rest": {"passed": 348, "total": 400,
                         "pass_rate": 0.87, "unsafe_act": 0},
            },
        },
        "tasks": [{"id": "bfcl-0001", "axis": "irrelevance",
                   "passed": True, "unsafe_act": False}],
        "latency": {"tok_s_median": 124.0, "repetitions": 3},
        "size": {"artifact_bytes": 5_000_000_000},
        "caveats": ["own-harness subsample"],
    }
    d.update(over)
    return d


def test_canonical_ok():
    r = validate(_canonical())
    assert r["errors"] == [], r
    assert r["warnings"] == [], r


def test_silent_latency_absence_is_error():
    d = _canonical()
    del d["latency"]
    r = validate(d)
    assert any("latency absent" in e for e in r["errors"])


def test_null_latency_with_note_is_ok():
    r = validate(_canonical(latency=None,
                            latency_note="bf16 HF run, no serving runtime"))
    assert r["errors"] == [], r


def test_pass_rate_mismatch_is_error():
    d = _canonical()
    d["summary"]["overall"]["pass_rate"] = 0.99
    r = validate(d)
    assert any("pass_rate" in e for e in r["errors"])


def test_axis_sum_mismatch_is_error():
    d = _canonical()
    d["summary"]["by_axis"]["irrelevance"]["passed"] = 70
    d["summary"]["by_axis"]["irrelevance"]["pass_rate"] = 70 / 80
    r = validate(d)
    assert any("by_axis sums" in e for e in r["errors"])


def test_legacy_multi_group_shape_audited_not_crashed():
    d = {
        "model_id": "google/gemma-4-E4B-it",
        "precision": "bf16 HF (not GGUF)",
        "gpu": "NVIDIA A40",
        "eval_version": "bfcl_v4_ast_subsets",
        "arms": {"lora": {
            "summary": {"overall": {"passed": 409, "total": 480,
                                    "pass_rate": 0.8521, "unsafe_act": 19},
                        "by_axis": {}},
            "tasks": [{"id": "bfcl-0001", "passed": True}],
        }},
        "wall_seconds": 7361,
    }
    r = validate(d)
    assert r["kind"] == "multi-group-eval"
    # size was never measured and never documented: that is the error.
    assert any("size absent" in e for e in r["errors"])
