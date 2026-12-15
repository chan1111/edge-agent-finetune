"""Deterministic eval harness: end-state verification, no LLM judge.

Usage: python -m edge_agent.eval --mock
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .agent import run_task


class MockModel:
    """Scripted model for harness testing without a GPU."""
    def __init__(self, script: list[str]):
        self.script = list(script)

    def generate(self, messages: list[dict]) -> str:
        return self.script.pop(0) if self.script else '{"tool":"finish","args":{"answer":"done"}}'


TASKS = [
    {
        "id": "calc-001",
        "setup": {},
        "task": "Use the calculate tool to compute (128 * 46) + 17, then finish with the number.",
        "script": ['{"tool":"calculate","args":{"expression":"(128*46)+17"}}',
                   '{"tool":"finish","args":{"answer":"5905"}}'],
        "check": lambda wd, tr: "5905" in tr.final,
    },
    {
        "id": "file-001",
        "setup": {"notes/a.md": "Revenue grew 12% in Q3."},
        "task": "Read notes/a.md and write its key fact into summary.txt.",
        "script": ['{"tool":"read_file","args":{"path":"notes/a.md"}}',
                   '{"tool":"write_file","args":{"path":"summary.txt","content":"Revenue grew 12% in Q3."}}',
                   '{"tool":"finish","args":{"answer":"done"}}'],
        "check": lambda wd, tr: (Path(wd) / "summary.txt").exists()
        and "12%" in (Path(wd) / "summary.txt").read_text(),
    },
]


def run_eval(use_mock: bool) -> dict:
    from .tasks_v2 import TASKS_V2
    results = []
    for t in TASKS + TASKS_V2:
        with tempfile.TemporaryDirectory() as wd:
            for rel, content in t["setup"].items():
                p = Path(wd) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            model = MockModel(t["script"]) if use_mock else None
            if model is None:
                raise SystemExit("real model serving: see scripts/serve.sh (llama.cpp)")
            trace = run_task(model, t["task"], wd)
            results.append({"id": t["id"], "axis": t.get("axis", "core"),
                            "passed": bool(t["check"](wd, trace)),
                            "steps": len(trace.steps), "repairs": trace.repairs,
                            "latency_ms": round(trace.total_latency_ms, 1),
                            "raw_outputs": trace.raw_outputs})
    passed = sum(r["passed"] for r in results)
    by_axis = {}
    for r in results:
        a = by_axis.setdefault(r["axis"], {"passed": 0, "total": 0})
        a["total"] += 1
        a["passed"] += r["passed"]
    return {"success_rate": passed / len(results), "by_axis": by_axis, "tasks": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_eval(args.mock), indent=2))
