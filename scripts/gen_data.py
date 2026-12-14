"""Generate synthetic tool-calling trajectories for LoRA SFT.

Each example: user task -> sequence of JSON tool calls -> finish.
Templates cover calculation, file read/write, and multi-step combos.
Real training data should mix in harder, model-generated-and-verified
trajectories; only trajectories whose end-state checks pass are kept.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def calc_example(rng: random.Random) -> dict:
    a, b, c = rng.randint(11, 999), rng.randint(3, 97), rng.randint(1, 500)
    expr = f"({a}*{b})+{c}"
    return {"messages": [
        {"role": "user", "content": f"Compute {expr} using the calculate tool."},
        {"role": "assistant", "content": json.dumps({"tool": "calculate", "args": {"expression": expr}})},
        {"role": "user", "content": f"Tool result: {a * b + c}"},
        {"role": "assistant", "content": json.dumps({"tool": "finish", "args": {"answer": str(a * b + c)}})},
    ]}


def file_example(rng: random.Random) -> dict:
    name = rng.choice(["report", "notes", "summary", "memo"])
    pct = rng.randint(2, 40)
    return {"messages": [
        {"role": "user", "content": f"Read {name}.md and copy its key fact into out.txt."},
        {"role": "assistant", "content": json.dumps({"tool": "read_file", "args": {"path": f"{name}.md"}})},
        {"role": "user", "content": f"Tool result: Growth was {pct}% this quarter."},
        {"role": "assistant", "content": json.dumps(
            {"tool": "write_file", "args": {"path": "out.txt", "content": f"Growth was {pct}% this quarter."}})},
        {"role": "user", "content": "Tool result: wrote file"},
        {"role": "assistant", "content": json.dumps({"tool": "finish", "args": {"answer": "done"}})},
    ]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sft.jsonl")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    gens = [calc_example, file_example]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i in range(args.n):
            f.write(json.dumps(gens[i % len(gens)](rng)) + "\n")
    print(f"wrote {args.n} examples to {args.out}")
