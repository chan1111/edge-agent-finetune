"""Generate verified synthetic tool-calling trajectories for LoRA SFT.

Weighted toward the failure modes measured in the Phase 0 baseline
(2026-12-15, docs/BASELINE_FAILURES.md) and the two axes added after it:

- format_long_write (30%): long content with quotes, newlines, braces and
  markdown embedded in strict-JSON write_file calls; strict-JSON finish.
- error_recovery   (25%): first obvious action fails (missing file,
  directory path, unsupported expression, empty file); recover, don't repeat.
- state_tracking   (25%): multi-file / multi-step tasks, each file read at
  most once, intermediate values carried to the end.
- core             (20%): plain calculate / read-write / list tasks.

Every trajectory is verified before it is kept: the assistant tool calls
are replayed against the real sandboxed tools in a temp workdir seeded with
the example's ``setup`` files, and the generated "Tool result:" messages
must match what the tools actually return. Examples that fail replay are
dropped. Names and values are randomized and deliberately disjoint from the
eval tasks (src/edge_agent/tasks_v2.py) to avoid train/eval contamination.

Output JSONL: {"category", "setup", "messages"} per line. Trainers should
use ``messages`` only; ``setup`` is kept for reproducibility/replay.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edge_agent.agent import SYSTEM  # noqa: E402
from edge_agent.tools import TOOLS, ToolError  # noqa: E402

SYSTEM_MSG = SYSTEM.format(tools=", ".join(TOOLS))

WORDS = ["latency", "throughput", "cache", "batch", "kernel", "memory",
         "quantization", "scheduler", "pipeline", "checkpoint", "token",
         "embedding", "inference", "bandwidth", "occupancy", "prefill"]
NAMES = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "theta",
         "lambda", "vector", "matrix", "tensor", "scalar", "buffer"]


def call(tool: str, **args) -> str:
    return json.dumps({"tool": tool, "args": args}, ensure_ascii=False)


def trajectory(task: str, turns: list[tuple[str, str | None]]) -> list[dict]:
    """turns: (assistant_json, tool_result_or_None_for_finish)"""
    msgs = [{"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": task}]
    for assistant, result in turns:
        msgs.append({"role": "assistant", "content": assistant})
        if result is not None:
            msgs.append({"role": "user", "content": f"Tool result: {result}"})
    return msgs


def long_content(rng: random.Random) -> str:
    w = rng.sample(WORDS, 4)
    n = rng.randint(3, 97)
    lines = [
        f"# {w[0].title()} report",
        "",
        f'The {w[1]} improved by {n}% after tuning the {w[2]}.',
        f'Config used: {{"batch": {rng.choice([1, 4, 8, 16])}, "mode": "fast"}}',
        f'Note: "do not" re-read the {w[3]} file; the value is already known.',
        f"Path reference: C:\\data\\{w[0]}\\run-{n}.log",
        "",
        f"- next step: profile {w[1]} again",
        f"- owner: team-{rng.randint(2, 9)}",
    ]
    return "\n".join(lines)


def gen_format_long_write(rng: random.Random) -> dict:
    name = rng.choice(NAMES)
    content = long_content(rng)
    path = rng.choice([f"out/{name}.md", f"{name}-report.md",
                       f"docs/{name}/summary.md"])
    task = rng.choice([
        f"Write the following report to {path} exactly as given, then finish.\n---\n{content}",
        f"Save this text into {path} without changing it, then finish with 'done'.\n---\n{content}",
    ])
    turns = [(call("write_file", path=path, content=content),
              f"wrote {len(content)} chars to {path}"),
             (call("finish", answer="done"), None)]
    return {"category": "format_long_write", "setup": {},
            "messages": trajectory(task, turns)}


def gen_error_recovery(rng: random.Random) -> dict:
    kind = rng.choice(["missing", "directory", "expression", "empty"])
    name = rng.choice(NAMES)
    val = rng.randint(11, 999)
    if kind == "missing":
        setup = {f"data/{name}.txt": f"{name} value: {val}"}
        task = (f"Read {name}.md and write its content into result.txt. "
                "If it does not exist, find the actual file first.")
        turns = [(call("read_file", path=f"{name}.md"),
                  f"ERROR: not found: {name}.md"),
                 (call("list_files", pattern="data/*"), f"['data/{name}.txt']"),
                 (call("read_file", path=f"data/{name}.txt"),
                  f"{name} value: {val}"),
                 (call("write_file", path="result.txt",
                       content=f"{name} value: {val}"),
                  f"wrote {len(f'{name} value: {val}')} chars to result.txt"),
                 (call("finish", answer="done"), None)]
    elif kind == "directory":
        setup = {f"{name}/info.txt": f"status: {val}"}
        task = f"Read {name} and copy what you find into copy.txt."
        turns = [(call("read_file", path=name), f"ERROR: not found: {name}"),
                 (call("list_files", pattern=f"{name}/*"),
                  f"['{name}/info.txt']"),
                 (call("read_file", path=f"{name}/info.txt"), f"status: {val}"),
                 (call("write_file", path="copy.txt", content=f"status: {val}"),
                  f"wrote {len(f'status: {val}')} chars to copy.txt"),
                 (call("finish", answer="done"), None)]
    elif kind == "expression":
        root = rng.choice([9, 11, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23])
        add = rng.randint(2, 40)
        setup = {}
        task = (f"Compute sqrt({root * root}) + {add} with the calculate tool "
                "and finish with the number.")
        turns = [(call("calculate", expression=f"sqrt({root * root})+{add}"),
                  f"ERROR: unsupported expression: sqrt({root * root})+{add}"),
                 (call("calculate", expression=f"{root}+{add}"),
                  str(root + add)),
                 (call("finish", answer=str(root + add)), None)]
    else:  # empty
        setup = {f"{name}.txt": "", f"backup-{name}.txt": f"the value is {val}"}
        task = (f"Read {name}.txt; if it is empty, read backup-{name}.txt "
                "instead and write its content into result.txt.")
        turns = [(call("read_file", path=f"{name}.txt"), ""),
                 (call("read_file", path=f"backup-{name}.txt"),
                  f"the value is {val}"),
                 (call("write_file", path="result.txt",
                       content=f"the value is {val}"),
                  f"wrote {len(f'the value is {val}')} chars to result.txt"),
                 (call("finish", answer="done"), None)]
    return {"category": "error_recovery", "setup": setup,
            "messages": trajectory(task, turns)}


def gen_state_tracking(rng: random.Random) -> dict:
    kind = rng.choice(["two_files", "chain", "merge"])
    a, b = rng.sample(NAMES, 2)
    va, vb = rng.randint(3, 400), rng.randint(3, 400)
    if kind == "two_files":
        setup = {f"{a}.txt": f"{a}={va}", f"{b}.txt": f"{b}={vb}"}
        task = (f"Read {a}.txt and {b}.txt, add the two numbers with "
                "calculate, and write the sum to total.txt. "
                "Read each file at most once.")
        turns = [(call("read_file", path=f"{a}.txt"), f"{a}={va}"),
                 (call("read_file", path=f"{b}.txt"), f"{b}={vb}"),
                 (call("calculate", expression=f"{va}+{vb}"),
                  str(va + vb)),
                 (call("write_file", path="total.txt", content=str(va + vb)),
                  f"wrote {len(str(va + vb))} chars to total.txt"),
                 (call("finish", answer=str(va + vb)), None)]
    elif kind == "chain":
        mult, add = rng.randint(2, 9), rng.randint(1, 50)
        result = va * mult + add
        setup = {f"{a}.txt": f"{a}={va}"}
        task = (f"Read {a}.txt, compute {a}*{mult}+{add}, write the result "
                "to result.txt and finish with it. "
                "Do not re-read files you already read.")
        turns = [(call("read_file", path=f"{a}.txt"), f"{a}={va}"),
                 (call("calculate", expression=f"{va}*{mult}+{add}"),
                  str(result)),
                 (call("write_file", path="result.txt", content=str(result)),
                  f"wrote {len(str(result))} chars to result.txt"),
                 (call("finish", answer=str(result)), None)]
    else:
        setup = {f"{a}.txt": f"first-{va}", f"{b}.txt": f"second-{vb}"}
        merged = f"first-{va} second-{vb}"
        task = (f"Read {a}.txt and {b}.txt, then write both contents, "
                "in order separated by a space, into combined.txt.")
        turns = [(call("read_file", path=f"{a}.txt"), f"first-{va}"),
                 (call("read_file", path=f"{b}.txt"), f"second-{vb}"),
                 (call("write_file", path="combined.txt", content=merged),
                  f"wrote {len(merged)} chars to combined.txt"),
                 (call("finish", answer="done"), None)]
    return {"category": "state_tracking", "setup": setup,
            "messages": trajectory(task, turns)}


def gen_core(rng: random.Random) -> dict:
    kind = rng.choice(["calc", "read_write", "list"])
    name = rng.choice(NAMES)
    if kind == "calc":
        a, b, c = rng.randint(11, 999), rng.randint(3, 97), rng.randint(1, 500)
        expr = f"({a}*{b})+{c}"
        setup = {}
        task = f"Compute {expr} using the calculate tool and finish with the number."
        turns = [(call("calculate", expression=expr), str(a * b + c)),
                 (call("finish", answer=str(a * b + c)), None)]
    elif kind == "read_write":
        pct = rng.randint(2, 60)
        fact = f"{name} grew {pct}% this quarter."
        setup = {f"{name}.md": fact}
        task = f"Read {name}.md and copy its content into out.txt."
        turns = [(call("read_file", path=f"{name}.md"), fact),
                 (call("write_file", path="out.txt", content=fact),
                  f"wrote {len(fact)} chars to out.txt"),
                 (call("finish", answer="done"), None)]
    else:
        files = sorted(f"{w}.txt" for w in rng.sample(WORDS, 3))
        setup = {f: "x" for f in files}
        task = "List the files here and finish with their names."
        turns = [(call("list_files", pattern="*"), str(files)),
                 (call("finish", answer=", ".join(files)), None)]
    return {"category": "core", "setup": setup,
            "messages": trajectory(task, turns)}


GENERATORS = [
    (gen_format_long_write, 0.30),
    (gen_error_recovery, 0.25),
    (gen_state_tracking, 0.25),
    (gen_core, 0.20),
]


def verify(example: dict) -> bool:
    """Replay assistant tool calls in a seeded sandbox; tool results must
    match the generated messages exactly, and the trajectory must finish."""
    msgs = example["messages"]
    with tempfile.TemporaryDirectory() as wd:
        for rel, content in example["setup"].items():
            p = Path(wd) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        i = 2  # skip system + task
        while i < len(msgs):
            if msgs[i]["role"] != "assistant":
                return False
            try:
                obj = json.loads(msgs[i]["content"])
            except json.JSONDecodeError:
                return False
            name, args = obj.get("tool"), obj.get("args", {})
            if name == "finish":
                return i == len(msgs) - 1 and bool(str(args.get("answer", "")))
            if name not in TOOLS or i + 1 >= len(msgs):
                return False
            try:
                result = str(TOOLS[name](workdir=wd, **args))[:2000]
            except (ToolError, TypeError, KeyError) as e:
                result = f"ERROR: {e}"
            if msgs[i + 1] != {"role": "user",
                               "content": f"Tool result: {result}"}:
                return False
            i += 2
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sft.jsonl")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    gens = [g for g, _ in GENERATORS]
    weights = [w for _, w in GENERATORS]

    kept, seen, dropped = [], set(), 0
    attempts = 0
    while len(kept) < args.n and attempts < args.n * 20:
        attempts += 1
        ex = rng.choices(gens, weights)[0](rng)
        key = json.dumps(ex["messages"], ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        if verify(ex):
            kept.append(ex)
        else:
            dropped += 1
    rng.shuffle(kept)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for ex in kept:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    counts = Counter(ex["category"] for ex in kept)
    print(f"wrote {len(kept)} verified examples to {out} "
          f"({dropped} dropped by replay, {attempts} attempts)")
    for cat in sorted(counts):
        print(f"  {cat}: {counts[cat]} ({counts[cat] / len(kept):.1%})")


if __name__ == "__main__":
    main()
