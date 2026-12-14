"""Agent loop: local LLM + schema-validated sandboxed tools."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .tools import TOOLS, ToolError


class Model(Protocol):
    def generate(self, messages: list[dict]) -> str: ...


@dataclass
class Step:
    tool: str
    args: dict
    ok: bool
    detail: str
    latency_ms: float


@dataclass
class Trace:
    task: str
    steps: list[Step] = field(default_factory=list)
    final: str = ""
    repairs: int = 0
    total_latency_ms: float = 0.0


SYSTEM = """You are an on-device agent. Respond with ONE JSON object per turn:
{{"tool": "<name>", "args": {{...}}}} to call a tool, or {{"tool": "finish", "args": {{"answer": "..."}}}} when done.
Available tools: {tools}"""


def run_task(model: Model, task: str, workdir: str, max_steps: int = 12) -> Trace:
    trace = Trace(task=task)
    messages = [
        {"role": "system", "content": SYSTEM.format(tools=", ".join(TOOLS))},
        {"role": "user", "content": task},
    ]
    start = time.perf_counter()
    for _ in range(max_steps):
        raw = model.generate(messages)
        call = _parse_call(raw)
        if call is None:
            if trace.repairs >= 1:
                trace.final = "FAILED: unparseable model output"
                break
            trace.repairs += 1
            messages.append({"role": "user", "content": "Invalid JSON. Reply with one JSON tool call only."})
            continue
        name, args = call
        if name == "finish":
            trace.final = str(args.get("answer", ""))
            break
        t0 = time.perf_counter()
        try:
            result = TOOLS[name](workdir=workdir, **args)
            ok, detail = True, str(result)[:2000]
        except (ToolError, TypeError, KeyError) as e:
            ok, detail = False, f"ERROR: {e}"
        trace.steps.append(Step(name, args, ok, detail, (time.perf_counter() - t0) * 1000))
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"Tool result: {detail}"})
    else:
        trace.final = "FAILED: max steps exceeded"
    trace.total_latency_ms = (time.perf_counter() - start) * 1000
    return trace


def _parse_call(raw: str) -> tuple[str, dict] | None:
    try:
        obj = json.loads(raw.strip().strip("`").removeprefix("json").strip())
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(obj, dict) or "tool" not in obj:
        return None
    args = obj.get("args", {})
    return str(obj["tool"]), args if isinstance(args, dict) else {}
