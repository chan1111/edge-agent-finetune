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
    raw_outputs: list[str] = field(default_factory=list)  # every model reply, verbatim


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
        trace.raw_outputs.append(raw)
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
    """Tolerant parse: accept bare JSON, fenced JSON, or JSON embedded in prose.

    Small models frequently wrap tool calls in prose or fences; strict
    parsing would count those as failures even when the call is right.
    unparseable output after correct tool choices, so the harness now
    extracts the first balanced {...} object instead of demanding the
    whole reply be JSON. Strictness is measured separately via
    tool-call validity; the agent loop should not die on prose wrapping.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    candidates = [text]
    start = text.find("{")
    if start > 0:
        candidates.append(text[start:])
    for cand in candidates:
        obj = _loads_balanced(cand)
        if isinstance(obj, dict) and "tool" in obj:
            args = obj.get("args", {})
            return str(obj["tool"]), args if isinstance(args, dict) else {}
    return None


def _loads_balanced(text: str):
    """json.loads, retrying with progressively shorter prefixes ending at }."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[: i + 1])
                except json.JSONDecodeError:
                    return None
    return None
