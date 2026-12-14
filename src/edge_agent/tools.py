"""Sandboxed tools. All file access is confined to the task workdir."""
from __future__ import annotations

import ast
import operator
from pathlib import Path


class ToolError(Exception):
    pass


def _safe_path(workdir: str, rel: str) -> Path:
    base = Path(workdir).resolve()
    p = (base / rel).resolve()
    if base != p and base not in p.parents:
        raise ToolError(f"path escapes sandbox: {rel}")
    return p


def list_files(workdir: str, pattern: str = "*") -> list[str]:
    return sorted(str(p.relative_to(Path(workdir))) for p in Path(workdir).rglob(pattern) if p.is_file())


def read_file(workdir: str, path: str) -> str:
    p = _safe_path(workdir, path)
    if not p.is_file():
        raise ToolError(f"not found: {path}")
    return p.read_text(encoding="utf-8")


def write_file(workdir: str, path: str, content: str) -> str:
    p = _safe_path(workdir, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} chars to {path}"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculate(workdir: str, expression: str) -> float:
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ToolError(f"unsupported expression: {expression}")
    return ev(ast.parse(expression, mode="eval").body)


TOOLS = {"list_files": list_files, "read_file": read_file,
         "write_file": write_file, "calculate": calculate}
