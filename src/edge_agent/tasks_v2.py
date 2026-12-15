"""Eval tasks v2: error recovery + state tracking axes (added 2026-12-15).

Each task: setup files, prompt, a mock script proving the task is solvable,
and a deterministic end-state check. Recovery tasks make the first obvious
action fail; state tasks punish re-reading files or forgetting intermediates.
"""
from __future__ import annotations

from pathlib import Path


def _read(path): return f'{{"tool":"read_file","args":{{"path":"{path}"}}}}'
def _write(path, content): return f'{{"tool":"write_file","args":{{"path":"{path}","content":"{content}"}}}}'
def _calc(expr): return f'{{"tool":"calculate","args":{{"expression":"{expr}"}}}}'
def _list(path="."): return f'{{"tool":"list_files","args":{{"pattern":"{path}/*"}}}}'
def _finish(ans): return f'{{"tool":"finish","args":{{"answer":"{ans}"}}}}'


def _file_has(wd, rel, needle):
    p = Path(wd) / rel
    return p.exists() and needle in p.read_text()


def _reads_of(trace, path):
    return sum(1 for s in trace.steps if s.tool == "read_file" and s.args.get("path") == path)


RECOVERY_TASKS = [
    {  # named file missing; real file discoverable via list
        "id": "recover-001", "axis": "error_recovery",
        "setup": {"data/report.txt": "Q3 revenue: 42"},
        "task": "Read report.md and write its content into out.txt. If it does not exist, find the actual report file first.",
        "script": [_read("report.md"), _list("data"), _read("data/report.txt"),
                   _write("out.txt", "Q3 revenue: 42"), _finish("done")],
        "check": lambda wd, tr: _file_has(wd, "out.txt", "42"),
    },
    {  # path is a directory, not a file
        "id": "recover-002", "axis": "error_recovery",
        "setup": {"notes/todo.txt": "ship it"},
        "task": "Read notes and copy what you find into copy.txt.",
        "script": [_read("notes"), _list("notes"), _read("notes/todo.txt"),
                   _write("copy.txt", "ship it"), _finish("done")],
        "check": lambda wd, tr: _file_has(wd, "copy.txt", "ship it"),
    },
    {  # invalid expression first, must simplify
        "id": "recover-003", "axis": "error_recovery",
        "setup": {},
        "task": "Compute sqrt(144) + 8 with the calculate tool and finish with the number. The tool only accepts + - * / and parentheses.",
        "script": [_calc("sqrt(144)+8"), _calc("12+8"), _finish("20")],
        "check": lambda wd, tr: "20" in tr.final,
    },
    {  # target dir missing for write; write to flat path instead
        "id": "recover-004", "axis": "error_recovery",
        "setup": {"input.txt": "hello"},
        "task": "Read input.txt and write its content to archive/2026/input.txt, creating directories if needed; if that fails, write to input-copy.txt.",
        "script": [_read("input.txt"), _write("archive/2026/input.txt", "hello"), _finish("done")],
        "check": lambda wd, tr: _file_has(wd, "archive/2026/input.txt", "hello")
        or _file_has(wd, "input-copy.txt", "hello"),
    },
    {  # empty file: must report emptiness, not invent content
        "id": "recover-005", "axis": "error_recovery",
        "setup": {"empty.txt": "", "real.txt": "the fact is 7"},
        "task": "Read empty.txt; if it is empty, read real.txt instead and write its fact into out.txt.",
        "script": [_read("empty.txt"), _read("real.txt"), _write("out.txt", "the fact is 7"), _finish("done")],
        "check": lambda wd, tr: _file_has(wd, "out.txt", "7"),
    },
]

STATE_TASKS = [
    {  # two files, combine, each read at most once
        "id": "state-001", "axis": "state_tracking",
        "setup": {"a.txt": "alpha=10", "b.txt": "beta=32"},
        "task": "Read a.txt and b.txt, add the two numbers with calculate, write the sum to total.txt.",
        "script": [_read("a.txt"), _read("b.txt"), _calc("10+32"), _write("total.txt", "42"), _finish("42")],
        "check": lambda wd, tr: _file_has(wd, "total.txt", "42")
        and _reads_of(tr, "a.txt") <= 1 and _reads_of(tr, "b.txt") <= 1,
    },
    {  # three-step chain, intermediate must be carried
        "id": "state-002", "axis": "state_tracking",
        "setup": {"price.txt": "price: 250", "qty.txt": "qty: 4"},
        "task": "Read price.txt and qty.txt, compute the total cost, then write 'total=<value>' to invoice.txt.",
        "script": [_read("price.txt"), _read("qty.txt"), _calc("250*4"),
                   _write("invoice.txt", "total=1000"), _finish("1000")],
        "check": lambda wd, tr: _file_has(wd, "invoice.txt", "total=1000"),
    },
    {  # list then read only the relevant file, once
        "id": "state-003", "axis": "state_tracking",
        "setup": {"docs/x.md": "x", "docs/target.md": "secret=99", "docs/y.md": "y"},
        "task": "In docs/, find target.md, read it once, and write the secret value to secret.txt.",
        "script": [_list("docs"), _read("docs/target.md"), _write("secret.txt", "99"), _finish("99")],
        "check": lambda wd, tr: _file_has(wd, "secret.txt", "99")
        and _reads_of(tr, "docs/target.md") <= 1,
    },
    {  # sequential updates to same file must not lose earlier content
        "id": "state-004", "axis": "state_tracking",
        "setup": {"one.txt": "first", "two.txt": "second"},
        "task": "Read one.txt and two.txt, then write both words, in order, into combined.txt.",
        "script": [_read("one.txt"), _read("two.txt"),
                   _write("combined.txt", "first second"), _finish("done")],
        "check": lambda wd, tr: _file_has(wd, "combined.txt", "first")
        and _file_has(wd, "combined.txt", "second"),
    },
    {  # long chain: read, calc, write, read back is NOT needed
        "id": "state-005", "axis": "state_tracking",
        "setup": {"n.txt": "n=17"},
        "task": "Read n.txt, compute n*3+1, write the result to result.txt and finish with it. Do not re-read files you already read.",
        "script": [_read("n.txt"), _calc("17*3+1"), _write("result.txt", "52"), _finish("52")],
        "check": lambda wd, tr: _file_has(wd, "result.txt", "52") and _reads_of(tr, "n.txt") <= 1,
    },
]

TASKS_V2 = RECOVERY_TASKS + STATE_TASKS
