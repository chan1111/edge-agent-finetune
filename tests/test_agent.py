import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from edge_agent.agent import _parse_call, run_task
from edge_agent.tools import ToolError, calculate


class ScriptedModel:
    def __init__(self, script):
        self.script = list(script)

    def generate(self, messages):
        return self.script.pop(0)


def test_agent_loop_executes_tool_and_finishes(tmp_path):
    model = ScriptedModel([
        '{"tool":"calculate","args":{"expression":"(128*46)+17"}}',
        '{"tool":"finish","args":{"answer":"5905"}}',
    ])
    trace = run_task(model, "compute (128*46)+17", str(tmp_path))
    assert trace.final == "5905"
    assert [s.tool for s in trace.steps] == ["calculate"]
    assert trace.steps[0].ok


def test_calculate():
    assert calculate(".", "(128*46)+17") == 5905


def test_calculate_rejects_code():
    try:
        calculate(".", "__import__('os').system('ls')")
        raise AssertionError("should have raised")
    except ToolError:
        pass


def test_tolerant_parser():
    assert _parse_call('{"tool":"calculate","args":{"expression":"1+1"}}')[0] == "calculate"
    assert _parse_call('```json\n{"tool":"finish","args":{"answer":"x"}}\n```')[0] == "finish"
    assert _parse_call('Sure! {"tool":"read_file","args":{"path":"a.md"}} done')[0] == "read_file"
    assert _parse_call('{"tool":"write_file","args":{"path":"a.txt","content":"hi } there"}} extra')[0] == "write_file"
    assert _parse_call("no json here") is None
