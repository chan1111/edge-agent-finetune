import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from edge_agent.eval import run_eval
from edge_agent.tools import ToolError, calculate


def test_mock_eval_passes():
    result = run_eval(use_mock=True)
    assert result["success_rate"] == 1.0


def test_calculate():
    assert calculate(".", "(128*46)+17") == 5905


def test_calculate_rejects_code():
    try:
        calculate(".", "__import__('os').system('ls')")
        raise AssertionError("should have raised")
    except ToolError:
        pass


def test_tolerant_parser():
    from edge_agent.agent import _parse_call
    assert _parse_call('{"tool":"calculate","args":{"expression":"1+1"}}')[0] == "calculate"
    assert _parse_call('```json\n{"tool":"finish","args":{"answer":"x"}}\n```')[0] == "finish"
    assert _parse_call('Sure! {"tool":"read_file","args":{"path":"a.md"}} done')[0] == "read_file"
    assert _parse_call('{"tool":"write_file","args":{"path":"a.txt","content":"hi } there"}} extra')[0] == "write_file"
    assert _parse_call("no json here") is None
