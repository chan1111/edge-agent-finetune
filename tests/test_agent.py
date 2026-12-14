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
