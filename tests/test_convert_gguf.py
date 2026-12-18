import importlib.util
import json
import struct
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "convert_gguf",
    Path(__file__).resolve().parents[1] / "scripts" / "convert_gguf.py")
convert_gguf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(convert_gguf)


def test_plan_shape():
    steps = convert_gguf.plan(Path("models/merged"), Path("models/gguf"),
                              "lora_p", Path("/opt/llama.cpp"))
    assert [s["step"] for s in steps] == [
        "convert", "quantize-Q8_0", "quantize-Q4_K_M", "verify"]
    assert steps[0]["output"].endswith("lora_p-f16.gguf")
    assert steps[1]["cmd"][-1] == "Q8_0"
    assert steps[2]["cmd"][-1] == "Q4_K_M"


def test_inspect_multimodal(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {"vocab_size": 262144, "hidden_size": 2560},
        "vision_config": {},
    }))
    (tmp_path / "model.safetensors").write_bytes(b"x")
    info = convert_gguf.inspect_config(tmp_path)
    assert info["multimodal"] is True
    assert info["vocab_size"] == 262144
    assert "warning" in info


def test_inspect_missing_dir():
    info = convert_gguf.inspect_config(Path("/nonexistent/merged"))
    assert info["exists"] is False and "error" in info


def test_verify_gguf_header(tmp_path):
    p = tmp_path / "m-Q8_0.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<I", 3) + b"\x00" * 64)
    v = convert_gguf.verify_gguf(p)
    assert v["magic_ok"] and v["gguf_version"] == 3 and v["bytes"] == 72
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 16)
    assert convert_gguf.verify_gguf(bad)["magic_ok"] is False


def test_dry_run_main(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "convert_gguf.py", "--model-dir", "/nonexistent/merged",
        "--group", "lora_p", "--dry-run"])
    assert convert_gguf.main() == 0
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report["dry_run"] is True
    assert "gaps" in out.err  # missing model/tools reported, not hidden
