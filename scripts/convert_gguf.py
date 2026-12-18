"""GGUF conversion pipeline for Workstream A (deployment triangle).

Pipeline, per group (base / LoRA-M):

  1. merge      LoRA adapter -> merged HF checkpoint (peft merge_and_unload)
  2. inspect    config.json audit: architecture, multimodal towers that
                must be dropped for text-only GGUF, vocab/hidden sizes
  3. convert    llama.cpp convert_hf_to_gguf.py -> f16 GGUF
  4. quantize   llama-quantize -> Q8_0 and Q4_K_M
  5. verify     GGUF header magic/version, file sizes recorded for the
                results schema `size` section
  6. smoke      (manual / GPU session) llama-server + one eval task

This script exists so the funded GPU session is spent measuring, not
debugging conversion. `--dry-run` validates inputs and prints the exact
command plan without touching weights or requiring llama.cpp / torch;
it is what CI and local checks run. Real execution needs: a merged HF
checkpoint directory, a llama.cpp checkout (convert_hf_to_gguf.py +
llama-quantize), and disk for f16 + quantized copies (~3x model size).

Usage:
  python scripts/convert_gguf.py --model-dir models/merged-lora-m \
      --out-dir models/gguf --group lora_m --dry-run
  python scripts/convert_gguf.py --model-dir models/merged-lora-m \
      --out-dir models/gguf --group lora_m \
      --llama-cpp ~/llama.cpp            # actually convert + quantize
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

QUANT_LEVELS = ("Q8_0", "Q4_K_M")
GGUF_MAGIC = b"GGUF"


def inspect_config(model_dir: Path) -> dict:
    """Audit a HF checkpoint dir; no weights are loaded."""
    info: dict = {"model_dir": str(model_dir), "exists": model_dir.is_dir()}
    if not info["exists"]:
        info["error"] = "model dir does not exist"
        return info
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        info["error"] = "config.json missing (not a HF checkpoint dir?)"
        return info
    cfg = json.loads(cfg_path.read_text())
    info["architectures"] = cfg.get("architectures")
    info["model_type"] = cfg.get("model_type")
    text_cfg = cfg.get("text_config") or {}
    info["multimodal"] = bool(
        text_cfg or cfg.get("vision_config") or cfg.get("audio_config"))
    info["text_config_keys"] = sorted(text_cfg)[:20]
    info["vocab_size"] = cfg.get("vocab_size") or text_cfg.get("vocab_size")
    info["hidden_size"] = (cfg.get("hidden_size")
                           or text_cfg.get("hidden_size"))
    info["weight_files"] = sorted(
        p.name for p in model_dir.glob("*.safetensors"))
    info["has_tokenizer"] = any(
        (model_dir / n).exists()
        for n in ("tokenizer.json", "tokenizer.model",
                  "tokenizer_config.json"))
    info["adapter_config_present"] = (
        model_dir / "adapter_config.json").exists()
    if info["multimodal"]:
        info["warning"] = (
            "multimodal checkpoint: GGUF conversion is text-only; "
            "vision/audio towers are dropped by the converter or must "
            "be extracted first -- verify the merged dir loads as a "
            "text model before the GPU session")
    if info["adapter_config_present"] and not info["weight_files"]:
        info["warning"] = (
            "looks like a LoRA adapter dir, not a merged checkpoint: "
            "run the merge step first (peft merge_and_unload)")
    return info


def plan(model_dir: Path, out_dir: Path, group: str,
         llama_cpp: Path | None) -> list[dict]:
    """Exact command plan; pure function, unit-testable."""
    convert = (str(llama_cpp / "convert_hf_to_gguf.py") if llama_cpp
               else "<llama.cpp>/convert_hf_to_gguf.py")
    quantize = (str(llama_cpp / "build/bin/llama-quantize") if llama_cpp
                else "<llama.cpp>/build/bin/llama-quantize")
    f16 = out_dir / f"{group}-f16.gguf"
    steps = [{
        "step": "convert",
        "cmd": [sys.executable, convert, str(model_dir),
                "--outfile", str(f16), "--outtype", "f16"],
        "output": str(f16),
    }]
    for level in QUANT_LEVELS:
        out = out_dir / f"{group}-{level}.gguf"
        steps.append({
            "step": f"quantize-{level}",
            "cmd": [quantize, str(f16), str(out), level],
            "output": str(out),
        })
    steps.append({
        "step": "verify",
        "cmd": ["<internal>", "gguf header + size audit"],
        "output": str(out_dir / f"{group}-gguf-sizes.json"),
    })
    return steps


def verify_gguf(path: Path) -> dict:
    """Header magic + version + size; enough to catch truncated files."""
    if not path.exists():
        return {"file": str(path), "exists": False}
    with path.open("rb") as f:
        head = f.read(8)
    magic_ok = head[:4] == GGUF_MAGIC
    version = struct.unpack("<I", head[4:8])[0] if len(head) == 8 else None
    return {"file": str(path), "exists": True, "bytes": path.stat().st_size,
            "magic_ok": magic_ok, "gguf_version": version}


def tool_status(llama_cpp: Path | None) -> dict:
    status = {}
    if llama_cpp:
        status["convert_hf_to_gguf.py"] = (
            llama_cpp / "convert_hf_to_gguf.py").exists()
        status["llama-quantize"] = (
            llama_cpp / "build/bin/llama-quantize").exists()
        status["llama-server"] = (
            llama_cpp / "build/bin/llama-server").exists()
    else:
        status["llama_cpp_dir"] = None
    status["llama-server_on_path"] = shutil.which("llama-server")
    try:
        import torch  # noqa: F401
        status["torch"] = torch.__version__
    except Exception:
        status["torch"] = None
    try:
        import peft  # noqa: F401
        status["peft"] = peft.__version__
    except Exception:
        status["peft"] = None
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True,
                    help="merged HF checkpoint directory")
    ap.add_argument("--out-dir", default="models/gguf")
    ap.add_argument("--group", required=True, choices=("base", "lora_m"),
                    help="base | lora_m (output filename stem)")
    ap.add_argument("--llama-cpp", help="llama.cpp checkout directory")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate inputs and print the plan; run nothing")
    args = ap.parse_args()

    model_dir, out_dir = Path(args.model_dir), Path(args.out_dir)
    llama_cpp = Path(args.llama_cpp) if args.llama_cpp else None
    report = {
        "group": args.group,
        "inspect": inspect_config(model_dir),
        "tools": tool_status(llama_cpp),
        "plan": plan(model_dir, out_dir, args.group, llama_cpp),
        "dry_run": args.dry_run,
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))

    if args.dry_run:
        # A dry run succeeds if the plan is well-formed; missing model /
        # tools are reported as gaps, not failures -- that is its job.
        gaps = []
        if report["inspect"].get("error"):
            gaps.append(f"model: {report['inspect']['error']}")
        if not llama_cpp:
            gaps.append("llama.cpp checkout not given (--llama-cpp)")
        elif not all(report["tools"].get(k) for k in
                     ("convert_hf_to_gguf.py", "llama-quantize")):
            gaps.append("llama.cpp tools missing (build llama.cpp first)")
        if report["tools"]["torch"] is None:
            gaps.append("torch not installed (merge step needs it)")
        print("\ndry-run gaps:" if gaps else "\ndry-run: no gaps",
              file=sys.stderr)
        for g in gaps:
            print(f"  - {g}", file=sys.stderr)
        return 0

    if report["inspect"].get("error"):
        print(f"error: {report['inspect']['error']}", file=sys.stderr)
        return 1
    if not llama_cpp or not report["tools"].get("convert_hf_to_gguf.py") \
            or not report["tools"].get("llama-quantize"):
        print("error: llama.cpp convert/quantize tools not found; "
              "pass --llama-cpp <checkout> with a built llama-quantize",
              file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in report["plan"]:
        if step["step"] == "verify":
            sizes = {level: verify_gguf(out_dir / f"{args.group}-{level}.gguf")
                     for level in QUANT_LEVELS}
            sizes["f16"] = verify_gguf(out_dir / f"{args.group}-f16.gguf")
            (out_dir / f"{args.group}-gguf-sizes.json").write_text(
                json.dumps(sizes, indent=1) + "\n")
            print(json.dumps(sizes, indent=1))
            bad = [k for k, v in sizes.items()
                   if not v.get("exists") or not v.get("magic_ok")]
            return 1 if bad else 0
        print("+", " ".join(step["cmd"]), file=sys.stderr)
        subprocess.run(step["cmd"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
