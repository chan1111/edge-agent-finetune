#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a single-file bf16 base model, on CPU.

Stdlib + numpy only (no torch, no safetensors package): the safetensors
container format is parsed/written directly.

Built for google/gemma-4-E4B-it (single model.safetensors, all BF16) plus a
PEFT adapter dir (adapter_config.json + adapter_model.safetensors) whose keys
look like

    base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight
    base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight

which map to the base tensor

    model.language_model.layers.0.self_attn.q_proj.weight

Math, per target tensor, in row blocks so peak memory stays bounded:

    W' = bf16_RNE( f32(W) + (alpha / r) * (B @ A) )

For this project r=16, alpha=32, scaling=2. Non-target tensors are copied
byte-for-byte from the base file. Config/tokenizer sidecar files are copied
from the base dir; adapter files are not. MERGE_INFO.json records provenance
(including sha256 of base, adapter, and merged weights).

Output is written to a sibling temp dir and renamed into place only after
everything succeeds; a failure leaves no partial output dir. An existing
output dir is never overwritten.

Usage:
    python3 merge_local.py --base-dir models/gemma-base \
        --adapter-dir adapters/lora_m --out-dir merged/lora_m --dry-run
    python3 merge_local.py --base-dir models/gemma-base \
        --adapter-dir adapters/lora_m --out-dir merged/lora_m
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Byte width per safetensors dtype, for offset validation / byte-copy.
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F32": 4, "I32": 4, "U32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}
# Adapter dtypes we can upcast to f32 exactly.
ADAPTER_DTYPES = {"F32", "F16", "BF16"}

# Sidecar files copied from the base dir when present. config.json is required.
SIDECAR_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "processor_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "LICENSE",
    "NOTICE",
]

ADAPTER_KEY_RE = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")

COPY_CHUNK = 8 * 1024 * 1024


class MergeError(Exception):
    pass


def _no_dup_object(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise MergeError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def read_safetensors_header(path: Path):
    """Return (header dict in file order, data_start offset, file size)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise MergeError(f"{path}: too small to be safetensors")
        (header_len,) = struct.unpack("<Q", raw)
        if header_len <= 0 or 8 + header_len > size:
            raise MergeError(f"{path}: implausible header length {header_len}")
        header_bytes = f.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"),
                            object_pairs_hook=_no_dup_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise MergeError(f"{path}: bad header JSON: {e}") from e
    if not isinstance(header, dict):
        raise MergeError(f"{path}: header is not a JSON object")
    data_start = 8 + header_len
    data_len = size - data_start
    for name, info in header.items():
        if name == "__metadata__":
            if not isinstance(info, dict):
                raise MergeError(f"{path}: __metadata__ is not an object")
            continue
        try:
            dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        except (TypeError, KeyError) as e:
            raise MergeError(f"{path}: tensor {name!r} missing dtype/shape/data_offsets") from e
        if dtype not in DTYPE_BYTES:
            raise MergeError(f"{path}: tensor {name!r} unknown dtype {dtype!r}")
        if not isinstance(shape, list) or not all(
                isinstance(d, int) and d >= 0 for d in shape):
            raise MergeError(f"{path}: tensor {name!r} bad shape {shape!r}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(o, int) for o in offsets)):
            raise MergeError(f"{path}: tensor {name!r} bad data_offsets {offsets!r}")
        begin, end = offsets
        numel = 1
        for d in shape:
            numel *= d
        if not (0 <= begin <= end <= data_len):
            raise MergeError(
                f"{path}: tensor {name!r} offsets {offsets} outside data "
                f"section of {data_len} bytes")
        if end - begin != numel * DTYPE_BYTES[dtype]:
            raise MergeError(
                f"{path}: tensor {name!r} byte length {end - begin} != "
                f"shape {shape} x {dtype}")
    return header, data_start, size


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(COPY_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """uint16 bf16 bit patterns -> float32 (exact)."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    """float32 -> uint16 bf16 bit patterns, round-to-nearest-even.

    NaN inputs become a quiet NaN with the sign preserved (payload dropped),
    matching the usual hardware conversion.
    """
    bits = x.astype(np.float32, copy=False).view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    rounded = (bits + rounding_bias) >> 16
    nan_mask = np.isnan(x)
    if nan_mask.any():
        sign = ((bits >> 16) & np.uint32(0x8000))
        rounded = np.where(nan_mask, sign | np.uint32(0x7FC0), rounded)
    return rounded.astype(np.uint16)


def load_adapter_tensor(f, data_start: int, info: dict) -> np.ndarray:
    """Read one adapter tensor as a float32 numpy array."""
    begin, end = info["data_offsets"]
    f.seek(data_start + begin)
    raw = f.read(end - begin)
    if len(raw) != end - begin:
        raise MergeError("short read on adapter file")
    dtype, shape = info["dtype"], info["shape"]
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4")
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "BF16":
        arr = bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
    else:
        raise MergeError(f"unsupported adapter dtype {dtype!r}")
    return arr.reshape(shape).copy()


def plan_merge(base_header: dict, adapter_header: dict, adapter_config: dict,
               expected_pairs):
    """Validate the adapter<->base key mapping. Returns (pairs, scaling).

    pairs: {base_tensor_name: (a_key, b_key)}. Hard-fails on any mismatch:
    unknown adapter keys, unpaired A/B, missing base tensor, wrong shapes,
    non-BF16 or non-2D target, target module not in adapter target_modules.
    """
    for flag in ("use_dora", "fan_in_fan_out"):
        if adapter_config.get(flag):
            raise MergeError(f"adapter_config {flag}=true is not supported")
    if adapter_config.get("bias") not in (None, "none"):
        raise MergeError(f"adapter_config bias={adapter_config.get('bias')!r} "
                         "is not supported (expected 'none')")
    r = adapter_config.get("r")
    alpha = adapter_config.get("lora_alpha")
    if not isinstance(r, int) or r <= 0:
        raise MergeError(f"adapter_config r={r!r} is not a positive int")
    if not isinstance(alpha, (int, float)) or alpha <= 0:
        raise MergeError(f"adapter_config lora_alpha={alpha!r} is not positive")
    if adapter_config.get("use_rslora"):
        scaling = alpha / (r ** 0.5)
    else:
        scaling = alpha / r
    rank_pattern = adapter_config.get("rank_pattern") or {}
    alpha_pattern = adapter_config.get("alpha_pattern") or {}
    if rank_pattern or alpha_pattern:
        raise MergeError("rank_pattern/alpha_pattern adapters are not supported")

    target_modules = adapter_config.get("target_modules")
    if isinstance(target_modules, str):
        target_modules = [target_modules]

    halves = {}  # base tensor name -> {"A": key, "B": key}
    for key in adapter_header:
        if key == "__metadata__":
            continue
        m = ADAPTER_KEY_RE.match(key)
        if not m:
            raise MergeError(f"unrecognized adapter tensor key: {key!r}")
        base_name = m.group(1) + ".weight"
        halves.setdefault(base_name, {})[m.group(2)] = key

    if not halves:
        raise MergeError("adapter contains no LoRA tensors")
    if expected_pairs is not None and len(halves) != expected_pairs:
        raise MergeError(f"expected {expected_pairs} LoRA pairs, "
                         f"found {len(halves)}")

    pairs = {}
    for base_name, ab in sorted(halves.items()):
        if set(ab) != {"A", "B"}:
            raise MergeError(f"{base_name}: unpaired LoRA tensors {sorted(ab)}")
        if base_name not in base_header:
            raise MergeError(f"adapter target not in base model: {base_name}")
        base_info = base_header[base_name]
        if base_info["dtype"] != "BF16":
            raise MergeError(f"{base_name}: base dtype {base_info['dtype']} != BF16")
        if len(base_info["shape"]) != 2:
            raise MergeError(f"{base_name}: base shape {base_info['shape']} is not 2D")
        out_features, in_features = base_info["shape"]
        a_info, b_info = adapter_header[ab["A"]], adapter_header[ab["B"]]
        for label, info in (("A", a_info), ("B", b_info)):
            if info["dtype"] not in ADAPTER_DTYPES:
                raise MergeError(f"{ab[label]}: dtype {info['dtype']} not in "
                                 f"{sorted(ADAPTER_DTYPES)}")
        if a_info["shape"] != [r, in_features]:
            raise MergeError(f"{ab['A']}: shape {a_info['shape']} != "
                             f"[r={r}, in={in_features}] for {base_name}")
        if b_info["shape"] != [out_features, r]:
            raise MergeError(f"{ab['B']}: shape {b_info['shape']} != "
                             f"[out={out_features}, r={r}] for {base_name}")
        if target_modules:
            module = base_name[: -len(".weight")].rsplit(".", 1)[-1]
            if module not in target_modules:
                raise MergeError(f"{base_name}: module {module!r} not in "
                                 f"adapter target_modules {target_modules}")
        pairs[base_name] = (ab["A"], ab["B"])
    return pairs, scaling, r, alpha


class HashingWriter:
    def __init__(self, f):
        self.f = f
        self.h = hashlib.sha256()
        self.n = 0

    def write(self, data: bytes):
        self.f.write(data)
        self.h.update(data)
        self.n += len(data)


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path, *,
          dry_run: bool, expected_pairs, block_elems: int, hash_inputs: bool):
    base_weights = base_dir / "model.safetensors"
    adapter_weights = adapter_dir / "adapter_model.safetensors"
    adapter_config_path = adapter_dir / "adapter_config.json"
    for p in (base_weights, adapter_weights, adapter_config_path,
              base_dir / "config.json"):
        if not p.is_file():
            raise MergeError(f"missing required file: {p}")
    if (base_dir / "model.safetensors.index.json").exists():
        raise MergeError("sharded base model (model.safetensors.index.json) "
                         "is not supported; expected a single model.safetensors")

    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"),
                                object_pairs_hook=_no_dup_object)
    base_header, base_data_start, base_size = read_safetensors_header(base_weights)
    adapter_header, adapter_data_start, adapter_size = \
        read_safetensors_header(adapter_weights)
    pairs, scaling, r, alpha = plan_merge(base_header, adapter_header,
                                          adapter_config, expected_pairs)
    base_tensors = [k for k in base_header if k != "__metadata__"]
    sidecars = [name for name in SIDECAR_FILES if (base_dir / name).is_file()]

    print(f"base:    {base_weights} ({base_size} bytes, "
          f"{len(base_tensors)} tensors)")
    print(f"adapter: {adapter_weights} ({adapter_size} bytes, "
          f"{len(pairs)} LoRA pairs, r={r}, alpha={alpha}, scaling={scaling})")
    print(f"targets: {len(pairs)} merged, "
          f"{len(base_tensors) - len(pairs)} byte-copied")
    print(f"sidecars to copy: {sidecars}")
    if dry_run:
        for name in sorted(pairs):
            print(f"  merge {pairs[name][0]} + {pairs[name][1]} -> {name} "
                  f"{base_header[name]['shape']}")
        print("dry-run: key mapping OK, nothing written")
        return

    if out_dir.exists():
        raise MergeError(f"output dir already exists, refusing to overwrite: "
                         f"{out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f"{out_dir.name}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        raise MergeError(f"temp dir already exists: {tmp_dir}")
    tmp_dir.mkdir()

    try:
        # Output header: same tensor order/dtype/shape as base, fresh
        # sequential offsets. __metadata__ carried over verbatim.
        out_header = {}
        if "__metadata__" in base_header:
            out_header["__metadata__"] = base_header["__metadata__"]
        offset = 0
        for name in base_tensors:
            info = base_header[name]
            length = info["data_offsets"][1] - info["data_offsets"][0]
            out_header[name] = {"dtype": info["dtype"], "shape": info["shape"],
                                "data_offsets": [offset, offset + length]}
            offset += length
        header_json = json.dumps(out_header, separators=(",", ":")).encode()
        header_json += b" " * (-len(header_json) % 8)  # pad to 8-byte multiple

        out_weights = tmp_dir / "model.safetensors"
        merged = 0
        with open(base_weights, "rb") as bf, \
                open(adapter_weights, "rb") as af, \
                open(out_weights, "wb") as of:
            w = HashingWriter(of)
            w.write(struct.pack("<Q", len(header_json)))
            w.write(header_json)
            for name in base_tensors:
                info = base_header[name]
                begin, end = info["data_offsets"]
                if name not in pairs:
                    bf.seek(base_data_start + begin)
                    remaining = end - begin
                    while remaining:
                        chunk = bf.read(min(COPY_CHUNK, remaining))
                        if not chunk:
                            raise MergeError(f"short read copying {name}")
                        w.write(chunk)
                        remaining -= len(chunk)
                    continue
                a_key, b_key = pairs[name]
                a = load_adapter_tensor(af, adapter_data_start,
                                        adapter_header[a_key])   # [r, in] f32
                b = load_adapter_tensor(af, adapter_data_start,
                                        adapter_header[b_key])   # [out, r] f32
                out_features, in_features = info["shape"]
                rows_per_block = max(1, min(out_features,
                                            block_elems // max(1, in_features)))
                scale32 = np.float32(scaling)
                for row0 in range(0, out_features, rows_per_block):
                    row1 = min(out_features, row0 + rows_per_block)
                    bf.seek(base_data_start + begin + row0 * in_features * 2)
                    raw = bf.read((row1 - row0) * in_features * 2)
                    if len(raw) != (row1 - row0) * in_features * 2:
                        raise MergeError(f"short read on {name} rows {row0}:{row1}")
                    w_block = bf16_to_f32(
                        np.frombuffer(raw, dtype="<u2").reshape(row1 - row0,
                                                                 in_features))
                    delta = (b[row0:row1] @ a) * scale32
                    merged_block = f32_to_bf16_rne(w_block + delta)
                    w.write(merged_block.astype("<u2").tobytes())
                merged += 1
                if merged % 32 == 0 or merged == len(pairs):
                    print(f"  merged {merged}/{len(pairs)} target tensors")
            of.flush()
            os.fsync(of.fileno())
        out_sha256, out_size = w.h.hexdigest(), w.n

        for name in sidecars:
            shutil.copyfile(base_dir / name, tmp_dir / name)

        info = {
            "base_model": adapter_config.get("base_model_name_or_path"),
            "base_dir": str(base_dir),
            "adapter_dir": str(adapter_dir),
            "merged_utc": datetime.now(timezone.utc).isoformat(),
            "math": "W' = bf16_RNE(f32(W) + (alpha/r) * (B @ A))",
            "lora_r": r,
            "lora_alpha": alpha,
            "scaling": scaling,
            "adapter_pairs": len(pairs),
            "base_tensors": len(base_tensors),
            "merged_tensors": len(pairs),
            "byte_copied_tensors": len(base_tensors) - len(pairs),
            "sidecar_files": sidecars,
            "model_safetensors_bytes": out_size,
            "model_safetensors_sha256": out_sha256,
        }
        if hash_inputs:
            info["base_model_safetensors_sha256"] = sha256_file(base_weights)
            info["adapter_model_safetensors_sha256"] = sha256_file(adapter_weights)
        (tmp_dir / "MERGE_INFO.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8")

        os.rename(tmp_dir, out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    print(f"done: {out_dir} (model.safetensors {out_size} bytes, "
          f"sha256 {out_sha256})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-dir", required=True, type=Path)
    ap.add_argument("--adapter-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate key mapping/shapes only; write nothing")
    ap.add_argument("--expected-pairs", type=int, default=258,
                    help="hard-fail unless exactly this many LoRA pairs "
                         "(default 258 for this project; 0 = any count)")
    ap.add_argument("--block-elems", type=int, default=1 << 20,
                    help="max elements per row block when merging "
                         "(default 1048576, ~4 MiB of f32)")
    ap.add_argument("--no-hash-inputs", action="store_true",
                    help="skip sha256 of base/adapter inputs in MERGE_INFO.json")
    args = ap.parse_args(argv)
    if args.block_elems <= 0:
        ap.error("--block-elems must be positive")
    try:
        merge(args.base_dir, args.adapter_dir, args.out_dir,
              dry_run=args.dry_run,
              expected_pairs=args.expected_pairs or None,
              block_elems=args.block_elems,
              hash_inputs=not args.no_hash_inputs)
    except MergeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
