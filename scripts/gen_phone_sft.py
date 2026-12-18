"""Generate private-API synthetic SFT training data (arm-A format).

Every example is replay-verified with the phone API validator/executor
before it is kept; failures are dropped and counted in the printed
stats. This is training data only; model evaluation uses external
benchmarks (BFCL, When2Call). See docs/TRAINING.md.

Usage:
  python3 scripts/gen_phone_sft.py --n 6000 --seed 42 --out data/phone_sft_pool6000.jsonl

data/*.jsonl is gitignored. Generation is local and free.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from edge_agent.phone_gen import generate_sft  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows, stats = generate_sft(args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(out), "seed": args.seed, **stats},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
