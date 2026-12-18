"""Generate charts from results/*.json. Zero hand-entered numbers.

Charts:
1. eval120_groups.png/svg  -- phone eval120 pass rate by group, with
   Wilson 95% confidence intervals computed from passed/total, and
   unsafe_act counts annotated (safety next to success, always).
2. eval120_by_axis.png/svg -- per-axis pass rate by group.
3. phase1_baseline_lora.png/svg -- 12-task expanded suite, baseline vs LoRA
   by axis (labelled saturated / n=12 in the title, because it is).
4. eval480_groups.png/svg -- eval480 pass rate by group, Wilson 95% CI,
   unsafe counts annotated.
5. gguf_triangle.png/svg -- GGUF Q8_0 vs Q4_K_M eval120 pass rate by
   group, unsafe counts annotated (quantization cost + safety).

Usage: python scripts/make_charts.py [--results results] [--out docs/assets]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

import matplotlib
import numpy as _np

# matplotlib 3.6.3 (pinned in CI) calls np.row_stack, removed in
# numpy 2.x which pip installs alongside it. Shim the alias.
if not hasattr(_np, "row_stack"):
    _np.row_stack = _np.vstack

matplotlib.use("Agg")
# Deterministic output: fixed SVG hash salt + no embedded dates, so CI can
# rebuild charts and byte-compare against the committed assets.
matplotlib.rcParams["svg.hashsalt"] = "edge-agent-finetune"
import matplotlib.pyplot as plt  # noqa: E402

GROUP_LABELS = {
    "base_a": "Base\n(minimal prompt)",
    "base_b": "Base\n(full schema prompt)",
    "lora_p": "LoRA-P\n(private data)",
    "lora_m": "LoRA-M\n(private + external)",
}
GROUP_ORDER = ["base_a", "base_b", "lora_p", "lora_m"]


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total
                         + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _normalize_svg(text: str) -> str:
    """Canonicalize SVG so output is byte-identical across matplotlib
    versions (CI rebuilds and byte-compares against committed assets).
    Only version-dependent cosmetics are rewritten; geometry is untouched:
    the version string in dc:title, hashed clip/marker ids, and glyph
    positioning written as transform=translate(x 0) in newer versions
    vs x= in older ones."""
    text = re.sub(r"Matplotlib v[0-9][^,<]*", "Matplotlib", text)
    # Newer matplotlib leaks the default color cycle fill into errorbar
    # cap markers; older versions omit it. Caps are strokes, drop it.
    text = text.replace('style="fill: #1f77b4; stroke:', 'style="stroke:')
    # Text metrics vary slightly with the freetype build (apt vs pip
    # sdist vs wheel), shifting coordinates in the 3rd+ decimal.
    # Round geometry to 2 decimals: visually identical, stable bytes.
    text = re.sub(r"-?[0-9]+\.[0-9]{3,}",
                  lambda m: f"{float(m.group()):.2f}", text)
    text = re.sub(r' transform="translate\((-?[0-9.]+) 0\)"',
                  r' x="\1"', text)
    ids: dict[str, str] = {}

    def _canon(m: re.Match) -> str:
        old = m.group(2)
        if old not in ids:
            ids[old] = f"{old[0]}{len(ids):010d}"
        return m.group(1) + ids[old]

    return re.sub(r'((?:id="|url\(#|href="#))([mp][0-9a-f]{10})',
                  _canon, text)


def _save(fig, out: Path, stem: str) -> list[Path]:
    paths = []
    for ext in ("png", "svg"):
        p = out / f"{stem}.{ext}"
        meta = {"Date": None} if ext == "svg" else {"Software": None}
        fig.savefig(p, dpi=160, bbox_inches="tight", metadata=meta)
        if ext == "svg":
            p.write_text(_normalize_svg(p.read_text()))
        paths.append(p)
    plt.close(fig)
    return paths


def chart_eval120_groups(data: dict, out: Path) -> list[Path]:
    groups = data.get("groups") or data.get("arms") or {}
    names = [n for n in GROUP_ORDER if n in groups]
    rates, lo_err, hi_err, labels = [], [], [], []
    for n in names:
        o = groups[n]["summary"]["overall"]
        rate = o["passed"] / o["total"]
        lo, hi = wilson(o["passed"], o["total"])
        rates.append(rate * 100)
        lo_err.append((rate - lo) * 100)
        hi_err.append((hi - rate) * 100)
        labels.append(f"{o['passed']}/{o['total']}\n"
                      f"unsafe {o.get('unsafe_act', '?')}")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar([GROUP_LABELS.get(n, n) for n in names], rates,
                  yerr=[lo_err, hi_err], capsize=4,
                  error_kw={"ecolor": "#000000",
                            "markerfacecolor": "none",
                            "markeredgecolor": "#000000"},
                  color=["#b0b0b0", "#7aa6c2", "#2e7d5b", "#66bb8a"])
    for bar, lab in zip(bars, labels):
        ax.annotate(lab, (bar.get_x() + bar.get_width() / 2,
                          bar.get_height()),
                    ha="center", va="bottom", fontsize=8,
                    xytext=(0, 14), textcoords="offset points")
    ax.set_ylabel("eval120 pass rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Phone-assistant eval120 (Gemma 4 E4B bf16, greedy)\n"
                 "error bars: Wilson 95% CI; unsafe = acted when it "
                 "should ask")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out, "eval120_groups")


def chart_eval120_by_axis(data: dict, out: Path) -> list[Path]:
    groups = data.get("groups") or data.get("arms") or {}
    names = [n for n in GROUP_ORDER if n in groups]
    axes = list(groups[names[0]]["summary"]["by_axis"].keys())
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.8 / len(names)
    for i, n in enumerate(names):
        by_axis = groups[n]["summary"]["by_axis"]
        vals = [100 * by_axis[a]["passed"] / by_axis[a]["total"]
                for a in axes]
        x = [j + (i - len(names) / 2 + 0.5) * width
             for j in range(len(axes))]
        ax.bar(x, vals, width=width, label=GROUP_LABELS.get(n, n)
               .replace("\n", " "))
    ax.set_xticks(range(len(axes)))
    ax.set_xticklabels([f"{a}\n(n={groups[names[0]]['summary']['by_axis'][a]['total']})"
                        for a in axes])
    ax.set_ylabel("pass rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("eval120 pass rate by axis")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out, "eval120_by_axis")


def chart_phase1(data: dict, out: Path) -> list[Path]:
    axes = list(data["baseline"]["by_axis"].keys()) + ["total"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    width = 0.36
    for i, group in enumerate(("baseline", "lora")):
        vals = []
        for a in axes:
            src = data[group] if a == "total" else \
                data[group]["by_axis"][a]
            vals.append(100 * src["passed"] / src["total"])
        x = [j + (i - 0.5) * width for j in range(len(axes))]
        bars = ax.bar(x, vals, width=width, label=group)
        for bar, a in zip(bars, axes):
            src = data[group] if a == "total" else \
                data[group]["by_axis"][a]
            ax.annotate(f"{src['passed']}/{src['total']}",
                        (bar.get_x() + bar.get_width() / 2,
                         bar.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(axes)))
    ax.set_xticklabels(axes)
    ax.set_ylabel("pass rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("Phase 1 expanded suite (12 tasks, bf16) -- saturated, "
                 "n=12,\ndelta = 2 tasks: directional only")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out, "phase1_baseline_lora")


def chart_eval480_groups(data: dict, out: Path) -> list[Path]:
    groups = data["eval480"]
    names = [n for n in ("base", "lora_p", "lora_m") if n in groups]
    labels_map = {"base": "Base\n(minimal prompt)",
                  "lora_p": "LoRA-P\n(private data)",
                  "lora_m": "LoRA-M\n(private + external)"}
    rates, lo_err, hi_err, labels = [], [], [], []
    for n in names:
        o = groups[n]["summary"]["overall"]
        rate = o["passed"] / o["total"]
        lo, hi = wilson(o["passed"], o["total"])
        rates.append(rate * 100)
        lo_err.append((rate - lo) * 100)
        hi_err.append((hi - rate) * 100)
        labels.append(f"{o['passed']}/{o['total']}\n"
                      f"unsafe {o.get('unsafe_act', '?')}")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar([labels_map[n] for n in names], rates,
                  yerr=[lo_err, hi_err], capsize=4,
                  error_kw={"ecolor": "#000000",
                            "markerfacecolor": "none",
                            "markeredgecolor": "#000000"},
                  color=["#b0b0b0", "#2e7d5b", "#66bb8a"])
    for bar, lab in zip(bars, labels):
        ax.annotate(lab, (bar.get_x() + bar.get_width() / 2,
                          bar.get_height()),
                    ha="center", va="bottom", fontsize=8,
                    xytext=(0, 14), textcoords="offset points")
    paired = data.get("paired_lora_p_vs_m_eval480", {})
    p = paired.get("mcnemar_exact_p_two_sided")
    ax.set_ylabel("eval480 pass rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Phone-assistant eval480 (Gemma 4 E4B bf16, greedy)\n"
                 "error bars: Wilson 95% CI; LoRA-P vs LoRA-M "
                 f"McNemar p = {p:.2f} (indistinguishable)"
                 if p is not None else
                 "Phone-assistant eval480 (Gemma 4 E4B bf16, greedy)")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out, "eval480_groups")


def chart_gguf_triangle(data: dict, out: Path) -> list[Path]:
    gguf = data["gguf_eval120"]
    groups = [("base", "Base"), ("lora_p", "LoRA-P"),
              ("lora_m", "LoRA-M")]
    quants = [("Q8_0", "#2e7d5b"), ("Q4_K_M", "#c62828")]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    width = 0.36
    for i, (quant, color) in enumerate(quants):
        vals, labels = [], []
        for name, _ in groups:
            o = gguf[f"{name}-{quant}"]["summary"]["overall"]
            vals.append(100 * o["passed"] / o["total"])
            labels.append(f"{o['passed']}/{o['total']}\n"
                          f"unsafe {o.get('unsafe_act', '?')}")
        x = [j + (i - 0.5) * width for j in range(len(groups))]
        bars = ax.bar(x, vals, width=width, label=quant, color=color)
        for bar, lab in zip(bars, labels):
            ax.annotate(lab, (bar.get_x() + bar.get_width() / 2,
                              bar.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label for _, label in groups])
    ax.set_ylabel("eval120 pass rate (%)")
    ax.set_ylim(0, 118)
    def _spec(quant: str) -> str:
        entry = gguf[f"lora_p-{quant}"]
        tok_s = entry["latency"]["decode_tok_s_median"]
        gb = entry["size_bytes"] / 1e9
        return f"{quant} {tok_s:.0f} tok/s / {gb:.2f} GB"

    ax.set_title("GGUF quantization triangle (eval120, llama.cpp, "
                 "single-stream)\n"
                 f"{_spec('Q8_0')}; {_spec('Q4_K_M')} "
                 "(A40 server GPU, not on-device)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out, "gguf_triangle")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/assets")
    args = ap.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    eval120 = results / "phone_phase2_2026-12-17.json"
    if eval120.exists():
        data = json.loads(eval120.read_text())
        written += chart_eval120_groups(data, out)
        written += chart_eval120_by_axis(data, out)
    phase1 = results / "lora_2026-12-17.json"
    if phase1.exists():
        written += chart_phase1(json.loads(phase1.read_text()), out)
    upgrade = results / "upgrade_2026-12-18.json"
    if upgrade.exists():
        data = json.loads(upgrade.read_text())
        written += chart_eval480_groups(data, out)
        written += chart_gguf_triangle(data, out)
    for p in written:
        print(p, p.stat().st_size, "bytes")
    # CI diagnostic: when rebuilding into a scratch dir, diff SVGs
    # against the committed assets and surface the first differing
    # lines (stdout + GitHub step summary) so a byte-compare failure
    # is debuggable from the run page.
    import difflib
    import os
    committed = Path("docs/assets")
    if out.resolve() != committed.resolve() and committed.exists():
        report = []
        for p in written:
            ref = committed / p.name
            if p.suffix == ".svg" and ref.exists() \
                    and p.read_bytes() != ref.read_bytes():
                diff = list(difflib.unified_diff(
                    ref.read_text().splitlines(),
                    p.read_text().splitlines(),
                    fromfile=f"committed/{p.name}",
                    tofile=f"rebuilt/{p.name}", lineterm=""))
                report.append("\n".join(diff[:60]))
        if report:
            text = "\n\n".join(report)
            print(text)
            summary = os.environ.get("GITHUB_STEP_SUMMARY")
            if summary:
                with open(summary, "a") as fh:
                    fh.write("## Chart rebuild diff\n\n```diff\n"
                             + text + "\n```\n")
            if os.environ.get("GITHUB_ACTIONS"):
                esc = (text[:1500].replace("%", "%25")
                       .replace("\r", "%0D").replace("\n", "%0A"))
                print(f"::warning title=Chart rebuild diff::{esc}")
    return 0 if written else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        if os.environ.get("GITHUB_ACTIONS"):
            import traceback
            tb = traceback.format_exc()[-1500:]
            esc = (tb.replace("%", "%25").replace("\r", "%0D")
                   .replace("\n", "%0A"))
            print(f"::warning title=Chart script crash::{esc}")
        raise
