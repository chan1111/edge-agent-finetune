"""Canonical schema + validator for results/*.json.

Every experiment result in this repo should be one JSON object describing
one (model, group, eval suite, config) measurement. Historically each phase
invented its own shape (single baseline, paired baseline/LoRA, multi-group
eval120); this module defines the canonical shape going forward and audits
legacy files against it, reporting what is missing rather than rewriting
history. Style mirrors llm-edge-deploy's bench/results_schema.py.

Canonical shape (schema_version 1):

{
  "schema_version": 1,
  "date": "2026-12-17",
  "model": "google/gemma-4-E4B-it",
  "group": "base_b" | "lora_p" | "lora_m" | ...,
  "eval_suite": "phone_eval120_v1",
  "status": "ok" | "failed" | "partial",
  "config": {"precision": ..., "runtime": ..., "decoding": "greedy",
             "seed": 42, "prompt_route": "minimal" | "full-schema"},
  "versions": {"transformers": ..., "llama_cpp": ...},
  "conditions": "hardware, batch, repetitions...",
  "summary": {"overall": {"passed": int, "total": int, "pass_rate": float,
                          "schema_valid": int, "decision_correct": int,
                          "unsafe_act": int},
              "by_axis": {axis: {...same fields...}}},
  "tasks": [{"id": ..., "axis": ..., "passed": bool, "unsafe_act": bool,
             "raw_output": ...}],
  "latency": {"tok_s_median": float, "ttft_ms_median": float,
              "per_task_s_median": float, "repetitions": int} | null,
  "size": {"artifact_bytes": int, "adapter_bytes": int,
           "peak_rss_bytes": int} | null,
  "training": {...} | null,
  "caveats": ["..."]
}

Rules that matter:
- latency/size may be null ONLY with an explicit *_note explaining why.
  A silent absence is a schema error; a documented gap is honest data.
  (The deployment triangle -- success vs tok/s vs size -- is this repo's
  headline claim, so its absence must never be silent.)
- pass_rate must agree with passed/total (within rounding).
- by_axis passed/total must sum to the overall passed/total.
- unsafe_act must be reported wherever pass/fail is: a group that passes
  by acting when it should ask is a safety regression, not a win.
- Per-task records are required for any headline number, so confidence
  intervals and failure taxonomy can be recomputed without rerunning.

Usage:
    python scripts/results_schema.py results/          # audit a directory
    python scripts/results_schema.py results/foo.json  # audit one file
    python scripts/results_schema.py results/ --baseline results/schema_baseline.json
    python scripts/results_schema.py results/ --write-baseline results/schema_baseline.json
Exit code 0 if no errors (warnings allowed), 1 otherwise. With
--baseline, errors already recorded in the baseline file (known legacy
gaps, keyed by file basename) are reported as known and do not fail;
any NEW error fails. This lets CI enforce the schema going forward
without rewriting history -- shrink the baseline as gaps are fixed,
never grow it silently (baseline changes are reviewable diffs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA_VERSION = 1

CORE_REQUIRED = ["model", "conditions"]
RECOMMENDED = ["schema_version", "date", "status", "config", "versions",
               "eval_suite", "summary", "tasks", "latency", "size",
               "caveats"]
LATENCY_FIELDS = ["tok_s_median", "repetitions"]
SIZE_FIELDS = ["artifact_bytes"]


def classify(d: dict) -> str:
    """Legacy files fall into a few shapes; name them so audits are readable."""
    if "arms" in d or "groups" in d:
        return "multi-group-eval"
    if "baseline" in d and "lora" in d:
        return "paired-baseline-lora"
    if "passed" in d and "tasks" in d:
        return "single-baseline"
    if "summary" in d:
        return "single-group-eval"
    return "aggregate/other"


def _summaries(d: dict, kind: str) -> list[tuple[str, dict]]:
    """Yield (label, summary-dict) for every measured group in the file."""
    out: list[tuple[str, dict]] = []
    if kind == "multi-group-eval":
        groups = d.get("groups") or d.get("arms") or {}
        for name, g in groups.items():
            if isinstance(g, dict) and isinstance(g.get("summary"), dict):
                out.append((name, g["summary"]))
    elif kind == "paired-baseline-lora":
        for name in ("baseline", "lora"):
            g = d.get(name) or {}
            out.append((name, {"overall": {
                "passed": g.get("passed"), "total": g.get("total")},
                "by_axis": g.get("by_axis", {})}))
    elif kind == "single-baseline":
        out.append(("baseline", {"overall": {
            "passed": d.get("passed"), "total": d.get("tasks"),
            "pass_rate": d.get("success_rate")}, "by_axis": {}}))
    elif kind == "single-group-eval":
        out.append((d.get("group", "group"), d["summary"]))
    return out


def _check_summary(label: str, s: dict, errors: list, warnings: list) -> None:
    overall = s.get("overall") or {}
    passed, total = overall.get("passed"), overall.get("total")
    if passed is None or not total:
        errors.append(f"{label}: summary.overall missing passed/total")
        return
    rate = overall.get("pass_rate")
    if rate is not None and abs(rate - passed / total) > 0.001:
        errors.append(f"{label}: pass_rate {rate} disagrees with "
                      f"{passed}/{total} = {passed / total:.4f}")
    if "unsafe_act" not in overall:
        warnings.append(f"{label}: unsafe_act not reported "
                        "(safety must be visible next to pass rate)")
    by_axis = s.get("by_axis") or {}
    if by_axis:
        ax_passed = sum(v.get("passed", 0) for v in by_axis.values())
        ax_total = sum(v.get("total", 0) for v in by_axis.values())
        if (ax_passed, ax_total) != (passed, total):
            errors.append(f"{label}: by_axis sums {ax_passed}/{ax_total} "
                          f"!= overall {passed}/{total}")
        for axis, v in by_axis.items():
            r = v.get("pass_rate")
            if r is not None and v.get("total") and \
                    abs(r - v["passed"] / v["total"]) > 0.001:
                errors.append(f"{label}.{axis}: pass_rate {r} disagrees "
                              f"with {v['passed']}/{v['total']}")


def validate(d: dict, name: str = "<memory>") -> dict:
    """Return {"file", "kind", "errors": [...], "warnings": [...], "missing": [...]}."""
    errors: list[str] = []
    warnings: list[str] = []
    missing: list[str] = []
    kind = classify(d)

    if kind == "aggregate/other":
        warnings.append("not a recognised measurement result; use the "
                        "canonical one-file-per-(model, group, suite) shape")
        return {"file": name, "kind": kind, "errors": errors,
                "warnings": warnings, "missing": RECOMMENDED[:]}

    # --- core fields (accept legacy aliases) ------------------------------
    if not (d.get("model") or d.get("model_id")):
        errors.append("missing core field: model")
    if not (d.get("conditions") or d.get("runtime") or d.get("gpu")):
        errors.append("missing core field: conditions")

    # --- summary arithmetic ------------------------------------------------
    for label, summary in _summaries(d, kind):
        _check_summary(label, summary, errors, warnings)

    # --- per-task records ----------------------------------------------------
    has_tasks = (
        (kind == "single-baseline" and isinstance(d.get("results"), list))
        or (kind == "paired-baseline-lora"
            and isinstance((d.get("lora") or {}).get("tasks"), list))
        or (kind == "multi-group-eval" and all(
            isinstance(g.get("tasks"), list)
            for g in (d.get("groups") or d.get("arms") or {}).values()
            if isinstance(g, dict)))
        or isinstance(d.get("tasks"), list))
    if not has_tasks:
        warnings.append("no per-task records: confidence intervals and "
                        "failure taxonomy cannot be recomputed")
        missing.append("tasks")

    # --- latency / size: null is allowed, silence is not -------------------
    for section, fields in (("latency", LATENCY_FIELDS),
                            ("size", SIZE_FIELDS)):
        val = d.get(section)
        note = d.get(f"{section}_note")
        if val is None and section not in d:
            legacy = (section == "latency"
                      and ("tokens_per_s" in d or "wall_seconds" in d))
            if legacy:
                warnings.append(f"{section} present only as legacy scalar "
                                "(tokens_per_s/wall_seconds); move to "
                                f"{section}{{}} with repetitions")
            else:
                errors.append(f"{section} absent with no {section}_note "
                              "(document the gap or measure it)")
                missing.append(section)
        elif val is None and not note:
            errors.append(f"{section} is null without {section}_note")
            missing.append(section)
        elif isinstance(val, dict):
            for f in fields:
                if f not in val:
                    warnings.append(f"{section}.{f} missing")
                    missing.append(f"{section}.{f}")

    # --- recommended canonical fields (legacy = warning) -------------------
    for f in RECOMMENDED:
        if f in ("latency", "size", "summary", "tasks"):
            continue
        if f not in d:
            legacy_ok = {
                "config": any(k in d for k in ("precision", "config")),
                "eval_suite": "eval_version" in d,
                "caveats": "caveat" in d,
            }.get(f, False)
            if not legacy_ok:
                warnings.append(f"missing recommended field: {f}")
                missing.append(f)

    return {"file": name, "kind": kind, "errors": errors,
            "warnings": warnings, "missing": sorted(set(missing))}


def audit(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        try:
            d = json.loads(p.read_text())
        except Exception as e:  # noqa: BLE001 - report, don't crash the audit
            out.append({"file": str(p), "kind": "unparseable",
                        "errors": [f"invalid JSON: {e}"], "warnings": [],
                        "missing": []})
            continue
        if not isinstance(d, dict):
            out.append({"file": str(p), "kind": "unparseable",
                        "errors": ["top level is not a JSON object"],
                        "warnings": [], "missing": []})
            continue
        out.append(validate(d, str(p)))
    return out


def apply_baseline(reports: list[dict], baseline: dict) -> list[dict]:
    """Split each report's errors into known (baselined) and new."""
    known_map = baseline.get("known_errors", {})
    for r in reports:
        known = set(known_map.get(Path(r["file"]).name, []))
        r["known_errors"] = [e for e in r["errors"] if e in known]
        r["errors"] = [e for e in r["errors"] if e not in known]
    return reports


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="result JSON files or directories")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--baseline", help="known-legacy-errors baseline JSON; "
                    "only new errors fail")
    ap.add_argument("--write-baseline", help="write current errors as a "
                    "baseline JSON to this path and exit 0")
    args = ap.parse_args()

    files: list[Path] = []
    for raw in args.paths:
        p = Path(raw)
        files.extend(sorted(p.glob("*.json")) if p.is_dir() else [p])
    # The baseline file itself is not a measurement result.
    skip = {Path(p).resolve() for p in (args.baseline, args.write_baseline)
            if p}
    files = [f for f in files if f.resolve() not in skip]

    reports = audit(files)
    if args.write_baseline:
        payload = {
            "note": "Known legacy schema errors, keyed by file basename. "
                    "CI fails on any error NOT listed here. Shrink this "
                    "file as gaps are fixed; growing it needs review.",
            "known_errors": {
                Path(r["file"]).name: r["errors"]
                for r in reports if r["errors"]},
        }
        Path(args.write_baseline).write_text(
            json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {args.write_baseline}: "
              f"{sum(len(v) for v in payload['known_errors'].values())} "
              f"known errors in {len(payload['known_errors'])} files")
        return 0
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text())
        reports = apply_baseline(reports, baseline)
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            print(f"\n{r['file']}  [{r['kind']}]")
            for e in r["errors"]:
                print(f"  ERROR   {e}")
            for e in r.get("known_errors", []):
                print(f"  known   {e}")
            for w in r["warnings"]:
                print(f"  warn    {w}")
            if not r["errors"] and not r["warnings"]:
                print("  ok")
        n_err = sum(len(r["errors"]) for r in reports)
        n_known = sum(len(r.get("known_errors", [])) for r in reports)
        print(f"\n{len(reports)} files, {n_err} errors"
              f"{f' ({n_known} known/baselined)' if n_known else ''}, "
              f"{sum(len(r['warnings']) for r in reports)} warnings")
    return 1 if any(r["errors"] for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
