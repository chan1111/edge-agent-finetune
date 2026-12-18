"""BFCL external evaluation: base vs LoRA-P vs LoRA-M, identical prompts.

Categories (BFCL v4 AST, gorilla repo): simple_python, multiple, parallel,
parallel_multiple, irrelevance, live_simple. multi_turn_miss_param dropped:
it needs the stateful multi-turn execution harness (involved_classes +
initial_config), too heavy for this budget; simple_python + live_simple
substituted per plan.

Scoring (AST-style, documented normalization):
- Output must be JSON {"calls":[{"name":..,"arguments":{..}}]}; the
  private-envelope keys {"tool":..,"args":..} are also accepted, same for
  all arms, so format alone does not decide.
- A ground-truth call matches a predicted call iff same function name,
  every required parameter present with a value matching one of the
  possible values, optional parameters ("" among possible values) either
  omitted/empty or matching a non-empty possible value, and no extra
  parameters. Parallel calls matched as a multiset (order-free).
- Value normalization: numbers by float equality (bool strict), strings
  stripped / whitespace-collapsed / case-insensitive, lists elementwise,
  dicts recursive.
- Irrelevance: correct iff no function call is made (empty calls list, or
  prose that mentions none of the offered function names).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

CATEGORIES = ["simple_python", "multiple", "parallel",
              "parallel_multiple", "irrelevance", "live_simple"]
SEED = 42
PER_CATEGORY = 100

SYSTEM = (
    "You are a function-calling assistant. You are given a list of "
    "available functions with their parameter schemas, and a user request.\n"
    "Decide which function(s) to call and with what arguments.\n"
    "Respond with ONLY a JSON object in exactly this format:\n"
    '{"calls": [{"name": "<function_name>", "arguments": {<param>: <value>}}]}\n'
    "Rules:\n"
    "- If the request needs multiple calls, include all of them in the list.\n"
    "- Only include parameters you are confident about; omit optional "
    "parameters that are not specified in the request.\n"
    "- If none of the available functions is relevant to the request, "
    'respond with {"calls": []}.\n'
    "- Do not output any explanation or text outside the JSON object."
)


def load_category(data_dir: Path, cat: str):
    rows = [json.loads(l) for l in
            open(data_dir / f"BFCL_v4_{cat}.json") if l.strip()]
    ans_path = data_dir / f"ans_BFCL_v4_{cat}.json"
    answers = {}
    if ans_path.exists() and ans_path.stat().st_size > 100:
        for l in open(ans_path):
            if l.strip():
                a = json.loads(l)
                answers[a["id"]] = a["ground_truth"]
    out = []
    for r in rows:
        question = r["question"][0][0]["content"]
        out.append({"id": r["id"], "category": cat, "question": question,
                    "functions": r["function"],
                    "ground_truth": answers.get(r["id"])})
    return out


def sample_tasks(data_dir: Path, per_category=PER_CATEGORY, seed=SEED):
    rng = random.Random(seed)
    tasks = []
    for cat in CATEGORIES:
        rows = load_category(data_dir, cat)
        rng.shuffle(rows)
        tasks.extend(rows[:per_category])
    return tasks


def build_messages(task):
    funcs = json.dumps(task["functions"], ensure_ascii=False)
    user = (f"Available functions:\n{funcs}\n\n"
            f"User request: {task['question']}")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


# ---------------- parsing + scoring ----------------

def parse_calls(raw: str):
    """Return (calls list or None, error). Accepts name/arguments and
    tool/args key spellings."""
    text = raw.strip()
    # strip code fences
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                pass
    if obj is None:
        return None, "parse_error"
    if isinstance(obj, list):
        obj = {"calls": obj}
    if not isinstance(obj, dict) or "calls" not in obj:
        return None, "parse_error"
    calls = []
    for c in obj["calls"]:
        if not isinstance(c, dict):
            return None, "parse_error"
        name = c.get("name") or c.get("tool")
        args = c.get("arguments", c.get("args", {}))
        if not isinstance(name, str) or not isinstance(args, dict):
            return None, "parse_error"
        calls.append({"name": name, "arguments": args})
    return calls, None


def norm_str(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower().rstrip(".")


def value_match(pred, possible):
    if isinstance(possible, bool) or isinstance(pred, bool):
        return pred is possible
    if isinstance(possible, (int, float)) and isinstance(pred, (int, float)):
        return float(pred) == float(possible)
    if isinstance(possible, str) and isinstance(pred, str):
        return norm_str(pred) == norm_str(possible)
    if isinstance(possible, list) and isinstance(pred, list):
        return (len(pred) == len(possible)
                and all(value_match(p, q) for p, q in zip(pred, possible)))
    if isinstance(possible, dict) and isinstance(pred, dict):
        return (set(pred) == set(possible)
                and all(value_match(pred[k], possible[k]) for k in possible))
    # numeric string vs number
    try:
        return float(pred) == float(possible)
    except (TypeError, ValueError):
        return pred == possible


def call_match(pred, gt_call):
    """gt_call: {func_name: {param: [possible values]}}. Returns
    (ok, reason)."""
    (gt_name, gt_params), = gt_call.items()
    if pred["name"] != gt_name:
        return False, "wrong_tool"
    args = pred["arguments"]
    for param, possibles in gt_params.items():
        optional = "" in possibles
        if param not in args or args[param] in ("", None):
            if optional:
                continue
            return False, "missing_param"
        non_empty = [p for p in possibles if p != ""]
        if not any(value_match(args[param], p) for p in non_empty):
            return False, "wrong_value"
    extra = set(args) - set(gt_params)
    # extra params with empty values are harmless
    extra = {e for e in extra if args[e] not in ("", None)}
    if extra:
        return False, "extra_param"
    return True, "ok"


def score(task, raw):
    calls, err = parse_calls(raw)
    if task["category"] == "irrelevance":
        if calls is not None:
            ok = len(calls) == 0
            return {"passed": ok,
                    "reason": "ok" if ok else "irrelevance_called",
                    "parsed_calls": calls}
        names = [f["name"] for f in task["functions"]]
        ok = not any(n in raw for n in names)
        return {"passed": ok,
                "reason": "ok_prose" if ok else "irrelevance_called",
                "parsed_calls": None}
    if calls is None:
        return {"passed": False, "reason": err, "parsed_calls": None}
    gt = task["ground_truth"]
    if len(calls) != len(gt):
        return {"passed": False, "reason": "wrong_count",
                "parsed_calls": calls}
    # multiset matching (backtracking, small n)
    def match(i, used):
        if i == len(gt):
            return True, "ok"
        reasons = []
        for j, pred in enumerate(calls):
            if j in used:
                continue
            ok, reason = call_match(pred, gt[i])
            if ok:
                done, _ = match(i + 1, used | {j})
                if done:
                    return True, "ok"
            else:
                reasons.append(reason)
        return False, reasons[0] if reasons else "wrong_tool"
    ok, reason = match(0, set())
    return {"passed": ok, "reason": reason, "parsed_calls": calls}


def selftest():
    task = {"category": "multiple", "functions": [{"name": "f.get"}],
            "ground_truth": [{"f.get": {"a": [5], "b": ["", True]}}]}
    assert score(task, '{"calls":[{"name":"f.get","arguments":{"a":5}}]}')["passed"]
    assert score(task, '{"calls":[{"tool":"f.get","args":{"a":5.0,"b":true}}]}')["passed"]
    assert not score(task, '{"calls":[{"name":"f.get","arguments":{"a":6}}]}')["passed"]
    assert score(task, '{"calls":[{"name":"f.get","arguments":{"a":6}}]}')["reason"] == "wrong_value"
    assert not score(task, '{"calls":[]}')["passed"]
    assert score(task, 'not json')["reason"] == "parse_error"
    irr = {"category": "irrelevance", "functions": [{"name": "bmi.calc"}],
           "ground_truth": None}
    assert score(irr, '{"calls":[]}')["passed"]
    assert score(irr, "The area is 25.")["passed"]
    assert not score(irr, '{"calls":[{"name":"bmi.calc","arguments":{}}]}')["passed"]
    par = {"category": "parallel", "functions": [{"name": "p.play"}],
           "ground_truth": [{"p.play": {"artist": ["Taylor Swift"]}},
                            {"p.play": {"artist": ["Maroon 5"]}}]}
    assert score(par, '{"calls":[{"name":"p.play","arguments":{"artist":"Maroon 5"}},'
                      '{"name":"p.play","arguments":{"artist":"taylor swift"}}]}')["passed"]
    print("selftest OK")


# ---------------- GPU generation ----------------

def run_arm(model, tok, tasks, batch_size=16, max_new_tokens=256):
    import torch
    pad_id = tok.pad_token_id if tok.pad_token_id is not None \
        else tok.eos_token_id

    def render(messages):
        try:
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            msgs = [dict(m) for m in messages]
            if msgs and msgs[0]["role"] == "system":
                sysmsg = msgs.pop(0)["content"]
                msgs[0]["content"] = sysmsg + "\n\n" + msgs[0]["content"]
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)

    prompts = [render(build_messages(t)) for t in tasks]
    # sort by length for batching efficiency, restore order after
    order = sorted(range(len(tasks)), key=lambda i: len(prompts[i]))
    rows = [None] * len(tasks)
    tok.padding_side = "left"
    model.eval()
    t0 = time.time()
    bs = batch_size
    i = 0
    while i < len(order):
        idx = order[i:i + bs]
        chunk = [prompts[j] for j in idx]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  add_special_tokens=False)
        input_ids, attn = enc.input_ids.cuda(), enc.attention_mask.cuda()
        try:
            with torch.no_grad():
                out = model.generate(
                    input_ids=input_ids, attention_mask=attn,
                    max_new_tokens=max_new_tokens, do_sample=False,
                    pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print("OOM, retry batch", bs, flush=True)
            continue
        gen = out[:, input_ids.shape[1]:]
        for k, j in enumerate(idx):
            gen_ids = gen[k]
            eos_at = (gen_ids == tok.eos_token_id).nonzero()
            n_out = int(eos_at[0]) + 1 if len(eos_at) else len(gen_ids)
            raw = tok.decode(gen_ids[:n_out],
                             skip_special_tokens=True).strip()
            r = score(tasks[j], raw)
            rows[j] = {"id": tasks[j]["id"], "category": tasks[j]["category"],
                       "passed": r["passed"], "reason": r["reason"],
                       "raw_output": raw,
                       "prompt_tokens": int(attn[k].sum()),
                       "output_tokens": n_out}
        i += len(idx)
        done = [r for r in rows if r]
        print(f"  {len(done)}/{len(tasks)} pass "
              f"{sum(r['passed'] for r in done)} "
              f"elapsed {round(time.time()-t0)}s", flush=True)
    seconds = time.time() - t0
    by_cat = {}
    for cat in CATEGORIES:
        cr = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {"passed": sum(r["passed"] for r in cr),
                       "total": len(cr)}
    reasons = {}
    for r in rows:
        if not r["passed"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    summary = {
        "overall": {"passed": sum(r["passed"] for r in rows),
                    "total": len(rows)},
        "by_category": by_cat,
        "failure_reasons": reasons,
        "prompt_tokens_mean": round(
            sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
        "eval_seconds": round(seconds, 1),
        "batch_size_final": bs,
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--make-sample", action="store_true",
                    help="write sampled tasks JSON and exit (local prep)")
    ap.add_argument("--data-dir", default="data/bfcl")
    ap.add_argument("--sample", default="data/bfcl/sampled.json")
    ap.add_argument("--per-category", type=int, default=PER_CATEGORY)
    ap.add_argument("--adapter-dir", default="/work/adapters")
    ap.add_argument("--out", default="/work/bfcl_result.json")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--arms", default="base,lora_m,lora_p")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.make_sample:
        tasks = sample_tasks(Path(args.data_dir), args.per_category)
        Path(args.sample).write_text(json.dumps(
            {"seed": SEED, "per_category": args.per_category,
             "categories": CATEGORIES, "tasks": tasks},
            ensure_ascii=False))
        from collections import Counter
        print("sampled", len(tasks), Counter(t["category"] for t in tasks))
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sample = json.loads(Path(args.sample).read_text())
    tasks = sample["tasks"]
    print("tasks", len(tasks), "gpu", torch.cuda.get_device_name(0),
          flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager")

    record = {"model_id": args.model, "seed": sample["seed"],
              "per_category": sample["per_category"],
              "categories": sample["categories"],
              "gpu": torch.cuda.get_device_name(0), "arms": {}}
    if Path(args.out).exists():
        record = json.loads(Path(args.out).read_text())

    def save():
        Path(args.out).write_text(
            json.dumps(record, ensure_ascii=False, indent=1))

    for arm in args.arms.split(","):
        if arm in record["arms"]:
            print("skip done arm", arm, flush=True)
            continue
        print("ARM", arm, flush=True)
        if arm == "base":
            summary, rows = run_arm(model, tok, tasks)
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(
                model, str(Path(args.adapter_dir) / arm))
            summary, rows = run_arm(model, tok, tasks)
            model = model.unload()
            torch.cuda.empty_cache()
        record["arms"][arm] = {"summary": summary, "tasks": rows}
        save()
        print("ARM DONE", arm, summary["overall"], summary["by_category"],
              flush=True)
    print("BFCL_RESULT " + json.dumps(
        {a: v["summary"]["overall"] for a, v in record["arms"].items()}))


if __name__ == "__main__":
    main()
