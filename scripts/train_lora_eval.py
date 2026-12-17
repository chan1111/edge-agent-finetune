"""GPU session runner (2026-12-17): Gemma 4 E4B baseline eval on the
expanded 12-task suite (core + error_recovery + state_tracking), LoRA SFT
on data/sft.jsonl (3,000 replay-verified trajectories, seed 42), then
re-eval with the adapter active. Same bf16 HF weights for both evals so
the only variable is the adapter. Prints one RESULT_JSON line at the end.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "src")
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# ---------- data (regenerate, seed 42 == committed data/sft.jsonl) ----------
os.makedirs("data", exist_ok=True)
sys.argv = ["gen_data.py", "--out", "data/sft.jsonl", "--n", "3000", "--seed", "42"]
sys.path.insert(0, "scripts")
import gen_data  # noqa: E402

gen_data.main()
rows = [json.loads(l) for l in open("data/sft.jsonl")]
log("sft rows", len(rows))

# ---------- model ----------
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

log("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0))
MODEL_IDS = ["google/gemma-4-E4B-it", "unsloth/gemma-4-E4B-it"]
model = tok = None
used_id = None
for mid in MODEL_IDS:
    try:
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.bfloat16, device_map="cuda",
            attn_implementation="eager")
        used_id = mid
        break
    except Exception as e:  # gated / missing mirror -> try next, log honestly
        log("load failed", mid, type(e).__name__, str(e)[:300])
if model is None:
    print("RESULT_JSON " + json.dumps({"error": "model_load_failed"}))
    raise SystemExit(1)
log("model", used_id, "params(B)", round(sum(p.numel() for p in model.parameters()) / 1e9, 2),
    "vram_gb", round(torch.cuda.max_memory_allocated() / 1e9, 1))


def render(messages, add_generation_prompt=False):
    try:
        return tok.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=add_generation_prompt)
    except Exception:
        # template without system role: fold system into first user turn
        msgs = [dict(m) for m in messages]
        if msgs and msgs[0]["role"] == "system":
            sysmsg = msgs.pop(0)["content"]
            msgs[0]["content"] = sysmsg + "\n\n" + msgs[0]["content"]
        return tok.apply_chat_template(
            msgs, tokenize=False,
            add_generation_prompt=add_generation_prompt)


class HFModel:
    def generate(self, messages):
        text = render(messages, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        with torch.no_grad():
            out = model.generate(
                ids, max_new_tokens=768, do_sample=False,
                pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


# ---------- eval ----------
from edge_agent.agent import run_task  # noqa: E402
from edge_agent.eval import TASKS  # noqa: E402
from edge_agent.tasks_v2 import TASKS_V2  # noqa: E402


def run_suite(label):
    model.eval()
    results = []
    for t in TASKS + TASKS_V2:
        with tempfile.TemporaryDirectory() as wd:
            for rel, content in t["setup"].items():
                p = Path(wd) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            trace = run_task(HFModel(), t["task"], wd)
            strict = 0
            for raw in trace.raw_outputs:
                try:
                    json.loads(raw.strip())
                    strict += 1
                except Exception:
                    pass
            r = {"id": t["id"], "axis": t.get("axis", "core"),
                 "passed": bool(t["check"](wd, trace)),
                 "steps": len(trace.steps), "repairs": trace.repairs,
                 "final": trace.final[:200],
                 "strict_json": f"{strict}/{len(trace.raw_outputs)}",
                 "raw_outputs": trace.raw_outputs}
            results.append(r)
            log(label, r["id"], r["axis"], "PASS" if r["passed"] else "FAIL",
                "steps", r["steps"], "repairs", r["repairs"], "strict", r["strict_json"])
    by_axis = {}
    for r in results:
        a = by_axis.setdefault(r["axis"], {"passed": 0, "total": 0})
        a["total"] += 1
        a["passed"] += r["passed"]
    passed = sum(r["passed"] for r in results)
    log(label, "TOTAL", f"{passed}/{len(results)}", by_axis)
    return {"passed": passed, "total": len(results), "by_axis": by_axis,
            "tasks": results}


baseline = run_suite("baseline")

# ---------- tokenize with assistant-only loss ----------
def encode(messages):
    full = render(messages)
    ids = tok(full, add_special_tokens=False).input_ids
    labels = [-100] * len(ids)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = render(messages[:i], add_generation_prompt=True)
        upto = render(messages[:i + 1])
        if not (full.startswith(prefix) and full.startswith(upto)):
            continue
        p = len(tok(prefix, add_special_tokens=False).input_ids)
        u = len(tok(upto, add_special_tokens=False).input_ids)
        for j in range(p, min(u, len(ids))):
            labels[j] = ids[j]
    return ids[:1024], labels[:1024]


encoded = [encode(r["messages"]) for r in rows]
frac = (sum(sum(1 for x in lab if x != -100) for _, lab in encoded)
        / sum(len(ids) for ids, _ in encoded))
log("tokenized", len(encoded), "assistant-token fraction", round(frac, 3),
    "max_len", max(len(i) for i, _ in encoded))
# sanity: decode labeled tokens of first example
ids0, lab0 = encoded[0]
log("labeled sample:", tok.decode([i for i, l in zip(ids0, lab0) if l != -100])[:200])

# ---------- LoRA ----------
from peft import LoraConfig, get_peft_model  # noqa: E402

cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    exclude_modules=r".*(vision_tower|audio_tower|vision_model|audio_model).*",
)
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()

EPOCHS, BS, ACCUM, LR = 1, 2, 4, 1e-4  # BS4 OOMed at ~step 40 on 24GB
steps_per_epoch = math.ceil(len(encoded) / (BS * ACCUM))
total_steps = steps_per_epoch * EPOCHS
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
warmup = max(1, int(0.03 * total_steps))


def lr_at(step):
    if step < warmup:
        return LR * step / warmup
    t = (step - warmup) / max(1, total_steps - warmup)
    return LR * 0.5 * (1 + math.cos(math.pi * t))


rng = random.Random(42)
order = list(range(len(encoded)))
rng.shuffle(order)
# length-bucketed batches to cut padding, order still shuffled within buckets
batches = [order[i:i + BS] for i in range(0, len(order), BS)]
batches.sort(key=lambda b: max(len(encoded[i][0]) for i in b))
bucketed = []
for i in range(0, len(batches), 50):
    chunk = batches[i:i + 50]
    rng.shuffle(chunk)
    bucketed += chunk
batches = bucketed

pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
step, micro, loss_acc, t_train = 0, 0, 0.0, time.time()
for epoch in range(EPOCHS):
    for b in batches:
        seqs = [encoded[i] for i in b]
        maxlen = max(len(s[0]) for s in seqs)
        input_ids = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
        labels = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(seqs), maxlen), dtype=torch.long)
        for k, (ids, lab) in enumerate(seqs):
            input_ids[k, :len(ids)] = torch.tensor(ids)
            labels[k, :len(lab)] = torch.tensor(lab)
            attn[k, :len(ids)] = 1
        out = model(input_ids=input_ids.cuda(), attention_mask=attn.cuda(),
                    labels=labels.cuda())
        (out.loss / ACCUM).backward()
        loss_acc += out.loss.item() / ACCUM
        micro += 1
        if micro % ACCUM == 0:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == 1:
                log(f"train step {step}/{total_steps} loss {loss_acc / 20 if step > 1 else loss_acc:.4f} "
                    f"lr {lr_at(step):.2e} elapsed {time.time()-t_train:.0f}s "
                    f"vram_gb {torch.cuda.max_memory_allocated()/1e9:.1f}")
                loss_acc = 0.0
log("train done steps", step, "seconds", round(time.time() - t_train),
    "peak_vram_gb", round(torch.cuda.max_memory_allocated() / 1e9, 1))
model.save_pretrained("/work/adapter")
log("adapter saved", sum(f.stat().st_size for f in Path("/work/adapter").rglob("*") if f.is_file()) // 1024, "KB")

model.config.use_cache = True
lora = run_suite("lora")

result = {
    "model_id": used_id, "precision": "bf16 HF (not GGUF)",
    "gpu": torch.cuda.get_device_name(0),
    "train": {"examples": len(rows), "epochs": EPOCHS, "lr": LR,
              "lora_r": 16, "lora_alpha": 32, "eff_batch": BS * ACCUM,
              "steps": step, "seconds": round(time.time() - t_train),
              "assistant_token_fraction": round(frac, 3)},
    "baseline": baseline, "lora": lora,
    "wall_seconds": round(time.time() - T0),
}
Path("/work/result.json").write_text(json.dumps(result, indent=1))
print("RESULT_JSON " + json.dumps({
    "model_id": used_id,
    "baseline": {k: baseline[k] for k in ("passed", "total", "by_axis")},
    "lora": {k: lora[k] for k in ("passed", "total", "by_axis")},
    "train_seconds": result["train"]["seconds"],
    "wall_seconds": result["wall_seconds"]}))
log("ALL DONE")
