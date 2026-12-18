"""Phase 2 GPU session: base A eval -> LoRA-P train/eval -> LoRA-M
train/eval -> base B eval, all on the frozen eval120.

LoRA-P: 6,000 private synthetic. LoRA-M: 4,000 private (nested pool head)
+ 2,000 external. Both 1 epoch, r16/alpha32, lr 1e-4 cosine, bf16,
assistant-only loss, effective batch 8. Eval: greedy, batched, arm-A
prompt for base/LoRA arms, arm-B prompt for the long-prompt baseline.

Results are written incrementally after every arm so a budget cutoff
still leaves a parseable partial record. Priority under a tight budget:
LoRA-P, base A, LoRA-M, base B (base A runs first here because it is
cheap insurance for the headline contrast; base B is skipped first).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-p", required=True)
    ap.add_argument("--data-m", required=True)
    ap.add_argument("--eval", default="evals/phone_eval120.json")
    ap.add_argument("--out", default="/work/phone_phase2_result.json")
    ap.add_argument("--adapter-dir", default="/work/adapters")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-seconds", type=float, default=0,
                    help="soft deadline from script start; 0 = none")
    ap.add_argument("--resume", action="store_true",
                    help="load existing --out record and skip done arms")
    ap.add_argument("--single-latency-tasks", type=int, default=10,
                    help="single-sample latency subset per arm if time "
                         "remains after all arms; 0 = skip")
    args = ap.parse_args()

    def remaining():
        if not args.budget_seconds:
            return float("inf")
        return args.budget_seconds - (time.time() - T0)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from edge_agent.phone_pilot import build_prompt, evaluate, summarize

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    log("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0),
        "budget_s", args.budget_seconds)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager")
    log("model", args.model, "params(B)",
        round(sum(p.numel() for p in model.parameters()) / 1e9, 2),
        "vram_gb", round(torch.cuda.max_memory_allocated() / 1e9, 1))

    eval_doc = json.loads(Path(args.eval).read_text())
    tasks = eval_doc["tasks"]
    log("eval tasks", len(tasks), "version", eval_doc.get("version"))

    record = {
        "model_id": args.model, "precision": "bf16 HF (not GGUF)",
        "gpu": torch.cuda.get_device_name(0),
        "eval_version": eval_doc.get("version"),
        "config": {"max_new_tokens": args.max_new_tokens,
                   "eval_batch": args.eval_batch, "seed": args.seed,
                   "lora_r": 16, "lora_alpha": 32, "lr": 1e-4,
                   "epochs": 1, "eff_batch": 8, "max_len": 1024},
        "arms": {}, "training": {}, "skipped": [],
    }
    if args.resume and Path(args.out).exists():
        prev = json.loads(Path(args.out).read_text())
        record["arms"] = prev.get("arms", {})
        record["training"] = prev.get("training", {})
        log("resumed arms", list(record["arms"]),
            "training", list(record["training"]))

    def save():
        record["wall_seconds"] = round(time.time() - T0)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(record, ensure_ascii=False, indent=1))

    def render(messages, add_generation_prompt=False):
        try:
            return tok.apply_chat_template(
                messages, tokenize=False,
                add_generation_prompt=add_generation_prompt)
        except Exception:
            msgs = [dict(m) for m in messages]
            if msgs and msgs[0]["role"] == "system":
                sysmsg = msgs.pop(0)["content"]
                msgs[0]["content"] = sysmsg + "\n\n" + msgs[0]["content"]
            return tok.apply_chat_template(
                msgs, tokenize=False,
                add_generation_prompt=add_generation_prompt)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None \
        else tok.eos_token_id

    # ---------------- batched eval ----------------
    def run_eval(label, prompt_arm):
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True
        prompts = [render(build_prompt(t, prompt_arm),
                          add_generation_prompt=True) for t in tasks]
        rows = [None] * len(tasks)
        batch_size = args.eval_batch if prompt_arm == "A" else 8
        tok.padding_side = "left"
        t_start = time.time()
        total_out_tokens = 0
        i = 0
        while i < len(tasks):
            chunk = prompts[i:i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      add_special_tokens=False)
            input_ids = enc.input_ids.cuda()
            attn = enc.attention_mask.cuda()
            try:
                with torch.no_grad():
                    out = model.generate(
                        input_ids=input_ids, attention_mask=attn,
                        max_new_tokens=args.max_new_tokens, do_sample=False,
                        pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                log(label, "OOM, retry batch", batch_size)
                continue
            gen = out[:, input_ids.shape[1]:]
            for j in range(len(chunk)):
                prompt_tokens = int(attn[j].sum())
                gen_ids = gen[j]
                # output tokens up to and including first EOS
                eos_at = (gen_ids == tok.eos_token_id).nonzero()
                n_out = int(eos_at[0]) + 1 if len(eos_at) else len(gen_ids)
                raw = tok.decode(gen_ids[:n_out],
                                 skip_special_tokens=True).strip()
                total_out_tokens += n_out
                r = evaluate(tasks[i + j], raw)
                r.update({"raw_output": raw,
                          "prompt_tokens": prompt_tokens,
                          "output_tokens": n_out})
                rows[i + j] = r
            i += len(chunk)
            done = [r for r in rows if r]
            log(label, f"{i}/{len(tasks)}",
                "pass", sum(r["passed"] for r in done),
                "elapsed", round(time.time() - t_start), "s")
        seconds = time.time() - t_start
        summary = summarize(rows)
        summary.update({
            "prompt_arm": prompt_arm,
            "prompt_tokens_mean": round(
                sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
            "output_tokens_mean": round(
                sum(r["output_tokens"] for r in rows) / len(rows), 1),
            "eval_seconds": round(seconds, 1),
            "tasks_per_min": round(len(rows) / seconds * 60, 2),
            "gen_tokens_per_s": round(total_out_tokens / seconds, 1),
            "batch_size_final": batch_size,
        })
        log(label, "TOTAL", summary["overall"],
            {a: (s["passed"], s["total"])
             for a, s in summary["by_axis"].items()},
            "prompt_tok", summary["prompt_tokens_mean"],
            "eval_s", summary["eval_seconds"])
        record["arms"][label] = {"summary": summary, "tasks": rows}
        save()
        return summary

    def single_latency(label, prompt_arm, n):
        """Optional unbatched latency on the first n eval tasks."""
        model.eval()
        tok.padding_side = "left"
        lat = []
        for t in tasks[:n]:
            text = render(build_prompt(t, prompt_arm),
                          add_generation_prompt=True)
            ids = tok(text, return_tensors="pt",
                      add_special_tokens=False).input_ids.cuda()
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(
                    ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
            lat.append({"id": t["id"], "latency_s": round(time.time() - t0, 3),
                        "output_tokens": int(out.shape[1] - ids.shape[1])})
        mean = round(sum(x["latency_s"] for x in lat) / len(lat), 3)
        log(label, "single-sample latency mean", mean, "s over", n)
        record["arms"][label]["summary"]["single_latency"] = {
            "n": n, "mean_s": mean, "tasks": lat}
        save()

    # ---------------- training ----------------
    def encode(messages):
        full = render(messages)
        ids = tok(full, add_special_tokens=False).input_ids
        labels = [-100] * len(ids)
        # single trailing assistant turn in all our data
        prefix = render(messages[:-1], add_generation_prompt=True)
        if full.startswith(prefix):
            p = len(tok(prefix, add_special_tokens=False).input_ids)
            for j in range(p, len(ids)):
                labels[j] = ids[j]
        return ids, labels

    def train_arm(label, data_path):
        nonlocal model
        rows = [json.loads(l) for l in open(data_path) if l.strip()]
        log(label, "rows in", len(rows), "from", data_path)
        encoded, dropped_long, dropped_nolabel = [], 0, 0
        for r in rows:
            ids, labels = encode(r["messages"])
            if len(ids) > 1024:
                dropped_long += 1
                continue
            if all(x == -100 for x in labels):
                dropped_nolabel += 1
                continue
            encoded.append((ids, labels))
        frac = (sum(sum(1 for x in lab if x != -100) for _, lab in encoded)
                / max(1, sum(len(ids) for ids, _ in encoded)))
        log(label, "encoded", len(encoded), "dropped_long", dropped_long,
            "dropped_nolabel", dropped_nolabel,
            "assistant_frac", round(frac, 3),
            "max_len", max(len(i) for i, _ in encoded),
            "mean_len", round(sum(len(i) for i, _ in encoded)
                              / len(encoded), 1))
        ids0, lab0 = encoded[0]
        log(label, "labeled sample:",
            tok.decode([i for i, l in zip(ids0, lab0) if l != -100])[:160])

        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            exclude_modules=r".*(vision_tower|audio_tower|vision_model|audio_model).*",
        )
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()

        eff_batch, lr = 8, 1e-4
        total_steps = math.ceil(len(encoded) / eff_batch)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
        warmup = max(1, int(0.03 * total_steps))

        def lr_at(step):
            if step < warmup:
                return lr * step / warmup
            t = (step - warmup) / max(1, total_steps - warmup)
            return lr * 0.5 * (1 + math.cos(math.pi * t))

        rng = random.Random(args.seed)
        order = list(range(len(encoded)))
        rng.shuffle(order)
        # length-bucketed micro-batches: BS4 for short seqs, BS2 for long,
        # optimizer step every eff_batch examples either way.
        micro_batches, buf = [], []
        for idx in order:
            buf.append(idx)
            bs = 4  # 48GB pod; 24GB OOMed on 262k-vocab logits
            if len(buf) >= bs:
                micro_batches.append(buf)
                buf = []
        if buf:
            micro_batches.append(buf)
        micro_batches.sort(
            key=lambda b: max(len(encoded[i][0]) for i in b))
        bucketed = []
        for i in range(0, len(micro_batches), 50):
            chunk = micro_batches[i:i + 50]
            rng.shuffle(chunk)
            bucketed += chunk
        micro_batches = bucketed

        step, examples_since_step = 0, 0
        loss_acc, loss_n, loss_history = 0.0, 0, []
        t_train = time.time()
        for b in micro_batches:
            seqs = [encoded[i] for i in b]
            maxlen = max(len(s[0]) for s in seqs)
            input_ids = torch.full((len(seqs), maxlen), pad_id,
                                   dtype=torch.long)
            labels_t = torch.full((len(seqs), maxlen), -100,
                                  dtype=torch.long)
            attn = torch.zeros((len(seqs), maxlen), dtype=torch.long)
            for k, (ids, lab) in enumerate(seqs):
                input_ids[k, :len(ids)] = torch.tensor(ids)
                labels_t[k, :len(lab)] = torch.tensor(lab)
                attn[k, :len(ids)] = 1
            out = model(input_ids=input_ids.cuda(),
                        attention_mask=attn.cuda(), labels=labels_t.cuda())
            # weight by examples so eff-batch loss is a per-example mean
            (out.loss * len(seqs) / eff_batch).backward()
            loss_acc += out.loss.item() * len(seqs)
            loss_n += len(seqs)
            examples_since_step += len(seqs)
            if examples_since_step >= eff_batch:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                examples_since_step = 0
                if step % 25 == 0 or step == 1:
                    avg = loss_acc / max(1, loss_n)
                    loss_history.append({"step": step, "loss": round(avg, 4)})
                    log(label, f"step {step}/{total_steps} loss {avg:.4f}",
                        "elapsed", round(time.time() - t_train), "s",
                        "vram_gb",
                        round(torch.cuda.max_memory_allocated() / 1e9, 1),
                        "remaining_budget_s", round(remaining()))
                    loss_acc, loss_n = 0.0, 0
        if examples_since_step:  # final partial step
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        if loss_n:
            loss_history.append(
                {"step": step, "loss": round(loss_acc / loss_n, 4)})
        seconds = time.time() - t_train
        log(label, "train done steps", step, "seconds", round(seconds),
            "loss first/last", loss_history[0], loss_history[-1])

        adapter_path = Path(args.adapter_dir) / label
        adapter_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_path))
        size_mb = round(sum(f.stat().st_size for f in adapter_path.rglob("*")
                            if f.is_file()) / 1e6, 1)
        log(label, "adapter saved", adapter_path, size_mb, "MB")

        record["training"][label] = {
            "data": data_path, "rows_in": len(rows),
            "examples_trained": len(encoded),
            "dropped_long": dropped_long,
            "dropped_nolabel": dropped_nolabel,
            "assistant_token_fraction": round(frac, 3),
            "steps": step, "seconds": round(seconds),
            "loss_history": loss_history,
            "loss_start": loss_history[0]["loss"],
            "loss_end": loss_history[-1]["loss"],
            "adapter_mb": size_mb,
        }
        save()
        model.config.use_cache = True
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        return seconds

    def unload_adapter():
        """Return to plain base model for the next arm / base eval."""
        nonlocal model
        try:
            model = model.unload()
        except Exception as e:
            log("unload failed, reloading base:", type(e).__name__, str(e)[:200])
            del model
            torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, device_map="cuda",
                attn_implementation="eager")
        torch.cuda.empty_cache()
        log("back to base model")

    # ---------------- session flow ----------------
    if "base_a" not in record["arms"]:
        run_eval("base_a", "A")

    if "lora_p" in record["training"] and "lora_p" in record["arms"]:
        p_seconds = record["training"]["lora_p"]["seconds"]
    else:
        p_seconds = train_arm("lora_p", args.data_p)
        run_eval("lora_p", "A")
        unload_adapter()

    # LoRA-M needs roughly p_seconds train + one eval; keep 10 min reserve.
    if "lora_m" in record["arms"]:
        pass
    elif remaining() > p_seconds + 900:
        train_arm("lora_m", args.data_m)
        run_eval("lora_m", "A")
        unload_adapter()
    else:
        record["skipped"].append(
            f"lora_m: remaining {round(remaining())}s <= train estimate "
            f"{round(p_seconds)}s + 900s reserve")
        log("SKIP lora_m, remaining", round(remaining()))
        save()

    if "base_b" in record["arms"]:
        pass
    elif remaining() > 900:
        run_eval("base_b", "B")
    else:
        record["skipped"].append(
            f"base_b: remaining {round(remaining())}s <= 900s")
        log("SKIP base_b, remaining", round(remaining()))
        save()

    # Optional single-sample latency, LoRA arms first. Adapters were
    # unloaded; reload each adapter only if plenty of budget remains.
    if args.single_latency_tasks and remaining() > 1500:
        from peft import PeftModel
        for label in ("lora_p", "lora_m"):
            if label not in record["arms"] or remaining() <= 900:
                continue
            model = PeftModel.from_pretrained(
                model, str(Path(args.adapter_dir) / label))
            single_latency(label, "A", args.single_latency_tasks)
            unload_adapter()
        if remaining() > 600:
            single_latency("base_a", "A", args.single_latency_tasks)

    save()
    print("RESULT_JSON " + json.dumps({
        "model_id": args.model,
        "arms": {a: v["summary"]["overall"]
                 for a, v in record["arms"].items()},
        "training": {k: {"seconds": v["seconds"],
                         "loss_start": v["loss_start"],
                         "loss_end": v["loss_end"]}
                     for k, v in record["training"].items()},
        "skipped": record["skipped"],
        "wall_seconds": record["wall_seconds"]}))
    log("ALL DONE")


if __name__ == "__main__":
    main()
