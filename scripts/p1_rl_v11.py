#!/usr/bin/env python3
"""Pasqualina-1.1 GRPO training script (Colab GPU).

Initializes from marinarosa/pasqualina-1 (Apache-2.0) and runs 1 epoch of GRPO
with verifier v2.1 (ground-truth is_clean + y_gold + over-deletion guard +
mid-sentence actually hard negatives). Merges LoRA into fp16/bf16 and backs up
to Drive when mounted.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

for mod in ["trl", "peft", "datasets"]:
    try:
        __import__(mod)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod], check=False)

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, "/content")
if "__file__" in globals():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import p1_rlverifier2_1 as RV21

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)
TPL = "{{ bos_token }}{%- for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{%- endfor %}"


def reward_fn(prompts, completions, is_clean=None, y_gold=None, **kw):
    rs = []
    n = len(prompts)
    is_clean = is_clean if is_clean is not None else [None] * n
    y_gold = y_gold if y_gold is not None else [None] * n
    for p, c, ic, yg in zip(prompts, completions, is_clean, y_gold):
        x = p.rsplit("user: ", 1)[-1].strip() if "user: " in p else p.strip()
        out = c.strip()
        r, _ = RV21.reward_v21(x, out, is_clean=ic, y_gold=yg, use_harper=True)
        rs.append(float(r))
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_model", default="marinarosa/pasqualina-1")
    ap.add_argument("--pool_jsonl", default="/content/rl_v11_pool.jsonl")
    ap.add_argument("--out_dir", default="/tmp/p1_v11_rl")
    ap.add_argument("--merged_dir", default="/tmp/p1_v11_merged")
    ap.add_argument("--drive_backup", default="/content/drive/MyDrive/pasqualina1/p1_v11_rl_merged")
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--num_generations", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_samples", type=int, default=480)
    args, _ = ap.parse_known_args()

    t0 = time.perf_counter()
    harper_ok = RV21.ensure_harper(download=True)
    print(f"[RL-v1.1] Harper ready={harper_ok} | init={args.init_model}", flush=True)

    all_rows = [json.loads(l) for l in open(args.pool_jsonl, encoding="utf-8") if l.strip()]
    if args.max_samples > 0 and len(all_rows) > args.max_samples:
        # Stratified subset: keep ALL hard_neg_clean, then balance clean / dirty GEC / PT calques
        hn = [r for r in all_rows if r.get("source") == "hard_neg_clean"]
        cl = [r for r in all_rows if r.get("source") == "mine_clean_verified"]
        pt = [r for r in all_rows if r.get("source") not in ("hard_neg_clean", "mine_clean_verified", "mine_dirty_cleanpref")]
        dg = [r for r in all_rows if r.get("source") == "mine_dirty_cleanpref"]
        rows = hn + cl[:120] + pt[:160] + dg[: max(0, args.max_samples - len(hn) - 120 - 160)]
        import random as _rnd
        _rnd.Random(42).shuffle(rows)
    else:
        rows = all_rows
    n_clean = sum(1 for r in rows if r["is_clean"])
    print(f"[RL-v1.1] Pool={len(rows)} (clean={n_clean}, dirty={len(rows)-n_clean})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.init_model, trust_remote_code=True)
    tok.chat_template = TPL
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        tok.pad_token = tok.bos_token
    tok.padding_side = "left"

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["x"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    ds = Dataset.from_dict({
        "prompt": prompts,
        "is_clean": [bool(r["is_clean"]) for r in rows],
        "y_gold": [r.get("y_gold", "") for r in rows],
    })

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(f"[RL-v1.1] GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} dtype={dtype}", flush=True)

    cfg = GRPOConfig(
        output_dir=args.out_dir,
        learning_rate=args.lr,
        num_generations=args.num_generations,
        max_completion_length=80,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        beta=args.beta,
        temperature=0.8,
        bf16=use_bf16,
        fp16=False,
        logging_steps=5,
        seed=42,
        save_strategy="no",
        report_to="none",
        use_vllm=False,
    )

    base = AutoModelForCausalLM.from_pretrained(args.init_model, trust_remote_code=True, dtype=dtype)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
    )
    model = get_peft_model(base, lora_cfg)
    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        reward_funcs=reward_fn,
        processing_class=tok,
    )
    res = trainer.train()
    adapter_dir = pathlib.Path(args.out_dir) / "adapter"
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    elapsed = time.perf_counter() - t0
    summary = {
        "init_model": args.init_model,
        "pool_size": len(rows),
        "clean_count": n_clean,
        "dirty_count": len(rows) - n_clean,
        "lr": args.lr,
        "beta": args.beta,
        "epochs": args.epochs,
        "train_loss": round(float(res.training_loss), 5),
        "elapsed_sec": round(elapsed, 1),
        "log_history": trainer.state.log_history,
    }
    pathlib.Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(args.out_dir) / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[RL-v1.1] Trained in {elapsed:.1f}s | loss={summary['train_loss']}", flush=True)

    # Merge into fp16 for deployment & fast eval
    del trainer, model, base
    torch.cuda.empty_cache()
    base_cpu = AutoModelForCausalLM.from_pretrained(args.init_model, trust_remote_code=True, dtype=torch.float16, device_map="cpu")
    merged = PeftModel.from_pretrained(base_cpu, str(adapter_dir)).merge_and_unload()
    m_dir = pathlib.Path(args.merged_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(m_dir), safe_serialization=True)
    tok.save_pretrained(str(m_dir))
    (m_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[RL-v1.1] Merged saved to {m_dir}", flush=True)

    if os.path.exists("/content/drive/MyDrive"):
        os.makedirs(os.path.dirname(args.drive_backup), exist_ok=True)
        shutil.copytree(str(m_dir), args.drive_backup, dirs_exist_ok=True)
        print(f"[Backup] Copied merged v1.1 to {args.drive_backup}", flush=True)
    else:
        print("[Backup] Drive not mounted; merged lives at", m_dir, flush=True)


if __name__ == "__main__":
    main()
