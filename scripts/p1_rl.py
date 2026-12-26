#!/usr/bin/env python3
"""Pasqualina-1 RL-v5 GRPO sweep with rules verifier (regardless of SFT outcome).
Policy init: merged v3c checkpoint. Reward: p1_rlverifier.reward(x, out) per rollout."""
import json, os, random, subprocess, sys, pathlib, urllib.request
for mod in ["trl","peft"]:
    try: __import__(mod)
    except Exception: subprocess.run([sys.executable,"-m","pip","install","-q",mod],check=False)
import torch
from trl import GRPOConfig, GRPOTrainer
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/content")
import p1_rlverifier2 as RV2

SYSTEM_PROMPT = "Edit the text for natural American English grammar and idiom using the fewest possible changes. If no changes are needed, output the text verbatim."
TPL = "{{ bos_token }}{%- for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{%- endfor %}}"
DATA_REPO = "marinarosa/p1-data-public"
def fetch(name):
    dst="/tmp/"+name
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{DATA_REPO}/resolve/main/{name}", dst)
    return dst
def reward_fn(prompts, completions, **kw):
    rs=[]
    for p,c in zip(prompts, completions):
        x=p.rsplit("user: ",1)[-1].strip() if "user: " in p else p.strip()
        out=c.strip()
        r,_=RV2.reward_v2(x,out)
        rs.append(float(r))
    return rs
def main():
    clean=[json.loads(l) for l in open(fetch("mine_clean.jsonl"))][:400]
    dirty=[json.loads(l) for l in open(fetch("mine_dirty.jsonl"))][:800]
    pool=[r["x"] for r in clean+dirty]
    random.seed(1); random.shuffle(pool)
    pool=pool[:1000]
    ds=Dataset.from_dict({"prompt":[None]*len(pool)})
    # build prompts
    tok=AutoTokenizer.from_pretrained("/content/drive/MyDrive/pasqualina1/p1_merged_v3c", trust_remote_code=True)
    tok.chat_template=TPL
    if tok.pad_token is None or tok.pad_token_id==tok.eos_token_id: tok.pad_token=tok.bos_token
    texts=[]
    for x in pool:
        p=tok.apply_chat_template([{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":x}], tokenize=False, add_generation_prompt=True)
        texts.append(p)
    ds=Dataset.from_dict({"prompt":texts})
    cfg=GRPOConfig(output_dir="/tmp/rl_v5b", learning_rate=1e-6, num_generations=4, max_completion_length=128,
                   per_device_train_batch_size=8, gradient_accumulation_steps=4, num_train_epochs=1,
                   beta=0.001, temperature=0.8, bf16=False, fp16=False, seed=42, save_strategy="no",
                   report_to="none", use_vllm=False)
    model=AutoModelForCausalLM.from_pretrained("/content/drive/MyDrive/pasqualina1/p1_merged_v3c", trust_remote_code=True, dtype=torch.float32)
    from peft import LoraConfig, get_peft_model
    model=get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
    trainer=GRPOTrainer(model=model, args=cfg, train_dataset=ds, reward_funcs=reward_fn)
    trainer.train()
    trainer.save_model("/tmp/rl_v5b_final")
    print("[RL] done", flush=True)
if __name__=="__main__":
    main()
