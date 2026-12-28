"""Generate Colab-compatible notebooks 02 (Stage 1 Surprisal-Gated SFT) and 03 (Stage 2 PRL Self-Teacher GRPO)."""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip() + "\n"}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip() + "\n"}


def make_nb(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP_CODE = r'''# @title Environment setup, pinned dependencies, hardware check, and seeds
%pip install -q "huggingface-hub>=2.8.0" "trackio==0.47.1" "datasets>=3.0.0" "transformers>=5.6.0" "accelerate>=1.2.0" "peft>=0.14.0" "trl>=0.15.0" "bitsandbytes>=0.45.0" "errant>=3.0.0" "spacy>=3.7.0" "rapidfuzz>=3.9.0" "matplotlib>=3.9.0"

import collections
import gc
import inspect
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import datasets
import errant
import huggingface_hub
import matplotlib.pyplot as plt
import numpy as np
import spacy
import torch
import torch.nn.functional as F
import trackio
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import get_cosine_schedule_with_warmup

try:
    spacy.load("en_core_web_sm")
except OSError:
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"], check=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


for candidate in [
    Path("/content/harness"),
    Path("/content/pasqualina-1/evals"),
    Path("/content/pasqualina-1/src"),
    Path("/content/evals"),
    Path("/content/src"),
    Path.cwd().parent.parent.parent / "harness",
    Path.cwd().parent.parent / "evals",
    Path.cwd().parent.parent / "src",
]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import metrics_v2 as M2
import paired_twins_v2_1 as PT
from hf_bucket_checkpoint_callback import (
    HfBucketCheckpointCallback,
    restore_latest_checkpoint_from_bucket,
)
from pasqualina.p1_2_eval import (
    CHAT_TEMPLATE_V11,
    SYSTEM_PROMPT_V11,
    evaluate_full_suite_v2_1,
    load_jsonl,
    make_hf_guarded_runner,
    norm,
)

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
print(
    f"Python: {platform.python_version()} | Torch: {torch.__version__} | "
    f"Transformers: {transformers.__version__} | "
    f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} "
    f"({vram_gb:.1f} GB) | BF16: {use_bf16}"
)
'''

AUTH_CODE = r'''# @title Authenticate with Hugging Face (env var first, Colab Secrets fallback)
def load_hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata  # type: ignore[import-not-found]
            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        raise RuntimeError("HF_TOKEN is not set. Pass --env HF_TOKEN=... or configure Colab Secrets.")
    os.environ["HF_TOKEN"] = token
    huggingface_hub.login(token=token, add_to_git_credential=False)
    return token


HF_TOKEN = load_hf_token()
print(f"Authenticated on Hugging Face as: {huggingface_hub.whoami(token=HF_TOKEN)['name']}")
'''

# ---------------------------------------------------------------------------
# Notebook 02: Stage 1 — Fast-Path Ablation: Surprisal-Gated SFT Only
# ---------------------------------------------------------------------------
nb02_cells = [
    md(
        """# Pasqualina 1.2 — Stage 1: Surprisal-Gated SFT Ablation (`pasqualina-1.2-lite`)

- **Experiment ID**: `p1_2-exp02-stage1-surprisal-gated-sft`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **Parent Model ($\\pi_S$)**: `marinarosa/pasqualina-1.1@63384fe50f215f954c53a64f63620bba20cf4529`
- **Datasets**: `marinarosa/pasqualina-1-2-hard-frontier` (Stage 0) + frozen `Eval Suite v2` & `v2.1`

## Falsifiable Hypothesis & 1-Variable Controlled Ablation

Frontier targets in $\\mathcal{D}_{\\text{hard}}$ contain isolated **surprisal spikes** ($s_t = -\\log \\pi_S(y^*_t \\mid x, y^*_{<t}) \\in [6, 15+]$ nats) outside `MiniCPM5-1B`'s learnable neighborhood. Standard SFT forces the 1B student to memorize those spikes, inflating gradients and eroding `no_change()` restraint.

Holding the parent weights (`pasqualina-1.1`), dataset mixture (`45% D_hard + 35% clean hard-neg/twins + 20% CoEdit anchor`), seed, LR, and optimizer steps **strictly identical**, we compare 4 loss weighting schemes on completion tokens:
1. **`vanilla`** (control): $w_t = 1$
2. **`hard_tau6`**: $w_t = \\mathbb{I}[s_t \\le 6.0]$ on dirty frontier targets ($w_t = 1$ on clean restraint rows)
3. **`hard_tau8`**: $w_t = \\mathbb{I}[s_t \\le 8.0]$ on dirty frontier targets ($w_t = 1$ on clean restraint rows)
4. **`soft_tau6`**: $w_t = \\exp(-0.5 \\max(0, s_t - 6.0))$ on dirty frontier targets ($w_t = 1$ on clean restraint rows)

**Success metric**: Surprisal-gated SFT beats both `pasqualina-1.1` and `vanilla` SFT on Paired Twin-Accuracy and OOD Probes/restraint while holding `Hard-Neg Para FPR == 0.00%` and `CoEdit >= 41.69`.
**Stop condition**: Abort any arm on NaN/Inf loss or `Hard-Neg Para FPR > 4%`.
"""
    ),
    md("## 1. Environment Setup & Hardware Check"),
    code(SETUP_CODE),
    md("## 2. Hugging Face Authentication"),
    code(AUTH_CODE),
    md("## 3. Experiment Configuration (`CONFIG`)"),
    code(
        r'''# @title Single top-level CONFIG dictionary
CONFIG = {
    "project": "pasqualina-1-2",
    "run_name": "p1_2-exp02-stage1-surprisal-gated-sft",
    "group": "stage1-surprisal-sft",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "smoke_max_steps": 5,
    # Pinned models & datasets
    "parent_model_id": "marinarosa/pasqualina-1.1",
    "parent_model_revision": "63384fe50f215f954c53a64f63620bba20cf4529",
    "hard_frontier_dataset_id": "marinarosa/pasqualina-1-2-hard-frontier",
    "eval_v2_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
    "eval_v2_dataset_revision": "df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08",
    "eval_v2_1_dataset_id": "marinarosa/pasqualina-1-2-eval-v2-1",
    # Mixture sizes (all 7,910 D_hard + ~35% clean hard-neg/twins/BR entities + ~18% CoEdit anchor)
    "n_dhard": 8000,
    "n_clean": 5000,
    "n_coedit": 2800,
    "twin_upsample": 8,
    "pt_noun_upsample": 6,
    # Shared training hyperparameters across all ablation arms
    "arms": ["vanilla", "hard_tau6", "hard_tau8", "soft_tau6"],
    "max_seq_length": 768,
    "learning_rate": 1.2e-5,
    "weight_decay": 0.01,
    "warmup_frac": 0.05,
    "num_train_epochs": 1.0,
    "effective_batch_size": 64,
    "per_device_batch_size": 16 if vram_gb >= 35.0 else (8 if vram_gb >= 20.0 else 2),
    "eval_batch_size": 64 if vram_gb >= 35.0 else 32,
    "eval_max_new_tokens": 384,
    # Storage & publishing
    "checkpoint_bucket_uri": "hf://buckets/marinarosa/pasqualina-1-2-checkpoints/stage1-lite",
    "hub_lite_model_id": "marinarosa/pasqualina-1-2-lite",
    "trackio_space_id": "marinarosa/llm-research-trackio",
    "out_report_path": "/tmp/p1_2_stage1_ablation_report.json",
}

seed_everything(CONFIG["seed"])
trackio.init(
    project=CONFIG["project"],
    name=CONFIG["run_name"] + ("-smoke" if CONFIG["smoke_test"] else ""),
    group=CONFIG["group"],
    space_id=CONFIG["trackio_space_id"],
    resume="allow",
    config=CONFIG,
)
print(f"Stage 1 arms={CONFIG['arms']} | bs={CONFIG['per_device_batch_size']} | eff_bs={CONFIG['effective_batch_size']}")
'''
    ),
    md("## 4. Load Mixture & Precompute Exact Frozen-Student Per-Token Surprisals ($s_t$)"),
    code(
        r'''# @title Load datasets and precompute exact token-level surprisals s_t under frozen pasqualina-1.1
hf_dir = Path("/tmp/p1_2_hf_in")
eval_v2_dir = Path("/tmp/eval_v2_in")
eval_v2_1_dir = Path("/tmp/eval_v2_1_in")
for d in (hf_dir, eval_v2_dir, eval_v2_1_dir):
    d.mkdir(parents=True, exist_ok=True)

huggingface_hub.snapshot_download(
    repo_id=CONFIG["hard_frontier_dataset_id"], repo_type="dataset",
    local_dir=str(hf_dir), token=HF_TOKEN,
)
huggingface_hub.snapshot_download(
    repo_id=CONFIG["eval_v2_dataset_id"], repo_type="dataset",
    revision=CONFIG["eval_v2_dataset_revision"], local_dir=str(eval_v2_dir), token=HF_TOKEN,
)
huggingface_hub.snapshot_download(
    repo_id=CONFIG["eval_v2_1_dataset_id"], repo_type="dataset",
    local_dir=str(eval_v2_1_dir), token=HF_TOKEN,
)

d_hard_all = load_jsonl(hf_dir / "d_hard.jsonl")
clean_all = load_jsonl(hf_dir / "clean_anchors.jsonl")
coedit_all = load_jsonl(hf_dir / "coedit_anchors.jsonl")
eval_twins = load_jsonl(eval_v2_1_dir / "paired_twins.jsonl")
br_ood_sent = load_jsonl(eval_v2_1_dir / "br_pre2022_ood_sent.jsonl")
br_ood_para = load_jsonl(eval_v2_1_dir / "br_pre2022_ood_para.jsonl")
br_ood_probes = load_jsonl(eval_v2_1_dir / "br_ood_curated_probes.jsonl")
marina_12 = load_jsonl(eval_v2_1_dir / "marina_12.jsonl")

rng = random.Random(CONFIG["seed"])
# Ensure all disjoint training twins & proper-noun hard negs are upsampled cleanly
twin_dirty = [r for r in d_hard_all if r.get("source") == "train_paired_twin_dirty"]
other_dhard = [r for r in d_hard_all if r.get("source") != "train_paired_twin_dirty"]
rng.shuffle(other_dhard)
dhard_mix = twin_dirty * CONFIG["twin_upsample"] + other_dhard[: CONFIG["n_dhard"]]

twin_clean = [r for r in clean_all if r.get("source") == "train_paired_twin_clean"]
noun_clean = [r for r in clean_all if r.get("source") == "pt_proper_noun_hard_neg"]
other_clean = [r for r in clean_all if r.get("source") not in ("train_paired_twin_clean", "pt_proper_noun_hard_neg")]
rng.shuffle(other_clean)
clean_mix = twin_clean * CONFIG["twin_upsample"] + noun_clean * CONFIG["pt_noun_upsample"] + other_clean[: CONFIG["n_clean"]]

rng.shuffle(coedit_all)
coedit_mix = coedit_all[: CONFIG["n_coedit"]]

train_rows = []
for r in dhard_mix:
    train_rows.append({"x": norm(r["x"]), "y": norm(r["y_star"]), "is_clean": False, "source": r.get("source", "d_hard")})
for r in clean_mix:
    train_rows.append({"x": norm(r["x"]), "y": norm(r["y_chosen"]), "is_clean": True, "source": r.get("source", "clean")})
for r in coedit_mix:
    y_val = norm(r.get("y_chosen") or r.get("y_star") or r["x"])
    train_rows.append({"x": norm(r["x"]), "y": y_val, "is_clean": (norm(r["x"]) == y_val), "source": r.get("source", "coedit")})

rng.shuffle(train_rows)
if CONFIG["smoke_test"]:
    train_rows = train_rows[:128]
    CONFIG["arms"] = ["vanilla", "hard_tau6"]

n_clean_rows = sum(r["is_clean"] for r in train_rows)
print(
    f"Stage 1 training mix: total={len(train_rows)} | dirty={len(train_rows)-n_clean_rows} "
    f"| clean={n_clean_rows} ({100*n_clean_rows/len(train_rows):.1f}%)"
)

# Precompute (or load cached) exact tokenized sequences + frozen pasqualina-1.1 surprisals s_t ONCE
tok = transformers.AutoTokenizer.from_pretrained(
    CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"], trust_remote_code=True
)
tok.chat_template = CHAT_TEMPLATE_V11
if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
    tok.pad_token = tok.bos_token
eos_id = tok.eos_token_id
pad_id = tok.pad_token_id

pre_cache_path = Path("/tmp/p1_2_stage1_precomputed.pt")
if (not CONFIG["smoke_test"]) and pre_cache_path.exists():
    cached_obj = torch.load(pre_cache_path, map_location="cpu", weights_only=False)
    precomputed = cached_obj["precomputed"]
    dirty_tok_total = cached_obj["dirty_tok_total"]
    dirty_tok_gt6 = cached_obj["dirty_tok_gt6"]
    dirty_tok_gt8 = cached_obj["dirty_tok_gt8"]
    dirty_loss_total = cached_obj.get("dirty_loss_total", 1.0)
    dirty_loss_gt6 = cached_obj.get("dirty_loss_gt6", 0.0)
    print(f"[Cache Hit] Loaded {len(precomputed)} precomputed rows from {pre_cache_path}")
else:
    ref_model = transformers.AutoModelForCausalLM.from_pretrained(
        CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"],
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto", trust_remote_code=True,
    ).eval()

    precomputed = []
    bs_pre = 48 if vram_gb >= 35.0 else (24 if vram_gb >= 20.0 else 12)
    t0 = time.perf_counter()
    dirty_tok_total = 0
    dirty_tok_gt6 = 0
    dirty_tok_gt8 = 0
    dirty_loss_total = 0.0
    dirty_loss_gt6 = 0.0

    # Length-sort for 2.5x faster precomputation
    pre_order = sorted(range(len(train_rows)), key=lambda i: len(train_rows[i]["x"]) + len(train_rows[i]["y"]))
    for start in range(0, len(pre_order), bs_pre):
        chunk = [train_rows[i] for i in pre_order[start : start + bs_pre]]
        id_lists, plens = [], []
        for r in chunk:
            p_str = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT_V11}, {"role": "user", "content": r["x"]}],
                tokenize=False, add_generation_prompt=True,
            )
            p_ids = tok.encode(p_str, add_special_tokens=False)
            c_ids = tok.encode(r["y"], add_special_tokens=False) + [eos_id]
            full_ids = (p_ids + c_ids)[: CONFIG["max_seq_length"]]
            plen = min(len(p_ids), len(full_ids) - 1)
            id_lists.append(full_ids)
            plens.append(plen)

        max_l = max(len(x) for x in id_lists)
        inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=ref_model.device)
        att = torch.zeros((len(chunk), max_l), dtype=torch.long, device=ref_model.device)
        for i, ids in enumerate(id_lists):
            inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=ref_model.device)
            att[i, : len(ids)] = 1

        with torch.inference_mode():
            logits = ref_model(input_ids=inp, attention_mask=att).logits
            shift_logits = logits[:, :-1, :].float()
            shift_tgt = inp[:, 1:]
            lps = torch.log_softmax(shift_logits, dim=-1).gather(-1, shift_tgt.unsqueeze(-1)).squeeze(-1)
            surp_np = (-lps).cpu().numpy()

        for i, (ids, plen, r) in enumerate(zip(id_lists, plens, chunk)):
            seq_len = len(ids)
            s_comp = surp_np[i, max(plen - 1, 0) : seq_len - 1].astype(np.float16)
            if not r["is_clean"]:
                s_f32 = s_comp.astype(np.float32)
                dirty_tok_total += len(s_comp)
                dirty_tok_gt6 += int(np.sum(s_f32 > 6.0))
                dirty_tok_gt8 += int(np.sum(s_f32 > 8.0))
                dirty_loss_total += float(np.sum(s_f32))
                dirty_loss_gt6 += float(np.sum(s_f32[s_f32 > 6.0]))
            precomputed.append({
                "input_ids": ids,
                "prompt_len": plen,
                "is_clean": r["is_clean"],
                "comp_surprisals": s_comp,
            })

    del ref_model
    gc.collect()
    torch.cuda.empty_cache()
    if not CONFIG["smoke_test"]:
        torch.save({
            "precomputed": precomputed,
            "dirty_tok_total": dirty_tok_total,
            "dirty_tok_gt6": dirty_tok_gt6,
            "dirty_tok_gt8": dirty_tok_gt8,
            "dirty_loss_total": dirty_loss_total,
            "dirty_loss_gt6": dirty_loss_gt6,
        }, pre_cache_path)
    print(
        f"Precomputed surprisals for {len(precomputed)} rows in {time.perf_counter()-t0:.1f}s | "
        f"Dirty tokens >6 nats: {dirty_tok_gt6}/{dirty_tok_total} ({100*dirty_tok_gt6/max(dirty_tok_total,1):.2f}%) "
        f"carrying {100*dirty_loss_gt6/max(dirty_loss_total,1e-6):.1f}% of dirty loss! | "
        f">8 nats: {dirty_tok_gt8}/{dirty_tok_total} ({100*dirty_tok_gt8/max(dirty_tok_total,1):.2f}%)"
    )
'''
    ),
    md("## 5. Train & Evaluate Controlled Surprisal-Gated SFT Ablation Arms"),
    code(
        r'''# @title Train all Stage 1 ablation arms and evaluate on full Eval Suite v2 + v2.1
annotator = errant.load("en")


def compute_token_weights(s_vals: torch.Tensor, is_clean: bool, arm: str) -> torch.Tensor:
    if is_clean or arm == "vanilla":
        return torch.ones_like(s_vals)
    if arm == "hard_tau6":
        return (s_vals <= 6.0).float()
    if arm == "hard_tau8":
        return (s_vals <= 8.0).float()
    if arm == "soft_tau6":
        return torch.exp(-0.5 * torch.clamp(s_vals - 6.0, min=0.0))
    raise ValueError(f"Unknown arm: {arm}")


def train_and_eval_arm(arm: str) -> tuple[dict, Path]:
    print(f"\n==================== STAGE 1 ARM: {arm} ====================", flush=True)
    seed_everything(CONFIG["seed"])
    import bitsandbytes as bnb

    # On T4 (no native BF16): load FP32 master weights + AMP FP16 autocast + GradScaler + PagedAdamW8bit (proven in 03b)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"],
        dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto", trust_remote_code=True,
    )
    if vram_gb < 32.0:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False

    bs = CONFIG["per_device_batch_size"]
    grad_acc = 2 if CONFIG["smoke_test"] else max(1, CONFIG["effective_batch_size"] // bs)
    # Length-bucketed microbatch ordering (2.5x faster on T4, zero padding waste)
    rng_b = random.Random(CONFIG["seed"])
    raw_idx = list(range(len(precomputed)))
    rng_b.shuffle(raw_idx)
    mega = bs * 64
    batches = []
    for m0 in range(0, len(raw_idx), mega):
        chunk = sorted(raw_idx[m0 : m0 + mega], key=lambda i: len(precomputed[i]["input_ids"]))
        for b0 in range(0, len(chunk) - bs + 1, bs):
            batches.append(chunk[b0 : b0 + bs])
    # Put longest batch FIRST so peak VRAM is stress-tested on step 1!
    if batches:
        max_bi = max(range(len(batches)), key=lambda bi: max(len(precomputed[j]["input_ids"]) for j in batches[bi]))
        first_b = batches.pop(max_bi)
        rng_b.shuffle(batches)
        batches.insert(0, first_b)

    total_micro = len(batches)
    total_opt_steps = max(1, total_micro // grad_acc)
    if CONFIG["smoke_test"]:
        total_opt_steps = min(CONFIG["smoke_max_steps"], total_opt_steps)
        total_micro = total_opt_steps * grad_acc

    if use_bf16:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"], betas=(0.9, 0.95)
        )
        scaler = None
    else:
        optimizer = bnb.optim.PagedAdamW8bit(
            model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"], betas=(0.9, 0.95)
        )
        scaler = torch.amp.GradScaler("cuda")

    warmup_steps = max(1, int(total_opt_steps * CONFIG["warmup_frac"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    loss_hist = []
    acc_loss = 0.0
    acc_w_kept = []
    t0 = time.perf_counter()

    for m_step in range(total_micro):
        batch = [precomputed[i] for i in batches[m_step]]
        max_l = max(len(b["input_ids"]) for b in batch)

        inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=model.device)
        att = torch.zeros((bs, max_l), dtype=torch.long, device=model.device)
        wts = torch.zeros((bs, max_l - 1), dtype=torch.float32, device=model.device)

        for i, b in enumerate(batch):
            ids = b["input_ids"]
            plen = b["prompt_len"]
            inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=model.device)
            att[i, : len(ids)] = 1
            s_t = torch.tensor(b["comp_surprisals"], dtype=torch.float32, device=model.device)
            w_t = compute_token_weights(s_t, b["is_clean"], arm)
            c_start = max(plen - 1, 0)
            c_end = c_start + len(w_t)
            wts[i, c_start:c_end] = w_t
            if not b["is_clean"]:
                acc_w_kept.append(float(w_t.mean().item()))

        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(input_ids=inp, attention_mask=att).logits
            active = wts > 0
            if active.any():
                sel_logits = logits[:, :-1, :][active].float()
                sel_tgt = inp[:, 1:][active]
                sel_w = wts[active]
                tok_nll = F.cross_entropy(sel_logits, sel_tgt, reduction="none")
                loss = (tok_nll * sel_w).sum() / sel_w.sum().clamp(min=1.0)
            else:
                loss = logits.sum() * 0.0

        if not torch.isfinite(loss):
            trackio.alert(title=f"Stage 1 {arm} NaN/Inf loss", text=f"Halted at micro-step {m_step}", level=trackio.AlertLevel.ERROR)
            raise RuntimeError(f"Non-finite loss in {arm} at micro-step {m_step}")

        if scaler is not None:
            scaler.scale(loss / grad_acc).backward()
        else:
            (loss / grad_acc).backward()
        acc_loss += float(loss.item())

        if (m_step + 1) % grad_acc == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            mean_loss = acc_loss / grad_acc
            loss_hist.append((opt_step, mean_loss))
            acc_loss = 0.0
            if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
                wk = float(np.mean(acc_w_kept[-200:])) if acc_w_kept else 1.0
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"  [{arm}] step {opt_step}/{total_opt_steps} | loss={mean_loss:.4f} | "
                    f"gnorm={grad_norm:.2f} | dirty_w_mean={wk:.3f} | lr={lr_now:.2e} | {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )
                trackio.log({
                    f"s1_{arm}/loss": mean_loss,
                    f"s1_{arm}/grad_norm": grad_norm,
                    f"s1_{arm}/dirty_w_mean": wk,
                    f"s1_{arm}/lr": lr_now,
                }, step=opt_step)

    # Free optimizer VRAM BEFORE saving FP16/BF16 weights and running Eval Suite v2 + v2.1!
    del optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()

    ckpt_dir = Path(f"/tmp/p1_2_stage1_{arm}")
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = model.to(save_dtype).eval()
    model.config.use_cache = True
    model.save_pretrained(str(ckpt_dir), safe_serialization=True)
    tok.save_pretrained(str(ckpt_dir))

    runner = make_hf_guarded_runner(
        model, tok, batch_size=CONFIG["eval_batch_size"],
        max_input_length=CONFIG["max_seq_length"], max_new_tokens=CONFIG["eval_max_new_tokens"],
    )
    ev = evaluate_full_suite_v2_1(
        runner, annotator, M2, eval_v2_dir, eval_twins,
        run_name=f"stage1_{arm}",
        br_ood_sent=br_ood_sent, br_ood_para=br_ood_para,
        br_ood_probes=br_ood_probes, marina_12=marina_12,
        smoke_limit=8 if CONFIG["smoke_test"] else None,
    )
    ev["train_loss_hist"] = loss_hist
    ev["dirty_weight_mean"] = round(float(np.mean(acc_w_kept)) if acc_w_kept else 1.0, 4)

    print(
        f"  [{arm} EVAL] CoEdit={ev['coedit_val']['F0.5']} | PT_Sent={ev['pt_calques_sent']['F0.5']} "
        f"(min={ev['pt_sent_min_cat_f05']}) | PT_Para={ev['pt_calques_para']['F0.5']} "
        f"(Pres={ev['pt_calques_para_pres']['clean_sentence_preservation_pct']}%) | "
        f"HN_Sent={ev['hard_neg_sent_fpr']}% | HN_Para={ev['hard_neg_para']['para_fpr_pct']}% | "
        f"Twins={ev['paired_twins']['paired_twin_accuracy_pct']}% | "
        f"OOD_Probes={ev['br_ood_curated_probes']['errant']['F0.5']} (PropKeep={ev['br_ood_curated_probes']['proper_noun_keep']})",
        flush=True,
    )
    trackio.log({
        f"eval_{arm}/coedit_f05": ev["coedit_val"]["F0.5"],
        f"eval_{arm}/pt_sent_f05": ev["pt_calques_sent"]["F0.5"],
        f"eval_{arm}/pt_para_f05": ev["pt_calques_para"]["F0.5"],
        f"eval_{arm}/para_pres_pct": ev["pt_calques_para_pres"]["clean_sentence_preservation_pct"],
        f"eval_{arm}/hn_para_fpr": ev["hard_neg_para"]["para_fpr_pct"],
        f"eval_{arm}/paired_twin_acc": ev["paired_twins"]["paired_twin_accuracy_pct"],
        f"eval_{arm}/ood_probes_f05": ev["br_ood_curated_probes"]["errant"]["F0.5"],
    }, step=total_opt_steps)

    del model
    # Clear ERRANT parse/edit caches between arms to keep Standard T4 CPU RAM low
    for attr in ("_p1_parse_cache", "_p1_edits_cache"):
        c = getattr(annotator, attr, None)
        if isinstance(c, dict):
            c.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return ev, ckpt_dir


partial_path = Path("/tmp/p1_2_stage1_partial.json")
arm_results = json.loads(partial_path.read_text(encoding="utf-8")) if (not CONFIG["smoke_test"] and partial_path.exists()) else {}
arm_dirs = {}
for arm in CONFIG["arms"]:
    cdir_existing = Path(f"/tmp/p1_2_stage1_{arm}")
    if (not CONFIG["smoke_test"]) and (arm in arm_results) and cdir_existing.exists():
        print(f"[Stage 1 Resume] Reusing already-completed arm: {arm}")
        arm_dirs[arm] = cdir_existing
        continue
    ev, cdir = train_and_eval_arm(arm)
    arm_results[arm] = ev
    arm_dirs[arm] = cdir
    if not CONFIG["smoke_test"]:
        partial_path.write_text(json.dumps(arm_results, indent=2, ensure_ascii=False), encoding="utf-8")


# Rank arms strictly by Promotion Gate priority: Hard-Neg Para FPR == 0 -> Twin Acc + OOD Probes + PT Para + CoEdit
def _rank_key(arm: str) -> tuple:
    ev = arm_results[arm]
    hn_ok = int(ev["hard_neg_para"]["para_fpr_pct"] == 0.0)
    co_ok = int(ev["coedit_val"]["F0.5"] >= 41.69)
    composite = (
        ev["paired_twins"]["paired_twin_accuracy_pct"]
        + 0.6 * ev["br_ood_curated_probes"]["errant"]["F0.5"]
        + 0.4 * ev["pt_calques_para"]["F0.5"]
        + 0.3 * ev["coedit_val"]["F0.5"]
        - 1.0 * ev["hard_neg_sent_fpr"]
    )
    return (hn_ok, co_ok, composite)


best_arm = max(CONFIG["arms"], key=_rank_key)
print(f"\n>>> STAGE 1 WINNER: {best_arm} <<<")

# Upload winning Stage 1 lite checkpoint to private HF repo & sync to bucket
best_rev = "smoke"
if not CONFIG["smoke_test"]:
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.create_repo(CONFIG["hub_lite_model_id"], repo_type="model", private=True, exist_ok=True)
    cinfo = api.upload_folder(
        repo_id=CONFIG["hub_lite_model_id"], repo_type="model",
        folder_path=str(arm_dirs[best_arm]),
        commit_message=f"Stage 1 Surprisal-Gated SFT winner ({best_arm})",
    )
    best_rev = cinfo.oid
    print(f"Published private Stage 1 winner: {CONFIG['hub_lite_model_id']}@{best_rev}")
    # Also prune non-winning local dirs to save /tmp disk
    for a, d in arm_dirs.items():
        if a != best_arm and d.exists():
            shutil.rmtree(d)

stage1_report = {
    "run_name": CONFIG["run_name"],
    "best_arm": best_arm,
    "hub_lite_model_id": CONFIG["hub_lite_model_id"],
    "hub_lite_revision": best_rev,
    "dirty_tok_gt6_pct": round(100 * dirty_tok_gt6 / max(dirty_tok_total, 1), 2),
    "dirty_tok_gt8_pct": round(100 * dirty_tok_gt8 / max(dirty_tok_total, 1), 2),
    "arms": arm_results,
}
Path(CONFIG["out_report_path"]).write_text(json.dumps(stage1_report, indent=2, ensure_ascii=False), encoding="utf-8")
trackio.finish()
'''
    ),
    md("## 6. Stage 1 Ablation Comparison Chart"),
    code(
        r'''# @title Plot Stage 1 Ablation (Vanilla vs Surprisal-Gated SFT)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)

arms = CONFIG["arms"]
x_pos = np.arange(len(arms))
w = 0.25
axes[0].bar(x_pos - w, [arm_results[a]["paired_twins"]["paired_twin_accuracy_pct"] for a in arms], width=w, label="Paired Twin Acc %", color="#f28e2b")
axes[0].bar(x_pos, [arm_results[a]["br_ood_curated_probes"]["errant"]["F0.5"] for a in arms], width=w, label="OOD Probes F0.5", color="#e15759")
axes[0].bar(x_pos + w, [arm_results[a]["pt_calques_para"]["F0.5"] for a in arms], width=w, label="PT Para F0.5", color="#59a14f")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(arms)
axes[0].set_ylim(0, 108)
axes[0].set_ylabel("Score / %")
axes[0].set_title("Stage 1: Surprisal-Gated SFT vs Vanilla SFT")
axes[0].legend(fontsize=8)

axes[1].bar(x_pos - w/2, [arm_results[a]["coedit_val"]["F0.5"] for a in arms], width=w, label="CoEdit F0.5", color="#4e79a7")
axes[1].bar(x_pos + w/2, [arm_results[a]["clean_ame_sent_fpr"] for a in arms], width=w, label="Clean Sent FPR % (lower=better)", color="#b07aa1")
axes[1].axhline(42.19, color="#4e79a7", linestyle="--", linewidth=1, label="v1.1 CoEdit (42.19)")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(arms)
axes[1].set_ylabel("Score / FPR %")
axes[1].set_title("CoEdit Anchor & Restraint Check")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()
'''
    ),
]

# ---------------------------------------------------------------------------
# Notebook 03: Stage 2 — Full Pedagogical RL (Privileged Self-Teacher GRPO)
# ---------------------------------------------------------------------------
nb03_cells = [
    md(
        """# Pasqualina 1.2 — Stage 2: Full Pedagogical RL (Privileged Self-Teacher GRPO)

- **Experiment ID**: `p1_2-exp03-stage2-prl-teacher-grpo`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **Base Weights (both $\\pi_S$ frozen and $\\pi_T$ LoRA parent)**: `marinarosa/pasqualina-1.1@63384fe50f215f954c53a64f63620bba20cf4529`
- **Dataset**: Hard Frontier `marinarosa/pasqualina-1-2-hard-frontier` (`d_hard.jsonl`)

## Falsifiable Hypothesis & Spike-Aware Pedagogy Reward

Instead of blind GRPO (which stalled in v1.1 because `MiniCPM5-1B` could not stumble upon hard multi-error fixes), we train a **privileged self-teacher** $\\pi_T(\\cdot \\mid x, c)$ initialized from `pasqualina-1.1` (LoRA `r=32`) that sees $c = \\{\\text{gold}: y^*, \\text{errors}: [\\dots]\\}$ and optimizes a **spike-aware student reachability reward** computed directly from the **frozen unprivileged student** $\\pi_S(\\cdot \\mid x)$ (via zero-copy `model.disable_adapter()` in the same VRAM):

1. **Deterministic Verifier $R(x, c, \\tau) \\in [0, 1]$**: multi-ref ERRANT $F_{0.5}$ (with safe contraction/synonym expansion) + verbatim clean sibling-sentence preservation + `guards.py` integrity (`0.0` on role/chatter/repeat/protected-token/digit violations or lazy identity copy on dirty $x$).
2. **Top-3 Spike Penalty**: $S_{\\text{top}3}(\\tau, x) = \\frac{1}{3} \\sum_{j=1}^3 s_{(j)}$ where $s_t = -\\log \\pi_S(\\tau_t \\mid x, \\tau_{<t})$.
3. **Gated Combined Teacher Reward** (guarantees every verified success $R \\ge \\delta$ strictly dominates any failure $R < \\delta$, preventing lazy identity-copy reward hacking):
   $$R_{\\text{ped}}(x, c, \\tau) = \\begin{cases} R(x, c, \\tau) + \\lambda \\cdot \\mathrm{clip}\\!\\left(1 - \\dfrac{S_{\\text{top}3}(\\tau, x)}{12.0},\\; 0,\\; 1\\right) & \\text{if } R(x, c, \\tau) \\ge \\delta \\\\ 0.5 \\cdot R(x, c, \\tau) & \\text{if } R(x, c, \\tau) < \\delta \\end{cases}$$

**Success metric**: $\\pi_T$ achieves high verified task success ($R \\ge 0.85$) on $\\mathcal{D}_{\\text{hard}}$ while strictly lowering top-3 student surprisal $S_{\\text{top}3}$ relative to raw frontier targets $y^*$.
"""
    ),
    md("## 1. Environment Setup & Hardware Check"),
    code(SETUP_CODE),
    md("## 2. Hugging Face Authentication"),
    code(AUTH_CODE),
    md("## 3. Experiment Configuration (`CONFIG`)"),
    code(
        r'''# @title Single top-level CONFIG dictionary
from trl import GRPOConfig, GRPOTrainer

CONFIG = {
    "project": "pasqualina-1-2",
    "run_name": "p1_2-exp03-stage2-prl-teacher-grpo",
    "group": "stage2-prl-teacher",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "smoke_max_steps": 5,
    # Pinned parent & Hard Frontier dataset
    "parent_model_id": "marinarosa/pasqualina-1.1",
    "parent_model_revision": "63384fe50f215f954c53a64f63620bba20cf4529",
    "hard_frontier_dataset_id": "marinarosa/pasqualina-1-2-hard-frontier",
    # Privileged teacher prompt
    "teacher_system_prompt": (
        "Edit the text for natural American English grammar and idiom using the fewest "
        "possible changes. If no changes are needed, output the text verbatim. "
        "Use the privileged reference and error tags to produce the closest valid minimal American English rewrite."
    ),
    # PRL reward hyperparameters
    "delta_gate": 0.85,
    "spike_top_k": 3,
    "spike_ceil_nats": 12.0,
    "lambda_reach": 0.50,
    # GRPO schedule: covers 100% of >6-nat spiked rows (~1,151) + hardest multi-error paragraphs (1,600 prompts = 200 steps)
    "prl_train_prompts": 1600,
    "num_generations": 8 if vram_gb >= 35.0 else 4,
    "per_device_train_batch_size": 8 if vram_gb >= 35.0 else 4,
    "gradient_accumulation_steps": 4 if vram_gb >= 35.0 else 8,
    "max_completion_length": 256,
    "learning_rate": 5e-6,
    "beta": 0.01,
    "temperature": 0.85,
    "num_train_epochs": 1.0,
    "lora_r": 32,
    "lora_alpha": 64,
    # Rollout generation for Stage 3 assimilation dataset
    "distill_num_samples": 4,
    "distill_temperature": 0.45,
    "distill_batch_size": 48 if vram_gb >= 35.0 else 24,
    # Storage & HF repos
    "output_dir": "/tmp/p1_2_prl_teacher",
    "checkpoint_bucket_uri": "hf://buckets/marinarosa/pasqualina-1-2-checkpoints/stage2-prl-teacher",
    "hub_teacher_repo_id": "marinarosa/pasqualina-1-2-prl-teacher",
    "hub_distill_dataset_id": "marinarosa/pasqualina-1-2-prl-rollouts",
    "trackio_space_id": "marinarosa/llm-research-trackio",
    "out_report_path": "/tmp/p1_2_stage2_prl_report.json",
}

seed_everything(CONFIG["seed"])
trackio.init(
    project=CONFIG["project"],
    name=CONFIG["run_name"] + ("-smoke" if CONFIG["smoke_test"] else ""),
    group=CONFIG["group"],
    space_id=CONFIG["trackio_space_id"],
    resume="allow",
    config=CONFIG,
)
print(
    f"Stage 2 PRL Teacher | vram={vram_gb:.1f}GB | num_gen={CONFIG['num_generations']} "
    f"bs={CONFIG['per_device_train_batch_size']} acc={CONFIG['gradient_accumulation_steps']} smoke={CONFIG['smoke_test']}"
)
'''
    ),
    md("## 4. Load $\\mathcal{D}_{\\text{hard}}$, Build Privileged Prompts & Multi-Ref Verifier + Zero-Copy Student Surprisal Scorer"),
    code(
        r'''# @title Prepare D_hard privileged prompts, verifier R(x,c,tau), and zero-copy student surprisal scorer
hf_dir = Path("/tmp/p1_2_hf_in")
hf_dir.mkdir(parents=True, exist_ok=True)
huggingface_hub.snapshot_download(
    repo_id=CONFIG["hard_frontier_dataset_id"], repo_type="dataset",
    local_dir=str(hf_dir), token=HF_TOKEN,
)
d_hard_all = load_jsonl(hf_dir / "d_hard.jsonl")
print(f"Loaded D_hard: {len(d_hard_all)} rows")

# Prioritize ALL >6-nat spiked rows first, then remaining high-spike / multi-error paragraphs
rng = random.Random(CONFIG["seed"])
tier1 = [r for r in d_hard_all if r.get("surprisal", {}).get("max_s", 0.0) > 6.0 or r.get("source") in ("train_paired_twin_dirty", "learner_curated")]
tier2 = [r for r in d_hard_all if r not in tier1 and (r.get("granularity") == "paragraph" or r.get("surprisal", {}).get("max_s", 0.0) >= 3.5)]
rng.shuffle(tier1)
rng.shuffle(tier2)
spiky_hard = tier1 + tier2
prl_rows = spiky_hard[: (32 if CONFIG["smoke_test"] else CONFIG["prl_train_prompts"])]
rng.shuffle(prl_rows)
print(
    f"Selected PRL GRPO training subset: {len(prl_rows)} rows "
    f"(para={sum(r['granularity']=='paragraph' for r in prl_rows)}, "
    f"median raw max_s={np.median([r['surprisal']['max_s'] for r in prl_rows]):.2f} nats, "
    f"median raw top3_s={np.median([r['surprisal']['top3_mean_s'] for r in prl_rows]):.2f} nats)"
)

tok = transformers.AutoTokenizer.from_pretrained(
    CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"], trust_remote_code=True
)
tok.chat_template = CHAT_TEMPLATE_V11
if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
    tok.pad_token = tok.bos_token
eos_id = tok.eos_token_id
pad_id = tok.pad_token_id


def make_privileged_prompt(row: dict) -> str:
    pc = row.get("priv_context", {})
    errs = ", ".join(pc.get("errors") or [row.get("category", "general_gec")])
    y_star = norm(pc.get("gold") or row["y_star"])
    x = norm(row["x"])
    return tok.apply_chat_template(
        [
            {"role": "system", "content": CONFIG["teacher_system_prompt"]},
            {"role": "context", "content": f"errors=[{errs}] | reference={y_star}"},
            {"role": "user", "content": x},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def make_unprivileged_prompt(x: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT_V11}, {"role": "user", "content": norm(x)}],
        tokenize=False,
        add_generation_prompt=True,
    )


# Safe deterministic multi-ref expansion (contractions & equivalent minimal PT-BR fixes)
_EQUIV_SUBS = [
    (r"\bI have\b", "I've"), (r"\bI've\b", "I have"),
    (r"\bIt is\b", "It's"), (r"\bIt's\b", "It is"),
    (r"\bWe are\b", "We're"), (r"\bWe're\b", "We are"),
    (r"\bdo not\b", "don't"), (r"\bdon't\b", "do not"),
    (r"\bcannot\b", "can't"), (r"\bcan't\b", "cannot"),
    (r"\bintend to\b", "plan to"), (r"\bplan to\b", "intend to"),
    (r"\bthinking of\b", "thinking about"), (r"\bthinking about\b", "thinking of"),
    (r"\bcarry out\b", "conduct"), (r"\bcarry out\b", "run"),
]


def expand_safe_refs(y_star: str) -> list[str]:
    refs = [y_star]
    for pat, rep in _EQUIV_SUBS:
        cand = re.sub(pat, rep, y_star, count=1)
        if cand != y_star and cand not in refs:
            refs.append(cand)
            if len(refs) >= 4:
                break
    return refs


rl_annotator = errant.load("en")
_PARSE_CACHE: dict[str, object] = {}
_EDITS_CACHE: dict[tuple[str, str], frozenset] = {}


def _get_edits(a: str, b: str) -> frozenset:
    if a == b:
        return frozenset()
    key = (a, b)
    res = _EDITS_CACHE.get(key)
    if res is None:
        if len(_PARSE_CACHE) > 25_000:
            _PARSE_CACHE.clear()
            _EDITS_CACHE.clear()
        pa = _PARSE_CACHE.get(a)
        if pa is None:
            pa = rl_annotator.parse(a)
            _PARSE_CACHE[a] = pa
        pb = _PARSE_CACHE.get(b)
        if pb is None:
            pb = rl_annotator.parse(b)
            _PARSE_CACHE[b] = pb
        res = frozenset((e.o_start, e.o_end, e.c_str) for e in rl_annotator.annotate(pa, pb) if e.type != "noop")
        _EDITS_CACHE[key] = res
    return res


def task_verifier_01(x: str, out: str, y_star: str, clean_sents: list[str]) -> float:
    """Deterministic verifier R(x, c, tau) in [0, 1] reusing GRPO v2.2 + guards.py integrity."""
    x, out, y_star = norm(x), norm(out), norm(y_star)
    if not out or out == x:
        return 0.0
    if M2.ROLE_LEAK_RE.match(out) or M2._has_new_4gram_loop(x, out):
        return 0.0
    if M2.CHATTER_RE.search(out) and not M2.CHATTER_RE.search(x):
        return 0.0
    # Protected tokens & digit invariance
    prot = M2.URL_EMAIL_HANDLE_RE.findall(x) + M2.INLINE_CODE_RE.findall(x)
    if any(t not in out for t in prot):
        return 0.0
    d_x, d_o, d_g = sorted(M2.DIGIT_RE.findall(x)), sorted(M2.DIGIT_RE.findall(out)), sorted(M2.DIGIT_RE.findall(y_star))
    if d_o != d_x and d_o != d_g:
        return 0.0
    wx, wo = max(len(x.split()), 1), len(out.split())
    if wx >= 8 and (wo / wx < 0.72 or wo / wx > 1.30):
        return 0.0

    refs = expand_safe_refs(y_star)
    if out in refs:
        f05 = 1.0
    else:
        h_ed = _get_edits(x, out)
        f05 = 0.0
        for ref in refs:
            g_ed = _get_edits(x, ref)
            tp = len(g_ed & h_ed)
            fp = len(h_ed - g_ed)
            fn = len(g_ed - h_ed)
            f05 = max(f05, M2._f05(tp, fp, fn))

    # Verbatim sibling-sentence preservation inside paragraphs
    if clean_sents:
        preserved = sum(1 for cs in clean_sents if cs in out)
        pres_ratio = preserved / len(clean_sents)
        if pres_ratio < 1.0:
            f05 *= (0.65 * pres_ratio)
    return float(max(0.0, min(1.0, f05)))


# Load base model + LoRA adapter for privileged teacher pi_T
base = transformers.AutoModelForCausalLM.from_pretrained(
    CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"],
    dtype=torch.bfloat16 if use_bf16 else torch.float16,
    device_map="auto", trust_remote_code=True,
)
lora_cfg = LoraConfig(
    r=CONFIG["lora_r"],
    lora_alpha=CONFIG["lora_alpha"],
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)
teacher_model = get_peft_model(base, lora_cfg)
teacher_model.print_trainable_parameters()


def score_student_top_k_surprisal(xs: list[str], taus: list[str], top_k: int = 3, mb: int = 8) -> list[float]:
    """Compute top-k token surprisal under FROZEN unprivileged student pi_S via zero-copy disable_adapter()."""
    if not xs:
        return []
    was_training = teacher_model.training
    prev_cache = getattr(teacher_model.config, "use_cache", True)
    teacher_model.eval()
    teacher_model.config.use_cache = False
    out_scores = []

    for s0 in range(0, len(xs), mb):
        sub_x = xs[s0 : s0 + mb]
        sub_t = taus[s0 : s0 + mb]
        id_lists, plens = [], []
        for x, tau in zip(sub_x, sub_t):
            p_ids = tok.encode(make_unprivileged_prompt(x), add_special_tokens=False)
            c_ids = tok.encode(norm(tau), add_special_tokens=False) + [eos_id]
            full_ids = (p_ids + c_ids)[:768]
            plen = min(len(p_ids), len(full_ids) - 1)
            id_lists.append(full_ids)
            plens.append(plen)

        max_l = max(len(z) for z in id_lists)
        inp = torch.full((len(sub_x), max_l), pad_id, dtype=torch.long, device=teacher_model.device)
        att = torch.zeros((len(sub_x), max_l), dtype=torch.long, device=teacher_model.device)
        for i, ids in enumerate(id_lists):
            inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=teacher_model.device)
            att[i, : len(ids)] = 1

        with teacher_model.disable_adapter(), torch.inference_mode():
            logits = teacher_model(input_ids=inp, attention_mask=att).logits
            shift_logits = logits[:, :-1, :].float()
            shift_tgt = inp[:, 1:]
            lps = torch.log_softmax(shift_logits, dim=-1).gather(-1, shift_tgt.unsqueeze(-1)).squeeze(-1)
            surp_np = (-lps).cpu().numpy()

        for i, (ids, plen) in enumerate(zip(id_lists, plens)):
            c_start = max(plen - 1, 0)
            vals = surp_np[i, c_start : len(ids) - 1]
            if len(vals) == 0:
                out_scores.append(CONFIG["spike_ceil_nats"])
            else:
                top_vals = np.sort(vals)[::-1][:top_k]
                out_scores.append(float(np.mean(top_vals)))

    teacher_model.config.use_cache = prev_cache
    if was_training:
        teacher_model.train()
    return out_scores


# Sanity check zero-copy student surprisal scorer
_chk_s = score_student_top_k_surprisal([prl_rows[0]["x"]], [prl_rows[0]["y_star"]], top_k=CONFIG["spike_top_k"])[0]
print(
    f"[Sanity Check] disable_adapter() top3_s={_chk_s:.3f} vs Stage 0 precomputed top3_s={prl_rows[0]['surprisal']['top3_mean_s']:.3f}"
)
assert abs(_chk_s - prl_rows[0]["surprisal"]["top3_mean_s"]) < 0.05, "Surprisal mismatch between disable_adapter() and Stage 0!"

_PRL_STATS = {"calls": 0, "t0": time.perf_counter(), "succ_hist": [], "top3_hist": [], "rew_std_hist": []}


def prl_reward_fn(prompts, completions, x_orig=None, y_star=None, clean_sentences=None, **kw):
    _PRL_STATS["calls"] += 1
    n = len(completions)
    taus = [
        (c[0]["content"] if isinstance(c, list) and c and isinstance(c[0], dict) else str(c))
        for c in completions
    ]
    xs = [str(x_orig[i]) for i in range(n)]
    ys = [str(y_star[i]) for i in range(n)]
    css = [list(clean_sentences[i]) if clean_sentences is not None else [] for i in range(n)]

    # 1. Task verifier R in [0, 1]
    r_tasks = [task_verifier_01(x, tau, yg, cs) for x, tau, yg, cs in zip(xs, taus, ys, css)]

    # 2. Compute student top-k surprisal ONLY for rollouts passing R >= delta (saves GPU time!)
    pass_idxs = [i for i, r in enumerate(r_tasks) if r >= CONFIG["delta_gate"]]
    top3_map = {}
    if pass_idxs:
        pass_top3 = score_student_top_k_surprisal(
            [xs[i] for i in pass_idxs], [taus[i] for i in pass_idxs], top_k=CONFIG["spike_top_k"]
        )
        for idx, s_val in zip(pass_idxs, pass_top3):
            top3_map[idx] = s_val

    rewards = []
    for i, r in enumerate(r_tasks):
        if r >= CONFIG["delta_gate"]:
            s_top = top3_map[i]
            reach_bonus = max(0.0, min(1.0, 1.0 - s_top / CONFIG["spike_ceil_nats"]))
            rewards.append(round(r + CONFIG["lambda_reach"] * reach_bonus, 4))
        else:
            rewards.append(round(0.5 * r, 4))

    succ_rate = 100.0 * len(pass_idxs) / max(n, 1)
    mean_top3 = float(np.mean(list(top3_map.values()))) if top3_map else float("nan")
    r_std = float(np.std(rewards))
    _PRL_STATS["succ_hist"].append((_PRL_STATS["calls"], succ_rate))
    if not math.isnan(mean_top3):
        _PRL_STATS["top3_hist"].append((_PRL_STATS["calls"], mean_top3))
    _PRL_STATS["rew_std_hist"].append((_PRL_STATS["calls"], r_std))

    if _PRL_STATS["calls"] == 1 or _PRL_STATS["calls"] % 15 == 0:
        print(
            f"  [PRL Call #{_PRL_STATS['calls']}] n={n} | succ(R>={CONFIG['delta_gate']})={succ_rate:.1f}% | "
            f"top3_s={mean_top3:.2f} | rew_mean={np.mean(rewards):.3f} std={r_std:.3f} | "
            f"elapsed={time.perf_counter()-_PRL_STATS['t0']:.0f}s",
            flush=True,
        )
        trackio.log({
            "prl/task_success_rate": succ_rate,
            "prl/top3_surprisal_pass": mean_top3 if not math.isnan(mean_top3) else 0.0,
            "prl/reward_mean": float(np.mean(rewards)),
            "prl/reward_std": r_std,
        }, step=_PRL_STATS["calls"])
    return rewards
'''
    ),
    md("## 5. Train Privileged Self-Teacher $\\pi_T$ with GRPO"),
    code(
        r'''# @title Run GRPO on privileged self-teacher pi_T with HF Bucket checkpointing
ds = datasets.Dataset.from_dict({
    "prompt": [make_privileged_prompt(r) for r in prl_rows],
    "x_orig": [r["x"] for r in prl_rows],
    "y_star": [r["y_star"] for r in prl_rows],
    "clean_sentences": [r.get("clean_sentences", []) for r in prl_rows],
})

bucket_cb = HfBucketCheckpointCallback(
    CONFIG["checkpoint_bucket_uri"], prefix="prl_grpo", private=True, max_remote_checkpoints=3, token=HF_TOKEN,
)

is_t4 = 0.0 < vram_gb < 20.0
cfg_sig = inspect.signature(GRPOConfig.__init__).parameters
grpo_kwargs = dict(
    output_dir=CONFIG["output_dir"],
    learning_rate=CONFIG["learning_rate"],
    num_generations=CONFIG["num_generations"],
    max_completion_length=CONFIG["max_completion_length"],
    per_device_train_batch_size=CONFIG["per_device_train_batch_size"],
    gradient_accumulation_steps=CONFIG["gradient_accumulation_steps"],
    num_train_epochs=CONFIG["num_train_epochs"],
    max_steps=CONFIG["smoke_max_steps"] if CONFIG["smoke_test"] else -1,
    beta=CONFIG["beta"],
    temperature=CONFIG["temperature"],
    bf16=use_bf16,
    fp16=(not use_bf16) and torch.cuda.is_available(),
    gradient_checkpointing=vram_gb < 35.0,
    max_grad_norm=1.0,
    logging_steps=1 if CONFIG["smoke_test"] else 5,
    save_strategy="no" if CONFIG["smoke_test"] else "steps",
    save_steps=50,
    save_total_limit=2,
    seed=CONFIG["seed"],
    report_to="none",
)
if "use_vllm" in cfg_sig:
    grpo_kwargs["use_vllm"] = False
if "generation_batch_size" in cfg_sig:
    grpo_kwargs["generation_batch_size"] = CONFIG["per_device_train_batch_size"] * (1 if CONFIG["smoke_test"] else 2)

grpo_args = GRPOConfig(**grpo_kwargs)


class TrackioDirectCallback(transformers.TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            numeric = {f"grpo/{k}": float(v) for k, v in logs.items() if isinstance(v, (int, float))}
            if numeric:
                trackio.log(numeric, step=state.global_step)


resume_ckpt = restore_latest_checkpoint_from_bucket(
    CONFIG["checkpoint_bucket_uri"], CONFIG["output_dir"],
    prefix="smoke-noop" if CONFIG["smoke_test"] else "prl_grpo", token=HF_TOKEN,
)
if resume_ckpt:
    print(f"[PRL Resume] Restored teacher checkpoint from bucket: {resume_ckpt}")

trainer = GRPOTrainer(
    model=teacher_model,
    args=grpo_args,
    train_dataset=ds,
    reward_funcs=prl_reward_fn,
    processing_class=tok,
    callbacks=[TrackioDirectCallback()] if CONFIG["smoke_test"] else [TrackioDirectCallback(), bucket_cb],
)
res = trainer.train(resume_from_checkpoint=resume_ckpt)
print(f"[PRL Teacher GRPO Done] train_loss={res.training_loss:.5f}")

adapter_dir = Path(CONFIG["output_dir"]) / "final_teacher_adapter"
trainer.save_model(str(adapter_dir))
tok.save_pretrained(str(adapter_dir))
if not CONFIG["smoke_test"]:
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.create_repo(CONFIG["hub_teacher_repo_id"], repo_type="model", private=True, exist_ok=True)
    cinfo_t = api.upload_folder(
        repo_id=CONFIG["hub_teacher_repo_id"], repo_type="model",
        folder_path=str(adapter_dir),
        commit_message="Stage 2: Privileged Self-Teacher pi_T LoRA adapter (PRL GRPO)",
    )
    teacher_rev = cinfo_t.oid
    print(f"Published private PRL self-teacher adapter: {CONFIG['hub_teacher_repo_id']}@{teacher_rev}")
else:
    teacher_rev = "smoke"
'''
    ),
    md(
        """## 6. Generate Self-Teachable Verified Dataset ($\\mathcal{D}_{\\text{PRL}}$) Across $\\mathcal{D}_{\\text{hard}}$

Using the trained privileged self-teacher $\\pi_T(\\cdot \\mid x, c)$, we sample `1` greedy + `3` stochastic (`temp=0.45`) rollouts for every $x \\in \\mathcal{D}_{\\text{hard}}$, filter strictly to **verified successes** ($R(x, c, \\tau) \\ge \\delta = 0.85$), and pick the valid rollout with the **lowest top-3 student surprisal** $S_{\\text{top}3}(\\tau, x)$! We compare $S_{\\text{top}3}(\\tau)$ directly against raw frontier $S_{\\text{top}3}(y^*)$ to confirm reachability gains.
"""
    ),
    code(
        r'''# @title Sample verified reachable rollouts from pi_T across D_hard and publish D_PRL
del trainer
gc.collect()
torch.cuda.empty_cache()

teacher_model.eval()
teacher_model.config.use_cache = True
tok.padding_side = "left"
eos_ids = teacher_model.config.eos_token_id

distill_source = d_hard_all[: (40 if CONFIG["smoke_test"] else len(d_hard_all))]
bs_d = CONFIG["distill_batch_size"]
k_samp = 2 if CONFIG["smoke_test"] else CONFIG["distill_num_samples"]

accepted_rows = []
fallback_rows = []
raw_top3_list = []
prl_top3_list = []
t_dist = time.perf_counter()

for start in range(0, len(distill_source), bs_d):
    chunk = distill_source[start : start + bs_d]
    prompts = [make_privileged_prompt(r) for r in chunk]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(teacher_model.device)
    plen = enc["input_ids"].shape[1]

    # Sample 1 greedy + (k_samp-1) stochastic rollouts per prompt
    all_cands = [[] for _ in range(len(chunk))]
    with torch.inference_mode():
        gen_g = teacher_model.generate(
            **enc, do_sample=False, max_new_tokens=256, repetition_penalty=1.0,
            eos_token_id=eos_ids, pad_token_id=pad_id,
        )
        for i in range(len(chunk)):
            all_cands[i].append(norm(tok.decode(gen_g[i, plen:], skip_special_tokens=True)))

        if k_samp > 1:
            gen_s = teacher_model.generate(
                **enc, do_sample=True, temperature=CONFIG["distill_temperature"], top_p=0.95,
                num_return_sequences=k_samp - 1, max_new_tokens=256, repetition_penalty=1.0,
                eos_token_id=eos_ids, pad_token_id=pad_id,
            )
            for i in range(len(chunk)):
                for s_idx in range(k_samp - 1):
                    txt = norm(tok.decode(gen_s[i * (k_samp - 1) + s_idx, plen:], skip_special_tokens=True))
                    if txt not in all_cands[i]:
                        all_cands[i].append(txt)

    # Verify candidates and score student top-3 surprisal on passing candidates
    pass_pairs = []
    pass_meta = []
    for i, r in enumerate(chunk):
        cs = r.get("clean_sentences", [])
        for cand in all_cands[i]:
            rv = task_verifier_01(r["x"], cand, r["y_star"], cs)
            if rv >= CONFIG["delta_gate"]:
                pass_pairs.append((r["x"], cand))
                pass_meta.append((i, cand, rv))

    top3_scores = score_student_top_k_surprisal(
        [p[0] for p in pass_pairs], [p[1] for p in pass_pairs], top_k=CONFIG["spike_top_k"]
    ) if pass_pairs else []

    best_per_row: dict[int, tuple[float, float, str]] = {}
    for (i, cand, rv), s_top in zip(pass_meta, top3_scores):
        prev = best_per_row.get(i)
        # Minimize student top-3 surprisal among verified successes (tie-break on higher R)
        if prev is None or (s_top < prev[0] - 0.05) or (abs(s_top - prev[0]) <= 0.05 and rv > prev[1]):
            best_per_row[i] = (s_top, rv, cand)

    for i, r in enumerate(chunk):
        raw_s = float(r.get("surprisal", {}).get("top3_mean_s", 0.0))
        if i in best_per_row:
            best_s, best_rv, best_cand = best_per_row[i]
            # Pick teacher rollout if verified & at least as reachable as raw y_star; otherwise keep y_star
            if best_s <= raw_s + 0.15:
                chosen_y = best_cand
                chosen_s = best_s
                origin = "prl_teacher_rollout"
            else:
                chosen_y = r["y_star"]
                chosen_s = raw_s
                origin = "raw_gold_lower_surprisal"
            raw_top3_list.append(raw_s)
            prl_top3_list.append(chosen_s)
            accepted_rows.append({
                "x": r["x"], "y_prl": chosen_y, "y_star": r["y_star"],
                "verifier_r": round(best_rv, 4),
                "raw_top3_s": round(raw_s, 3), "prl_top3_s": round(chosen_s, 3),
                "origin": origin,
                "granularity": r.get("granularity", "sentence"),
                "category": r.get("category", "general_gec"),
                "source": r.get("source", "d_hard"),
            })
        else:
            fallback_rows.append({
                "x": r["x"], "y_prl": r["y_star"], "y_star": r["y_star"],
                "verifier_r": 0.0,
                "raw_top3_s": round(raw_s, 3), "prl_top3_s": round(raw_s, 3),
                "origin": "fallback_raw_gold",
                "granularity": r.get("granularity", "sentence"),
                "category": r.get("category", "general_gec"),
                "source": r.get("source", "d_hard"),
            })

    if (start // bs_d) % 25 == 0 or start + bs_d >= len(distill_source):
        done = min(start + bs_d, len(distill_source))
        yld = 100.0 * len(accepted_rows) / max(done, 1)
        print(
            f"  [PRL Distill] {done}/{len(distill_source)} | yield={yld:.1f}% | "
            f"raw_top3={np.mean(raw_top3_list) if raw_top3_list else 0:.2f} -> "
            f"prl_top3={np.mean(prl_top3_list) if prl_top3_list else 0:.2f} | {time.perf_counter()-t_dist:.0f}s",
            flush=True,
        )

dist_dir = Path("/tmp/p1_2_prl_rollouts")
dist_dir.mkdir(parents=True, exist_ok=True)
(dist_dir / "prl_verified.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in accepted_rows) + "\n", encoding="utf-8"
)
(dist_dir / "prl_fallback.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in fallback_rows) + "\n", encoding="utf-8"
)

prl_report = {
    "run_name": CONFIG["run_name"],
    "teacher_repo_id": CONFIG["hub_teacher_repo_id"],
    "teacher_revision": teacher_rev,
    "distill_total": len(distill_source),
    "verified_accepted_count": len(accepted_rows),
    "verified_yield_pct": round(100.0 * len(accepted_rows) / max(len(distill_source), 1), 2),
    "teacher_rewrote_differently_count": sum(r["y_prl"] != r["y_star"] for r in accepted_rows),
    "raw_top3_surprisal_mean": round(float(np.mean(raw_top3_list)), 3) if raw_top3_list else 0.0,
    "prl_top3_surprisal_mean": round(float(np.mean(prl_top3_list)), 3) if prl_top3_list else 0.0,
    "top3_surprisal_reduction_nats": round(float(np.mean(raw_top3_list) - np.mean(prl_top3_list)), 3) if raw_top3_list else 0.0,
    "succ_hist": _PRL_STATS["succ_hist"],
    "top3_hist": _PRL_STATS["top3_hist"],
}

if not CONFIG["smoke_test"]:
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.create_repo(CONFIG["hub_distill_dataset_id"], repo_type="dataset", private=True, exist_ok=True)
    (dist_dir / "prl_report.json").write_text(json.dumps(prl_report, indent=2), encoding="utf-8")
    cinfo_d = api.upload_folder(
        repo_id=CONFIG["hub_distill_dataset_id"], repo_type="dataset",
        folder_path=str(dist_dir),
        commit_message="Stage 2: publish verified PRL self-teacher rollouts D_PRL",
    )
    prl_report["distill_dataset_revision"] = cinfo_d.oid
    print(f"Published private PRL rollouts dataset: {CONFIG['hub_distill_dataset_id']}@{cinfo_d.oid}")

Path(CONFIG["out_report_path"]).write_text(json.dumps(prl_report, indent=2), encoding="utf-8")
trackio.log({
    "prl_distill/verified_yield_pct": prl_report["verified_yield_pct"],
    "prl_distill/raw_top3_mean": prl_report["raw_top3_surprisal_mean"],
    "prl_distill/prl_top3_mean": prl_report["prl_top3_surprisal_mean"],
    "prl_distill/reduction_nats": prl_report["top3_surprisal_reduction_nats"],
    "prl_distill/rewrote_differently": prl_report["teacher_rewrote_differently_count"],
}, step=_PRL_STATS["calls"] + 1)
trackio.finish()
print(json.dumps({k: v for k, v in prl_report.items() if not k.endswith("_hist")}, indent=2))
'''
    ),
    md("## 7. Stage 2 PRL Training & Reachability Reduction Plot"),
    code(
        r'''# @title Plot PRL Task Success Rate & Top-3 Student Surprisal Reduction
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)

if _PRL_STATS["succ_hist"]:
    axes[0].plot([p[0] for p in _PRL_STATS["succ_hist"]], [p[1] for p in _PRL_STATS["succ_hist"]], color="#59a14f", label="Task Success (R>=0.85)")
    axes[0].set_xlabel("GRPO Reward Call")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title("Privileged Self-Teacher GRPO Task Success")
    axes[0].legend(fontsize=8)

if raw_top3_list and prl_top3_list:
    axes[1].hist(np.clip(raw_top3_list, 0, 14), bins=28, alpha=0.6, label=f"Raw Frontier y* (mean={np.mean(raw_top3_list):.2f})", color="#e15759", density=True)
    axes[1].hist(np.clip(prl_top3_list, 0, 14), bins=28, alpha=0.6, label=f"PRL Self-Teacher (mean={np.mean(prl_top3_list):.2f})", color="#4e79a7", density=True)
    axes[1].set_xlabel("Top-3 Student Surprisal (nats)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Reachability Shift: Raw y* vs PRL Self-Teacher")
    axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()
'''
    ),
]

(OUT_DIR / "02_surprisal_gated_sft.ipynb").write_text(json.dumps(make_nb(nb02_cells), indent=1), encoding="utf-8")
(OUT_DIR / "03_prl_teacher_grpo.ipynb").write_text(json.dumps(make_nb(nb03_cells), indent=1), encoding="utf-8")
print("Generated 02_surprisal_gated_sft.ipynb and 03_prl_teacher_grpo.ipynb successfully.")
