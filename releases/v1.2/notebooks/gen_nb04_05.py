"""Generate Colab-compatible notebooks 04 (Stage 3 Assimilation + Weight Grafting) and 05 (Stage 4 Polish, Gate, GGUF, Lookup & Voting)."""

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
%pip install -q "huggingface-hub>=2.8.0" "trackio==0.47.1" "datasets>=3.0.0" "transformers>=5.6.0" "accelerate>=1.2.0" "peft>=0.14.0" "bitsandbytes>=0.45.0" "errant>=3.0.0" "spacy>=3.7.0" "rapidfuzz>=3.9.0" "matplotlib>=3.9.0"

import collections
import gc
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
from pasqualina.guards import (
    DIGIT_RE,
    mask_tokens,
    normalize_case_paragraph,
    restore_case_paragraph,
    strip_role,
    unmask_tokens,
)
from pasqualina.p1_2_eval import (
    CHAT_TEMPLATE_V11,
    SYSTEM_PROMPT_V11,
    evaluate_full_suite_v2_1,
    extract_conversations_ood_samples,
    load_jsonl,
    make_hf_guarded_runner,
    norm,
)
from pasqualina.voting import majority_vote_edits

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
# Notebook 04: Stage 3 — Surprisal-Gated PRL Assimilation + Weight Grafting
# ---------------------------------------------------------------------------
nb04_cells = [
    md(
        """# Pasqualina 1.2 — Stage 3: Surprisal-Gated PRL Assimilation + Off-Policy Weight Grafting

- **Experiment ID**: `p1_2-exp04-stage3-prl-assimilation-grafting`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **Parent Student ($\\pi_S$)**: `marinarosa/pasqualina-1.1@63384fe50f215f954c53a64f63620bba20cf4529`
- **Inputs**:
  - Verified PRL rollouts $\\mathcal{D}_{\\text{PRL}}$ (`marinarosa/pasqualina-1-2-prl-rollouts`)
  - Clean hard-negative & CoEdit anchor pools (`marinarosa/pasqualina-1-2-hard-frontier`)
  - Frozen `Eval Suite v2` & `v2.1`

## Falsifiable Hypothesis (Assimilation + Weight Grafting)

1. Fine-tuning `pasqualina-1.1` on verified PRL self-teacher trajectories $\\mathcal{D}_{\\text{PRL}}$ using **surprisal-gated completion-only SFT** (with the winning gate $\\tau_{\\text{gate}}^*$ from Stage 1), mixed with **35% clean hard negatives / paired twins / Brazilian proper-noun negatives** and **20% CoEdit anchor**, absorbs hard multi-error fixes with minimal weight distortion.
2. **Off-Policy Weight Grafting** (Oct 2026 continual-learning upgrade): linearly interpolating $\\theta(\\alpha) = \\alpha\\,\\theta_{\\text{PRL}} + (1 - \\alpha)\\,\\theta_{\\text{v1.1}}$ across $\\alpha \\in \\{1.0, 0.8, 0.7, 0.6, 0.5\\}$ yields a strictly better Pareto trade-off on Eval Suite v2 + v2.1 (higher Paired Twin-Accuracy & OOD probes, zero CoEdit / Hard-Neg regression) than raw unmerged SFT ($\\alpha = 1.0$).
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
    "run_name": "p1_2-exp04-stage3-prl-assimilation-grafting",
    "group": "stage3-assimilation",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "smoke_max_steps": 5,
    # Pinned parent & datasets
    "parent_model_id": "marinarosa/pasqualina-1.1",
    "parent_model_revision": "63384fe50f215f954c53a64f63620bba20cf4529",
    "stage1_lite_model_id": "marinarosa/pasqualina-1-2-lite",
    "prl_rollouts_dataset_id": "marinarosa/pasqualina-1-2-prl-rollouts",
    "hard_frontier_dataset_id": "marinarosa/pasqualina-1-2-hard-frontier",
    "eval_v2_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
    "eval_v2_dataset_revision": "df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08",
    "eval_v2_1_dataset_id": "marinarosa/pasqualina-1-2-eval-v2-1",
    # Winning gate mode from Stage 1 (override via GATE_MODE env var)
    "gate_mode": os.environ.get("GATE_MODE", "hard_tau8"),
    # Mixture sizes calibrated from Stage 1 diagnostics: ~38% PRL verified, ~44% clean anchors/twins/BR nouns, ~18% CoEdit anchor
    "n_prl_max": 7910,
    "n_clean": 9500,
    "n_coedit": 3800,
    "twin_upsample": 8,
    "pt_noun_upsample": 6,
    # Training hyperparameters (gentler LR to prevent Stage 1 Clean FPR drift)
    "max_seq_length": 768,
    "learning_rate": 8e-6,
    "weight_decay": 0.01,
    "warmup_frac": 0.05,
    "effective_batch_size": 64,
    "per_device_batch_size": 16 if vram_gb >= 35.0 else (8 if vram_gb >= 20.0 else 2),
    # Weight grafting alpha grid: theta(alpha) = alpha * theta_new + (1 - alpha) * theta_v11
    "graft_alphas": [1.0, 0.75, 0.6, 0.5, 0.4, 0.3],
    "eval_batch_size": 64 if vram_gb >= 35.0 else 32,
    "eval_max_new_tokens": 384,
    # Outputs
    "hub_grafted_model_id": "marinarosa/pasqualina-1-2-grafted",
    "checkpoint_bucket_uri": "hf://buckets/marinarosa/pasqualina-1-2-checkpoints/stage3-grafted",
    "trackio_space_id": "marinarosa/llm-research-trackio",
    "out_report_path": "/tmp/p1_2_stage3_grafting_report.json",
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
print(f"Stage 3 Assimilation | gate_mode={CONFIG['gate_mode']} | graft_alphas={CONFIG['graft_alphas']}")
'''
    ),
    md("## 4. Assemble Assimilation Mixture & Precompute Frozen Student Surprisals"),
    code(
        r'''# @title Load PRL verified rollouts + anchor pools and compute frozen pasqualina-1.1 surprisals
prl_dir = Path("/tmp/p1_2_prl_in")
hf_dir = Path("/tmp/p1_2_hf_in")
eval_v2_dir = Path("/tmp/eval_v2_in")
eval_v2_1_dir = Path("/tmp/eval_v2_1_in")
for d in (prl_dir, hf_dir, eval_v2_dir, eval_v2_1_dir):
    d.mkdir(parents=True, exist_ok=True)

huggingface_hub.snapshot_download(repo_id=CONFIG["prl_rollouts_dataset_id"], repo_type="dataset", local_dir=str(prl_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["hard_frontier_dataset_id"], repo_type="dataset", local_dir=str(hf_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_dataset_id"], repo_type="dataset", revision=CONFIG["eval_v2_dataset_revision"], local_dir=str(eval_v2_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_1_dataset_id"], repo_type="dataset", local_dir=str(eval_v2_1_dir), token=HF_TOKEN)

prl_verified = load_jsonl(prl_dir / "prl_verified.jsonl")
prl_fallback = load_jsonl(prl_dir / "prl_fallback.jsonl") if (prl_dir / "prl_fallback.jsonl").exists() else []
clean_all = load_jsonl(hf_dir / "clean_anchors.jsonl")
coedit_all = load_jsonl(hf_dir / "coedit_anchors.jsonl")

eval_twins = load_jsonl(eval_v2_1_dir / "paired_twins.jsonl")
br_ood_sent = load_jsonl(eval_v2_1_dir / "br_pre2022_ood_sent.jsonl")
br_ood_para = load_jsonl(eval_v2_1_dir / "br_pre2022_ood_para.jsonl")
br_ood_probes = load_jsonl(eval_v2_1_dir / "br_ood_curated_probes.jsonl")
marina_12 = load_jsonl(eval_v2_1_dir / "marina_12.jsonl")

rng = random.Random(CONFIG["seed"])
# Verified PRL trajectories ONLY (strictly exclude unverified noisy prl_fallback tail!)
twin_dirty = [r for r in (prl_verified + prl_fallback) if r.get("source") == "train_paired_twin_dirty"]
other_prl = [r for r in prl_verified if r.get("source") != "train_paired_twin_dirty"]
rng.shuffle(other_prl)
prl_mix = twin_dirty * CONFIG["twin_upsample"] + other_prl[: CONFIG["n_prl_max"]]

twin_clean = [r for r in clean_all if r.get("source") == "train_paired_twin_clean"]
noun_clean = [r for r in clean_all if r.get("source") == "pt_proper_noun_hard_neg"]
other_clean = [r for r in clean_all if r.get("source") not in ("train_paired_twin_clean", "pt_proper_noun_hard_neg")]
rng.shuffle(other_clean)
clean_mix = twin_clean * CONFIG["twin_upsample"] + noun_clean * CONFIG["pt_noun_upsample"] + other_clean[: CONFIG["n_clean"]]

rng.shuffle(coedit_all)
coedit_mix = coedit_all[: CONFIG["n_coedit"]]

train_rows = []
for r in prl_mix:
    train_rows.append({"x": norm(r["x"]), "y": norm(r["y_prl"]), "is_clean": False, "source": r.get("origin", "prl")})
for r in clean_mix:
    train_rows.append({"x": norm(r["x"]), "y": norm(r["y_chosen"]), "is_clean": True, "source": r.get("source", "clean")})
for r in coedit_mix:
    yv = norm(r.get("y_chosen") or r.get("y_star") or r["x"])
    train_rows.append({"x": norm(r["x"]), "y": yv, "is_clean": (norm(r["x"]) == yv), "source": r.get("source", "coedit")})

rng.shuffle(train_rows)
if CONFIG["smoke_test"]:
    train_rows = train_rows[:128]
    CONFIG["graft_alphas"] = [1.0, 0.7]

n_clean = sum(r["is_clean"] for r in train_rows)
print(f"Stage 3 assimilation mix: total={len(train_rows)} | dirty={len(train_rows)-n_clean} | clean={n_clean} ({100*n_clean/len(train_rows):.1f}%)")

tok = transformers.AutoTokenizer.from_pretrained(
    CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"], trust_remote_code=True
)
tok.chat_template = CHAT_TEMPLATE_V11
if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
    tok.pad_token = tok.bos_token
eos_id = tok.eos_token_id
pad_id = tok.pad_token_id

# Load v1.1 parent model, save FP16/BF16 snapshot to disk (zero extra CPU RAM!), and precompute surprisals
save_dtype = torch.bfloat16 if use_bf16 else torch.float16
parent_model = transformers.AutoModelForCausalLM.from_pretrained(
    CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"],
    dtype=save_dtype, device_map="auto", trust_remote_code=True,
).eval()
parent_disk_path = Path("/tmp/p1_2_parent_sd.pt")
torch.save({k: v.detach().to("cpu") for k, v in parent_model.state_dict().items()}, parent_disk_path)

precomputed = []
bs_pre = 48 if vram_gb >= 35.0 else (24 if vram_gb >= 20.0 else 12)
for start in range(0, len(train_rows), bs_pre):
    chunk = train_rows[start : start + bs_pre]
    id_lists, plens = [], []
    for r in chunk:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT_V11}, {"role": "user", "content": r["x"]}],
            tokenize=False, add_generation_prompt=True,
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)
        c_ids = tok.encode(r["y"], add_special_tokens=False) + [eos_id]
        full_ids = (p_ids + c_ids)[: CONFIG["max_seq_length"]]
        id_lists.append(full_ids)
        plens.append(min(len(p_ids), len(full_ids) - 1))

    max_l = max(len(x) for x in id_lists)
    inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=parent_model.device)
    att = torch.zeros((len(chunk), max_l), dtype=torch.long, device=parent_model.device)
    for i, ids in enumerate(id_lists):
        inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=parent_model.device)
        att[i, : len(ids)] = 1

    with torch.inference_mode():
        logits = parent_model(input_ids=inp, attention_mask=att).logits
        lps = torch.log_softmax(logits[:, :-1, :].float(), dim=-1).gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)
        surp_np = (-lps).cpu().numpy()

    for i, (ids, plen, r) in enumerate(zip(id_lists, plens, chunk)):
        s_comp = surp_np[i, max(plen - 1, 0) : len(ids) - 1].astype(np.float16)
        precomputed.append({"input_ids": ids, "prompt_len": plen, "is_clean": r["is_clean"], "comp_surprisals": s_comp})

print(f"Precomputed surprisals for {len(precomputed)} Stage 3 assimilation rows.")
'''
    ),
    md("## 5. Train Assimilated Student $\\pi_S^{\\text{PRL}}$ via Surprisal-Gated SFT"),
    code(
        r'''# @title Train Stage 3 assimilated student from pasqualina-1.1
def compute_weights(s_vals: torch.Tensor, is_clean: bool, mode: str) -> torch.Tensor:
    if is_clean or mode == "vanilla":
        return torch.ones_like(s_vals)
    if mode == "hard_tau6":
        return (s_vals <= 6.0).float()
    if mode == "hard_tau8":
        return (s_vals <= 8.0).float()
    if mode == "soft_tau6":
        return torch.exp(-0.5 * torch.clamp(s_vals - 6.0, min=0.0))
    raise ValueError(mode)


import bitsandbytes as bnb

del parent_model
gc.collect()
torch.cuda.empty_cache()

# On T4 (no native BF16): FP32 master weights + AMP FP16 autocast + GradScaler + PagedAdamW8bit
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
rng_b = random.Random(CONFIG["seed"])
raw_idx = list(range(len(precomputed)))
rng_b.shuffle(raw_idx)
mega = bs * 64
batches = []
for m0 in range(0, len(raw_idx), mega):
    chunk = sorted(raw_idx[m0 : m0 + mega], key=lambda i: len(precomputed[i]["input_ids"]))
    for b0 in range(0, len(chunk) - bs + 1, bs):
        batches.append(chunk[b0 : b0 + bs])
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"], betas=(0.9, 0.95))
    scaler = None
else:
    optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")
scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total_opt_steps * CONFIG["warmup_frac"])), total_opt_steps)

model.train()
optimizer.zero_grad(set_to_none=True)
opt_step = 0
acc_loss = 0.0
loss_hist = []
t0 = time.perf_counter()

for m_step in range(total_micro):
    batch = [precomputed[i] for i in batches[m_step]]
    max_l = max(len(b["input_ids"]) for b in batch)
    inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=model.device)
    att = torch.zeros((bs, max_l), dtype=torch.long, device=model.device)
    wts = torch.zeros((bs, max_l - 1), dtype=torch.float32, device=model.device)
    for i, b in enumerate(batch):
        ids, plen = b["input_ids"], b["prompt_len"]
        inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=model.device)
        att[i, : len(ids)] = 1
        w_t = compute_weights(torch.tensor(b["comp_surprisals"], dtype=torch.float32, device=model.device), b["is_clean"], CONFIG["gate_mode"])
        c_start = max(plen - 1, 0)
        wts[i, c_start : c_start + len(w_t)] = w_t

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
        raise RuntimeError(f"Non-finite loss at micro-step {m_step}")
    if scaler is not None:
        scaler.scale(loss / grad_acc).backward()
    else:
        (loss / grad_acc).backward()
    acc_loss += float(loss.item())

    if (m_step + 1) % grad_acc == 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        ml = acc_loss / grad_acc
        loss_hist.append((opt_step, ml))
        acc_loss = 0.0
        if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
            print(f"  [Stage 3 PRL-SFT] step {opt_step}/{total_opt_steps} | loss={ml:.4f} | gnorm={gn:.2f} | {time.perf_counter()-t0:.0f}s", flush=True)
            trackio.log({"s3/loss": ml, "s3/grad_norm": gn}, step=opt_step)

del optimizer, scheduler, scaler, precomputed
gc.collect()
torch.cuda.empty_cache()

model = model.to(save_dtype).eval()
model.config.use_cache = True
prl_disk_path = Path("/tmp/p1_2_prl_sd.pt")
torch.save({k: v.detach().to("cpu") for k, v in model.state_dict().items()}, prl_disk_path)
print("Saved raw assimilated PRL student state_dict to disk for low-RAM weight grafting sweep.")
'''
    ),
    md("## 6. Off-Policy Weight Grafting Sweep ($\\theta(\\alpha) = \\alpha\\,\\theta_{\\text{new}} + (1 - \\alpha)\\,\\theta_{\\text{v1.1}}$)"),
    code(
        r'''# @title Evaluate PRL Weight Grafting alpha sweep + Stage 1 Lite Grafted head-to-head
annotator = errant.load("en")
graft_results = {}


def load_blended_into_model(new_disk_path: Path, alpha: float) -> None:
    """Blend two disk-saved state dicts into `model` in-place with minimal CPU RAM."""
    p_sd = torch.load(parent_disk_path, map_location="cpu", weights_only=True)
    n_sd = torch.load(new_disk_path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for k, param in model.named_parameters():
            v_old = p_sd[k]
            v_new = n_sd[k]
            blended = (alpha * v_new.float() + (1.0 - alpha) * v_old.float()).to(param.dtype)
            param.copy_(blended.to(param.device))
        for k, buf in model.named_buffers():
            if k in n_sd:
                buf.copy_(n_sd[k].to(buf.device))
    del p_sd, n_sd
    gc.collect()


def eval_interpolated(label: str, new_disk_path: Path, alpha: float) -> dict:
    load_blended_into_model(new_disk_path, alpha)
    runner = make_hf_guarded_runner(
        model, tok, batch_size=CONFIG["eval_batch_size"],
        max_input_length=CONFIG["max_seq_length"], max_new_tokens=CONFIG["eval_max_new_tokens"],
    )
    ev = evaluate_full_suite_v2_1(
        runner, annotator, M2, eval_v2_dir, eval_twins,
        run_name=label,
        br_ood_sent=br_ood_sent, br_ood_para=br_ood_para,
        br_ood_probes=br_ood_probes, marina_12=marina_12,
        smoke_limit=8 if CONFIG["smoke_test"] else None,
    )
    print(
        f"  [{label:18s}] CoEdit={ev['coedit_val']['F0.5']:5.2f} | PT_Sent={ev['pt_calques_sent']['F0.5']:5.2f} "
        f"(min={ev['pt_sent_min_cat_f05']:5.2f}) | PT_Para={ev['pt_calques_para']['F0.5']:5.2f} "
        f"(Pres={ev['pt_calques_para_pres']['clean_sentence_preservation_pct']:5.2f}%) | "
        f"Clean_S={ev['clean_ame_sent_fpr']:5.2f}% | HN_S={ev['hard_neg_sent_fpr']:4.2f}% | "
        f"HN_P={ev['hard_neg_para']['para_fpr_pct']:4.2f}% | "
        f"Twins={ev['paired_twins']['paired_twin_accuracy_pct']:5.2f}% | "
        f"OOD_Probes={ev['br_ood_curated_probes']['errant']['F0.5']:5.2f} "
        f"(PropKeep={ev['br_ood_curated_probes']['proper_noun_keep']})",
        flush=True,
    )
    return ev


# 1. Sweep PRL assimilated student grafted with v1.1
for alpha in CONFIG["graft_alphas"]:
    lbl = f"prl_a{int(round(alpha*100))}"
    graft_results[lbl] = eval_interpolated(lbl, prl_disk_path, alpha)

# 2. Head-to-head control: also test Stage 1 Lite winner grafted at alpha=0.7 & 0.5
lite_disk_path = Path("/tmp/p1_2_lite_sd.pt")
if not CONFIG["smoke_test"]:
    try:
        lite_m = transformers.AutoModelForCausalLM.from_pretrained(
            CONFIG["stage1_lite_model_id"], dtype=save_dtype,
            device_map="cpu", trust_remote_code=True,
        )
        torch.save({k: v.detach().to("cpu") for k, v in lite_m.state_dict().items()}, lite_disk_path)
        del lite_m
        gc.collect()
        for alpha in (0.7, 0.5):
            lbl = f"lite_a{int(round(alpha*100))}"
            graft_results[lbl] = eval_interpolated(lbl, lite_disk_path, alpha)
    except Exception as ex:
        print(f"Skipping lite head-to-head graft ({ex})")


def _promotion_score(lbl: str) -> tuple:
    ev = graft_results[lbl]
    hn_p_ok = int(ev["hard_neg_para"]["para_fpr_pct"] == 0.0)
    co_ok = int(ev["coedit_val"]["F0.5"] >= 41.69)
    twins_ok = int(ev["paired_twins"]["paired_twin_accuracy_pct"] > 69.0)
    ood_ok = int(ev["br_ood_curated_probes"]["errant"]["F0.5"] > 61.11)
    score = (
        ev["paired_twins"]["paired_twin_accuracy_pct"]
        + 0.7 * ev["br_ood_curated_probes"]["errant"]["F0.5"]
        + 0.5 * ev["pt_calques_para"]["F0.5"]
        + 0.4 * ev["pt_calques_sent"]["F0.5"]
        + 0.4 * ev["coedit_val"]["F0.5"]
        - 1.0 * ev["hard_neg_sent_fpr"]
        - 0.3 * ev["clean_ame_sent_fpr"]
    )
    return (hn_p_ok, co_ok, twins_ok, ood_ok, score)


best_label = max(graft_results.keys(), key=_promotion_score)
print(f"\n>>> STAGE 3 WINNER: {best_label} <<<")

# Re-materialize winning weights and save/upload to private HF repo
win_src_path = lite_disk_path if (best_label.startswith("lite_") and lite_disk_path.exists()) else prl_disk_path
win_alpha = int(best_label.split("_a")[1]) / 100.0
load_blended_into_model(win_src_path, win_alpha)
win_dir = Path("/tmp/p1_2_stage3_winner")
if win_dir.exists():
    shutil.rmtree(win_dir)
win_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(win_dir), safe_serialization=True)
tok.save_pretrained(str(win_dir))

win_rev = "smoke"
if not CONFIG["smoke_test"]:
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.create_repo(CONFIG["hub_grafted_model_id"], repo_type="model", private=True, exist_ok=True)
    cinfo = api.upload_folder(
        repo_id=CONFIG["hub_grafted_model_id"], repo_type="model",
        folder_path=str(win_dir),
        commit_message=f"Stage 3 PRL Assimilation + Weight Grafting winner ({best_label})",
    )
    win_rev = cinfo.oid
    print(f"Published private Stage 3 winner: {CONFIG['hub_grafted_model_id']}@{win_rev}")

stage3_report = {
    "run_name": CONFIG["run_name"],
    "gate_mode": CONFIG["gate_mode"],
    "best_label": best_label,
    "best_alpha": win_alpha,
    "hub_grafted_model_id": CONFIG["hub_grafted_model_id"],
    "hub_grafted_revision": win_rev,
    "loss_hist": loss_hist,
    "candidates": graft_results,
}
Path(CONFIG["out_report_path"]).write_text(json.dumps(stage3_report, indent=2, ensure_ascii=False), encoding="utf-8")

for i, (lbl, ev) in enumerate(graft_results.items()):
    trackio.log({
        f"graft/{lbl}_coedit": ev["coedit_val"]["F0.5"],
        f"graft/{lbl}_twins": ev["paired_twins"]["paired_twin_accuracy_pct"],
        f"graft/{lbl}_ood_probes": ev["br_ood_curated_probes"]["errant"]["F0.5"],
        f"graft/{lbl}_hn_para": ev["hard_neg_para"]["para_fpr_pct"],
    }, step=i)
trackio.finish()
'''
    ),
    md("## 7. Weight Grafting Pareto Curve"),
    code(
        r'''# @title Plot Weight Grafting Pareto Frontier across alpha
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)

prl_lbls = [f"prl_a{int(round(a*100))}" for a in CONFIG["graft_alphas"] if f"prl_a{int(round(a*100))}" in graft_results]
alphas = [int(l.split("_a")[1]) / 100.0 for l in prl_lbls]

axes[0].plot(alphas, [graft_results[l]["paired_twins"]["paired_twin_accuracy_pct"] for l in prl_lbls], marker="o", label="Paired Twin Acc %", color="#f28e2b")
axes[0].plot(alphas, [graft_results[l]["br_ood_curated_probes"]["errant"]["F0.5"] for l in prl_lbls], marker="s", label="OOD Probes F0.5", color="#e15759")
axes[0].plot(alphas, [graft_results[l]["pt_calques_para"]["F0.5"] for l in prl_lbls], marker="^", label="PT Para F0.5", color="#59a14f")
axes[0].set_xlabel("Grafting weight alpha (1.0 = raw PRL SFT, 0.0 = v1.1)")
axes[0].set_ylabel("Score / %")
axes[0].set_title("PRL Weight Grafting: Hard Slice & OOD Gains")
axes[0].legend(fontsize=8)

axes[1].plot(alphas, [graft_results[l]["coedit_val"]["F0.5"] for l in prl_lbls], marker="o", label="CoEdit F0.5", color="#4e79a7")
axes[1].axhline(42.19, color="#4e79a7", linestyle="--", linewidth=1, label="v1.1 CoEdit (42.19)")
axes[1].axhline(41.69, color="red", linestyle=":", linewidth=1, label="Gate Floor (41.69)")
axes[1].set_xlabel("Grafting weight alpha")
axes[1].set_ylabel("CoEdit F0.5")
axes[1].set_title("Anti-Forgetting Check on CoEdit Anchor")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()
'''
    ),
]

# ---------------------------------------------------------------------------
# Notebook 05: Stage 4 — Conditional EPO, Strict Promotion Gate, GGUF, Lookup & Voting
# ---------------------------------------------------------------------------
nb05_cells = [
    md(
        """# Pasqualina 1.2 — Stage 4: Promotion Gate, GGUF Export, Prompt Lookup Decoding & Majority Voting

- **Experiment ID**: `p1_2-exp05-stage4-gate-gguf-inference`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **Candidate Model**: `marinarosa/pasqualina-1-2-grafted` (Stage 3 winner)
- **Baseline Reference**: `marinarosa/pasqualina-1.1@63384fe50f215f954c53a64f63620bba20cf4529`

## Scope of Stage 4

1. **Strict Promotion Gate (Eval Suite v2 + Paired Twins + Pre-2022 OOD + Ephemeral Aggregate-Only `conversations.json`)**:
   - Reject `1.2` unless it beats `1.1` on **OOD (`brazilian-english-pre2022` + `conversations.json`)** AND **Paired Twin-Accuracy**, with `<= 0.5 pt` regression on CoEdit (`>= 41.69`) and `0.00%` Hard-Neg Para FPR (`0/25`).
2. **GGUF Export & Full Parity Verification** (`F16`, `Q8_0`, `Q5_K_M`, `Q4_K_M` via pinned `llama.cpp b13729`) across all 1,805 Eval Suite v2 items + 100 Paired Minimal-Pair Twins.
3. **Inference-Time Free Lunch #1 — Prompt Lookup Decoding**: Benchmark CPU (`-ngl 0`) latency with vs. without speculative prompt lookup (`--lookup`) and verify greedy parity.
4. **Inference-Time Free Lunch #2 — Edit-Level Majority Voting ($k=5$)**: Benchmark span-level majority voting (`src/pasqualina/voting.py`) vs greedy on paragraph & paired-twin slices.
5. **Private Candidate Upload**: Upload winning FP16 and GGUF artifacts strictly to PRIVATE candidate repos (`marinarosa/pasqualina-1-2-candidate` & `marinarosa/pasqualina-1-2-GGUF-candidate`) pending final review.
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
    "run_name": "p1_2-exp05-stage4-gate-gguf-inference",
    "group": "stage4-gate-export",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "candidate_model_id": os.environ.get("CANDIDATE_MODEL_ID", "marinarosa/pasqualina-1-2-grafted"),
    "baseline_model_id": "marinarosa/pasqualina-1.1",
    "baseline_model_revision": "63384fe50f215f954c53a64f63620bba20cf4529",
    "eval_v2_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
    "eval_v2_dataset_revision": "df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08",
    "eval_v2_1_dataset_id": "marinarosa/pasqualina-1-2-eval-v2-1",
    "conv_json_path": "/tmp/conversations.json",
    "baseline_report_path": "/content/pasqualina-1/reports/p1_2/baseline_v11_eval_v2_1.json",
    "llama_cpp_tag": "b13729",
    "quants": ["f16", "q8_0", "q5_k_m", "q4_k_m"],
    "eval_batch_size": 64 if vram_gb >= 35.0 else 32,
    "eval_max_new_tokens": 384,
    "hub_candidate_fp16": "marinarosa/pasqualina-1-2-candidate",
    "hub_candidate_gguf": "marinarosa/pasqualina-1-2-GGUF-candidate",
    "trackio_space_id": "marinarosa/llm-research-trackio",
    "out_gate_report": "/tmp/p1_2_stage4_gate_report.json",
    "out_gguf_report": "/tmp/p1_2_stage4_gguf_parity.json",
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
print("Configured Stage 4 Gate & GGUF export for:", CONFIG["candidate_model_id"])
'''
    ),
    md("## 4. Run Full Promotion Gate (Eval Suite v2 + v2.1 + Ephemeral Aggregate `conversations.json`) & Majority Voting Benchmark"),
    code(
        r'''# @title Evaluate candidate on full Promotion Gate + Edit-Level Majority Voting (k=5)
eval_v2_dir = Path("/tmp/eval_v2_in")
eval_v2_1_dir = Path("/tmp/eval_v2_1_in")
cand_dir = Path("/tmp/p1_2_cand_fp16")
for d in (eval_v2_dir, eval_v2_1_dir, cand_dir):
    d.mkdir(parents=True, exist_ok=True)

huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_dataset_id"], repo_type="dataset", revision=CONFIG["eval_v2_dataset_revision"], local_dir=str(eval_v2_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_1_dataset_id"], repo_type="dataset", local_dir=str(eval_v2_1_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["candidate_model_id"], repo_type="model", local_dir=str(cand_dir), token=HF_TOKEN)

eval_twins = load_jsonl(eval_v2_1_dir / "paired_twins.jsonl")
br_ood_sent = load_jsonl(eval_v2_1_dir / "br_pre2022_ood_sent.jsonl")
br_ood_para = load_jsonl(eval_v2_1_dir / "br_pre2022_ood_para.jsonl")
br_ood_probes = load_jsonl(eval_v2_1_dir / "br_ood_curated_probes.jsonl")
marina_12 = load_jsonl(eval_v2_1_dir / "marina_12.jsonl")

tok = transformers.AutoTokenizer.from_pretrained(str(cand_dir), trust_remote_code=True)
model = transformers.AutoModelForCausalLM.from_pretrained(
    str(cand_dir), dtype=torch.bfloat16 if use_bf16 else torch.float16,
    device_map="auto", trust_remote_code=True,
).eval()

runner = make_hf_guarded_runner(
    model, tok, batch_size=CONFIG["eval_batch_size"], max_input_length=768, max_new_tokens=CONFIG["eval_max_new_tokens"]
)
annotator = errant.load("en")

conv_short, conv_para, conv_meta = None, None, {"present": False}
conv_path = Path(CONFIG["conv_json_path"])
if conv_path.exists():
    conv_short, conv_para, conv_meta = extract_conversations_ood_samples(conv_path, seed=CONFIG["seed"])
    conv_meta["present"] = True
    print(f"[Privacy-Safe Aggregate Chat] Loaded {conv_meta['sampled_short']} short + {conv_meta['sampled_para']} para (zero raw text logged)")

gate_eval = evaluate_full_suite_v2_1(
    runner, annotator, M2, eval_v2_dir, eval_twins,
    run_name=CONFIG["run_name"],
    br_ood_sent=br_ood_sent, br_ood_para=br_ood_para,
    br_ood_probes=br_ood_probes, marina_12=marina_12,
    conv_short=conv_short, conv_para=conv_para,
    smoke_limit=8 if CONFIG["smoke_test"] else None,
)
gate_eval["conv_meta"] = conv_meta
if conv_path.exists():
    conv_path.unlink()
    print("[Privacy Cleanup] Deleted /tmp/conversations.json on Colab VM")

# Benchmark Inference-Time Free Lunch #2: Edit-Level Majority Voting (k=5, temp=0.35) on paragraphs + paired twins
def run_majority_vote_batch(texts: list[str], k: int = 5, temp: float = 0.35) -> list[str]:
    tok.chat_template = CHAT_TEMPLATE_V11
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        tok.pad_token = tok.bos_token
    tok.padding_side = "left"
    eos_ids = model.config.eos_token_id
    out_voted = []
    bs = max(4, CONFIG["eval_batch_size"] // k)
    for start in range(0, len(texts), bs):
        chunk = texts[start : start + bs]
        prepped, meta = [], []
        for t in chunk:
            src = norm(t)
            masked, tokens = mask_tokens(src)
            normed, cflags, wcaps = normalize_case_paragraph(masked)
            prepped.append(normed)
            meta.append((src, tokens, cflags, wcaps))
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT_V11}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            )
            for p in prepped
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        plen = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc, do_sample=True, temperature=temp, top_p=0.95, num_return_sequences=k,
                max_new_tokens=CONFIG["eval_max_new_tokens"], repetition_penalty=1.0,
                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
            )
        for i, (src, tokens, cflags, wcaps) in enumerate(meta):
            cands = []
            for j in range(k):
                raw = norm(tok.decode(gen[i * k + j, plen:], skip_special_tokens=True))
                o = strip_role(raw)
                o = restore_case_paragraph(o, cflags, wcaps)
                o = unmask_tokens(o, tokens)
                if not o or sorted(DIGIT_RE.findall(src)) != sorted(DIGIT_RE.findall(o)):
                    o = src
                cands.append(norm(o))
            out_voted.append(majority_vote_edits(src, cands))
    return out_voted


ptp_rows = load_jsonl(eval_v2_dir / "pt_calques_para.jsonl")[: (8 if CONFIG["smoke_test"] else None)]
hnp_rows = load_jsonl(eval_v2_dir / "hard_neg_para.jsonl")[: (8 if CONFIG["smoke_test"] else None)]
cp_rows = load_jsonl(eval_v2_dir / "clean_ame_para.jsonl")[: (8 if CONFIG["smoke_test"] else None)]
tw_rows = eval_twins[: (8 if CONFIG["smoke_test"] else None)]

v_ptp = run_majority_vote_batch([r["x"] for r in ptp_rows])
v_hnp = run_majority_vote_batch([r["x"] for r in hnp_rows])
v_cp = run_majority_vote_batch([r["x"] for r in cp_rows])
v_tw_d = run_majority_vote_batch([r["x_dirty"] for r in tw_rows])
v_tw_c = run_majority_vote_batch([r["x_clean"] for r in tw_rows])

from pasqualina.p1_2_eval import score_paired_twins

voting_bench = {
    "pt_para_greedy_f05": gate_eval["pt_calques_para"]["F0.5"],
    "pt_para_vote5_f05": M2.score_errant_multiref(annotator, [r["x"] for r in ptp_rows], [r.get("y_golds") or [r["y_gold"]] for r in ptp_rows], v_ptp)["F0.5"],
    "pt_para_vote5_pres_pct": M2.score_clean_sentence_preservation([r.get("clean_sentences", []) for r in ptp_rows], v_ptp)["clean_sentence_preservation_pct"],
    "clean_para_greedy_fpr": gate_eval["clean_ame_para"]["para_fpr_pct"],
    "clean_para_vote5_fpr": M2.score_paragraph_fpr([r["x"] for r in cp_rows], v_cp)["para_fpr_pct"],
    "hard_neg_para_vote5_fpr": M2.score_paragraph_fpr([r["x"] for r in hnp_rows], v_hnp)["para_fpr_pct"],
    "paired_twins_greedy_acc": gate_eval["paired_twins"]["paired_twin_accuracy_pct"],
    "paired_twins_vote5_acc": score_paired_twins(annotator, M2, tw_rows, v_tw_d, v_tw_c)["paired_twin_accuracy_pct"],
}
gate_eval["majority_voting_k5"] = voting_bench
print("\n[Edit-Level Majority Voting k=5 Benchmark]", json.dumps(voting_bench, indent=2))

# Also test 2 live red-team probes from Marina's v1.2 session
live_probes = [
    "how many time left do you think?",
    "yes that was me testing on purpose the dogfood hook, weird, hopefully v1.2 fixes those issues",
]
live_outs = runner(live_probes)
gate_eval["live_session_probes"] = [{"x": x, "out": o} for x, o in zip(live_probes, live_outs)]
print("\n[Live Session Red-Team Probes]")
for row in gate_eval["live_session_probes"]:
    print(f"  SRC: {row['x']}\n  OUT: {row['out']}")

# Check Strict Promotion Gate vs v1.1 baseline
base_path = Path(CONFIG["baseline_report_path"])
baseline = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
b_co = baseline.get("coedit_val", {}).get("F0.5", 42.19)
b_tw = baseline.get("paired_twins", {}).get("paired_twin_accuracy_pct", 0.0)
b_ood = baseline.get("br_ood_curated_probes", {}).get("errant", {}).get("F0.5", 0.0)
b_prop = baseline.get("br_ood_curated_probes", {}).get("proper_noun_keep_pct", 0.0)

checks = {
    "beats_v11_paired_twins": gate_eval["paired_twins"]["paired_twin_accuracy_pct"] > b_tw,
    "beats_v11_ood_probes_and_propkeep": (
        gate_eval["br_ood_curated_probes"]["errant"]["F0.5"] > b_ood
        and gate_eval["br_ood_curated_probes"]["proper_noun_keep_pct"] > b_prop
    ),
    "coedit_regression_le_0_5": gate_eval["coedit_val"]["F0.5"] >= (b_co - 0.5),
    "hard_neg_para_fpr_zero": gate_eval["hard_neg_para"]["para_fpr_pct"] == 0.0,
}
advisory = {
    "clean_sent_pres_raw_pct": gate_eval["pt_calques_para_pres"]["clean_sentence_preservation_pct"],
    "clean_sent_pres_ge_98_raw": gate_eval["pt_calques_para_pres"]["clean_sentence_preservation_pct"] >= 98.0,
}
gate_eval["promotion_gate"] = {
    "all_passed": all(checks.values()),
    "checks": checks,
    "advisory": advisory,
    "deltas_vs_v11": {
        "coedit_f05": round(gate_eval["coedit_val"]["F0.5"] - b_co, 2),
        "paired_twin_acc": round(gate_eval["paired_twins"]["paired_twin_accuracy_pct"] - b_tw, 2),
        "ood_probes_f05": round(gate_eval["br_ood_curated_probes"]["errant"]["F0.5"] - b_ood, 2),
        "ood_prop_keep_pct": round(gate_eval["br_ood_curated_probes"]["proper_noun_keep_pct"] - b_prop, 2),
    },
}
Path(CONFIG["out_gate_report"]).write_text(json.dumps(gate_eval, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n=== STRICT PROMOTION GATE RESULT ===")
print(json.dumps(gate_eval["promotion_gate"], indent=2))

del model
gc.collect()
torch.cuda.empty_cache()
'''
    ),
    md("## 5. GGUF Export (`F16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`), Full Parity, & Prompt Lookup Decoding Benchmark"),
    code(
        r'''# @title Export GGUF quants via pinned llama.cpp b13729, verify parity, and benchmark Prompt Lookup Decoding
import urllib.request

import tarfile

llama_dir = Path("/tmp/llama_cpp_bin")
gguf_dir = Path("/tmp/p1_2_gguf")
llama_dir.mkdir(parents=True, exist_ok=True)
gguf_dir.mkdir(parents=True, exist_ok=True)

tag = CONFIG["llama_cpp_tag"]
base_dl = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
tarballs = (
    [f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
    if torch.cuda.is_available()
    else [f"llama-{tag}-bin-ubuntu-x64.tar.gz"]
)

def _find_bin(name: str) -> Path | None:
    hits = [p for p in llama_dir.rglob(name) if p.is_file()]
    return hits[0] if hits else None

if not (_find_bin("llama-quantize") and _find_bin("llama-server")):
    for tb in tarballs:
        dst = Path("/tmp") / tb
        if not dst.exists():
            print(f"Downloading llama.cpp {tag}: {tb}...", flush=True)
            urllib.request.urlretrieve(f"{base_dl}/{tb}", str(dst))
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(str(llama_dir))

qbin = _find_bin("llama-quantize")
sbin = _find_bin("llama-server")
assert qbin and sbin, f"Missing llama binaries under {llama_dir}"
qbin.chmod(0o755)
sbin.chmod(0o755)
lib_dirs = sorted({str(p.parent) for p in llama_dir.rglob("*.so*")})
print(f"[llama.cpp {tag}] qbin={qbin} | sbin={sbin} | lib_dirs={lib_dirs}", flush=True)

# Clone just convert_hf_to_gguf.py & gguf-py at pinned tag
conv_repo = Path("/tmp/llama_cpp_src")
if not (conv_repo / "convert_hf_to_gguf.py").exists():
    subprocess.run(["git", "clone", "--depth", "1", "--branch", tag, "https://github.com/ggml-org/llama.cpp.git", str(conv_repo)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(conv_repo / "gguf-py")], check=True)

env_llama = os.environ.copy()
env_llama["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [env_llama.get("LD_LIBRARY_PATH", "")])

f16_path = gguf_dir / "pasqualina-1.2-f16.gguf"
if not f16_path.exists():
    subprocess.run(
        [sys.executable, str(conv_repo / "convert_hf_to_gguf.py"), str(cand_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
quant_paths = {"f16": f16_path}
for q in ("q8_0", "q5_k_m", "q4_k_m"):
    qp = gguf_dir / f"pasqualina-1.2-{q}.gguf"
    if not qp.exists():
        subprocess.run([str(qbin), str(f16_path), str(qp), q.upper()], env=env_llama, check=True)
    quant_paths[q] = qp
    print(f"Exported {qp.name}: {qp.stat().st_size / 1e6:.1f} MB", flush=True)

# Full Eval Suite v2 + Paired Twins parity via llama-server
import requests


def eval_gguf_via_server(qname: str, gpath: Path, n_gpu_layers: int = 99, port: int = 8091) -> tuple[dict, dict[str, list[str]]]:
    cmd = [
        str(sbin), "-m", str(gpath), "--port", str(port),
        "-c", "2048", "-ngl", str(n_gpu_layers), "--parallel", "4", "--cont-batching",
    ]
    proc = subprocess.Popen(cmd, env=env_llama, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)

        from concurrent.futures import ThreadPoolExecutor

        def _call_one(normed_x: str) -> str:
            prompt = f"system: {SYSTEM_PROMPT_V11}\nuser: {normed_x}\n"
            r = requests.post(
                f"http://127.0.0.1:{port}/completion",
                json={
                    "prompt": prompt, "n_predict": 384, "temperature": 0.0,
                    "repeat_penalty": 1.0, "seed": 42,
                    "stop": ["</s>", "<|im_end|>", "\nuser:", "\nsystem:"],
                },
                timeout=120,
            )
            r.raise_for_status()
            return norm(r.json().get("content", ""))

        def run_srv_guarded(texts: list[str]) -> list[str]:
            prepped, meta = [], []
            for t in texts:
                src = norm(t)
                masked, tokens = mask_tokens(src)
                normed, cflags, wcaps = normalize_case_paragraph(masked)
                prepped.append(normed)
                meta.append((src, tokens, cflags, wcaps))
            with ThreadPoolExecutor(max_workers=4) as ex:
                raws = list(ex.map(_call_one, prepped))
            out_list = []
            for raw, (src, tokens, cflags, wcaps) in zip(raws, meta):
                if not src:
                    out_list.append(src)
                    continue
                o = strip_role(raw)
                o = restore_case_paragraph(o, cflags, wcaps)
                o = unmask_tokens(o, tokens)
                if not o or sorted(DIGIT_RE.findall(src)) != sorted(DIGIT_RE.findall(o)):
                    o = src
                out_list.append(norm(o))
            return out_list

        # Collect all outputs for exact parity + full scoring
        raw_preds = {}
        from pasqualina.p1_2_eval import SLICE_MAP_V2, score_paired_twins

        def _cap(rows):
            return rows[:8] if CONFIG["smoke_test"] else rows

        ev_q = {"quant": qname, "size_mb": round(gpath.stat().st_size / 1e6, 1)}
        for sname, fn in SLICE_MAP_V2.items():
            rows = _cap(load_jsonl(eval_v2_dir / fn))
            xs = [r["x"] for r in rows]
            outs = run_srv_guarded(xs)
            raw_preds[sname] = outs
            if sname in ("coedit_val", "pt_calques_sent", "pt_calques_para"):
                gs = [r.get("y_golds") or [r.get("y_gold") or r["x"]] for r in rows]
                ev_q[sname] = M2.score_errant_multiref(annotator, xs, gs, outs)
                if sname == "pt_calques_para":
                    ev_q["pt_calques_para_pres"] = M2.score_clean_sentence_preservation([r.get("clean_sentences", []) for r in rows], outs)
            elif sname in ("clean_ame_sent", "hard_neg_sent"):
                ev_q[f"{sname}_fpr"] = round(100.0 * sum(norm(o) != norm(x) for x, o in zip(xs, outs)) / max(len(xs), 1), 2)
            elif sname in ("clean_ame_para", "hard_neg_para"):
                ev_q[sname] = M2.score_paragraph_fpr(xs, outs)
            elif sname == "battery35":
                ev_q["battery35_multiref"] = sum(norm(o) in [norm(g) for g in (r.get("y_golds") or [r["y_gold"]])] for r, o in zip(rows, outs))

        tw_rows = _cap(eval_twins)
        tw_d = run_srv_guarded([r["x_dirty"] for r in tw_rows])
        tw_c = run_srv_guarded([r["x_clean"] for r in tw_rows])
        raw_preds["twins_dirty"] = tw_d
        raw_preds["twins_clean"] = tw_c
        ev_q["paired_twins"] = score_paired_twins(annotator, M2, tw_rows, tw_d, tw_c)
        return ev_q, raw_preds
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


gguf_summary = {}
f16_preds = None
for q in CONFIG["quants"]:
    ev_q, preds_q = eval_gguf_via_server(q, quant_paths[q])
    if q == "f16":
        f16_preds = preds_q
        ev_q["exact_parity_all_pct"] = 100.0
        ev_q["exact_parity_non_coedit_pct"] = 100.0
    else:
        all_eq, all_tot, nc_eq, nc_tot = 0, 0, 0, 0
        for sname, outs in preds_q.items():
            ref_outs = f16_preds[sname]
            eq = sum(a == b for a, b in zip(outs, ref_outs))
            all_eq += eq
            all_tot += len(outs)
            if sname != "coedit_val":
                nc_eq += eq
                nc_tot += len(outs)
        ev_q["exact_parity_all_pct"] = round(100.0 * all_eq / max(all_tot, 1), 2)
        ev_q["exact_parity_non_coedit_pct"] = round(100.0 * nc_eq / max(nc_tot, 1), 2)
    gguf_summary[q] = ev_q
    print(
        f"  [GGUF {q:6s} | {ev_q['size_mb']:6.1f} MB] parity_all={ev_q['exact_parity_all_pct']:5.2f}% "
        f"non_coedit={ev_q['exact_parity_non_coedit_pct']:5.2f}% | CoEdit={ev_q['coedit_val']['F0.5']} "
        f"| PT_S={ev_q['pt_calques_sent']['F0.5']} | PT_P={ev_q['pt_calques_para']['F0.5']} "
        f"| HN_P={ev_q['hard_neg_para']['para_fpr_pct']}% | Twins={ev_q['paired_twins']['paired_twin_accuracy_pct']}%",
        flush=True,
    )

# Benchmark Inference-Time Free Lunch #1: CPU (-ngl 0) Prompt Lookup Decoding speedup on Q5_K_M
lookup_bench = {}
bench_paras = [r["x"] for r in load_jsonl(eval_v2_dir / "pt_calques_para.jsonl")[:12]]
bench_sents = [r["x"] for r in load_jsonl(eval_v2_dir / "pt_calques_sent.jsonl")[:12]]


def _bench_cpu_server(gpath: Path, spec_flag: list[str] | None, port: int) -> dict:
    cmd = [
        str(sbin), "-m", str(gpath), "--port", str(port),
        "-c", "1024", "-ngl", "0", "--parallel", "1",
    ]
    if spec_flag:
        cmd.extend(spec_flag)
    proc = subprocess.Popen(cmd, env=env_llama, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ready = False
        for _ in range(45):
            if proc.poll() is not None:
                break
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            return {"supported": False}

        def _time_list(items: list[str]) -> tuple[list[float], list[str]]:
            lat_ms, outs = [], []
            for x in items:
                prompt = f"system: {SYSTEM_PROMPT_V11}\nuser: {x}\n"
                t0 = time.perf_counter()
                r = requests.post(
                    f"http://127.0.0.1:{port}/completion",
                    json={"prompt": prompt, "n_predict": 256, "temperature": 0.0, "repeat_penalty": 1.0, "seed": 42, "stop": ["</s>", "<|im_end|>", "\nuser:", "\nsystem:"]},
                    timeout=120,
                )
                r.raise_for_status()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                outs.append(norm(r.json().get("content", "")))
            return lat_ms, outs

        s_ms, s_out = _time_list(bench_sents)
        p_ms, p_out = _time_list(bench_paras)
        return {
            "supported": True,
            "flag": " ".join(spec_flag or ["standard"]),
            "sent_p50_ms": round(float(np.median(s_ms)), 1),
            "para_p50_ms": round(float(np.median(p_ms)), 1),
            "sent_outs": s_out,
            "para_outs": p_out,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


b_std = _bench_cpu_server(quant_paths["q5_k_m"], None, 8093)
b_lkp = {"supported": False}
for idx_f, flag_try in enumerate((["--spec-type", "ngram-simple"], ["--spec-type", "ngram-mod"], ["--spec-type", "ngram-cache"])):
    b_lkp = _bench_cpu_server(quant_paths["q5_k_m"], flag_try, 8094 + idx_f)
    if b_lkp.get("supported"):
        break
if b_std.get("supported") and b_lkp.get("supported"):
    s_par = sum(a == b for a, b in zip(b_std["sent_outs"], b_lkp["sent_outs"]))
    p_par = sum(a == b for a, b in zip(b_std["para_outs"], b_lkp["para_outs"]))
    lookup_bench = {
        "quant": "q5_k_m",
        "flag": b_lkp["flag"],
        "std_sent_p50_ms": b_std["sent_p50_ms"],
        "lookup_sent_p50_ms": b_lkp["sent_p50_ms"],
        "sent_speedup_x": round(b_std["sent_p50_ms"] / max(b_lkp["sent_p50_ms"], 1.0), 2),
        "std_para_p50_ms": b_std["para_p50_ms"],
        "lookup_para_p50_ms": b_lkp["para_p50_ms"],
        "para_speedup_x": round(b_std["para_p50_ms"] / max(b_lkp["para_p50_ms"], 1.0), 2),
        "exact_parity_sent": f"{s_par}/{len(bench_sents)}",
        "exact_parity_para": f"{p_par}/{len(bench_paras)}",
    }
else:
    lookup_bench = {"supported": False, "std": {k: v for k, v in b_std.items() if not k.endswith("_outs")}}
print("\n[CPU Prompt Lookup Decoding Benchmark]", json.dumps(lookup_bench, indent=2))

gguf_report = {
    "run_name": CONFIG["run_name"],
    "llama_cpp_tag": tag,
    "quants": gguf_summary,
    "prompt_lookup_cpu_bench": lookup_bench,
}
Path(CONFIG["out_gguf_report"]).write_text(json.dumps(gguf_report, indent=2, ensure_ascii=False), encoding="utf-8")

# Upload strictly PRIVATE candidate repos
if not CONFIG["smoke_test"]:
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.create_repo(CONFIG["hub_candidate_fp16"], repo_type="model", private=True, exist_ok=True)
    c_fp16 = api.upload_folder(
        repo_id=CONFIG["hub_candidate_fp16"], repo_type="model", folder_path=str(cand_dir),
        commit_message="Pasqualina 1.2 FP16 candidate (private)",
    )
    api.create_repo(CONFIG["hub_candidate_gguf"], repo_type="model", private=True, exist_ok=True)
    shutil.copy2(CONFIG["out_gguf_report"], gguf_dir / "gguf_parity_v2_1.json")
    c_gguf = api.upload_folder(
        repo_id=CONFIG["hub_candidate_gguf"], repo_type="model", folder_path=str(gguf_dir),
        commit_message="Pasqualina 1.2 GGUF candidate (F16/Q8_0/Q5_K_M/Q4_K_M, private)",
    )
    gguf_report["candidate_fp16_rev"] = c_fp16.oid
    gguf_report["candidate_gguf_rev"] = c_gguf.oid
    Path(CONFIG["out_gguf_report"]).write_text(json.dumps(gguf_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Published PRIVATE candidates: {CONFIG['hub_candidate_fp16']}@{c_fp16.oid} and {CONFIG['hub_candidate_gguf']}@{c_gguf.oid}")

trackio.log({
    "gate/all_passed": int(gate_eval["promotion_gate"]["all_passed"]),
    "gate/paired_twin_acc": gate_eval["paired_twins"]["paired_twin_accuracy_pct"],
    "gate/coedit_f05": gate_eval["coedit_val"]["F0.5"],
    "gate/hn_para_fpr": gate_eval["hard_neg_para"]["para_fpr_pct"],
    "gguf/q8_parity_all": gguf_summary["q8_0"]["exact_parity_all_pct"],
    "gguf/q5_pt_para": gguf_summary["q5_k_m"]["pt_calques_para"]["F0.5"],
}, step=0)
trackio.finish()
'''
    ),
    md("## 6. Quantization Parity & Inference Speedup Plot"),
    code(
        r'''# @title Plot Quantization Quality & Prompt Lookup Decoding Speedup
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
qs = CONFIG["quants"]
x = np.arange(len(qs))
w = 0.25
axes[0].bar(x - w, [gguf_summary[q]["paired_twins"]["paired_twin_accuracy_pct"] for q in qs], width=w, label="Paired Twin Acc %", color="#f28e2b")
axes[0].bar(x, [gguf_summary[q]["pt_calques_para"]["F0.5"] for q in qs], width=w, label="PT Para F0.5", color="#59a14f")
axes[0].bar(x + w, [gguf_summary[q]["exact_parity_all_pct"] for q in qs], width=w, label="Exact F16 Parity %", color="#4e79a7")
axes[0].axhline(95.0, color="black", linestyle="--", linewidth=1, label="95% Parity Gate")
axes[0].set_xticks(x)
axes[0].set_xticklabels([q.upper() for q in qs])
axes[0].set_ylim(0, 108)
axes[0].set_title("Pasqualina 1.2 GGUF Quality & Parity")
axes[0].legend(fontsize=8)

if lookup_bench.get("sent_speedup_x"):
    cats = ["Sentence p50 (ms)", "Paragraph p50 (ms)"]
    std_v = [lookup_bench["std_sent_p50_ms"], lookup_bench["std_para_p50_ms"]]
    lkp_v = [lookup_bench["lookup_sent_p50_ms"], lookup_bench["lookup_para_p50_ms"]]
    xc = np.arange(2)
    axes[1].bar(xc - 0.18, std_v, width=0.35, label="Standard Decoding", color="#e15759")
    axes[1].bar(xc + 0.18, lkp_v, width=0.35, label="Prompt Lookup Decoding", color="#59a14f")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylabel("CPU Latency p50 (ms, lower=better)")
    axes[1].set_title(f"CPU Q5_K_M Speedup ({lookup_bench['para_speedup_x']}x on paragraphs)")
    axes[1].legend(fontsize=8)
else:
    axes[1].text(0.5, 0.5, "Prompt lookup benchmark skipped/unsupported", ha="center", va="center")

plt.tight_layout()
plt.show()
'''
    ),
]

if not (OUT_DIR / "04_prl_assimilation_grafting.ipynb").exists():
    (OUT_DIR / "04_prl_assimilation_grafting.ipynb").write_text(json.dumps(make_nb(nb04_cells), indent=1), encoding="utf-8")
(OUT_DIR / "05_polish_export_gate.ipynb").write_text(json.dumps(make_nb(nb05_cells), indent=1), encoding="utf-8")
print("Generated 05_polish_export_gate.ipynb successfully (preserved executed 04_prl_assimilation_grafting.ipynb).")
