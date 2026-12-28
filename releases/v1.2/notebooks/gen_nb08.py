"""Generate Colab-compatible notebook 08: Stage 7 — Single-BOS Controlled Ablations,
Single-Variable Stage 2 Decomposition, 3-Seed Replication, and Exact Statistical Audit.
"""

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
%pip install -q "huggingface-hub>=2.8.0" "trackio==0.47.1" "datasets>=3.0.0" "transformers>=5.6.0" "accelerate>=1.2.0" "bitsandbytes>=0.45.0" "errant>=3.0.0" "spacy>=3.7.0" "scipy>=1.13.0" "matplotlib>=3.9.0"

import collections
import ctypes
import gc
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import bitsandbytes as bnb
import datasets
import errant
import huggingface_hub
import matplotlib.pyplot as plt
import numpy as np
import psutil
import scipy.stats
import spacy
import torch
import torch.nn.functional as F
import trackio
import transformers
from transformers import get_cosine_schedule_with_warmup

_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC = None


def free_ram(tag: str = "") -> float:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass
    rss_gb = psutil.Process().memory_info().rss / 1e9
    if tag:
        print(f"  [mem] {tag}: CPU RSS={rss_gb:.2f} GB", flush=True)
    return rss_gb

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
    Path.cwd().parent.parent.parent / "harness",
    Path.cwd().parent.parent / "evals",
    Path.cwd().parent.parent / "src",
]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import metrics_v2 as M2
from pasqualina.p1_2_eval import (
    CHAT_TEMPLATE_V11,
    SLICE_MAP_V2,
    SYSTEM_PROMPT_V11,
    load_jsonl,
    make_hf_guarded_runner,
    norm,
    score_paired_twins,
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

nb08_cells = [
    md(
        """# Pasqualina 1.2 — Stage 7: Single-BOS Controlled Ablations, Single-Variable Decomposition, 3-Seed Replication & Exact Statistical Audit

- **Experiment ID**: `p1_2-exp08-stage7-scientific-rigor`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **Purpose**: Provide airtight, single-BOS-verified (`add_special_tokens=False`) causal and statistical evidence across four strictly controlled experiments:
  1. **Part A — Clean Single-BOS Academic GEC Re-Evaluation (`v1.0`, `v1.1`, `v1.2`) + Per-Item Baseline Arrays**: Re-evaluates `pasqualina-1.0`, `pasqualina-1.1`, and `pasqualina-1.2` under verified single-BOS PyTorch on Eval Suite v2, Paired Twins v2.1, and strictly eval-only academic GEC (`BEA-19 Dev`, `CoNLL-14 Test`, `JFLEG Test`).
  2. **Part B — Single-BOS Re-Verification of Token Loss Masking (Stage 1 Ablation)**: Controlled 3-arm comparison (`s1_vanilla`, `s1_hard_tau6`, `s1_hard_tau8`) on identical data (`lr=1.2e-5`, `eff_bs=64`, 1 epoch, `seed=42`) under clean single-BOS evaluation.
  3. **Part C — Single-Variable Stage 2 Decomposition Controls (Locked `alpha=0.60`, `lr=8e-6`, `49.5%` clean, `tau=8`, `seed=42`)**:
     - `ctrl_unfiltered_dhard`: all `7,910` unfiltered Hard-Frontier rows (no Stage 2 filtering, no rewrites)
     - `ctrl_filtered_raw_targets`: exact `6,418` Stage-2-passing rows using unmodified `Corpus v2.1` targets (`y_star`)
     - `prl_full_s42`: exact `6,418` Stage-2-passing rows using the `193` self-teacher rewrites (`y_prl`)
     This cleanly isolates **filtering** (`unfiltered -> filtered_raw`) and **rewriting** (`filtered_raw -> prl_full`) as single variables with zero hyperparameter confounds.
  4. **Part D — 3-Seed Multi-Seed Replication (`seeds = [42, 1337, 2026]`) at Locked `alpha=0.60` + Exact Paired Statistics**: Reports `mean ± std` across 3 independent training seeds (zero $\alpha$-sweeping on the test suite), exact two-sided **McNemar p-values**, and **10,000-resample paired bootstrap 95% confidence intervals** against single-BOS `pasqualina-1.1` on Eval Suite v2, Paired Twins, `BEA-19 Dev`, and `CoNLL-14 Test`.
"""
    ),
    md("## 1. Environment Setup & Hardware Check"),
    code(SETUP_CODE),
    md("## 2. Hugging Face Authentication"),
    code(AUTH_CODE),
    md("## 3. Experiment Configuration (`CONFIG`) & Step-0 Single-BOS Tokenization Parity Assertion"),
    code(
        r'''# @title Single top-level CONFIG dictionary + mandatory single-BOS parity check
CONFIG = {
    "project": "pasqualina-1-2",
    "run_name": "p1_2-exp08-stage7-scientific-rigor",
    "group": "stage7-rigor-ablations",
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "parent_model_id": "marinarosa/pasqualina-1.1",
    "parent_model_revision": "63384fe50f215f954c53a64f63620bba20cf4529",
    "v10_model_id": "marinarosa/pasqualina-1",
    "v10_model_revision": "main",
    "v12_model_id": "marinarosa/pasqualina-1.2",
    "eval_v2_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
    "eval_v2_dataset_revision": "df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08",
    "eval_v2_1_dataset_id": "marinarosa/pasqualina-1-2-eval-v2-1",
    "eval_v2_1_dataset_revision": "4406c08e6ec11300c5dd949e3664c59bd63fe3ba",
    "hard_frontier_dataset_id": "marinarosa/pasqualina-1-2-hard-frontier",
    "hard_frontier_revision": "2a905df356fb3ef995f8121562792443dc0d27af",
    "prl_rollouts_dataset_id": "marinarosa/pasqualina-1-2-prl-rollouts",
    "prl_rollouts_revision": "f6326e7ad0bd77d539f1dbb8333d5ebc6d0178a4",
    # Stage 1 identical hyperparameters (single-BOS re-verification — matches 02_surprisal_gated_sft.ipynb)
    "s1_n_clean": 5000,
    "s1_n_coedit": 2800,
    "s1_twin_upsample": 8,
    "s1_noun_upsample": 6,
    "s1_lr": 1.2e-5,
    "s1_arms": ["vanilla", "hard_tau6", "hard_tau8"],
    # Stage 3 locked hyperparameters (matches 04_prl_assimilation_grafting.ipynb exactly)
    "s3_n_clean": 9500,
    "s3_n_coedit": 3800,
    "s3_twin_upsample": 8,
    "s3_noun_upsample": 6,
    "s3_lr": 8e-6,
    "locked_alpha": 0.60,
    "seeds": [42, 1337, 2026],
    # Hardware-aware batch sizes
    "effective_batch_size": 64,
    "per_device_batch_size": 8 if vram_gb >= 35.0 else (4 if vram_gb >= 20.0 else 2),
    "eval_batch_size": 64 if vram_gb >= 35.0 else (48 if vram_gb >= 20.0 else 32),
    "max_seq_length": 768,
    "eval_max_new_tokens": 384,
    "weight_decay": 0.01,
    "warmup_frac": 0.05,
    "bootstrap_iters": 10000,
    "smoke_max_steps": 4,
    "trackio_space_id": "marinarosa/llm-research-trackio",
    "out_report_path": "/tmp/p1_2_stage7_rigor.json",
}

if CONFIG["smoke_test"]:
    CONFIG["s1_arms"] = ["vanilla", "hard_tau8"]
    CONFIG["seeds"] = [42, 1337]
    CONFIG["bootstrap_iters"] = 200

seed_everything(42)
trackio.init(
    project=CONFIG["project"],
    name=CONFIG["run_name"] + ("-smoke" if CONFIG["smoke_test"] else ""),
    group=CONFIG["group"],
    space_id=CONFIG["trackio_space_id"],
    resume="allow",
    config=CONFIG,
)

# MANDATORY STEP-0 SINGLE-BOS TOKENIZATION PARITY ASSERTION
tok = transformers.AutoTokenizer.from_pretrained(
    CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"], trust_remote_code=True
)
tok.chat_template = CHAT_TEMPLATE_V11
if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
    tok.pad_token = tok.bos_token
sample_prompt = tok.apply_chat_template(
    [{"role": "system", "content": SYSTEM_PROMPT_V11}, {"role": "user", "content": "Hello world."}],
    tokenize=False, add_generation_prompt=True,
)
ids_single = tok(sample_prompt, add_special_tokens=False)["input_ids"]
assert ids_single[0] == tok.bos_token_id and ids_single[1] != tok.bos_token_id, (
    f"Single-BOS assertion failed! ids[:5]={ids_single[:5]}, bos_id={tok.bos_token_id}"
)
print(f"[PASS] Single-BOS tokenization verified: ids[:6]={ids_single[:6]} (bos_id={tok.bos_token_id})")
'''
    ),
    md("## 4. Load All Frozen Eval Suites, Academic GEC Benchmarks & Training Pools"),
    code(
        r'''# @title Download frozen Eval v2, v2.1, academic GEC (eval-only), Hard Frontier, and PRL rollouts
eval_v2_dir = Path("/tmp/eval_v2_in")
eval_v2_1_dir = Path("/tmp/eval_v2_1_in")
hf_front_dir = Path("/tmp/hard_frontier_in")
prl_dir = Path("/tmp/prl_rollouts_in")
acad_dir = Path("/tmp/academic_gec_eval_only")
for d in (eval_v2_dir, eval_v2_1_dir, hf_front_dir, prl_dir, acad_dir):
    d.mkdir(parents=True, exist_ok=True)

huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_dataset_id"], repo_type="dataset", revision=CONFIG["eval_v2_dataset_revision"], local_dir=str(eval_v2_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_1_dataset_id"], repo_type="dataset", revision=CONFIG["eval_v2_1_dataset_revision"], local_dir=str(eval_v2_1_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["hard_frontier_dataset_id"], repo_type="dataset", revision=CONFIG["hard_frontier_revision"], local_dir=str(hf_front_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["prl_rollouts_dataset_id"], repo_type="dataset", revision=CONFIG["prl_rollouts_revision"], local_dir=str(prl_dir), token=HF_TOKEN)

eval_twins = load_jsonl(eval_v2_1_dir / "paired_twins.jsonl")
br_ood_probes = load_jsonl(eval_v2_1_dir / "br_ood_curated_probes.jsonl")
d_hard_all = load_jsonl(hf_front_dir / "d_hard.jsonl")
clean_all = load_jsonl(hf_front_dir / "clean_anchors.jsonl")
coedit_all = load_jsonl(hf_front_dir / "coedit_anchors.jsonl")
prl_verified = load_jsonl(prl_dir / "prl_verified.jsonl")
prl_fallback = load_jsonl(prl_dir / "prl_fallback.jsonl") if (prl_dir / "prl_fallback.jsonl").exists() else []

print(f"Loaded D_hard={len(d_hard_all)} | PRL_verified={len(prl_verified)} | PRL_fallback={len(prl_fallback)} | clean={len(clean_all)} | coedit={len(coedit_all)}")


def compute_gleu_corpus(srcs: list[str], refs_list: list[list[str]], hyps: list[str], n: int = 4, num_iter: int = 200, seed: int = 42) -> float:
    def _ngrams(toks: list[str], k: int) -> collections.Counter:
        return collections.Counter(tuple(toks[i : i + k]) for i in range(max(0, len(toks) - k + 1)))

    def _stats(src_t: list[str], ref_t: list[str], hyp_t: list[str]) -> list[int]:
        out = [len(hyp_t), len(ref_t)]
        for k in range(1, n + 1):
            s_ng, r_ng, h_ng = _ngrams(src_t, k), _ngrams(ref_t, k), _ngrams(hyp_t, k)
            match = sum((h_ng & r_ng).values())
            pen = sum((h_ng & (s_ng - r_ng)).values())
            out.extend([max(0, match - pen), max(sum(h_ng.values()), 0)])
        return out

    s_toks = [norm(s).split() for s in srcs]
    h_toks = [norm(h).split() for h in hyps]
    r_toks_all = [[norm(r).split() for r in rs] for rs in refs_list]
    per_item = [[_stats(st, rt, ht) for rt in rts] for st, rts, ht in zip(s_toks, r_toks_all, h_toks)]
    rng = random.Random(seed)
    scores = []
    for _ in range(num_iter):
        tot = [0] * (2 + 2 * n)
        for ist in per_item:
            ch = ist[rng.randrange(len(ist))]
            for j, v in enumerate(ch):
                tot[j] += v
        hlen, rlen = tot[0], tot[1]
        bp = 1.0 if hlen > rlen else math.exp(1.0 - rlen / max(hlen, 1))
        lp, zero = 0.0, False
        for k in range(n):
            num, den = tot[2 + 2 * k], tot[3 + 2 * k]
            if num <= 0 or den <= 0:
                zero = True
                break
            lp += math.log(num / den)
        scores.append(0.0 if zero else (bp * math.exp(lp / n)))
    return round(100.0 * float(np.mean(scores)), 2)


def parse_m2_to_multiref(m2_text: str) -> list[dict]:
    rows = []
    for bi, blk in enumerate([b.strip() for b in m2_text.strip().split("\n\n") if b.strip()]):
        lines = blk.splitlines()
        if not lines or not lines[0].startswith("S "):
            continue
        src_toks = lines[0][2:].split()
        edits_by_ann: dict[int, list[tuple[int, int, str]]] = collections.defaultdict(list)
        for l in lines[1:]:
            if not l.startswith("A "):
                continue
            parts = l[2:].split("|||")
            if len(parts) < 6:
                continue
            s0, e0 = map(int, parts[0].split())
            ann_id = int(parts[5])
            if parts[1] == "noop" or s0 == -1:
                edits_by_ann.setdefault(ann_id, [])
            else:
                edits_by_ann[ann_id].append((s0, e0, parts[2]))
        if not edits_by_ann:
            edits_by_ann[0] = []
        golds = []
        for ann_id in sorted(edits_by_ann.keys()):
            toks, off = list(src_toks), 0
            for s0, e0, cor in sorted(edits_by_ann[ann_id], key=lambda e: (e[0], e[1])):
                rep = cor.split() if cor else []
                toks[s0 + off : e0 + off] = rep
                off += len(rep) - (e0 - s0)
            g = " ".join(toks)
            if g not in golds:
                golds.append(g)
        rows.append({"id": f"m2_{bi}", "x": " ".join(src_toks), "y_golds": golds})
    return rows


def detok_simple(s: str) -> str:
    s = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    s = re.sub(r"\s+('s|'re|'ve|'ll|'d|'m|n't)\b", r"\1", s)
    s = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', s)
    return norm(s)


# Load academic GEC (strictly eval-only!)
ds_jf = datasets.load_dataset("jhu-clsp/jfleg", split="test")
jfleg_rows = [{"id": f"jfleg_{i}", "x": norm(r["sentence"]), "y_golds": [norm(c) for c in r["corrections"] if norm(c)]} for i, r in enumerate(ds_jf) if norm(r["sentence"])]

tgz_path = acad_dir / "conll14st-test-data.tar.gz"
if not tgz_path.exists():
    urllib.request.urlretrieve("https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz", tgz_path)
with tarfile.open(tgz_path, "r:gz") as tf:
    m2_m = next(m for m in tf.getmembers() if m.name.endswith("official-2014.combined.m2"))
    raw_conll = parse_m2_to_multiref(tf.extractfile(m2_m).read().decode("utf-8"))
conll_rows = [{"id": r["id"], "x": detok_simple(r["x"]), "y_golds": [detok_simple(g) for g in r["y_golds"]]} for r in raw_conll]

ds_bea = datasets.load_dataset("martinsr/wi_locness", split="validation")
bea19_rows = []
for idx, r in enumerate(ds_bea):
    src = norm(r["text"])
    ed = r["edits"]
    out_s = src
    for st, en, rep in sorted(zip(ed.get("start", []), ed.get("end", []), ed.get("text", [])), key=lambda z: z[0], reverse=True):
        if rep is not None:
            out_s = out_s[:st] + rep + out_s[en:]
    bea19_rows.append({"id": f"bea19_{idx}", "x": src, "y_golds": [norm(out_s)]})

print(f"Academic GEC loaded: JFLEG={len(jfleg_rows)} | CoNLL-14={len(conll_rows)} | BEA-19 Dev={len(bea19_rows)}")
'''
    ),
    md("## 5. Per-Item Evaluator & Exact Paired Statistical Utilities (McNemar + Paired Bootstrap 95% CI)"),
    code(
        r'''# @title Define per-item single-BOS evaluator + exact McNemar & 10,000-resample paired bootstrap CI
annotator = errant.load("en")
save_dtype = torch.bfloat16 if use_bf16 else torch.float16


def clear_errant_caches() -> None:
    if hasattr(annotator, "_p1_parse_cache"):
        annotator._p1_parse_cache.clear()
    if hasattr(annotator, "_p1_edits_cache"):
        annotator._p1_edits_cache.clear()


def _cap(rows):
    return rows[:12] if CONFIG["smoke_test"] else rows


slices_v2 = {k: _cap(load_jsonl(eval_v2_dir / fn)) for k, fn in SLICE_MAP_V2.items()}
twins_eval = _cap(eval_twins)
probes_eval = _cap(br_ood_probes)
bea_eval = _cap(bea19_rows)
conll_eval = _cap(conll_rows)
jfleg_eval = _cap(jfleg_rows)


def _golds(r):
    return list(r["y_golds"]) if r.get("y_golds") else [r.get("y_gold") or r["x"]]


def score_errant_per_item(xs: list[str], gs_list: list[list[str]], outs: list[str]) -> tuple[dict, list[list[int]]]:
    """Return both aggregate ERRANT metrics and per-item [tp, fp, fn] triples for exact paired bootstrap."""
    per_item = []
    tot_tp = tot_fp = tot_fn = 0
    for x, gs, o in zip(xs, gs_list, outs):
        res = M2.score_errant_multiref(annotator, [x], [gs], [o])
        tp, fp, fn = int(res["tp"]), int(res["fp"]), int(res["fn"])
        per_item.append([tp, fp, fn])
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
    p = 100.0 * tot_tp / max(tot_tp + tot_fp, 1)
    r = 100.0 * tot_tp / max(tot_tp + tot_fn, 1)
    f05 = 1.25 * p * r / max(0.25 * p + r, 1e-9)
    agg = {"n": len(xs), "tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "P": round(p, 2), "R": round(r, 2), "F0.5": round(f05, 2)}
    return agg, per_item


def eval_model_rigorous(model, tok, label: str, *, include_academic: bool = True, include_jfleg: bool = False) -> tuple[dict, dict]:
    """Run clean single-BOS PyTorch evaluation and return (summary_metrics, per_item_arrays)."""
    t0 = time.perf_counter()
    runner = make_hf_guarded_runner(
        model, tok, batch_size=CONFIG["eval_batch_size"],
        max_input_length=768, max_new_tokens=CONFIG["eval_max_new_tokens"],
    )
    summary = {"label": label}
    items = {}

    # 1. Core Eval Suite v2
    for sname in ("coedit_val", "pt_calques_sent", "pt_calques_para"):
        rows = slices_v2[sname]
        xs = [r["x"] for r in rows]
        gs = [_golds(r) for r in rows]
        outs = runner(xs)
        agg, pi = score_errant_per_item(xs, gs, outs)
        summary[sname] = agg
        items[sname] = pi
        if sname == "pt_calques_para":
            pres = M2.score_clean_sentence_preservation([r.get("clean_sentences", []) for r in rows], outs)
            summary["pt_calques_para_pres_pct"] = pres["clean_sentence_preservation_pct"]

    for sname in ("clean_ame_sent", "hard_neg_sent"):
        rows = slices_v2[sname]
        xs = [r["x"] for r in rows]
        outs = runner(xs)
        fp_arr = [int(norm(o) != norm(x)) for x, o in zip(xs, outs)]
        summary[f"{sname}_fpr"] = round(100.0 * sum(fp_arr) / max(len(fp_arr), 1), 2)
        items[sname] = fp_arr

    for sname in ("clean_ame_para", "hard_neg_para"):
        rows = slices_v2[sname]
        xs = [r["x"] for r in rows]
        outs = runner(xs)
        fp_arr = [int(norm(o) != norm(x)) for x, o in zip(xs, outs)]
        summary[f"{sname}_fpr"] = round(100.0 * sum(fp_arr) / max(len(fp_arr), 1), 2)
        items[sname] = fp_arr

    # 2. Paired Minimal-Pair Twins (with per-pair pass binary array!)
    tw_d = runner([r["x_dirty"] for r in twins_eval])
    tw_c = runner([r["x_clean"] for r in twins_eval])
    tw_res = score_paired_twins(annotator, M2, twins_eval, tw_d, tw_c)
    summary["paired_twins_acc"] = tw_res["paired_twin_accuracy_pct"]
    summary["paired_twins_para_acc"] = tw_res["by_granularity"].get("paragraph", {}).get("twin_acc_pct", 0.0)
    summary["paired_twins_clean_fpr"] = tw_res["clean_fpr_pct"]
    fail_ids = {f["pair_id"] for f in tw_res["sample_failures"]}
    # Recompute exact per-pair 0/1 (no 30-item truncation!)
    tw_pass_arr, tw_para_arr = [], []
    for row, d_o, c_o in zip(twins_eval, tw_d, tw_c):
        c_ok = norm(c_o) == norm(row["x_clean"])
        golds_n = [norm(g) for g in row["y_dirty_golds"]]
        if norm(d_o) in golds_n:
            d_ok = True
        else:
            d_ok = M2.score_errant_multiref(annotator, [row["x_dirty"]], [row["y_dirty_golds"]], [norm(d_o)])["F0.5"] >= 99.99
        ok = int(d_ok and c_ok)
        tw_pass_arr.append(ok)
        if row.get("granularity") == "paragraph":
            tw_para_arr.append(ok)
    items["paired_twins"] = tw_pass_arr
    items["paired_twins_para"] = tw_para_arr

    # 3. Diagnostic OOD Probes
    pr_xs = [r["x"] for r in probes_eval]
    pr_out = runner(pr_xs)
    pr_agg, _ = score_errant_per_item(pr_xs, [r["y_golds"] for r in probes_eval], pr_out)
    prop_ok = sum(all(t in o for t in r["must_keep_tokens"]) for r, o in zip(probes_eval, pr_out) if r.get("must_keep_tokens"))
    prop_tot = sum(1 for r in probes_eval if r.get("must_keep_tokens"))
    summary["ood_probes_f05"] = pr_agg["F0.5"]
    summary["ood_prop_keep"] = f"{prop_ok}/{prop_tot}"

    # 4. Blind External Academic GEC (strictly eval-only!)
    if include_academic:
        b_xs = [r["x"] for r in bea_eval]
        b_out = runner(b_xs)
        b_agg, b_pi = score_errant_per_item(b_xs, [r["y_golds"] for r in bea_eval], b_out)
        summary["bea19_dev"] = b_agg
        items["bea19_dev"] = b_pi

        c_xs = [r["x"] for r in conll_eval]
        c_out = runner(c_xs)
        c_agg, c_pi = score_errant_per_item(c_xs, [r["y_golds"] for r in conll_eval], c_out)
        summary["conll14_test"] = c_agg
        items["conll14_test"] = c_pi

    if include_jfleg:
        j_xs = [r["x"] for r in jfleg_eval]
        j_gs = [r["y_golds"] for r in jfleg_eval]
        j_out = runner(j_xs)
        j_gleu = compute_gleu_corpus(j_xs, j_gs, j_out)
        j_agg, _ = score_errant_per_item(j_xs, j_gs, j_out)
        summary["jfleg_test"] = {"GLEU": j_gleu, **j_agg}

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    clear_errant_caches()
    print(
        f"  [{label:26s}] CoEdit={summary['coedit_val']['F0.5']:5.2f} | PT_S={summary['pt_calques_sent']['F0.5']:5.2f} | "
        f"PT_P={summary['pt_calques_para']['F0.5']:5.2f} ({summary['pt_calques_para_pres_pct']:5.1f}%) | "
        f"Cl_S={summary['clean_ame_sent_fpr']:4.1f}% Cl_P={summary['clean_ame_para_fpr']:4.1f}% | "
        f"HN_S={summary['hard_neg_sent_fpr']:4.1f}% HN_P={summary['hard_neg_para_fpr']:4.1f}% | "
        f"Twins={summary['paired_twins_acc']:4.1f}% (P={summary['paired_twins_para_acc']:4.1f}%) | "
        f"BEA19={summary.get('bea19_dev',{}).get('F0.5','-')} | CoNLL14={summary.get('conll14_test',{}).get('F0.5','-')} ({summary['elapsed_sec']}s)",
        flush=True,
    )
    return summary, items


def exact_mcnemar(base_arr: list[int], cand_arr: list[int]) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes (1=event, 0=non-event)."""
    b = sum(1 for x, y in zip(base_arr, cand_arr) if x == 0 and y == 1)
    c = sum(1 for x, y in zip(base_arr, cand_arr) if x == 1 and y == 0)
    n_disc = b + c
    p_val = 1.0 if n_disc == 0 else float(scipy.stats.binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue)
    delta_pp = round(100.0 * (sum(cand_arr) - sum(base_arr)) / max(len(base_arr), 1), 2)
    return {"b_0to1": b, "c_1to0": c, "delta_pp": delta_pp, "mcnemar_p": round(p_val, 4)}


def paired_bootstrap_f05(base_pi: list[list[int]], cand_pi: list[list[int]], n_iter: int = 10000, seed: int = 42) -> dict:
    """10,000-resample paired bootstrap 95% CI and two-sided p-value for delta F0.5."""
    b_arr = np.asarray(base_pi, dtype=np.float64)
    c_arr = np.asarray(cand_pi, dtype=np.float64)
    n = len(b_arr)
    rng = np.random.default_rng(seed)

    def _f05(arr):
        tp, fp, fn = arr[..., 0], arr[..., 1], arr[..., 2]
        p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-9), 0.0)
        r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1e-9), 0.0)
        return np.where(0.25 * p + r > 0, 100.0 * 1.25 * p * r / np.maximum(0.25 * p + r, 1e-9), 0.0)

    obs = float(_f05(c_arr.sum(0)) - _f05(b_arr.sum(0)))
    deltas = []
    chunk = 1000
    for s0 in range(0, n_iter, chunk):
        m = min(chunk, n_iter - s0)
        idx = rng.integers(0, n, size=(m, n))
        ds = _f05(c_arr[idx].sum(axis=1)) - _f05(b_arr[idx].sum(axis=1))
        deltas.append(ds)
    all_d = np.concatenate(deltas)
    lo, hi = np.percentile(all_d, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(all_d <= 0.0), np.mean(all_d >= 0.0)))
    return {"delta_f05": round(obs, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)], "boot_p": round(min(p_two, 1.0), 4)}
'''
    ),
    md("## 6. Part A — Clean Single-BOS Baselines & Academic GEC (`v1.0`, `v1.1`, `v1.2`)"),
    code(
        r'''# @title Evaluate v1.0, v1.1, and v1.2 under verified single-BOS PyTorch (with per-item arrays)
report_path = Path(CONFIG["out_report_path"].replace(".json", "_smoke.json") if CONFIG["smoke_test"] else CONFIG["out_report_path"])
per_item_path = Path("/tmp/p1_2_stage7_per_item_smoke.json" if CONFIG["smoke_test"] else "/tmp/p1_2_stage7_per_item.json")
if (not CONFIG["smoke_test"]) and (not report_path.exists()):
    try:
        dl_r = huggingface_hub.hf_hub_download("marinarosa/pasqualina-1-2-grafted", "stage7_rigor_checkpoint.json", token=HF_TOKEN)
        report_path.write_text(Path(dl_r).read_text(encoding="utf-8"), encoding="utf-8")
        print("[Resume] Restored stage7_rigor_checkpoint.json from Hugging Face!", flush=True)
    except Exception:
        pass
if (not CONFIG["smoke_test"]) and (not per_item_path.exists()):
    try:
        dl_p = huggingface_hub.hf_hub_download("marinarosa/pasqualina-1-2-grafted", "stage7_per_item_checkpoint.json", token=HF_TOKEN)
        per_item_path.write_text(Path(dl_p).read_text(encoding="utf-8"), encoding="utf-8")
        print("[Resume] Restored stage7_per_item_checkpoint.json from Hugging Face!", flush=True)
    except Exception:
        pass
rigor_report = json.loads(report_path.read_text(encoding="utf-8")) if (report_path.exists() and not CONFIG["smoke_test"]) else {
    "run_name": CONFIG["run_name"],
    "single_bos_verified": True,
    "part_a_baselines": {},
    "part_b_s1_single_bos": {},
    "part_c_stage2_controls": {},
    "part_d_multiseed": {},
    "paired_stats_vs_v11": {},
}
per_item_store = json.loads(per_item_path.read_text(encoding="utf-8")) if (per_item_path.exists() and not CONFIG["smoke_test"]) else {}


def save_report() -> None:
    report_path.write_text(json.dumps(rigor_report, indent=2, ensure_ascii=False), encoding="utf-8")
    per_item_path.write_text(json.dumps(per_item_store, ensure_ascii=False), encoding="utf-8")
    if not CONFIG["smoke_test"]:
        try:
            api_s = huggingface_hub.HfApi(token=HF_TOKEN)
            api_s.upload_file(
                path_or_fileobj=str(report_path),
                path_in_repo="stage7_rigor_checkpoint.json",
                repo_id="marinarosa/pasqualina-1-2-grafted",
                repo_type="model",
                commit_message="Checkpoint Stage 7 scientific rigor partial results",
            )
            api_s.upload_file(
                path_or_fileobj=str(per_item_path),
                path_in_repo="stage7_per_item_checkpoint.json",
                repo_id="marinarosa/pasqualina-1-2-grafted",
                repo_type="model",
                commit_message="Checkpoint Stage 7 per-item arrays",
            )
        except Exception as ex:
            print(f"  [warn] HF checkpoint sync skipped: {ex}", flush=True)


parent_disk_path = Path("/tmp/p1_2_s7_parent_sd.pt")

for mname, repo_id, rev in [
    ("pasqualina-1.0", CONFIG["v10_model_id"], CONFIG["v10_model_revision"]),
    ("pasqualina-1.1", CONFIG["parent_model_id"], CONFIG["parent_model_revision"]),
    ("pasqualina-1.2", CONFIG["v12_model_id"], None),
]:
    if mname in rigor_report["part_a_baselines"] and mname in per_item_store and not CONFIG["smoke_test"]:
        if mname == "pasqualina-1.1" and not parent_disk_path.exists():
            mdl_p = transformers.AutoModelForCausalLM.from_pretrained(
                repo_id, revision=rev, dtype=save_dtype, device_map="cpu", trust_remote_code=True,
            ).eval()
            torch.save({k: v.detach().to("cpu") for k, v in mdl_p.state_dict().items()}, parent_disk_path)
            del mdl_p
            gc.collect()
        print(f"Skipping cached Part A: {mname}")
        continue
    print(f"\n=== PART A (Single-BOS): {mname} ===", flush=True)
    m_tok = transformers.AutoTokenizer.from_pretrained(repo_id, revision=rev, trust_remote_code=True)
    mdl = transformers.AutoModelForCausalLM.from_pretrained(
        repo_id, revision=rev, dtype=save_dtype, device_map={"": 0}, trust_remote_code=True,
    ).eval()
    if mname == "pasqualina-1.1" and not parent_disk_path.exists():
        torch.save({k: v.detach().to("cpu") for k, v in mdl.state_dict().items()}, parent_disk_path)
    summ, pi = eval_model_rigorous(mdl, m_tok, mname, include_academic=True, include_jfleg=True)
    rigor_report["part_a_baselines"][mname] = summ
    per_item_store[mname] = pi
    save_report()
    del mdl, m_tok
    free_ram(f"after {mname}")
'''
    ),
    md("## 7. Shared Surprisal-Precomputation & Full-FT Training Helper (Memory-Safe T4/L4/A100)"),
    code(
        r'''# @title Shared helper: precompute frozen v1.1 surprisals + train 1-epoch full-FT + optional weight interpolation
eos_id = tok.eos_token_id
pad_id = tok.pad_token_id


def precompute_surprisals(rows: list[dict]) -> list[dict]:
    parent_m = transformers.AutoModelForCausalLM.from_pretrained(
        CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"],
        dtype=save_dtype, device_map={"": 0}, trust_remote_code=True,
    ).eval()
    pre = []
    bs_pre = 48 if vram_gb >= 35.0 else (24 if vram_gb >= 20.0 else 12)
    for start in range(0, len(rows), bs_pre):
        chunk = rows[start : start + bs_pre]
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
        inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=parent_m.device)
        att = torch.zeros((len(chunk), max_l), dtype=torch.long, device=parent_m.device)
        for i, ids in enumerate(id_lists):
            inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=parent_m.device)
            att[i, : len(ids)] = 1
        with torch.inference_mode():
            logits = parent_m(input_ids=inp, attention_mask=att).logits
            lps = torch.log_softmax(logits[:, :-1, :].float(), dim=-1).gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)
            surp_np = (-lps).cpu().numpy()
        for i, (ids, plen, r) in enumerate(zip(id_lists, plens, chunk)):
            s_comp = surp_np[i, max(plen - 1, 0) : len(ids) - 1].astype(np.float16)
            pre.append({"input_ids": ids, "prompt_len": plen, "is_clean": r["is_clean"], "comp_surprisals": s_comp})
    del parent_m
    free_ram("after precompute_surprisals")
    return pre


def compute_gate_weights(s_vals: torch.Tensor, is_clean: bool, mode: str) -> torch.Tensor:
    if is_clean or mode == "vanilla":
        return torch.ones_like(s_vals)
    if mode == "hard_tau6":
        return (s_vals <= 6.0).float()
    if mode == "hard_tau8":
        return (s_vals <= 8.0).float()
    raise ValueError(mode)


def train_and_eval_arm(
    label: str,
    precomputed: list[dict],
    *,
    gate_mode: str,
    lr: float,
    seed: int,
    graft_alpha: float | None,
    include_academic: bool = False,
) -> tuple[dict, dict]:
    seed_everything(seed)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        CONFIG["parent_model_id"], revision=CONFIG["parent_model_revision"],
        dtype=save_dtype,
        device_map={"": 0}, trust_remote_code=True,
    )
    if not use_bf16:
        model = model.float()
    if vram_gb < 32.0:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False

    bs = CONFIG["per_device_batch_size"]
    grad_acc = 2 if CONFIG["smoke_test"] else max(1, CONFIG["effective_batch_size"] // bs)
    rng_b = random.Random(seed)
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
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CONFIG["weight_decay"], betas=(0.9, 0.95))
        scaler = None
    else:
        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=lr, weight_decay=CONFIG["weight_decay"], betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda")
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total_opt_steps * CONFIG["warmup_frac"])), total_opt_steps)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step, acc_loss = 0, 0.0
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
            w_t = compute_gate_weights(torch.tensor(b["comp_surprisals"], dtype=torch.float32, device=model.device), b["is_clean"], gate_mode)
            c_start = max(plen - 1, 0)
            wts[i, c_start : c_start + len(w_t)] = w_t

        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(input_ids=inp, attention_mask=att).logits
            active = wts > 0
            if active.any():
                tok_nll = F.cross_entropy(logits[:, :-1, :][active].float(), inp[:, 1:][active], reduction="none")
                loss = (tok_nll * wts[active]).sum() / wts[active].sum().clamp(min=1.0)
            else:
                loss = logits.sum() * 0.0
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {label} at micro-step {m_step}")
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
            acc_loss = 0.0
            if opt_step == 1 or opt_step % 50 == 0 or opt_step == total_opt_steps:
                print(f"  [{label}] step {opt_step}/{total_opt_steps} | loss={ml:.4f} | gnorm={gn:.2f} | {time.perf_counter()-t0:.0f}s", flush=True)

    del optimizer, scheduler, scaler
    free_ram(f"after train {label}")

    model = model.to(save_dtype).eval()
    model.config.use_cache = True

    if graft_alpha is not None and graft_alpha < 1.0:
        p_sd = torch.load(parent_disk_path, map_location="cpu", weights_only=True, mmap=True)
        with torch.no_grad():
            for k, param in model.named_parameters():
                v_old = p_sd[k].to(param.device, dtype=torch.float32)
                param.copy_((graft_alpha * param.float() + (1.0 - graft_alpha) * v_old).to(param.dtype))
                del v_old
        del p_sd
        free_ram(f"after graft {label}")

    summ, pi = eval_model_rigorous(model, tok, label, include_academic=include_academic, include_jfleg=False)
    summ["train_sec"] = round(time.perf_counter() - t0, 1)
    summ["seed"] = seed
    summ["gate_mode"] = gate_mode
    summ["lr"] = lr
    summ["graft_alpha"] = graft_alpha if graft_alpha is not None else 1.0
    del model
    free_ram(f"after eval {label}")
    return summ, pi
'''
    ),
    md("## 8. Part B — Single-BOS Re-Verification of Stage 1 Token-Loss-Masking Ablation"),
    code(
        r'''# @title Run 3-arm Stage 1 Token-Loss-Masking control (vanilla vs hard_tau6 vs hard_tau8) under clean single-BOS
rng_s1 = random.Random(42)
tw_d_s1 = [r for r in d_hard_all if r.get("source") == "train_paired_twin_dirty"]
other_d_s1 = [r for r in d_hard_all if r.get("source") != "train_paired_twin_dirty"]
tw_c_s1 = [r for r in clean_all if r.get("source") == "train_paired_twin_clean"]
noun_c_s1 = [r for r in clean_all if r.get("source") == "pt_proper_noun_hard_neg"]
other_c_s1 = [r for r in clean_all if r.get("source") not in ("train_paired_twin_clean", "pt_proper_noun_hard_neg")]
rng_s1.shuffle(other_c_s1)
co_s1 = list(coedit_all)
rng_s1.shuffle(co_s1)

s1_rows = []
for r in tw_d_s1 * CONFIG["s1_twin_upsample"] + other_d_s1:
    s1_rows.append({"x": norm(r["x"]), "y": norm(r["y_star"]), "is_clean": False})
for r in tw_c_s1 * CONFIG["s1_twin_upsample"] + noun_c_s1 * CONFIG["s1_noun_upsample"] + other_c_s1[: CONFIG["s1_n_clean"]]:
    s1_rows.append({"x": norm(r["x"]), "y": norm(r["y_chosen"]), "is_clean": True})
for r in co_s1[: CONFIG["s1_n_coedit"]]:
    yv = norm(r.get("y_chosen") or r.get("y_star") or r["x"])
    s1_rows.append({"x": norm(r["x"]), "y": yv, "is_clean": (norm(r["x"]) == yv)})
rng_s1.shuffle(s1_rows)
if CONFIG["smoke_test"]:
    s1_rows = s1_rows[:96]

need_s1 = [a for a in CONFIG["s1_arms"] if CONFIG["smoke_test"] or f"s1_{a}" not in rigor_report["part_b_s1_single_bos"]]
if need_s1:
    print(f"\n=== PART B: Precomputing surprisals for {len(s1_rows)} Stage 1 rows (needed: {need_s1}) ===", flush=True)
    s1_pre = precompute_surprisals(s1_rows)

    for arm in CONFIG["s1_arms"]:
        lbl = f"s1_{arm}"
        if lbl in rigor_report["part_b_s1_single_bos"] and not CONFIG["smoke_test"]:
            print(f"Skipping cached {lbl}")
            continue
        summ, pi = train_and_eval_arm(
            lbl, s1_pre, gate_mode=arm, lr=CONFIG["s1_lr"], seed=42, graft_alpha=None, include_academic=False
        )
        rigor_report["part_b_s1_single_bos"][lbl] = summ
        per_item_store[lbl] = pi
        save_report()

    del s1_pre
    free_ram("after part_b")
else:
    print("\n=== PART B: All 3 Stage 1 arms already cached — skipping! ===", flush=True)
'''
    ),
    md("## 9. Part C & Part D — Single-Variable Stage 2 Decomposition + 3-Seed Replication (Locked `alpha=0.60`)"),
    code(
        r'''# @title Build exact matched mixes for Single-Variable Controls (Part C) & 3-Seed Replication (Part D)
def build_stage3_mix(mode: str, seed: int) -> list[dict]:
    """Build matched 49.5%-clean Stage 3 mix isolating ONLY the dirty pool/target variable:
      - 'unfiltered_dhard': all 7,910 unfiltered D_hard rows with original y_star
      - 'filtered_raw_targets': exact 6,418 Stage-2-passing rows with original Corpus v2.1 y_star (0 PRL rewrites)
      - 'prl_full': exact 6,418 Stage-2-passing rows with Stage-2 y_prl (includes the 193 PRL rewrites)
    """
    rng = random.Random(seed)
    tw_c = [r for r in clean_all if r.get("source") == "train_paired_twin_clean"]
    noun_c = [r for r in clean_all if r.get("source") == "pt_proper_noun_hard_neg"]
    other_c = [r for r in clean_all if r.get("source") not in ("train_paired_twin_clean", "pt_proper_noun_hard_neg")]
    rng.shuffle(other_c)
    clean_mix = tw_c * CONFIG["s3_twin_upsample"] + noun_c * CONFIG["s3_noun_upsample"] + other_c[: CONFIG["s3_n_clean"]]

    co_pool = list(coedit_all)
    rng.shuffle(co_pool)
    coedit_mix = co_pool[: CONFIG["s3_n_coedit"]]

    rows = []
    if mode == "unfiltered_dhard":
        tw_d = [r for r in d_hard_all if r.get("source") == "train_paired_twin_dirty"]
        other_d = [r for r in d_hard_all if r.get("source") != "train_paired_twin_dirty"]
        rng.shuffle(other_d)
        for r in tw_d * CONFIG["s3_twin_upsample"] + other_d:
            rows.append({"x": norm(r["x"]), "y": norm(r["y_star"]), "is_clean": False})
    else:
        tw_d = [r for r in (prl_verified + prl_fallback) if r.get("source") == "train_paired_twin_dirty"]
        other_d = [r for r in prl_verified if r.get("source") != "train_paired_twin_dirty"]
        rng.shuffle(other_d)
        for r in tw_d * CONFIG["s3_twin_upsample"] + other_d:
            y_val = norm(r["y_prl"]) if mode == "prl_full" else norm(r["y_star"])
            rows.append({"x": norm(r["x"]), "y": y_val, "is_clean": False})

    for r in clean_mix:
        rows.append({"x": norm(r["x"]), "y": norm(r["y_chosen"]), "is_clean": True})
    for r in coedit_mix:
        yv = norm(r.get("y_chosen") or r.get("y_star") or r["x"])
        rows.append({"x": norm(r["x"]), "y": yv, "is_clean": (norm(r["x"]) == yv)})
    rng.shuffle(rows)
    if CONFIG["smoke_test"]:
        rows = rows[:96]
    return rows


# Part C: Single-Variable Controls at seed=42, locked alpha=0.60, lr=8e-6, hard_tau8
pre_prl_full = None
for mode, lbl in [
    ("unfiltered_dhard", "ctrl_unfiltered_dhard"),
    ("filtered_raw_targets", "ctrl_filtered_raw_targets"),
    ("prl_full", "prl_full_s42"),
]:
    if lbl in rigor_report["part_c_stage2_controls"] and not CONFIG["smoke_test"]:
        print(f"Skipping cached {lbl}")
        continue
    mix = build_stage3_mix(mode, seed=42)
    n_cl = sum(r["is_clean"] for r in mix)
    print(f"\n=== PART C [{lbl}]: n={len(mix)} (clean={100*n_cl/len(mix):.1f}%) ===", flush=True)
    pre = precompute_surprisals(mix)
    summ, pi = train_and_eval_arm(
        lbl, pre, gate_mode="hard_tau8", lr=CONFIG["s3_lr"], seed=42,
        graft_alpha=CONFIG["locked_alpha"], include_academic=True,
    )
    rigor_report["part_c_stage2_controls"][lbl] = summ
    if lbl == "prl_full_s42":
        rigor_report["part_d_multiseed"]["seed_42"] = summ
        pre_prl_full = pre
    else:
        del pre
        free_ram(f"after part_c {lbl}")
    per_item_store[lbl] = pi
    save_report()

# Part D: Additional Independent Seeds (1337, 2026) on the exact same training set at locked alpha=0.60
need_extra_seeds = [sd for sd in CONFIG["seeds"] if f"seed_{sd}" not in rigor_report["part_d_multiseed"]]
if need_extra_seeds and pre_prl_full is None:
    mix_d = build_stage3_mix("prl_full", seed=42)
    pre_prl_full = precompute_surprisals(mix_d)

for sd in CONFIG["seeds"]:
    skey = f"seed_{sd}"
    lbl = f"prl_full_s{sd}"
    if skey in rigor_report["part_d_multiseed"]:
        print(f"Skipping already completed {skey}")
        continue
    print(f"\n=== PART D [{lbl}]: n={len(pre_prl_full)} (seed={sd}, locked alpha={CONFIG['locked_alpha']}) ===", flush=True)
    summ, pi = train_and_eval_arm(
        lbl, pre_prl_full, gate_mode="hard_tau8", lr=CONFIG["s3_lr"], seed=sd,
        graft_alpha=CONFIG["locked_alpha"], include_academic=True,
    )
    rigor_report["part_d_multiseed"][skey] = summ
    per_item_store[lbl] = pi
    save_report()

del pre_prl_full
free_ram("after part_d")
'''
    ),
    md("## 10. Exact Statistical Summary (3-Seed `mean ± std`, Exact McNemar `p`, 10,000-Resample Paired Bootstrap 95% CIs)"),
    code(
        r'''# @title Compute 3-seed mean +/- std and exact paired significance tests vs single-BOS pasqualina-1.1
seed_runs = [rigor_report["part_d_multiseed"][f"seed_{sd}"] for sd in CONFIG["seeds"] if f"seed_{sd}" in rigor_report["part_d_multiseed"]]

def _ms(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), 2), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 2), "values": [round(float(x), 2) for x in vals]}

multiseed_agg = {
    "n_seeds": len(seed_runs),
    "seeds": CONFIG["seeds"],
    "locked_alpha": CONFIG["locked_alpha"],
    "coedit_val_f05": _ms([r["coedit_val"]["F0.5"] for r in seed_runs]),
    "pt_calques_sent_f05": _ms([r["pt_calques_sent"]["F0.5"] for r in seed_runs]),
    "pt_calques_para_f05": _ms([r["pt_calques_para"]["F0.5"] for r in seed_runs]),
    "pt_calques_para_pres_pct": _ms([r["pt_calques_para_pres_pct"] for r in seed_runs]),
    "clean_ame_sent_fpr": _ms([r["clean_ame_sent_fpr"] for r in seed_runs]),
    "clean_ame_para_fpr": _ms([r["clean_ame_para_fpr"] for r in seed_runs]),
    "hard_neg_sent_fpr": _ms([r["hard_neg_sent_fpr"] for r in seed_runs]),
    "hard_neg_para_fpr": _ms([r["hard_neg_para_fpr"] for r in seed_runs]),
    "paired_twins_acc": _ms([r["paired_twins_acc"] for r in seed_runs]),
    "paired_twins_para_acc": _ms([r["paired_twins_para_acc"] for r in seed_runs]),
    "bea19_dev_f05": _ms([r["bea19_dev"]["F0.5"] for r in seed_runs]),
    "conll14_test_f05": _ms([r["conll14_test"]["F0.5"] for r in seed_runs]),
}
rigor_report["multiseed_summary"] = multiseed_agg

# Exact paired significance tests (published v1.2 single-BOS AND Stage 7 controls vs single-BOS v1.1)
if "pasqualina-1.1" in per_item_store:
    base_pi = per_item_store["pasqualina-1.1"]
    for cname in ("pasqualina-1.2", "ctrl_unfiltered_dhard", "ctrl_filtered_raw_targets", "prl_full_s42", "prl_full_s1337", "prl_full_s2026"):
        if cname not in per_item_store:
            continue
        cpi = per_item_store[cname]
        st = {}
        for fkey in ("coedit_val", "pt_calques_sent", "pt_calques_para", "bea19_dev", "conll14_test"):
            if fkey in base_pi and fkey in cpi:
                st[fkey] = paired_bootstrap_f05(base_pi[fkey], cpi[fkey], n_iter=CONFIG["bootstrap_iters"])
        for bkey in ("clean_ame_sent", "clean_ame_para", "hard_neg_sent", "hard_neg_para", "paired_twins", "paired_twins_para"):
            if bkey in base_pi and bkey in cpi:
                st[bkey] = exact_mcnemar(base_pi[bkey], cpi[bkey])
        rigor_report["paired_stats_vs_v11"][cname] = st

# Also direct paired test: prl_full_s42 vs ctrl_filtered_raw_targets (isolates the 193 PRL rewrites!)
if "ctrl_filtered_raw_targets" in per_item_store and "prl_full_s42" in per_item_store:
    b_raw, c_prl = per_item_store["ctrl_filtered_raw_targets"], per_item_store["prl_full_s42"]
    rigor_report["paired_stats_prl_rewrites_vs_raw_targets"] = {
        **{k: paired_bootstrap_f05(b_raw[k], c_prl[k], n_iter=CONFIG["bootstrap_iters"]) for k in ("coedit_val", "pt_calques_sent", "pt_calques_para", "bea19_dev", "conll14_test")},
        **{k: exact_mcnemar(b_raw[k], c_prl[k]) for k in ("clean_ame_sent", "hard_neg_sent", "paired_twins")},
    }

# Also direct paired test: s1_hard_tau8 vs s1_vanilla under clean single-BOS!
if "s1_vanilla" in per_item_store and "s1_hard_tau8" in per_item_store:
    b_v, c_g = per_item_store["s1_vanilla"], per_item_store["s1_hard_tau8"]
    rigor_report["paired_stats_s1_tau8_vs_vanilla"] = {
        **{k: paired_bootstrap_f05(b_v[k], c_g[k], n_iter=CONFIG["bootstrap_iters"]) for k in ("coedit_val", "pt_calques_sent", "pt_calques_para")},
        **{k: exact_mcnemar(b_v[k], c_g[k]) for k in ("clean_ame_sent", "hard_neg_para", "paired_twins")},
    }

save_report()
print("\n=== 3-SEED SUMMARY (locked alpha=0.60, single-BOS) ===")
print(json.dumps(multiseed_agg, indent=2))
print("\n=== EXACT PAIRED STATS: pasqualina-1.2 vs pasqualina-1.1 (single-BOS) ===")
print(json.dumps(rigor_report["paired_stats_vs_v11"].get("pasqualina-1.2", {}), indent=2))
print("\n=== EXACT PAIRED STATS: s1_hard_tau8 vs s1_vanilla (single-BOS) ===")
print(json.dumps(rigor_report.get("paired_stats_s1_tau8_vs_vanilla", {}), indent=2))
print("\n=== EXACT PAIRED STATS: prl_full_s42 vs ctrl_filtered_raw_targets (isolating 193 rewrites) ===")
print(json.dumps(rigor_report.get("paired_stats_prl_rewrites_vs_raw_targets", {}), indent=2))

trackio.log({
    "s7/multiseed_coedit_mean": multiseed_agg["coedit_val_f05"]["mean"],
    "s7/multiseed_pt_para_mean": multiseed_agg["pt_calques_para_f05"]["mean"],
    "s7/multiseed_twins_mean": multiseed_agg["paired_twins_acc"]["mean"],
    "s7/multiseed_bea19_mean": multiseed_agg["bea19_dev_f05"]["mean"],
    "s7/multiseed_clean_s_mean": multiseed_agg["clean_ame_sent_fpr"]["mean"],
}, step=0)
trackio.finish()
'''
    ),
    md("## 11. Summary Plot — Single-Variable Controls & 3-Seed Variance"),
    code(
        r'''# @title Plot Single-Variable Controls and 3-Seed Confidence Bars
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)

# Panel 1: Stage 1 Token-Loss-Masking (single-BOS)
s1_lbls = [f"s1_{a}" for a in CONFIG["s1_arms"] if f"s1_{a}" in rigor_report["part_b_s1_single_bos"]]
if s1_lbls:
    x = np.arange(len(s1_lbls))
    w = 0.25
    axes[0].bar(x - w, [rigor_report["part_b_s1_single_bos"][l]["coedit_val"]["F0.5"] for l in s1_lbls], width=w, label="CoEdit F0.5", color="#4e79a7")
    axes[0].bar(x, [rigor_report["part_b_s1_single_bos"][l]["pt_calques_para"]["F0.5"] for l in s1_lbls], width=w, label="PT-BR Para F0.5", color="#59a14f")
    axes[0].bar(x + w, [rigor_report["part_b_s1_single_bos"][l]["paired_twins_acc"] for l in s1_lbls], width=w, label="Paired Twins %", color="#f28e2b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(s1_lbls)
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Part B: Stage 1 Token Masking (Single-BOS)")
    axes[0].legend(fontsize=8)

# Panel 2: Part C Single-Variable Decomposition + 3-Seed Mean +/- Std
c_lbls = [k for k in ("ctrl_unfiltered_dhard", "ctrl_filtered_raw_targets", "prl_full_s42") if k in rigor_report["part_c_stage2_controls"]]
if c_lbls:
    x2 = np.arange(len(c_lbls))
    w2 = 0.25
    axes[1].bar(x2 - w2, [rigor_report["part_c_stage2_controls"][l]["pt_calques_para"]["F0.5"] for l in c_lbls], width=w2, label="PT-BR Para F0.5", color="#59a14f")
    axes[1].bar(x2, [rigor_report["part_c_stage2_controls"][l]["paired_twins_acc"] for l in c_lbls], width=w2, label="Paired Twins %", color="#f28e2b")
    axes[1].bar(x2 + w2, [rigor_report["part_c_stage2_controls"][l]["coedit_val"]["F0.5"] for l in c_lbls], width=w2, label="CoEdit F0.5", color="#4e79a7")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Unfiltered", "Filtered\n(Raw Gold)", "Filtered +\nPRL Rewrites"], fontsize=8)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Part C: Single-Variable Controls (alpha=0.60)")
    axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()
'''
    ),
]

(OUT_DIR / "08_scientific_rigor_ablations.ipynb").write_text(json.dumps(make_nb(nb08_cells), indent=1), encoding="utf-8")
print("Generated 08_scientific_rigor_ablations.ipynb successfully.")
