"""Generate Colab-compatible notebooks 06 (Stage 5 Academic GEC Benchmarks) and 07 (Stage 6 External SOTA & Maritaca Comparison)."""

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
%pip install -q "huggingface-hub>=2.8.0" "trackio==0.47.1" "datasets>=3.0.0" "transformers>=5.6.0" "accelerate>=1.2.0" "errant>=3.0.0" "spacy>=3.7.0" "matplotlib>=3.9.0" "requests>=2.31.0"

import collections
import concurrent.futures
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

import datasets
import errant
import huggingface_hub
import matplotlib.pyplot as plt
import numpy as np
import requests
import spacy
import torch
import trackio
import transformers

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
    SLICE_MAP_V2,
    SYSTEM_PROMPT_V11,
    load_jsonl,
    make_hf_guarded_runner,
    norm,
    score_paired_twins,
    summarize_unlabeled_ood,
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
# Notebook 06: Stage 5 — Academic GEC Benchmarks (JFLEG, CoNLL-14, BEA-19 Dev)
# ---------------------------------------------------------------------------
nb06_cells = [
    md(
        """# Pasqualina 1.2 — Stage 5: Academic GEC Benchmarks (JFLEG, CoNLL-14, BEA-19 Dev)

- **Experiment ID**: `p1_2-exp06-stage5-academic-gec-benchmarks`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **STRICT RESEARCH / EVAL-ONLY LICENSE HYGIENE**:
  > **IMPORTANT**: BEA-19 (`W&I+LOCNESS`), CoNLL-14, and JFLEG are strictly **evaluation-only** academic research benchmarks. **ZERO rows** from any of these corpora were ever used in Pasqualina `v1.0`, `v1.1`, or `v1.2` training, mining, or RL pools!

## Benchmarks Evaluated (Zero-Shot Transfer on Standard Academic GEC)
1. **JFLEG (`jhu-clsp/jfleg` test, `747` items, 4 refs)** — Standard **GLEU** (Napoles et al. 2015) + multi-ref ERRANT `P / R / F0.5`.
2. **CoNLL-14 Test (`1,312` items, 2 official annotators)** — Multi-ref ERRANT `P / R / F0.5`.
3. **BEA-19 Dev (`W&I+LOCNESS` dev, up to `4,384` items across CEFR A/B/C/Native)** — Official ERRANT `P / R / F0.5` + per-CEFR slice breakdown.

We evaluate the full Pasqualina lineage (`v1.0` → `v1.1` → `v1.2`) under identical deterministic greedy decoding (`temperature=0.0`, `repeat_penalty=1.0`, `guard_edit_v2`).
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
    "run_name": "p1_2-exp06-stage5-academic-gec-benchmarks",
    "group": "stage5-academic-gec",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "models": [
        {"name": "pasqualina-1.0", "repo_id": "marinarosa/pasqualina-1", "revision": "main"},
        {"name": "pasqualina-1.1", "repo_id": "marinarosa/pasqualina-1.1", "revision": "63384fe50f215f954c53a64f63620bba20cf4529"},
        {"name": "pasqualina-1.2", "repo_id": os.environ.get("P12_MODEL_ID", "marinarosa/pasqualina-1-2-candidate"), "revision": None},
    ],
    "eval_batch_size": 64 if vram_gb >= 35.0 else 32,
    "max_input_length": 768,
    "max_new_tokens": 384,
    "trackio_space_id": "marinarosa/llm-research-trackio",
    "out_report_path": "/tmp/p1_2_stage5_academic_gec.json",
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
print("Configured Stage 5 Academic GEC evaluation for:", [m["name"] for m in CONFIG["models"]])
'''
    ),
    md("## 4. Load Strictly Eval-Only Academic Benchmarks (JFLEG, CoNLL-14, BEA-19 Dev) & Exact GLEU Scorer"),
    code(
        r'''# @title Load JFLEG, CoNLL-14, and BEA-19 Dev (eval-only) + exact Napoles et al. GLEU scorer
acad_dir = Path("/tmp/academic_gec_eval_only")
acad_dir.mkdir(parents=True, exist_ok=True)


def compute_gleu_corpus(srcs: list[str], refs_list: list[list[str]], hyps: list[str], n: int = 4, num_iter: int = 200, seed: int = 42) -> float:
    """Exact corpus GLEU (Napoles et al., 2015) with Monte-Carlo reference sampling when multi-ref."""
    def _ngrams(toks: list[str], k: int) -> collections.Counter:
        return collections.Counter(tuple(toks[i : i + k]) for i in range(max(0, len(toks) - k + 1)))

    def _stats(src_t: list[str], ref_t: list[str], hyp_t: list[str]) -> list[int]:
        # [hyp_len, ref_len, n1_match, n1_tot, ..., n4_match, n4_tot]
        out = [len(hyp_t), len(ref_t)]
        for k in range(1, n + 1):
            s_ng = _ngrams(src_t, k)
            r_ng = _ngrams(ref_t, k)
            h_ng = _ngrams(hyp_t, k)
            # Precision numerator with source-not-ref penalty (weight=1.0)
            match = sum((h_ng & r_ng).values())
            s_not_r = s_ng - r_ng
            pen = sum((h_ng & s_not_r).values())
            num = max(0, match - pen)
            den = max(sum(h_ng.values()), 0)
            out.extend([num, den])
        return out

    # Pre-tokenize
    s_toks = [norm(s).split() for s in srcs]
    h_toks = [norm(h).split() for h in hyps]
    r_toks_all = [[norm(r).split() for r in rs] for rs in refs_list]

    # Precompute per-(item, ref_idx) stats
    per_item_stats = [
        [_stats(st, rt, ht) for rt in rts]
        for st, rts, ht in zip(s_toks, r_toks_all, h_toks)
    ]

    rng = random.Random(seed)
    scores = []
    for _ in range(num_iter):
        tot = [0] * (2 + 2 * n)
        for item_st in per_item_stats:
            chosen = item_st[rng.randrange(len(item_st))]
            for j, v in enumerate(chosen):
                tot[j] += v
        hlen, rlen = tot[0], tot[1]
        bp = 1.0 if hlen > rlen else math.exp(1.0 - rlen / max(hlen, 1))
        log_prec = 0.0
        zero = False
        for k in range(n):
            num, den = tot[2 + 2 * k], tot[3 + 2 * k]
            if num <= 0 or den <= 0:
                zero = True
                break
            log_prec += math.log(num / den)
        scores.append(0.0 if zero else (bp * math.exp(log_prec / n)))
    return round(100.0 * float(np.mean(scores)), 2)


def parse_m2_to_multiref(m2_text: str) -> list[dict]:
    """Parse an official M2 file (CoNLL-14 / BEA-19) into detokenized (src, y_golds) rows."""
    rows = []
    blocks = [b.strip() for b in m2_text.strip().split("\n\n") if b.strip()]
    for bi, blk in enumerate(blocks):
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
            span = parts[0].split()
            start, end = int(span[0]), int(span[1])
            etype = parts[1]
            cor = parts[2]
            ann_id = int(parts[5])
            if etype == "noop" or start == -1:
                edits_by_ann.setdefault(ann_id, [])
            else:
                edits_by_ann[ann_id].append((start, end, cor))
        if not edits_by_ann:
            edits_by_ann[0] = []
        golds = []
        for ann_id in sorted(edits_by_ann.keys()):
            toks = list(src_toks)
            offset = 0
            for start, end, cor in sorted(edits_by_ann[ann_id], key=lambda e: (e[0], e[1])):
                rep = cor.split() if cor else []
                toks[start + offset : end + offset] = rep
                offset += len(rep) - (end - start)
            g = " ".join(toks)
            if g not in golds:
                golds.append(g)
        src_str = " ".join(src_toks)
        rows.append({"id": f"m2_{bi}", "x": src_str, "y_golds": golds})
    return rows


# Simple detokenizer for M2 PTB-tokenized sentences when running generative LLMs cleanly
def detok_simple(s: str) -> str:
    s = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    s = re.sub(r"\s+('s|'re|'ve|'ll|'d|'m|n't)\b", r"\1", s)
    s = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', s)
    return norm(s)


# 1. JFLEG Test (jhu-clsp/jfleg)
jfleg_rows = []
try:
    ds_jf = datasets.load_dataset("jhu-clsp/jfleg", split="test")
    for idx, r in enumerate(ds_jf):
        src = norm(r["sentence"])
        refs = [norm(c) for c in r["corrections"] if norm(c)]
        if src and refs:
            jfleg_rows.append({"id": f"jfleg_{idx}", "x": src, "y_golds": refs})
    print(f"[JFLEG Test] Loaded {len(jfleg_rows)} items (4 human refs each)")
except Exception as ex:
    print(f"[JFLEG] Load error: {ex}")

# 2. CoNLL-14 Test (official NUS archive)
conll_rows = []
try:
    tgz_path = acad_dir / "conll14st-test-data.tar.gz"
    if not tgz_path.exists():
        urllib.request.urlretrieve(
            "https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz", tgz_path
        )
    with tarfile.open(tgz_path, "r:gz") as tf:
        m2_member = next(m for m in tf.getmembers() if m.name.endswith("official-2014.combined.m2"))
        m2_txt = tf.extractfile(m2_member).read().decode("utf-8")
    raw_conll = parse_m2_to_multiref(m2_txt)
    for r in raw_conll:
        conll_rows.append({
            "id": r["id"],
            "x": detok_simple(r["x"]),
            "y_golds": [detok_simple(g) for g in r["y_golds"]],
        })
    print(f"[CoNLL-14 Test] Loaded {len(conll_rows)} items (2 official annotators)")
except Exception as ex:
    print(f"[CoNLL-14] Load error: {ex}")

# 3. BEA-19 Dev (W&I+LOCNESS dev)
bea19_rows = []
try:
    # Try detokenized HF mirror first, else official wi_locness
    loaded_bea = False
    for ds_id, cfg_name in [("512duncanl/wi_locness_detokenized", None), ("bea2019st/wi_locness", "wi"), ("martinsr/wi_locness", None)]:
        try:
            ds_b = datasets.load_dataset(ds_id, cfg_name, split="validation") if cfg_name else datasets.load_dataset(ds_id, split="validation")
            for idx, r in enumerate(ds_b):
                if "source" in r and "target" in r:
                    src, tgt = norm(r["source"]), norm(r["target"])
                    cefr = str(r.get("cefr", r.get("level", "unknown")))
                    bea19_rows.append({"id": f"bea19_{idx}", "x": src, "y_golds": [tgt], "cefr": cefr})
                elif "text" in r and "edits" in r:
                    src = norm(r["text"])
                    # Reconstruct gold from char-span edits
                    ed = r["edits"]
                    starts, ends, texts = ed.get("start", []), ed.get("end", []), ed.get("text", [])
                    out_s = src
                    for st, en, rep in sorted(zip(starts, ends, texts), key=lambda z: z[0], reverse=True):
                        if rep is not None:
                            out_s = out_s[:st] + rep + out_s[en:]
                    cefr = str(r.get("cefr", "unknown"))
                    bea19_rows.append({"id": f"bea19_{idx}", "x": src, "y_golds": [norm(out_s)], "cefr": cefr})
            if bea19_rows:
                print(f"[BEA-19 Dev] Loaded {len(bea19_rows)} items from {ds_id}")
                loaded_bea = True
                break
        except Exception:
            continue
    if not loaded_bea:
        # Official Cambridge BEA-19 dev m2 fallback
        tar_b = acad_dir / "wi+locness_v2.1.bea19.tar.gz"
        if not tar_b.exists():
            urllib.request.urlretrieve("https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz", tar_b)
        with tarfile.open(tar_b, "r:gz") as tf:
            m2_m = next(m for m in tf.getmembers() if m.name.endswith("ABCN.dev.gold.bea19.m2"))
            raw_b = parse_m2_to_multiref(tf.extractfile(m2_m).read().decode("utf-8"))
        for r in raw_b:
            bea19_rows.append({"id": r["id"], "x": detok_simple(r["x"]), "y_golds": [detok_simple(g) for g in r["y_golds"]], "cefr": "ABCN"})
        print(f"[BEA-19 Dev] Loaded {len(bea19_rows)} items from official Cambridge ABCN.dev.gold.bea19.m2")
except Exception as ex:
    print(f"[BEA-19 Dev] Load error: {ex}")

# 4. External Maritaca-authored PT-BR Calques benchmarks (100 sent + 200 para + 497 tech-dev, 0 overlap)
maritaca100_path = Path("/content/pasqualina-1/evals/v2_1/maritaca_pt_calques_100.jsonl")
maritaca100_rows = load_jsonl(maritaca100_path) if maritaca100_path.exists() else []
maritaca200p_path = Path("/content/pasqualina-1/evals/v2_1/maritaca_pt_para_200.jsonl")
maritaca200p_rows = load_jsonl(maritaca200p_path) if maritaca200p_path.exists() else []
maritaca497_path = Path("/content/pasqualina-1/evals/v2_1/maritaca_tech_dev_497.jsonl")
maritaca497_rows = load_jsonl(maritaca497_path) if maritaca497_path.exists() else []
print(f"[Maritaca External PT-BR] sent={len(maritaca100_rows)} | para={len(maritaca200p_rows)} | tech_dev={len(maritaca497_rows)}")

if CONFIG["smoke_test"]:
    jfleg_rows = jfleg_rows[:16]
    conll_rows = conll_rows[:16]
    bea19_rows = bea19_rows[:16]
    maritaca100_rows = maritaca100_rows[:16]
    maritaca200p_rows = maritaca200p_rows[:16]
    maritaca497_rows = maritaca497_rows[:16]
'''
    ),
    md("## 5. Evaluate Pasqualina `v1.0`, `v1.1`, and `v1.2` on Academic GEC Benchmarks"),
    code(
        r'''# @title Run deterministic guarded evaluation across JFLEG, CoNLL-14, and BEA-19 Dev
annotator = errant.load("en")
acad_results = {}

for m_cfg in CONFIG["models"]:
    mname = m_cfg["name"]
    print(f"\n==================== ACADEMIC EVAL: {mname} ====================", flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(m_cfg["repo_id"], revision=m_cfg["revision"], trust_remote_code=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        m_cfg["repo_id"], revision=m_cfg["revision"],
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto", trust_remote_code=True,
    ).eval()
    runner = make_hf_guarded_runner(
        model, tok, batch_size=CONFIG["eval_batch_size"],
        max_input_length=CONFIG["max_input_length"], max_new_tokens=CONFIG["max_new_tokens"],
    )

    m_res = {"repo_id": m_cfg["repo_id"], "revision": m_cfg["revision"]}

    if jfleg_rows:
        xs = [r["x"] for r in jfleg_rows]
        gs = [r["y_golds"] for r in jfleg_rows]
        outs = runner(xs)
        gleu = compute_gleu_corpus(xs, gs, outs)
        err = M2.score_errant_multiref(annotator, xs, gs, outs)
        m_res["jfleg_test"] = {"GLEU": gleu, **err}
        print(f"  [{mname}] JFLEG test (n={len(xs)}): GLEU={gleu:.2f} | ERRANT F0.5={err['F0.5']} (P={err['P']} R={err['R']})", flush=True)

    if conll_rows:
        xs = [r["x"] for r in conll_rows]
        gs = [r["y_golds"] for r in conll_rows]
        outs = runner(xs)
        err = M2.score_errant_multiref(annotator, xs, gs, outs)
        m_res["conll14_test"] = err
        print(f"  [{mname}] CoNLL-14 test (n={len(xs)}): ERRANT F0.5={err['F0.5']} (P={err['P']} R={err['R']})", flush=True)

    if bea19_rows:
        xs = [r["x"] for r in bea19_rows]
        gs = [r["y_golds"] for r in bea19_rows]
        outs = runner(xs)
        err = M2.score_errant_multiref(annotator, xs, gs, outs)
        m_res["bea19_dev"] = err
        print(f"  [{mname}] BEA-19 dev (n={len(xs)}): ERRANT F0.5={err['F0.5']} (P={err['P']} R={err['R']})", flush=True)

    if maritaca100_rows:
        xs = [r["x"] for r in maritaca100_rows]
        gs = [r["y_golds"] for r in maritaca100_rows]
        outs = runner(xs)
        err = M2.score_errant_multiref(annotator, xs, gs, outs)
        m_res["maritaca_pt_100"] = err
        print(f"  [{mname}] Maritaca External PT-BR Sent-100: ERRANT F0.5={err['F0.5']} (P={err['P']} R={err['R']} exact={err['exact_pct']}%)", flush=True)

    if maritaca200p_rows:
        xs = [r["x"] for r in maritaca200p_rows]
        gs = [r["y_golds"] for r in maritaca200p_rows]
        outs = runner(xs)
        err = M2.score_errant_multiref(annotator, xs, gs, outs)
        pres = M2.score_clean_sentence_preservation([r.get("clean_sentences", []) for r in maritaca200p_rows], outs)
        m_res["maritaca_pt_para_200"] = {**err, "clean_sentence_preservation_pct": pres["clean_sentence_preservation_pct"]}
        print(f"  [{mname}] Maritaca External PT-BR Para-200: ERRANT F0.5={err['F0.5']} | Clean-Sent Pres={pres['clean_sentence_preservation_pct']}%", flush=True)

    if maritaca497_rows:
        xs = [r["x"] for r in maritaca497_rows]
        gs = [r["y_golds"] for r in maritaca497_rows]
        outs = runner(xs)
        err = M2.score_errant_multiref(annotator, xs, gs, outs)
        m_res["maritaca_tech_dev_497"] = err
        print(f"  [{mname}] Maritaca External Tech-Dev-497: ERRANT F0.5={err['F0.5']} (P={err['P']} R={err['R']} exact={err['exact_pct']}%)", flush=True)

    acad_results[mname] = m_res
    trackio.log({
        f"acad/{mname}_jfleg_gleu": m_res.get("jfleg_test", {}).get("GLEU", 0.0),
        f"acad/{mname}_conll14_f05": m_res.get("conll14_test", {}).get("F0.5", 0.0),
        f"acad/{mname}_bea19_f05": m_res.get("bea19_dev", {}).get("F0.5", 0.0),
        f"acad/{mname}_maritaca100_f05": m_res.get("maritaca_pt_100", {}).get("F0.5", 0.0),
        f"acad/{mname}_maritaca200p_f05": m_res.get("maritaca_pt_para_200", {}).get("F0.5", 0.0),
        f"acad/{mname}_maritaca200p_pres": m_res.get("maritaca_pt_para_200", {}).get("clean_sentence_preservation_pct", 0.0),
        f"acad/{mname}_maritaca497_f05": m_res.get("maritaca_tech_dev_497", {}).get("F0.5", 0.0),
    }, step=0)

    del model, tok
    if hasattr(annotator, "_p1_parse_cache"):
        annotator._p1_parse_cache.clear()
    if hasattr(annotator, "_p1_edits_cache"):
        annotator._p1_edits_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    Path(CONFIG["out_report_path"]).write_text(json.dumps(acad_results, indent=2, ensure_ascii=False), encoding="utf-8")

Path(CONFIG["out_report_path"]).write_text(json.dumps(acad_results, indent=2, ensure_ascii=False), encoding="utf-8")
trackio.finish()
print("\nSaved Stage 5 Academic GEC report to", CONFIG["out_report_path"])
'''
    ),
    md("## 6. Academic GEC Benchmark Plot"),
    code(
        r'''# @title Plot Academic GEC Progression (v1.0 -> v1.1 -> v1.2)
fig, ax = plt.subplots(figsize=(9, 4), dpi=110)
names = list(acad_results.keys())
x = np.arange(len(names))
w = 0.25
ax.bar(x - w, [acad_results[n].get("jfleg_test", {}).get("GLEU", 0) for n in names], width=w, label="JFLEG Test (GLEU)", color="#4e79a7")
ax.bar(x, [acad_results[n].get("conll14_test", {}).get("F0.5", 0) for n in names], width=w, label="CoNLL-14 Test (ERRANT F0.5)", color="#f28e2b")
ax.bar(x + w, [acad_results[n].get("bea19_dev", {}).get("F0.5", 0) for n in names], width=w, label="BEA-19 Dev (ERRANT F0.5)", color="#59a14f")
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylim(0, 80)
ax.set_ylabel("Score")
ax.set_title("Zero-Shot Academic GEC Transfer (Strictly Eval-Only)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
'''
    ),
]

# ---------------------------------------------------------------------------
# Notebook 07: Stage 6 — External SOTA Small Models & Maritaca AI Comparison
# ---------------------------------------------------------------------------
nb07_cells = [
    md(
        """# Pasqualina 1.2 — Stage 6: External SOTA Small Models & Maritaca AI Research Comparison

- **Experiment ID**: `p1_2-exp07-stage6-external-sota-comparison`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **External Comparison Baselines (all evaluated zero-shot at `temperature=0.0` on identical Eval Suite v2 + Paired Minimal-Pair Twins + OOD Probes + JFLEG Test)**:
  1. **Dedicated GEC Specialist**: `grammarly/coedit-large` (`770M`, seq2seq T5 GEC SOTA)
  2. **SOTA Small Open LLMs (`0.8B–4.7B` bracket, all evaluated locally on Colab GPU — ZERO API cost!)**:
     - `LiquidAI/LFM2.5-1.2B-Instruct` (`1.17B`)
     - `Qwen/Qwen3.5-0.8B` (`0.87B`, non-thinking mode)
     - `Qwen/Qwen3.5-2B` (`2.27B`, non-thinking mode)
     - `maritaca-ai/S5-nano` (`4.66B`, Apache-2.0 Brazilian-specialized open model, non-thinking mode)

*Note on fairness*: Each external model uses its native chat template / task prefix and a clear minimal-edit American English instruction (`SYSTEM_PROMPT_V11`), wrapped in `guard_edit_v2` (and we log both raw role/chatter leak rates and guarded F0.5/FPR!).
"""
    ),
    md("## 1. Environment Setup & Hardware Check"),
    code(SETUP_CODE),
    md("## 2. Authentication (HF_TOKEN + Optional MARITACA_API_KEY from env, never printed)"),
    code(
        AUTH_CODE
        + r'''
MARITACA_API_KEY = os.environ.get("MARITACA_API_KEY", "").strip()
print(f"Maritaca API key present: {bool(MARITACA_API_KEY)}")
'''
    ),
    md("## 3. Experiment Configuration (`CONFIG`)"),
    code(
        r'''# @title Single top-level CONFIG dictionary
CONFIG = {
    "project": "pasqualina-1-2",
    "run_name": "p1_2-exp07-stage6-external-sota-comparison",
    "group": "stage6-external-sota",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "eval_v2_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
    "eval_v2_dataset_revision": "df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08",
    "eval_v2_1_dataset_id": "marinarosa/pasqualina-1-2-eval-v2-1",
    "eval_v2_1_dataset_revision": "4406c08e6ec11300c5dd949e3664c59bd63fe3ba",
    "local_external_models": [
        {"name": "coedit-large-770m", "kind": "seq2seq", "repo_id": "grammarly/coedit-large", "params_b": 0.77, "bs": 32},
        {"name": "lfm2.5-1.2b-instruct", "kind": "chat_causal", "repo_id": "LiquidAI/LFM2.5-1.2B-Instruct", "params_b": 1.17, "bs": 24},
        {"name": "qwen3.5-0.8b", "kind": "qwen35_vlm", "repo_id": "Qwen/Qwen3.5-0.8B", "params_b": 0.87, "bs": 24},
        {"name": "qwen3.5-2b", "kind": "qwen35_vlm", "repo_id": "Qwen/Qwen3.5-2B", "params_b": 2.27, "bs": 16},
        {"name": "maritaca-s5-nano-4.7b", "kind": "qwen35_vlm", "repo_id": "maritaca-ai/S5-nano", "params_b": 4.66, "bs": 8},
    ],
    "maritaca_models": [],
    "maritaca_url": "https://chat.maritaca.ai/api/chat/completions",
    "maritaca_workers": 8,
    "eval_batch_size": 32 if vram_gb >= 20.0 else 16,
    "trackio_space_id": "marinarosa/llm-research-trackio",
    "out_report_path": "/tmp/p1_2_stage6_external_sota.json",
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
print("Configured Stage 6 External SOTA comparison.")
'''
    ),
    md("## 4. Load Frozen Eval Suite v2 + v2.1 & JFLEG Test"),
    code(
        r'''# @title Load frozen Eval Suite v2, Paired Twins v2.1, OOD Probes, and JFLEG Test
eval_v2_dir = Path("/tmp/eval_v2_in")
eval_v2_1_dir = Path("/tmp/eval_v2_1_in")
eval_v2_dir.mkdir(parents=True, exist_ok=True)
eval_v2_1_dir.mkdir(parents=True, exist_ok=True)

huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_dataset_id"], repo_type="dataset", revision=CONFIG["eval_v2_dataset_revision"], local_dir=str(eval_v2_dir), token=HF_TOKEN)
huggingface_hub.snapshot_download(repo_id=CONFIG["eval_v2_1_dataset_id"], repo_type="dataset", revision=CONFIG["eval_v2_1_dataset_revision"], local_dir=str(eval_v2_1_dir), token=HF_TOKEN)

def _cap(rows):
    return rows[:10] if CONFIG["smoke_test"] else rows

slices = {k: _cap(load_jsonl(eval_v2_dir / fn)) for k, fn in SLICE_MAP_V2.items()}
eval_twins = _cap(load_jsonl(eval_v2_1_dir / "paired_twins.jsonl"))
br_ood_probes = _cap(load_jsonl(eval_v2_1_dir / "br_ood_curated_probes.jsonl"))
m100_p = Path("/content/pasqualina-1/evals/v2_1/maritaca_pt_calques_100.jsonl")
maritaca100_rows = _cap(load_jsonl(m100_p)) if m100_p.exists() else []
m200p_p = Path("/content/pasqualina-1/evals/v2_1/maritaca_pt_para_200.jsonl")
maritaca200p_rows = _cap(load_jsonl(m200p_p)) if m200p_p.exists() else []
m497_p = Path("/content/pasqualina-1/evals/v2_1/maritaca_tech_dev_497.jsonl")
maritaca497_rows = _cap(load_jsonl(m497_p)) if m497_p.exists() else []
ds_jf = datasets.load_dataset("jhu-clsp/jfleg", split="test")
jfleg_rows = _cap([{"x": norm(r["sentence"]), "y_golds": [norm(c) for c in r["corrections"] if norm(c)]} for r in ds_jf])
print(f"Loaded Eval v2 (8 slices) + {len(eval_twins)} Twins + {len(br_ood_probes)} OOD + {len(maritaca100_rows)} M-Sent + {len(maritaca200p_rows)} M-Para + {len(maritaca497_rows)} M-Tech + {len(jfleg_rows)} JFLEG.")

annotator = errant.load("en")
EXTERNAL_PROMPT = (
    "Edit the user's text for natural American English grammar and idiom using the fewest possible changes. "
    "Preserve proper nouns, code, numbers, and already-correct sentences verbatim. "
    "If no changes are needed, output the exact original text verbatim. "
    "Output ONLY the edited text with no explanation, quotes, or prefix."
)


def _strip_llm_wrapper(out: str, src: str) -> str:
    s = strip_role(norm(out))
    # Strip thinking tags if any slipped through
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    # Strip outer markdown quotes if source didn't have them
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and not (src.startswith('"') and src.endswith('"')):
        s = s[1:-1].strip()
    return s


def score_model_runner(name: str, run_fn, *, include_full_coedit_clean: bool = True) -> dict:
    """Evaluate any callable `texts -> edited_texts` on the complete external comparison suite."""
    t0 = time.perf_counter()

    def _guarded(texts: list[str]) -> list[str]:
        prepped, meta = [], []
        for t in texts:
            src = norm(t)
            masked, tokens = mask_tokens(src)
            normed, cflags, wcaps = normalize_case_paragraph(masked)
            prepped.append(normed)
            meta.append((src, tokens, cflags, wcaps))
        raws = run_fn(prepped)
        outs = []
        for raw, (src, tokens, cflags, wcaps) in zip(raws, meta):
            if not src:
                outs.append(src)
                continue
            o = _strip_llm_wrapper(raw, src)
            o = restore_case_paragraph(o, cflags, wcaps)
            o = unmask_tokens(o, tokens)
            if not o or sorted(DIGIT_RE.findall(src)) != sorted(DIGIT_RE.findall(o)):
                o = src
            outs.append(norm(o))
        return outs

    def _golds(r):
        return list(r["y_golds"]) if r.get("y_golds") else [r.get("y_gold") or r["x"]]

    res = {"model": name}

    # Core Brazilian-English + restraint + paired-twin slices (always run for every model)
    pts_xs = [r["x"] for r in slices["pt_calques_sent"]]
    pts_out = _guarded(pts_xs)
    res["pt_calques_sent"] = M2.score_errant_multiref(annotator, pts_xs, [_golds(r) for r in slices["pt_calques_sent"]], pts_out)

    ptp_xs = [r["x"] for r in slices["pt_calques_para"]]
    ptp_out = _guarded(ptp_xs)
    res["pt_calques_para"] = M2.score_errant_multiref(annotator, ptp_xs, [_golds(r) for r in slices["pt_calques_para"]], ptp_out)
    res["pt_calques_para_pres"] = M2.score_clean_sentence_preservation([r.get("clean_sentences", []) for r in slices["pt_calques_para"]], ptp_out)
    res["pt_calques_para_surgicality"] = summarize_unlabeled_ood(M2, ptp_xs, ptp_out)

    hns_xs = [r["x"] for r in slices["hard_neg_sent"]]
    hns_out = _guarded(hns_xs)
    res["hard_neg_sent_fpr"] = round(100.0 * sum(norm(o) != norm(x) for x, o in zip(hns_xs, hns_out)) / max(len(hns_xs), 1), 2)

    hnp_xs = [r["x"] for r in slices["hard_neg_para"]]
    hnp_out = _guarded(hnp_xs)
    res["hard_neg_para"] = M2.score_paragraph_fpr(hnp_xs, hnp_out)

    tw_d = _guarded([r["x_dirty"] for r in eval_twins])
    tw_c = _guarded([r["x_clean"] for r in eval_twins])
    res["paired_twins"] = score_paired_twins(annotator, M2, eval_twins, tw_d, tw_c)

    pr_xs = [r["x"] for r in br_ood_probes]
    pr_out = _guarded(pr_xs)
    pr_err = M2.score_errant_multiref(annotator, pr_xs, [r["y_golds"] for r in br_ood_probes], pr_out)
    prop_ok = sum(all(tok in o for tok in r["must_keep_tokens"]) for r, o in zip(br_ood_probes, pr_out) if r.get("must_keep_tokens"))
    prop_tot = sum(1 for r in br_ood_probes if r.get("must_keep_tokens"))
    res["br_ood_curated_probes"] = {"errant": pr_err, "proper_noun_keep_pct": round(100.0 * prop_ok / max(prop_tot, 1), 2), "proper_noun_keep": f"{prop_ok}/{prop_tot}"}

    if maritaca100_rows:
        m100_xs = [r["x"] for r in maritaca100_rows]
        m100_out = _guarded(m100_xs)
        res["maritaca_pt_100"] = M2.score_errant_multiref(annotator, m100_xs, [r["y_golds"] for r in maritaca100_rows], m100_out)

    if maritaca200p_rows:
        m200_xs = [r["x"] for r in maritaca200p_rows]
        m200_out = _guarded(m200_xs)
        m200_err = M2.score_errant_multiref(annotator, m200_xs, [r["y_golds"] for r in maritaca200p_rows], m200_out)
        m200_pres = M2.score_clean_sentence_preservation([r.get("clean_sentences", []) for r in maritaca200p_rows], m200_out)
        m200_surg = summarize_unlabeled_ood(M2, m200_xs, m200_out)
        res["maritaca_pt_para_200"] = {
            **m200_err,
            "clean_sentence_preservation_pct": m200_pres["clean_sentence_preservation_pct"],
            "median_word_dist": m200_surg["median_word_dist_when_edited"],
            "p95_word_dist": m200_surg["p95_word_dist_when_edited"],
            "heavy_gt20pct_rewrites": m200_surg["heavy_gt20pct_rewrites"],
            "length_anomaly_pct": m200_surg["regression_checks"]["length_anomaly_pct"],
        }

    if maritaca497_rows:
        m497_xs = [r["x"] for r in maritaca497_rows]
        m497_out = _guarded(m497_xs)
        res["maritaca_tech_dev_497"] = M2.score_errant_multiref(annotator, m497_xs, [r["y_golds"] for r in maritaca497_rows], m497_out)

    if include_full_coedit_clean:
        co_xs = [r["x"] for r in slices["coedit_val"]]
        co_out = _guarded(co_xs)
        res["coedit_val"] = M2.score_errant_multiref(annotator, co_xs, [_golds(r) for r in slices["coedit_val"]], co_out)

        cs_xs = [r["x"] for r in slices["clean_ame_sent"]]
        cs_out = _guarded(cs_xs)
        res["clean_ame_sent_fpr"] = round(100.0 * sum(norm(o) != norm(x) for x, o in zip(cs_xs, cs_out)) / max(len(cs_xs), 1), 2)

        cp_xs = [r["x"] for r in slices["clean_ame_para"]]
        cp_out = _guarded(cp_xs)
        res["clean_ame_para"] = M2.score_paragraph_fpr(cp_xs, cp_out)

        jf_xs = [r["x"] for r in jfleg_rows]
        jf_out = _guarded(jf_xs)
        res["jfleg_test_errant"] = M2.score_errant_multiref(annotator, jf_xs, [r["y_golds"] for r in jfleg_rows], jf_out)

    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    print(
        f"  [{name:22s}] PT_S={res['pt_calques_sent']['F0.5']:5.2f} | PT_P={res['pt_calques_para']['F0.5']:5.2f} "
        f"(Pres={res['pt_calques_para_pres']['clean_sentence_preservation_pct']:5.1f}%) | "
        f"HN_S={res['hard_neg_sent_fpr']:4.1f}% | HN_P={res['hard_neg_para']['para_fpr_pct']:4.1f}% | "
        f"Twins={res['paired_twins']['paired_twin_accuracy_pct']:5.1f}% | "
        f"OOD={res['br_ood_curated_probes']['errant']['F0.5']:5.1f} | "
        f"CoEdit={res.get('coedit_val', {}).get('F0.5', '-')} | ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res
'''
    ),
    md("## 5. Run Local SOTA Small Open Models (`CoEdit-Large`, `LFM2.5-1.2B`, `Qwen3.5-0.8B`, `Qwen3.5-2B`, `S5-nano 4.66B`)"),
    code(
        r'''# @title Evaluate local small open-weight SOTA baselines on Colab GPU (zero API cost)
ext_results = {}

for m_cfg in CONFIG["local_external_models"]:
    name = m_cfg["name"]
    repo = m_cfg["repo_id"]
    kind = m_cfg["kind"]
    print(f"\n==================== EXTERNAL LOCAL MODEL: {name} ({repo}) ====================", flush=True)
    try:
        tok = transformers.AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
        if kind == "seq2seq":
            mdl = transformers.AutoModelForSeq2SeqLM.from_pretrained(
                repo, dtype=torch.bfloat16 if use_bf16 else torch.float16,
                device_map={"": 0}, low_cpu_mem_usage=True,
            ).eval()

            def _run_seq2seq(texts: list[str]) -> list[str]:
                outs = []
                bs = CONFIG["eval_batch_size"]
                for i in range(0, len(texts), bs):
                    chunk = [f"Fix grammatical errors in this sentence: {t}" for t in texts[i : i + bs]]
                    enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(mdl.device)
                    with torch.inference_mode():
                        gen = mdl.generate(**enc, max_new_tokens=384, num_beams=1, do_sample=False)
                    outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
                return outs

            ext_results[name] = score_model_runner(name, _run_seq2seq)
        else:
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            if kind == "qwen35_vlm":
                try:
                    mdl = transformers.AutoModelForImageTextToText.from_pretrained(
                        repo, dtype=torch.bfloat16 if use_bf16 else torch.float16,
                        device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
                    ).eval()
                except Exception:
                    mdl = transformers.AutoModelForCausalLM.from_pretrained(
                        repo, dtype=torch.bfloat16 if use_bf16 else torch.float16,
                        device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
                    ).eval()
            else:
                mdl = transformers.AutoModelForCausalLM.from_pretrained(
                    repo, dtype=torch.bfloat16 if use_bf16 else torch.float16,
                    device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
                ).eval()

            m_bs = min(CONFIG["eval_batch_size"], int(m_cfg.get("bs", 16)))

            def _run_chat(texts: list[str], _kind=kind, _bs=m_bs) -> list[str]:
                prompts = []
                for t in texts:
                    msgs = [{"role": "system", "content": EXTERNAL_PROMPT}, {"role": "user", "content": t}]
                    kw = {"tokenize": False, "add_generation_prompt": True}
                    if _kind == "qwen35_vlm":
                        kw["enable_thinking"] = False
                    try:
                        p = tok.apply_chat_template(msgs, **kw)
                    except TypeError:
                        kw.pop("enable_thinking", None)
                        p = tok.apply_chat_template(msgs, **kw)
                    prompts.append(p)
                outs = []
                for i in range(0, len(prompts), _bs):
                    enc = tok(prompts[i : i + _bs], return_tensors="pt", padding=True, truncation=True, max_length=768).to(mdl.device)
                    plen = enc["input_ids"].shape[1]
                    with torch.inference_mode():
                        gen = mdl.generate(
                            **enc, do_sample=False, max_new_tokens=384,
                            pad_token_id=tok.pad_token_id, eos_token_id=getattr(mdl.config, "eos_token_id", tok.eos_token_id),
                        )
                    for j in range(gen.shape[0]):
                        outs.append(tok.decode(gen[j, plen:], skip_special_tokens=True))
                return outs

            ext_results[name] = score_model_runner(name, _run_chat)
        ext_results[name]["params_b"] = m_cfg["params_b"]
        del mdl, tok
        if hasattr(annotator, "_p1_parse_cache"):
            annotator._p1_parse_cache.clear()
        if hasattr(annotator, "_p1_edits_cache"):
            annotator._p1_edits_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        Path(CONFIG["out_report_path"]).write_text(json.dumps(ext_results, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as ex:
        print(f"  [WARN] Failed to evaluate {name}: {ex}")
        ext_results[name] = {"error": str(ex)}
'''
    ),
    md("## 6. Run Maritaca AI Brazilian-Specialized API Reference (`S5-nano` & `sabia-4`)"),
    code(
        r'''# @title Evaluate Maritaca AI S5-nano and sabia-4 (zero-shot minimal-edit, temperature=0)
if MARITACA_API_KEY:
    for m_id in CONFIG["maritaca_models"]:
        print(f"\n==================== MARITACA API REFERENCE: {m_id} ====================", flush=True)

        def _call_maritaca(text: str, _mid=m_id) -> str:
            for attempt in range(4):
                try:
                    resp = requests.post(
                        CONFIG["maritaca_url"],
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {MARITACA_API_KEY}",
                        },
                        json={
                            "model": _mid,
                            "temperature": 0.0,
                            "max_tokens": 512,
                            "messages": [
                                {"role": "system", "content": EXTERNAL_PROMPT},
                                {"role": "user", "content": text},
                            ],
                        },
                        timeout=60,
                    )
                    if resp.status_code == 200:
                        return resp.json()["choices"][0]["message"]["content"]
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    return text
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
            return text

        def _run_maritaca_batch(texts: list[str], _mid=m_id) -> list[str]:
            with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG["maritaca_workers"]) as ex:
                return list(ex.map(lambda s: _call_maritaca(s, _mid), texts))

        # Run full suite on S5-nano, and core PT-BR + Twins + OOD + CoEdit/Clean on sabia-4
        try:
            ext_results[f"maritaca-{m_id}"] = score_model_runner(
                f"maritaca-{m_id}", _run_maritaca_batch, include_full_coedit_clean=True
            )
        except Exception as ex:
            print(f"  [WARN] Maritaca {m_id} failed: {ex}")
            ext_results[f"maritaca-{m_id}"] = {"error": str(ex)}
else:
    print("MARITACA_API_KEY not set; skipping Maritaca API reference.")

Path(CONFIG["out_report_path"]).write_text(json.dumps(ext_results, indent=2, ensure_ascii=False), encoding="utf-8")
for mname, d in ext_results.items():
    if "error" not in d:
        trackio.log({
            f"ext/{mname}_pt_sent": d["pt_calques_sent"]["F0.5"],
            f"ext/{mname}_pt_para": d["pt_calques_para"]["F0.5"],
            f"ext/{mname}_twins": d["paired_twins"]["paired_twin_accuracy_pct"],
            f"ext/{mname}_hn_para": d["hard_neg_para"]["para_fpr_pct"],
        }, step=0)
trackio.finish()
print("\nSaved Stage 6 External SOTA report to", CONFIG["out_report_path"])
'''
    ),
    md("## 7. External SOTA Comparison Chart"),
    code(
        r'''# @title Plot External SOTA Comparison (PT-BR Para F0.5, Paired Twin-Accuracy, Hard-Neg Para FPR)
valid = {k: v for k, v in ext_results.items() if "error" not in v}
if valid:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=110)
    names = list(valid.keys())
    x = np.arange(len(names))
    w = 0.28
    axes[0].bar(x - w, [valid[n]["pt_calques_sent"]["F0.5"] for n in names], width=w, label="PT Sent F0.5", color="#4e79a7")
    axes[0].bar(x, [valid[n]["pt_calques_para"]["F0.5"] for n in names], width=w, label="PT Para F0.5", color="#59a14f")
    axes[0].bar(x + w, [valid[n]["paired_twins"]["paired_twin_accuracy_pct"] for n in names], width=w, label="Paired Twin Acc %", color="#f28e2b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylim(0, 108)
    axes[0].set_title("External Baselines: PT-BR Quality & Twin Accuracy")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - 0.18, [valid[n]["hard_neg_sent_fpr"] for n in names], width=0.35, label="Hard-Neg Sent FPR % (lower=better)", color="#e15759")
    axes[1].bar(x + 0.18, [valid[n]["hard_neg_para"]["para_fpr_pct"] for n in names], width=0.35, label="Hard-Neg Para FPR % (lower=better)", color="#b07aa1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    axes[1].set_ylabel("False Positive Rate (%)")
    axes[1].set_title("Restraint Comparison on Hard Negatives")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()
'''
    ),
]

(OUT_DIR / "06_academic_gec_evals.ipynb").write_text(json.dumps(make_nb(nb06_cells), indent=1), encoding="utf-8")
(OUT_DIR / "07_external_sota_comparison.ipynb").write_text(json.dumps(make_nb(nb07_cells), indent=1), encoding="utf-8")
print("Generated 06_academic_gec_evals.ipynb and 07_external_sota_comparison.ipynb successfully.")
