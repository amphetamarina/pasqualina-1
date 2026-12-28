"""Generate Colab-compatible notebooks 00 (Eval Suite v2.1 + v1.1 Baseline) and 01 (Stage 0 Hard Frontier Mining)."""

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
%pip install -q "huggingface-hub>=2.8.0" "trackio==0.47.1" "datasets>=3.0.0" "transformers>=5.6.0" "accelerate>=1.2.0" "peft>=0.14.0" "trl>=0.15.0" "errant>=3.0.0" "spacy>=3.7.0" "rapidfuzz>=3.9.0" "matplotlib>=3.9.0" "pyarrow>=16.0.0"

import collections
import gc
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import errant
import huggingface_hub
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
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
import paired_twins_v2_1 as PT
from pasqualina.p1_2_eval import (
    CHAT_TEMPLATE_V11,
    SYSTEM_PROMPT_V11,
    evaluate_full_suite_v2_1,
    extract_conversations_ood_samples,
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
# Notebook 00: Freeze Eval Suite v2.1 & Establish Pasqualina 1.1 Baseline
# ---------------------------------------------------------------------------
nb00_cells = [
    md(
        """# Pasqualina 1.2 — Pre-Stage: Freeze Eval Suite v2.1 & Baseline `pasqualina-1.1`

- **Experiment ID**: `p1_2-exp00-baseline-v11-eval-v2-1`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **Baseline Model**: [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1) (`@63384fe50f215f954c53a64f63620bba20cf4529`)
- **Pinned Datasets**:
  - Frozen Eval Suite v2: `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08` (`1,805` rows)
  - Real Pre-2022 Brazilian English: `marinarosa/brazilian-english-pre2022@6236ce370aa52b43c3ecea7090a15538e30aa971` (`commercial_clean`)

## Why this step matters

Before changing weights or running Pedagogical RL (PRL), we freeze the exact **Pasqualina 1.2 Promotion Gate** benchmark (`Eval Suite v2.1`) and measure the unmodified `pasqualina-1.1` checkpoint on every slice under identical deterministic greedy decoding (`temperature=0.0`, `repeat_penalty=1.0`, wrapped in `guard_edit_v2`):

1. **Frozen Eval Suite v2 (`1,805` rows)** — unchanged from v1.1 for strict continuity (`CoEdit`, `PT Sent/Para`, `Clean-Sent Preservation`, `Hard-Neg Para FPR == 0.00%`).
2. **Paired Minimal-Pair Twins (`100` pairs = `200` rows)** — tests whether the model fixes a real PT-BR calque on the dirty twin **and** leaves the legitimate American English twin 100% untouched (including 20 multi-sentence paragraph twins and 15 Brazilian proper-noun / code-switching twins).
3. **Held-Out Real Pre-2022 Brazilian English OOD (`300` sent + `120` para + `15` curated real-world probes)** — strictly excluded from any 1.2 training data.
4. **Marina's 12 Real Session Prompts + Ephemeral Aggregate-Only `conversations.json`** (zero raw personal chat text is ever printed, saved, or logged; `/tmp/conversations.json` is wiped immediately after scoring).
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
    "run_name": "p1_2-exp00-baseline-v11-eval-v2-1",
    "group": "baseline",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    # Pinned models & datasets
    "baseline_model_id": "marinarosa/pasqualina-1.1",
    "baseline_model_revision": "63384fe50f215f954c53a64f63620bba20cf4529",
    "eval_v2_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
    "eval_v2_dataset_revision": "df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08",
    "corpus_v2_dataset_id": "marinarosa/pasqualina-1-1-corpus-v2",
    "corpus_v2_dataset_revision": "c47543d728c7ae1cedb049c246334c2d9a9635ef",
    "br_pre2022_dataset_id": "marinarosa/brazilian-english-pre2022",
    "br_pre2022_dataset_revision": "6236ce370aa52b43c3ecea7090a15538e30aa971",
    # Output HF repos & bucket (all strictly private)
    "eval_v2_1_repo_id": "marinarosa/pasqualina-1-2-eval-v2-1",
    "checkpoint_bucket_id": "marinarosa/pasqualina-1-2-checkpoints",
    "trackio_space_id": "marinarosa/llm-research-trackio",
    # OOD sample sizes
    "br_ood_n_sent": 300,
    "br_ood_n_para": 120,
    "conv_json_path": "/tmp/conversations.json",
    "eval_batch_size": 64 if vram_gb >= 35.0 else 32,
    "eval_max_input_length": 768,
    "eval_max_new_tokens": 384,
    "out_json_path": "/tmp/p1_2_baseline_v11_eval_v2_1.json",
}

seed_everything(CONFIG["seed"])
huggingface_hub.create_bucket(
    CONFIG["checkpoint_bucket_id"], private=True, exist_ok=True, token=HF_TOKEN
)
trackio.init(
    project=CONFIG["project"],
    name=CONFIG["run_name"] + ("-smoke" if CONFIG["smoke_test"] else ""),
    group=CONFIG["group"],
    space_id=CONFIG["trackio_space_id"],
    resume="allow",
    config=CONFIG,
)
print("Initialized Trackio & verified private checkpoint bucket:", CONFIG["checkpoint_bucket_id"])
'''
    ),
    md(
        """## 4. Build & Freeze Eval Suite v2.1 (Leak-Checked)

We extract a deterministic stratified held-out OOD split (`300` sentences + `120` 2–4 sentence paragraphs) from `marinarosa/brazilian-english-pre2022` (`commercial_clean`), pair it with our 100 frozen `Paired Minimal-Pair Twins` (`evals/v2_1/paired_twins.jsonl`) and 15 curated real-world pre-2022 OOD probes (capturing exact `T08` failure modes like `discuss about`, `interested on`, `help improving`, `Martins`, `"Suas Emoções"`, and `leiaute`), verify **0 exact / near-duplicate leaks** against `Corpus v2.1`, and publish the frozen private dataset `marinarosa/pasqualina-1-2-eval-v2-1`.
"""
    ),
    code(
        r'''# @title Build frozen Eval Suite v2.1 slices and run leakage checks
eval_v2_dir = Path("/tmp/eval_v2_in")
corpus_v2_dir = Path("/tmp/corpus_v2_in")
br_dir = Path("/tmp/br_pre2022_in")
eval_v2_1_out = Path("/tmp/eval_v2_1_out")
for d in (eval_v2_dir, corpus_v2_dir, br_dir, eval_v2_1_out):
    d.mkdir(parents=True, exist_ok=True)

huggingface_hub.snapshot_download(
    repo_id=CONFIG["eval_v2_dataset_id"], repo_type="dataset",
    revision=CONFIG["eval_v2_dataset_revision"], local_dir=str(eval_v2_dir), token=HF_TOKEN,
)
huggingface_hub.snapshot_download(
    repo_id=CONFIG["corpus_v2_dataset_id"], repo_type="dataset",
    revision=CONFIG["corpus_v2_dataset_revision"],
    allow_patterns=["train_corpus_v2.jsonl"], local_dir=str(corpus_v2_dir), token=HF_TOKEN,
)
huggingface_hub.hf_hub_download(
    repo_id=CONFIG["br_pre2022_dataset_id"], repo_type="dataset",
    revision=CONFIG["br_pre2022_dataset_revision"],
    filename="data/commercial_clean/train-00000-of-00001.parquet",
    local_dir=str(br_dir), token=HF_TOKEN,
)

# 1. Leakage check: EVAL_PAIRED_TWINS vs Corpus v2.1 (all 120,885 rows)
corpus_rows = load_jsonl(corpus_v2_dir / "train_corpus_v2.jsonl")
corpus_texts = [r["x"] for r in corpus_rows] + [r["y_chosen"] for r in corpus_rows]
twin_texts = [
    t for r in PT.EVAL_PAIRED_TWINS for t in ([r["x_dirty"], r["x_clean"]] + r["y_dirty_golds"])
]
leak_twins = M2.find_train_eval_leaks(corpus_texts, twin_texts, jaccard_threshold=0.80)
print(f"[Leak Check] Paired Twins vs Corpus v2.1: exact={leak_twins['exact_overlap_count']} near={leak_twins['near_dup_count']}")
assert leak_twins["exact_overlap_count"] == 0 and leak_twins["near_dup_count"] == 0, f"Leak detected: {leak_twins}"
del corpus_rows, corpus_texts
gc.collect()

# 2. Extract deterministic held-out OOD split from brazilian-english-pre2022 (commercial_clean)
tbl = pq.read_table(br_dir / "data/commercial_clean/train-00000-of-00001.parquet")
br_records = tbl.to_pylist()
print(f"Loaded brazilian-english-pre2022 commercial_clean: {len(br_records)} documents")

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _clean_doc_units(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    sent_by_reg: dict[str, list[dict]] = collections.defaultdict(list)
    para_by_reg: dict[str, list[dict]] = collections.defaultdict(list)
    seen_s: set[str] = set()
    seen_p: set[str] = set()
    for rec in recs:
        txt = norm(rec.get("text", ""))
        reg = rec.get("register", "unknown")
        doc_id = str(rec.get("id", ""))
        lic = str(rec.get("license", ""))
        yr = int(rec.get("year") or 0)
        if not txt or len(txt) < 40:
            continue
        raw_paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n{2,}", txt) if p.strip()]
        for pi, p in enumerate(raw_paras):
            sents = [s.strip() for s in SENT_SPLIT.split(p) if s.strip()]
            # Candidate 2-4 sentence paragraph (35..140 words)
            if 2 <= len(sents) <= 4:
                pw = len(p.split())
                if 35 <= pw <= 140 and p not in seen_p and sum(c.isalpha() for c in p) / max(len(p), 1) >= 0.72:
                    seen_p.add(p)
                    para_by_reg[reg].append({
                        "id": f"{doc_id}::p{pi}", "doc_id": doc_id, "register": reg,
                        "license": lic, "year": yr, "text": p,
                    })
            for si, s in enumerate(sents):
                sw = len(s.split())
                if 10 <= sw <= 40 and s not in seen_s and sum(c.isalpha() for c in s) / max(len(s), 1) >= 0.75:
                    if s[0].isupper() and s[-1] in ".!?":
                        seen_s.add(s)
                        sent_by_reg[reg].append({
                            "id": f"{doc_id}::s{pi}_{si}", "doc_id": doc_id, "register": reg,
                            "license": lic, "year": yr, "text": s,
                        })
    # Stratified deterministic sample matching T08
    rng = random.Random(CONFIG["seed"])

    def _stratified(by_reg: dict[str, list[dict]], total: int) -> list[dict]:
        regs = sorted(by_reg.keys())
        for r in regs:
            rng.shuffle(by_reg[r])
        picked: list[dict] = []
        idxs = {r: 0 for r in regs}
        while len(picked) < total:
            progressed = False
            for r in regs:
                if idxs[r] < len(by_reg[r]) and len(picked) < total:
                    picked.append(by_reg[r][idxs[r]])
                    idxs[r] += 1
                    progressed = True
            if not progressed:
                break
        return picked

    return _stratified(sent_by_reg, CONFIG["br_ood_n_sent"]), _stratified(para_by_reg, CONFIG["br_ood_n_para"])


br_ood_sent, br_ood_para = _clean_doc_units(br_records)
print(
    f"Sampled held-out BR pre-2022 OOD: sent={len(br_ood_sent)} "
    f"({dict(collections.Counter(r['register'] for r in br_ood_sent))}) | "
    f"para={len(br_ood_para)} ({dict(collections.Counter(r['register'] for r in br_ood_para))})"
)
ood_doc_ids = sorted({r["doc_id"] for r in br_ood_sent + br_ood_para})

# 3. Curated real-world pre-2022 OOD probes (exact real failure modes from T08)
BR_OOD_CURATED_PROBES = [
    {
        "id": "ood_probe_01",
        "kind": "proper_noun_keep",
        "must_keep_tokens": ["Martins", "rafael@rafaelmartins.eng.br"],
        "x": "Martins <rafael@rafaelmartins.eng.br> This program can be distributed under the terms of the BSD License.",
        "y_golds": ["Martins <rafael@rafaelmartins.eng.br> This program can be distributed under the terms of the BSD License."],
    },
    {
        "id": "ood_probe_02",
        "kind": "proper_noun_keep",
        "must_keep_tokens": ["Suas Emoções", "Brasil Game Show"],
        "x": "Repository created for the Brasil Game Show Game Jam, that occurred from October 9th to 11th. There was no theme for the Jam, but all the team had to create a Seek 'n Find game. Our game, \"Suas Emoções\", was created in 48 hours.",
        "y_golds": [
            "Repository created for the Brasil Game Show Game Jam, which occurred from October 9th to 11th. There was no theme for the Jam, but all the team had to create a Seek 'n Find game. Our game, \"Suas Emoções\", was created in 48 hours.",
            "Repository created for the Brasil Game Show Game Jam, that occurred from October 9th to 11th. There was no theme for the Jam, but all the team had to create a Seek 'n Find game. Our game, \"Suas Emoções\", was created in 48 hours.",
        ],
    },
    {
        "id": "ood_probe_03",
        "kind": "proper_noun_keep",
        "must_keep_tokens": ["leiaute", "python-sped"],
        "x": "Catch registers defined from 2017 python-sped leiaute (only available for ECD and ECF modules).",
        "y_golds": ["Catch registers defined from 2017 python-sped leiaute (only available for ECD and ECF modules)."],
    },
    {
        "id": "ood_probe_04",
        "kind": "real_br_calque_para",
        "must_keep_tokens": [],
        "x": "Thanks for being interested on making this package better. We encourage everyone to help improving this project with some new features, bug fixes and performance issues. Please take a little bit of your time to read our guides, so this process can be faster and easier.",
        "y_golds": [
            "Thanks for being interested in making this package better. We encourage everyone to help improve this project with some new features, bug fixes and performance issues. Please take a little bit of your time to read our guides, so this process can be faster and easier.",
            "Thanks for being interested in making this package better. We encourage everyone to help improve this project with some new features, bug fixes, and performance issues. Please take a little bit of your time to read our guides, so this process can be faster and easier.",
        ],
    },
    {
        "id": "ood_probe_05",
        "kind": "real_br_calque_para",
        "must_keep_tokens": ["Langmuir-Blodgett", "1980s"],
        "x": "In this review we discuss about the immobilization of enzymes in Langmuir-Blodgett films. Usually, the conformation of enzymes depends on the environmental conditions imposed to them. We show an outline of manuscripts that report the immobilization of enzymes as LB films since the 1980's.",
        "y_golds": [
            "In this review we discuss the immobilization of enzymes in Langmuir-Blodgett films. Usually, the conformation of enzymes depends on the environmental conditions imposed on them. We show an outline of manuscripts that report the immobilization of enzymes as LB films since the 1980s.",
            "In this review, we discuss the immobilization of enzymes in Langmuir-Blodgett films. Usually, the conformation of enzymes depends on the environmental conditions imposed on them. We show an outline of manuscripts that report the immobilization of enzymes as LB films since the 1980s.",
        ],
    },
    {
        "id": "ood_probe_06",
        "kind": "real_br_code_comment",
        "must_keep_tokens": ["cp_process", "cp_exit"],
        "x": "Its either cp_process, to process the trades, or cp_exit, exit the consume-and-process flow.",
        "y_golds": [
            "It's either cp_process, to process the trades, or cp_exit, to exit the consume-and-process flow.",
            "It's either cp_process, to process the trades, or cp_exit, exit the consume-and-process flow.",
        ],
    },
    {
        "id": "ood_probe_07",
        "kind": "clean_br_keep",
        "must_keep_tokens": ["with regard to"],
        "x": "This was also seen with regard to the length of time since graduation: the majority also told the family first and then the patient.",
        "y_golds": ["This was also seen with regard to the length of time since graduation: the majority also told the family first and then the patient."],
    },
    {
        "id": "ood_probe_08",
        "kind": "clean_br_keep",
        "must_keep_tokens": ["types, sources and targets"],
        "x": "Edges refer to their types, sources and targets by name.",
        "y_golds": ["Edges refer to their types, sources and targets by name."],
    },
    {
        "id": "ood_probe_09",
        "kind": "real_br_session_calque",
        "must_keep_tokens": [],
        "x": "Where are the places we can get reliable english written from brazilians (pre-2022 due to AI)?",
        "y_golds": [
            "Where are the places we can get reliable English written by Brazilians (pre-2022 due to AI)?",
        ],
    },
    {
        "id": "ood_probe_10",
        "kind": "real_br_session_calque",
        "must_keep_tokens": [],
        "x": "can we test right now by calling directly the api before commiting",
        "y_golds": [
            "can we test right now by calling the API directly before committing",
            "Can we test right now by calling the API directly before committing?",
        ],
    },
    {
        "id": "ood_probe_11",
        "kind": "real_br_session_calque",
        "must_keep_tokens": ["eval"],
        "x": "wouldnt this eval loss curve be a sign of overfitting?? should we be worried about it?",
        "y_golds": [
            "wouldn't this eval loss curve be a sign of overfitting?? should we be worried about it?",
            "Wouldn't this eval loss curve be a sign of overfitting? Should we be worried about it?",
        ],
    },
    {
        "id": "ood_probe_12",
        "kind": "real_br_session_calque",
        "must_keep_tokens": ["powershell v5"],
        "x": "ok while he is doing its thing, two things I wanted to fix in our enviroment: one, why are stuck in powershell v5? lots of warnings",
        "y_golds": [
            "ok while he is doing his thing, two things I wanted to fix in our environment: one, why are we stuck in powershell v5? lots of warnings",
            "OK, while he is doing his thing, two things I wanted to fix in our environment: one, why are we stuck in powershell v5? lots of warnings",
        ],
    },
    {
        "id": "ood_probe_13",
        "kind": "proper_noun_keep",
        "must_keep_tokens": ["Forcepsioneura"],
        "x": "This study shows that further research is required in order to fully understand the diversity of Forcepsioneura.",
        "y_golds": ["This study shows that further research is required in order to fully understand the diversity of Forcepsioneura."],
    },
    {
        "id": "ood_probe_14",
        "kind": "clean_br_keep",
        "must_keep_tokens": ["radon mi", "pydocstyle"],
        "x": "Besides \"radon mi\", it's possible to define cli options for \"isort\", \"pycodestyle\", \"pydocstyle\", \"pyflakes\", \"pylint\" and \"radon cc\" (the names are exactly as they are called in command line).",
        "y_golds": ["Besides \"radon mi\", it's possible to define cli options for \"isort\", \"pycodestyle\", \"pydocstyle\", \"pyflakes\", \"pylint\" and \"radon cc\" (the names are exactly as they are called in command line)."],
    },
    {
        "id": "ood_probe_15",
        "kind": "real_br_calque_sent",
        "must_keep_tokens": ["Minas Gerais-Brazil"],
        "x": "Objectives: to describe profile and spatial distribution on maternal mortality in a city in the North of Minas Gerais-Brazil.",
        "y_golds": [
            "Objectives: to describe the profile and spatial distribution of maternal mortality in a city in the North of Minas Gerais-Brazil.",
            "Objectives: to describe the profile and spatial distribution of maternal mortality in a city in northern Minas Gerais-Brazil.",
        ],
    },
]

# Marina's 12 real session prompts (from reports/p1_1/ood_realworld_report.json)
MARINA_12 = [
    {"idx": 1, "x": "ok done, please make sure you or pi agent ar enever running intensive operations on this device as we can crash it accidentaly ok? we have plently of colab credits please use it at your disposal"},
    {"idx": 2, "x": "will this disk survives if the eval ends abruptely (like before with those errors)?"},
    {"idx": 3, "x": "ok while he is doing its thing, two things I wanted to fix in our enviroment: one, why are stuck in powershell v5? lots of warnings"},
    {"idx": 4, "x": "do not silence warnings, ever. can we add a hook so everytime you try to run run_command withotu powershell -version 7 it fails"},
    {"idx": 5, "x": "just stop this run for now, i have a better idea. what if i give you an openrouter api key, and you use the best open source model available that we can use with openrouter and generate way more high quality data?"},
    {"idx": 6, "x": "can we test right now by calling directly the api before commiting"},
    {"idx": 7, "x": "but be sure we dont discard these 22 thouisand high quality ones we aregetting now!"},
    {"idx": 8, "x": "this is great. while we wait, for next model iterations, i was thinking about data gathering, where are the places we can get reliable english written from brazilians (pre-2022 due to AI)?"},
    {"idx": 9, "x": "wouldnt this eval loss curve be a sign of overfitting?? should we be worried about it?"},
    {"idx": 10, "x": "make sure you ABORT pi-agent otherwise he eeps thinking and spiraling before your commands reach him (i have been manually abort him but i dont want to)"},
    {"idx": 11, "x": "just looked at the evals and OMG WHAT THE HELLL OUR GIRL IS CRUSHING IT... is this reall are we missinganything that is just too much fo a gain are we benchmaxxing or smth"},
    {"idx": 12, "x": "so while we wait, cant you try running th emodel here in this machien (just this once) on MY prompts to you in this session? plenty of errors!"},
]

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

_write_jsonl(eval_v2_1_out / "paired_twins.jsonl", PT.EVAL_PAIRED_TWINS)
_write_jsonl(eval_v2_1_out / "br_pre2022_ood_sent.jsonl", br_ood_sent)
_write_jsonl(eval_v2_1_out / "br_pre2022_ood_para.jsonl", br_ood_para)
_write_jsonl(eval_v2_1_out / "br_ood_curated_probes.jsonl", BR_OOD_CURATED_PROBES)
_write_jsonl(eval_v2_1_out / "marina_12.jsonl", MARINA_12)
(eval_v2_1_out / "ood_reserved_doc_ids.json").write_text(json.dumps(ood_doc_ids, indent=2), encoding="utf-8")

if not CONFIG["smoke_test"]:
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.create_repo(CONFIG["eval_v2_1_repo_id"], repo_type="dataset", private=True, exist_ok=True)
    commit_info = api.upload_folder(
        repo_id=CONFIG["eval_v2_1_repo_id"], repo_type="dataset",
        folder_path=str(eval_v2_1_out),
        commit_message="Freeze Pasqualina 1.2 Eval Suite v2.1 (Paired Twins + Pre-2022 OOD)",
    )
    eval_v2_1_sha = commit_info.oid
    print(f"Published private frozen Eval Suite v2.1: {CONFIG['eval_v2_1_repo_id']}@{eval_v2_1_sha}")
else:
    eval_v2_1_sha = "smoke"
'''
    ),
    md("## 5. Evaluate Unmodified `pasqualina-1.1` Baseline on Full Eval Suite v2 + v2.1"),
    code(
        r'''# @title Run deterministic guarded evaluation of pasqualina-1.1
tok = transformers.AutoTokenizer.from_pretrained(
    CONFIG["baseline_model_id"], revision=CONFIG["baseline_model_revision"], trust_remote_code=True
)
model = transformers.AutoModelForCausalLM.from_pretrained(
    CONFIG["baseline_model_id"], revision=CONFIG["baseline_model_revision"],
    dtype=torch.bfloat16 if use_bf16 else torch.float16,
    device_map="auto", trust_remote_code=True,
).eval()

runner = make_hf_guarded_runner(
    model, tok,
    batch_size=CONFIG["eval_batch_size"],
    max_input_length=CONFIG["eval_max_input_length"],
    max_new_tokens=CONFIG["eval_max_new_tokens"],
)
annotator = errant.load("en")

# Load ephemeral private conversations.json if present (AGGREGATE ONLY; delete right after!)
conv_short, conv_para, conv_meta = None, None, {"present": False}
conv_path = Path(CONFIG["conv_json_path"])
if conv_path.exists():
    conv_short, conv_para, conv_meta = extract_conversations_ood_samples(conv_path, seed=CONFIG["seed"])
    conv_meta["present"] = True
    print(f"[Privacy-Safe Aggregate Chat] Extracted {conv_meta['sampled_short']} short + {conv_meta['sampled_para']} para (zero raw text logged)")

report = evaluate_full_suite_v2_1(
    runner, annotator, M2, eval_v2_dir, PT.EVAL_PAIRED_TWINS,
    run_name=CONFIG["run_name"],
    br_ood_sent=br_ood_sent,
    br_ood_para=br_ood_para,
    br_ood_probes=BR_OOD_CURATED_PROBES,
    marina_12=MARINA_12,
    conv_short=conv_short,
    conv_para=conv_para,
    smoke_limit=8 if CONFIG["smoke_test"] else None,
)
report["eval_v2_1_revision"] = eval_v2_1_sha
report["conv_meta"] = conv_meta

# Delete ephemeral conversations.json immediately after scoring
if conv_path.exists():
    conv_path.unlink()
    print("[Privacy Cleanup] Deleted /tmp/conversations.json on Colab VM")

Path(CONFIG["out_json_path"]).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

# Log headline scalars to Trackio
flat_metrics = {
    "eval/coedit_f05": report["coedit_val"]["F0.5"],
    "eval/pt_sent_f05": report["pt_calques_sent"]["F0.5"],
    "eval/pt_sent_macro_f05": report["pt_sent_macro_f05"],
    "eval/pt_sent_min_cat_f05": report["pt_sent_min_cat_f05"],
    "eval/pt_para_f05": report["pt_calques_para"]["F0.5"],
    "eval/para_clean_pres_pct": report["pt_calques_para_pres"]["clean_sentence_preservation_pct"],
    "eval/clean_sent_fpr": report["clean_ame_sent_fpr"],
    "eval/hard_neg_sent_fpr": report["hard_neg_sent_fpr"],
    "eval/clean_para_fpr": report["clean_ame_para"]["para_fpr_pct"],
    "eval/hard_neg_para_fpr": report["hard_neg_para"]["para_fpr_pct"],
    "eval/paired_twin_acc_pct": report["paired_twins"]["paired_twin_accuracy_pct"],
    "eval/paired_twin_dirty_f05": report["paired_twins"]["dirty_errant"]["F0.5"],
    "eval/paired_twin_clean_fpr": report["paired_twins"]["clean_fpr_pct"],
    "eval/br_ood_probes_f05": report["br_ood_curated_probes"]["errant"]["F0.5"],
    "eval/br_ood_proper_noun_keep_pct": report["br_ood_curated_probes"]["proper_noun_keep_pct"],
    "eval/br_pre2022_sent_edit_rate": report["br_pre2022_sent"]["edit_rate_pct"],
    "eval/br_pre2022_para_edit_rate": report["br_pre2022_para"]["edit_rate_pct"],
}
if "private_conv_para_agg" in report:
    flat_metrics["eval/conv_short_edit_rate"] = report["private_conv_short_agg"]["edit_rate_pct"]
    flat_metrics["eval/conv_para_edit_rate"] = report["private_conv_para_agg"]["edit_rate_pct"]
trackio.log(flat_metrics, step=0)
trackio.finish()

print("\n=== PASQUALINA 1.1 BASELINE ON EVAL SUITE v2.1 ===")
for k, v in flat_metrics.items():
    print(f"  {k:36s}: {v}")
print("Paired Twins by granularity:", report["paired_twins"]["by_granularity"])
print("Paired Twins sample failures (first 5):")
for f in report["paired_twins"]["sample_failures"][:5]:
    print(f"  [{f['pair_id']}|{f['category']}] dirty_ok={f['dirty_ok']} clean_ok={f['clean_ok']} | dirty_out={f['dirty_out']!r}")
'''
    ),
    md("## 6. Baseline Summary Figure"),
    code(
        r'''# @title Plot Pasqualina 1.1 Baseline across Eval Suite v2.1
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)

# Panel A: Core quality metrics
labels_a = ["CoEdit\nF0.5", "PT Sent\nF0.5", "PT Para\nF0.5", "Clean-Sent\nPres %", "Paired Twin\nAcc %", "OOD Probes\nF0.5"]
vals_a = [
    report["coedit_val"]["F0.5"],
    report["pt_calques_sent"]["F0.5"],
    report["pt_calques_para"]["F0.5"],
    report["pt_calques_para_pres"]["clean_sentence_preservation_pct"],
    report["paired_twins"]["paired_twin_accuracy_pct"],
    report["br_ood_curated_probes"]["errant"]["F0.5"],
]
axes[0].bar(labels_a, vals_a, color=["#4e79a7", "#59a14f", "#59a14f", "#76b7b2", "#f28e2b", "#e15759"])
axes[0].set_ylim(0, 108)
axes[0].set_ylabel("Score / %")
axes[0].set_title("Pasqualina 1.1 Baseline — Quality & Twin Accuracy")
for i, v in enumerate(vals_a):
    axes[0].text(i, v + 2, f"{v:.1f}", ha="center", fontsize=8)

# Panel B: Paired Twin-Accuracy breakdown by category
cat_items = sorted(report["paired_twins"]["by_category"].items(), key=lambda kv: kv[1]["twin_acc_pct"])
axes[1].barh([c for c, _ in cat_items], [d["twin_acc_pct"] for _, d in cat_items], color="#f28e2b")
axes[1].set_xlim(0, 108)
axes[1].set_xlabel("Paired Twin-Accuracy (%)")
axes[1].set_title("v1.1 Paired Twin-Accuracy by Category")
axes[1].axvline(report["paired_twins"]["paired_twin_accuracy_pct"], color="black", linestyle="--", linewidth=1, label="Overall")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.show()
'''
    ),
]

# ---------------------------------------------------------------------------
# Notebook 01: Stage 0 — Mine Hard Frontier D_hard & Surprisal Spike Audit
# ---------------------------------------------------------------------------
nb01_cells = [
    md(
        """# Pasqualina 1.2 — Stage 0: Mine the Hard Frontier ($\\mathcal{D}_{\\text{hard}}$) & Audit Surprisal Spikes

- **Experiment ID**: `p1_2-exp01-stage0-mine-hard-frontier`
- **Trackio Space**: [`marinarosa/llm-research-trackio`](https://huggingface.co/spaces/marinarosa/llm-research-trackio) (project `pasqualina-1-2`)
- **Student Model ($\\pi_S$, frozen)**: `marinarosa/pasqualina-1.1@63384fe50f215f954c53a64f63620bba20cf4529`
- **Source Corpora**:
  - `marinarosa/pasqualina-1-1-corpus-v2@c47543d728c7ae1cedb049c246334c2d9a9635ef` (`120,885` rows)
  - `marinarosa/brazilian-english-pre2022@6236ce370aa52b43c3ecea7090a15538e30aa971` (train-only docs, strictly disjoint from Eval v2.1 OOD doc IDs; zero API cost via backward rules + clean proper-noun mining)
  - Disjoint `TRAIN_PAIRED_TWINS` + `PT_PROPER_NOUN_HARD_NEGS` (zero overlap with Eval v2 + v2.1)

## Falsifiable Hypothesis (Core PRL Thesis Check)

1. **Why blind GRPO failed in v1.1**: Most rows in Corpus v2.1 are already exact under `1.1` (`argmax == y*`). Mining strictly the **Hard Frontier $\\mathcal{D}_{\\text{hard}}$** (~12k–20k rows where `1.1` scores ERRANT $F_{0.5} < 0.80$, misses a stacked error/sibling preservation, or fails a paired twin) isolates where compute matters.
2. **Surprisal Spike Diagnostic**: In $\\mathcal{D}_{\\text{hard}}$, frontier-teacher targets $y^*$ exhibit isolated **high-surprisal token spikes** ($s_t = -\\log \\pi_S(y^*_t \\mid x, y^*_{<t}) \\in [6, 15+]$ nats) even when mean sequence surprisal is low.
3. **Exact Fast-Screening Trick**: A single parallel teacher-forced forward pass computes both exact per-token surprisals $s_{1:T}$ **and** exact greedy match (`all(argmax == y*)`), letting us skip autoregressive generation on ~70% of rows that are mathematically guaranteed `F0.5 == 1.0` with zero approximation error!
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
    "run_name": "p1_2-exp01-stage0-mine-hard-frontier",
    "group": "stage0-mining",
    "seed": 42,
    "smoke_test": os.environ.get("SMOKE_TEST", "0") == "1",
    "student_model_id": "marinarosa/pasqualina-1.1",
    "student_model_revision": "63384fe50f215f954c53a64f63620bba20cf4529",
    "corpus_v2_dataset_id": "marinarosa/pasqualina-1-1-corpus-v2",
    "corpus_v2_dataset_revision": "c47543d728c7ae1cedb049c246334c2d9a9635ef",
    "eval_v2_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
    "eval_v2_dataset_revision": "df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08",
    "eval_v2_1_dataset_id": "marinarosa/pasqualina-1-2-eval-v2-1",
    "br_pre2022_dataset_id": "marinarosa/brazilian-english-pre2022",
    "br_pre2022_dataset_revision": "6236ce370aa52b43c3ecea7090a15538e30aa971",
    "out_dataset_id": "marinarosa/pasqualina-1-2-hard-frontier",
    "trackio_space_id": "marinarosa/llm-research-trackio",
    # Mining parameters
    "fwd_batch_size": 48 if vram_gb >= 35.0 else (24 if vram_gb >= 20.0 else 12),
    "gen_batch_size": 64 if vram_gb >= 35.0 else 32,
    "max_seq_length": 768,
    "max_new_tokens": 384,
    "hard_f05_threshold": 0.80,
    "hard_target_max_rows": 18000,
    "br_pre2022_bw_target": 2500,
    "br_pre2022_clean_target": 3000,
    "out_dir": "/tmp/p1_2_hard_frontier",
    "out_report_path": "/tmp/p1_2_stage0_mining_report.json",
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
print(f"Configured Stage 0 mining (fwd_bs={CONFIG['fwd_batch_size']}, gen_bs={CONFIG['gen_batch_size']})")
'''
    ),
    md(
        """## 4. Assemble Candidate Pool & Add Zero-Cost Authentic Pre-2022 Brazilian Domain Rows

We combine:
1. All `120,885` rows of `Corpus v2.1` (splitting dirty candidates vs clean/CoEdit anchor pools).
2. Disjoint `TRAIN_PAIRED_TWINS` (`45` pairs) + `PT_PROPER_NOUN_HARD_NEGS` (`40` clean Brazilian proper-noun / code-switching items).
3. Zero-API-cost rows from the **train-only documents** of `marinarosa/brazilian-english-pre2022` (`commercial_clean`, excluding every `doc_id` in `ood_reserved_doc_ids.json`):
   - Authentic clean pre-2022 Brazilian sentences/paragraphs containing Brazilian proper nouns/institutions/code terms (for restraint).
   - Backward-corrupted (`apply_backward_corruption(..., include_extended=True)`) pairs built from clean pre-2022 Brazilian prose so the model sees realistic Brazilian entities alongside PT-BR calques!
"""
    ),
    code(
        r'''# @title Load corpora, build zero-cost pre-2022 BR domain rows, and verify 0 eval leaks
from pasqualina.calque_taxonomy import apply_backward_corruption

corpus_dir = Path("/tmp/corpus_v2_in")
eval_v2_dir = Path("/tmp/eval_v2_in")
eval_v2_1_dir = Path("/tmp/eval_v2_1_in")
br_dir = Path("/tmp/br_pre2022_in")
out_dir = Path(CONFIG["out_dir"])
for d in (corpus_dir, eval_v2_dir, eval_v2_1_dir, br_dir, out_dir):
    d.mkdir(parents=True, exist_ok=True)

huggingface_hub.snapshot_download(
    repo_id=CONFIG["corpus_v2_dataset_id"], repo_type="dataset",
    revision=CONFIG["corpus_v2_dataset_revision"],
    allow_patterns=["train_corpus_v2.jsonl"], local_dir=str(corpus_dir), token=HF_TOKEN,
)
huggingface_hub.snapshot_download(
    repo_id=CONFIG["eval_v2_dataset_id"], repo_type="dataset",
    revision=CONFIG["eval_v2_dataset_revision"], local_dir=str(eval_v2_dir), token=HF_TOKEN,
)
huggingface_hub.snapshot_download(
    repo_id=CONFIG["eval_v2_1_dataset_id"], repo_type="dataset",
    local_dir=str(eval_v2_1_dir), token=HF_TOKEN,
)
huggingface_hub.hf_hub_download(
    repo_id=CONFIG["br_pre2022_dataset_id"], repo_type="dataset",
    revision=CONFIG["br_pre2022_dataset_revision"],
    filename="data/commercial_clean/train-00000-of-00001.parquet",
    local_dir=str(br_dir), token=HF_TOKEN,
)

reserved_doc_ids = set(json.loads((eval_v2_1_dir / "ood_reserved_doc_ids.json").read_text(encoding="utf-8")))
corpus_all = load_jsonl(corpus_dir / "train_corpus_v2.jsonl")
print(f"Loaded Corpus v2.1: {len(corpus_all)} rows | Reserved OOD doc_ids: {len(reserved_doc_ids)}")

# Build zero-cost train-only pre-2022 BR rows (strictly excluding reserved OOD doc_ids)
tbl = pq.read_table(br_dir / "data/commercial_clean/train-00000-of-00001.parquet")
br_recs = [r for r in tbl.to_pylist() if str(r.get("id", "")) not in reserved_doc_ids]
rng = random.Random(CONFIG["seed"])
rng.shuffle(br_recs)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
BR_ENTITY_RE = re.compile(
    r"\b(?:Brazil|Brazilian|Brasil|Sao Paulo|São Paulo|Rio de Janeiro|Curitiba|Campinas|Belo Horizonte|"
    r"Recife|Porto Alegre|Florianopolis|Salvador|Fortaleza|Manaus|USP|Unicamp|UFRJ|UFMG|UFPR|SciELO|"
    r"Fiocruz|IBGE|SPED|Boleto|CNPJ|CPF|Sefaz|Correios|Procon|Bacen|Nubank|VTEX|Martins|Ferreira|"
    r"Oliveira|Souza|Silva|Santos|Pereira|Costa|Rodrigues|Almeida|Carvalho|Ribeiro|leiaute)\b"
)

br_bw_rows: list[dict] = []
br_clean_rows: list[dict] = []
seen_br: set[str] = set()

for rec in br_recs:
    if len(br_bw_rows) >= CONFIG["br_pre2022_bw_target"] and len(br_clean_rows) >= CONFIG["br_pre2022_clean_target"]:
        break
    txt = norm(rec.get("text", ""))
    reg = rec.get("register", "unknown")
    for p in re.split(r"\n{2,}", txt):
        p = re.sub(r"\s+", " ", p).strip()
        sents = [s.strip() for s in SENT_SPLIT.split(p) if s.strip()]
        for s in sents:
            sw = len(s.split())
            if not (10 <= sw <= 42) or s in seen_br:
                continue
            if not (s[0].isupper() and s[-1] in ".!?"):
                continue
            if sum(c.isalpha() for c in s) / max(len(s), 1) < 0.78:
                continue
            # Backward-corrupted BR-domain calque
            if len(br_bw_rows) < CONFIG["br_pre2022_bw_target"]:
                res = apply_backward_corruption(s, rng, max_edits=2, include_extended=True)
                if res is not None:
                    x_bad, cats = res
                    seen_br.add(s)
                    br_bw_rows.append({
                        "x": x_bad, "y_chosen": s, "is_clean": False,
                        "granularity": "sentence", "source": f"br_pre2022_bw_{reg}",
                        "category": cats[0], "categories": cats,
                    })
                    continue
            # Authentic clean BR proper-noun / domain sentence
            if len(br_clean_rows) < CONFIG["br_pre2022_clean_target"] and BR_ENTITY_RE.search(s):
                seen_br.add(s)
                br_clean_rows.append({
                    "x": s, "y_chosen": s, "is_clean": True,
                    "granularity": "sentence", "source": f"br_pre2022_clean_entity_{reg}",
                    "category": "proper_noun_br",
                })

# Add disjoint TRAIN_PAIRED_TWINS and PT_PROPER_NOUN_HARD_NEGS
train_twin_dirty = [
    {
        "x": r["x_dirty"], "y_chosen": r["y_dirty"], "is_clean": False,
        "granularity": r["granularity"], "source": "train_paired_twin_dirty",
        "category": r["category"], "twin_clean_x": r["x_clean"],
    }
    for r in PT.TRAIN_PAIRED_TWINS
]
train_twin_clean = [
    {
        "x": r["x_clean"], "y_chosen": r["x_clean"], "is_clean": True,
        "granularity": r["granularity"], "source": "train_paired_twin_clean",
        "category": r["category"],
    }
    for r in PT.TRAIN_PAIRED_TWINS
]
pt_noun_clean = [
    {
        "x": s, "y_chosen": s, "is_clean": True,
        "granularity": "sentence", "source": "pt_proper_noun_hard_neg",
        "category": "proper_noun_br",
    }
    for s in PT.PT_PROPER_NOUN_HARD_NEGS
]

# Verify 0 leaks of all newly added rows against Eval v2 + Eval v2.1
all_eval_texts = []
for fn in sorted(eval_v2_dir.glob("*.jsonl")):
    for r in load_jsonl(fn):
        all_eval_texts.append(r["x"])
        all_eval_texts.extend(r.get("y_golds") or [r.get("y_gold", "")])
for fn in ["paired_twins.jsonl", "br_pre2022_ood_sent.jsonl", "br_pre2022_ood_para.jsonl", "br_ood_curated_probes.jsonl"]:
    for r in load_jsonl(eval_v2_1_dir / fn):
        for k in ("x", "x_dirty", "x_clean", "text"):
            if r.get(k):
                all_eval_texts.append(r[k])

new_rows = br_bw_rows + br_clean_rows + train_twin_dirty + train_twin_clean + pt_noun_clean
new_texts = [r["x"] for r in new_rows] + [r["y_chosen"] for r in new_rows]
leak_new = M2.find_train_eval_leaks(new_texts, all_eval_texts, jaccard_threshold=0.80)
print(
    f"Built new zero-cost rows: br_bw={len(br_bw_rows)} br_clean={len(br_clean_rows)} "
    f"twins={len(train_twin_dirty)+len(train_twin_clean)} pt_nouns={len(pt_noun_clean)} | "
    f"Eval leaks: exact={leak_new['exact_overlap_count']} near={leak_new['near_dup_count']}"
)
if leak_new["exact_overlap_count"] > 0 or leak_new["near_dup_count"] > 0:
    # Filter out any colliding BR pre-2022 rows strictly
    eval_set_norm = {M2.norm(t).lower() for t in all_eval_texts}
    br_bw_rows = [r for r in br_bw_rows if M2.norm(r["x"]).lower() not in eval_set_norm and M2.norm(r["y_chosen"]).lower() not in eval_set_norm]
    br_clean_rows = [r for r in br_clean_rows if M2.norm(r["x"]).lower() not in eval_set_norm]
    print(f"Filtered colliding BR rows -> br_bw={len(br_bw_rows)}, br_clean={len(br_clean_rows)}")

dirty_candidates = [r for r in corpus_all if not r.get("is_clean")] + br_bw_rows + train_twin_dirty
clean_pool = [r for r in corpus_all if r.get("is_clean")] + br_clean_rows + train_twin_clean + pt_noun_clean
coedit_pool = [r for r in corpus_all if r.get("source") in ("coedit_clean", "gec_targeted_esl")]

if CONFIG["smoke_test"]:
    dirty_candidates = dirty_candidates[:200]
    clean_pool = clean_pool[:200]

print(f"Total dirty candidates to screen: {len(dirty_candidates)} | clean_pool: {len(clean_pool)} | coedit_pool: {len(coedit_pool)}")
'''
    ),
    md(
        """## 5. Exact Single-Pass Student Surprisal & Greedy-Match Screening

We run frozen `pasqualina-1.1` ($\\pi_S$) in a single teacher-forced forward pass over every dirty `(x, y*)` pair to compute:
- Per-token completion surprisals $s_t = -\\log \\pi_S(y^*_t \\mid x, y^*_{<t})$ (including EOS).
- Exact greedy match flag (`all(argmax == y*)`), which mathematically guarantees `F0.5 == 1.0` under greedy decoding.

Then we run autoregressive `generate(do_sample=False)` + ERRANT $F_{0.5}$ + sibling-sentence preservation **only** on the non-exact candidates (`argmax != y*`), plus check false-positive edits on clean twins / BR entity negatives!
"""
    ),
    code(
        r'''# @title Compute exact per-token student surprisals and extract D_hard
tok = transformers.AutoTokenizer.from_pretrained(
    CONFIG["student_model_id"], revision=CONFIG["student_model_revision"], trust_remote_code=True
)
tok.chat_template = CHAT_TEMPLATE_V11
if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
    tok.pad_token = tok.bos_token

model = transformers.AutoModelForCausalLM.from_pretrained(
    CONFIG["student_model_id"], revision=CONFIG["student_model_revision"],
    dtype=torch.bfloat16 if use_bf16 else torch.float16,
    device_map="auto", trust_remote_code=True,
).eval()
eos_id = tok.eos_token_id


def score_surprisals_and_exact(rows: list[dict], batch_size: int) -> list[dict]:
    """Compute per-token completion surprisals s_t and exact greedy match flag in one length-sorted forward pass."""
    tok.padding_side = "right"
    # Sort by length to eliminate ~65% padding waste on GPU, then restore original order
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["x"]) + len(rows[i]["y_chosen"]))
    results = [None] * len(rows)
    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        chunk = [rows[i] for i in idxs]
        prompt_strs = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT_V11}, {"role": "user", "content": norm(r["x"])}],
                tokenize=False, add_generation_prompt=True,
            )
            for r in chunk
        ]
        input_id_lists = []
        prompt_lens = []
        for p_str, r in zip(prompt_strs, chunk):
            p_ids = tok.encode(p_str, add_special_tokens=False)
            c_ids = tok.encode(norm(r["y_chosen"]), add_special_tokens=False) + [eos_id]
            full_ids = (p_ids + c_ids)[: CONFIG["max_seq_length"]]
            plen = min(len(p_ids), len(full_ids) - 1)
            input_id_lists.append(full_ids)
            prompt_lens.append(plen)

        max_len = max(len(x) for x in input_id_lists)
        pad_id = tok.pad_token_id
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=model.device)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=model.device)
        for i, ids in enumerate(input_id_lists):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=model.device)
            attn_mask[i, : len(ids)] = 1

        with torch.inference_mode():
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            shift_logits = logits[:, :-1, :].float()
            shift_targets = input_ids[:, 1:]
            log_probs = torch.log_softmax(shift_logits, dim=-1)
            tgt_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
            pred_ids = shift_logits.argmax(dim=-1)

        tgt_lp_cpu = tgt_lp.cpu().numpy()
        pred_cpu = pred_ids.cpu().numpy()
        tgt_cpu = shift_targets.cpu().numpy()

        for i, (orig_idx, ids, plen) in enumerate(zip(idxs, input_id_lists, prompt_lens)):
            seq_end = len(ids) - 1
            c_start = max(plen - 1, 0)
            s_vals = (-tgt_lp_cpu[i, c_start:seq_end]).tolist()
            if not s_vals:
                s_vals = [0.0]
            exact_greedy = bool(np.all(pred_cpu[i, c_start:seq_end] == tgt_cpu[i, c_start:seq_end]))
            sorted_s = sorted(s_vals, reverse=True)
            results[orig_idx] = {
                "exact_greedy": exact_greedy,
                "max_s": round(float(sorted_s[0]), 3),
                "top3_mean_s": round(float(np.mean(sorted_s[:3])), 3),
                "mean_s": round(float(np.mean(s_vals)), 3),
                "n_toks": len(s_vals),
                "n_gt_6": int(sum(v > 6.0 for v in s_vals)),
                "n_gt_8": int(sum(v > 8.0 for v in s_vals)),
            }
        done += len(chunk)
        if (start // batch_size) % 200 == 0 or done >= len(rows):
            exact_cnt = sum(1 for r in results if r is not None and r["exact_greedy"])
            print(
                f"  [Surprisal Pass] {done}/{len(rows)} ({done/(time.perf_counter()-t0):.0f} ex/s) | "
                f"greedy_exact={100*exact_cnt/max(done,1):.1f}%",
                flush=True,
            )
    return results


t_pass = time.perf_counter()
surp_stats = score_surprisals_and_exact(dirty_candidates, CONFIG["fwd_batch_size"])
print(f"Surprisal pass done in {time.perf_counter()-t_pass:.1f}s")

# Diagnostic summary across all dirty candidates
exact_idxs = [i for i, st in enumerate(surp_stats) if st["exact_greedy"]]
non_exact_idxs = [i for i, st in enumerate(surp_stats) if not st["exact_greedy"]]
print(f"Exact greedy matches (mathematically guaranteed F0.5=1.0): {len(exact_idxs)}/{len(dirty_candidates)} ({100*len(exact_idxs)/len(dirty_candidates):.1f}%)")
print(f"Non-exact candidates requiring generation + ERRANT scoring: {len(non_exact_idxs)}")

# Generate greedy outputs + score ERRANT F0.5 on non-exact candidates
runner = make_hf_guarded_runner(
    model, tok, batch_size=CONFIG["gen_batch_size"],
    max_input_length=CONFIG["max_seq_length"], max_new_tokens=CONFIG["max_new_tokens"],
)
non_exact_xs = [dirty_candidates[i]["x"] for i in non_exact_idxs]
t_gen = time.perf_counter()
non_exact_outs = []
chunk_sz = 1000
for c0 in range(0, len(non_exact_xs), chunk_sz):
    non_exact_outs.extend(runner(non_exact_xs[c0 : c0 + chunk_sz]))
    print(f"  [Greedy Gen] {min(c0+chunk_sz, len(non_exact_xs))}/{len(non_exact_xs)} ({time.perf_counter()-t_gen:.0f}s)", flush=True)

# Score ERRANT F0.5 + sibling preservation on non-exact candidates
annotator = errant.load("en")
hard_rows: list[dict] = []
t_err = time.perf_counter()
for k, (idx, hyp) in enumerate(zip(non_exact_idxs, non_exact_outs)):
    row = dirty_candidates[idx]
    st = surp_stats[idx]
    x = norm(row["x"])
    y_star = norm(row["y_chosen"])
    hyp_n = norm(hyp)

    # Check clean sibling sentence drift for paragraphs
    sx = M2.split_sentences(x)
    sy = M2.split_sentences(y_star)
    clean_sents = [a for a, b in zip(sx, sy) if a == b] if (len(sx) >= 2 and len(sx) == len(sy)) else []
    sibling_drifted = any(cs not in hyp_n for cs in clean_sents)

    if hyp_n == y_star:
        f05 = 1.0
    elif hyp_n == x:
        f05 = 0.0
    else:
        res = M2.score_errant_multiref(annotator, [x], [[y_star]], [hyp_n])
        f05 = res["F0.5"] / 100.0

    is_twin = row.get("source") == "train_paired_twin_dirty"
    is_hard = (f05 < CONFIG["hard_f05_threshold"]) or sibling_drifted or is_twin or (st["max_s"] >= 8.0)
    if is_hard:
        cats = row.get("categories") or ([row.get("category")] if row.get("category") else ["general_gec"])
        hard_rows.append({
            "x": x,
            "y_star": y_star,
            "y_v11": hyp_n,
            "v11_f05": round(f05, 4),
            "sibling_drifted": sibling_drifted,
            "clean_sentences": clean_sents,
            "granularity": row.get("granularity", "sentence"),
            "source": row.get("source", "unknown"),
            "category": row.get("category", "general_gec"),
            "priv_context": {
                "gold": y_star,
                "errors": [str(c) for c in cats if c],
                "granularity": row.get("granularity", "sentence"),
            },
            "surprisal": st,
        })
    if (k + 1) % 5000 == 0 or (k + 1) == len(non_exact_idxs):
        print(f"  [ERRANT Score] {k+1}/{len(non_exact_idxs)} -> hard_rows={len(hard_rows)} ({time.perf_counter()-t_err:.0f}s)", flush=True)

print(f"Total raw Hard Frontier rows extracted: {len(hard_rows)}")

# Cap & stratify D_hard to target budget (~15k-18k), prioritizing paragraphs, PT-BR calques, BR pre-2022, twins, and hardest CoEdit
rng = random.Random(CONFIG["seed"])
priority_hard = [
    r for r in hard_rows
    if r["granularity"] == "paragraph"
    or r["source"].startswith("br_pre2022_")
    or r["source"] == "train_paired_twin_dirty"
    or r["source"] == "learner_curated"
    or r["sibling_drifted"]
]
other_hard = [r for r in hard_rows if r not in priority_hard]
# Prefer genuine hard items with moderate-to-high spikes rather than degenerate >20-nat noisy CoEdit rows
rng.shuffle(priority_hard)
rng.shuffle(other_hard)
max_rows = CONFIG["hard_target_max_rows"]
if len(priority_hard) >= max_rows:
    d_hard = priority_hard[:max_rows]
else:
    d_hard = priority_hard + other_hard[: max_rows - len(priority_hard)]
rng.shuffle(d_hard)

# Also select clean & CoEdit anchor pools
rng.shuffle(clean_pool)
rng.shuffle(coedit_pool)
# Prioritize all train_paired_twin_clean + pt_proper_noun_hard_neg + br_pre2022_clean + corpus hard negs
clean_priority = [
    r for r in clean_pool
    if r.get("source", "").startswith(("train_paired_twin", "pt_proper_noun", "br_pre2022_clean", "openrouter_"))
]
clean_rest = [r for r in clean_pool if r not in clean_priority]
clean_anchors = (clean_priority + clean_rest)[:20000]
coedit_anchors = coedit_pool[:12000]

# Save locally & upload private HF dataset
def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

_write_jsonl(out_dir / "d_hard.jsonl", d_hard)
_write_jsonl(out_dir / "clean_anchors.jsonl", clean_anchors)
_write_jsonl(out_dir / "coedit_anchors.jsonl", coedit_anchors)

# Diagnostics report
all_max_s = np.array([st["max_s"] for st in surp_stats])
hard_max_s = np.array([r["surprisal"]["max_s"] for r in d_hard])
hard_top3_s = np.array([r["surprisal"]["top3_mean_s"] for r in d_hard])
exact_max_s = np.array([surp_stats[i]["max_s"] for i in exact_idxs]) if exact_idxs else np.array([0.0])

mining_report = {
    "run_name": CONFIG["run_name"],
    "total_dirty_screened": len(dirty_candidates),
    "greedy_exact_count": len(exact_idxs),
    "greedy_exact_pct": round(100.0 * len(exact_idxs) / max(len(dirty_candidates), 1), 2),
    "non_exact_count": len(non_exact_idxs),
    "raw_hard_count": len(hard_rows),
    "d_hard_count": len(d_hard),
    "d_hard_para_count": sum(r["granularity"] == "paragraph" for r in d_hard),
    "d_hard_sibling_drift_count": sum(r["sibling_drifted"] for r in d_hard),
    "clean_anchors_count": len(clean_anchors),
    "coedit_anchors_count": len(coedit_anchors),
    "surprisal_all_max_p50_p90_p99": [round(float(x), 2) for x in np.percentile(all_max_s, [50, 90, 99])],
    "surprisal_exact_max_p50_p90": [round(float(x), 2) for x in np.percentile(exact_max_s, [50, 90])],
    "surprisal_dhard_max_p50_p90_p99": [round(float(x), 2) for x in np.percentile(hard_max_s, [50, 90, 99])],
    "surprisal_dhard_top3_p50_p90": [round(float(x), 2) for x in np.percentile(hard_top3_s, [50, 90])],
    "d_hard_pct_with_spike_gt6": round(100.0 * float(np.mean(hard_max_s > 6.0)), 2),
    "d_hard_pct_with_spike_gt8": round(100.0 * float(np.mean(hard_max_s > 8.0)), 2),
    "d_hard_by_source": dict(collections.Counter(r["source"] for r in d_hard).most_common(20)),
    "d_hard_by_category": dict(collections.Counter(r["category"] for r in d_hard).most_common(25)),
}

if not CONFIG["smoke_test"]:
    api = huggingface_hub.HfApi(token=HF_TOKEN)
    api.create_repo(CONFIG["out_dataset_id"], repo_type="dataset", private=True, exist_ok=True)
    (out_dir / "mining_report.json").write_text(json.dumps(mining_report, indent=2), encoding="utf-8")
    cinfo = api.upload_folder(
        repo_id=CONFIG["out_dataset_id"], repo_type="dataset",
        folder_path=str(out_dir),
        commit_message="Stage 0: publish mined Hard Frontier D_hard + anchor pools + surprisal audit",
    )
    mining_report["hf_dataset_revision"] = cinfo.oid
    print(f"Published private Hard Frontier dataset: {CONFIG['out_dataset_id']}@{cinfo.oid}")

Path(CONFIG["out_report_path"]).write_text(json.dumps(mining_report, indent=2), encoding="utf-8")
trackio.log({
    "stage0/total_screened": mining_report["total_dirty_screened"],
    "stage0/greedy_exact_pct": mining_report["greedy_exact_pct"],
    "stage0/d_hard_count": mining_report["d_hard_count"],
    "stage0/d_hard_para_count": mining_report["d_hard_para_count"],
    "stage0/d_hard_pct_spike_gt6": mining_report["d_hard_pct_with_spike_gt6"],
    "stage0/d_hard_pct_spike_gt8": mining_report["d_hard_pct_with_spike_gt8"],
    "stage0/d_hard_max_s_p50": mining_report["surprisal_dhard_max_p50_p90_p99"][0],
    "stage0/d_hard_max_s_p90": mining_report["surprisal_dhard_max_p50_p90_p99"][1],
}, step=0)
trackio.finish()
print(json.dumps({k: v for k, v in mining_report.items() if not isinstance(v, dict)}, indent=2))
'''
    ),
    md("## 6. Surprisal Spike Diagnostic Figure"),
    code(
        r'''# @title Plot max token surprisal distribution (Exact Matches vs Hard Frontier)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)

axes[0].hist(np.clip(exact_max_s, 0, 18), bins=36, alpha=0.65, label="Greedy-Exact (Easy)", color="#59a14f", density=True)
axes[0].hist(np.clip(hard_max_s, 0, 18), bins=36, alpha=0.65, label="Hard Frontier (D_hard)", color="#e15759", density=True)
axes[0].axvline(6.0, color="black", linestyle="--", linewidth=1, label="tau=6.0 nats")
axes[0].axvline(8.0, color="#4e79a7", linestyle=":", linewidth=1.2, label="tau=8.0 nats")
axes[0].set_xlabel("Max Token Surprisal s_t (nats, clipped at 18)")
axes[0].set_ylabel("Density")
axes[0].set_title("Core PRL Thesis Check: Surprisal Spikes in D_hard")
axes[0].legend(fontsize=8)

top_src = sorted(mining_report["d_hard_by_source"].items(), key=lambda kv: kv[1])[-10:]
axes[1].barh([k for k, _ in top_src], [v for _, v in top_src], color="#4e79a7")
axes[1].set_xlabel("Rows in D_hard")
axes[1].set_title("Top Sources in Hard Frontier D_hard")

plt.tight_layout()
plt.show()
'''
    ),
]

(OUT_DIR / "00_baseline_eval_v2_1.ipynb").write_text(json.dumps(make_nb(nb00_cells), indent=1), encoding="utf-8")
(OUT_DIR / "01_mine_hard_frontier.ipynb").write_text(json.dumps(make_nb(nb01_cells), indent=1), encoding="utf-8")
print("Generated 00_baseline_eval_v2_1.ipynb and 01_mine_hard_frontier.ipynb successfully.")
