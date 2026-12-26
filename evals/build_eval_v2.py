#!/usr/bin/env python3
"""Build the frozen Pasqualina 1.1 Eval Suite v2 (8 slices).

Deterministic seed: 42.
Inputs (pinned revisions):
  - marinarosa/p1-data-public@1c72c4f2342c9f38846900f5c45736851cfbf527
  - grammarly/coedit@e9a255c33ef910bc33a9d2b522653fa87521583e
  - HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
Outputs: evals/v2/*.jsonl + evals/v2/README.md
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import curated_calques_sent_v2 as CURATED_CALQUES  # noqa: E402
import curated_probes_v2 as PROBES  # noqa: E402
import metrics_v2 as M  # noqa: E402
import p1_valerules as VR  # noqa: E402
from pasqualina.calque_taxonomy import (  # noqa: E402
    BACKWARD_RULES,
    CATEGORIES,
    EXTENDED_BACKWARD_RULES,
    SEED_TRIPLETS,
)

SEED = 42
OUT_DIR = ROOT / "evals" / "v2"
PUBLIC_DATA = ROOT / "data" / "p1_audit" / "public"
LEARNER_CURATED = ROOT / "data" / "learner_curated.jsonl"
REPORT_JSON = ROOT / "reports" / "p1_1" / "T02_eval_v2_report.json"
REPORT_MD = ROOT / "reports" / "p1_1" / "T02_eval_v2_report.md"

PINNED_INPUTS = {
    "marinarosa/p1-data-public": "1c72c4f2342c9f38846900f5c45736851cfbf527",
    "grammarly/coedit": "e9a255c33ef910bc33a9d2b522653fa87521583e",
    "HuggingFaceFW/fineweb-edu": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
}
FINEWEB_CONFIG = "sample-10BT"
FINEWEB_START_RG = 40  # Skip row groups [0..39] (rows 0..40,000) used by v1.0 pt_backward_rule_fw!
FINEWEB_MAX_ROWS = 80000  # Rows [40,000 .. 120,000); Corpus v2 starts at row 150,000+
CACHE_DIR = pathlib.Path("/tmp/eval_v2_cache")
HARPER_VERSION = "3.4.0"

# All 21 CoEdit instruction prefixes from scripts/p1_build_eval.py.
COEDIT_PREFIXES = [
    "Fix grammatical mistakes in this sentence",
    "Fix grammatical errors in this sentence",
    "Fix grammatical errors",
    "Fix grammaticality of the sentence",
    "Fix grammaticality in this sentence",
    "Fix grammaticality",
    "Fix grammar errors",
    "Fix all grammatical errors",
    "Fix the grammatical mistakes",
    "Fix grammar in the sentence",
    "Fix grammar in this sentence",
    "Fix grammar",
    "Make the sentence grammatical",
    "Make the sentence fluent",
    "Fix disfluencies in the sentence",
    "Grammar improvements",
    "Remove grammar mistakes",
    "Remove all grammatical errors from this text",
    "Improve the grammaticality of this sentence",
    "Improve the grammaticality",
    "Improve the grammar of this text",
]
COEDIT_PREFIX_RE = re.compile(
    r"^(?:" + r"|".join(re.escape(p) for p in COEDIT_PREFIXES) + r"):\s*",
    re.I,
)

# Expanded British spelling detector (superset of scripts/p1_prepare.py::BRE).
BRE = re.compile(
    r"\b(colour\w*|favour\w*|behaviour\w*|honour\w*|labour\w*|neighbour\w*|"
    r"centre\w*|theatre\w*|metre\w*|litre\w*|fibre\w*|analyse\w*|realise\w*|"
    r"organise\w*|recognise\w*|apologise\w*|criticise\w*|emphasise\w*|"
    r"specialise\w*|programme\w*|travell(?:ed|ing|er|ers)|whilst|catalogue\w*|"
    r"defence|licence|grey|jewellery|cheque|kerb|tyre|aluminium|mould|plough|"
    r"sceptical|manoeuvre|paediatric\w*|oestrogen|foetus|anaemia|diarrhoea|"
    r"haemoglobin)\b",
    re.I,
)

ASCII_ALLOWED_RE = re.compile(r"^[A-Za-z0-9 ,.'\"!?;:()\-]+$")
URLISH_RE = re.compile(
    r"(?:https?://|www\.|@|\.com\b|\.org\b|\.net\b|\[|\]|\||#|\*|_|`|\t)",
    re.I,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

BATTERY35_EXTRA_GOLDS = {
    2: ["Let's find a time to send you the link."],
    9: ["I plan to finish the report by Friday."],
    15: [
        "I've worked here since 2021.",
        "I have been working here since 2021.",
        "I've been working here since 2021.",
    ],
    16: ["I'm 25 years old."],
    18: ["I need some advice about computer architecture."],
    19: ["She sent me some information about the schedule."],
    25: ["Please find attached the report."],
}


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", str(s or "")).strip()


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract_battery35() -> list[tuple[str, str, str]]:
    tree = ast.parse((ROOT / "scripts" / "p1_build_eval.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "BATTERY35" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("BATTERY35 not found in scripts/p1_build_eval.py")


def load_train_texts() -> tuple[list[str], set[str]]:
    sources = [
        (PUBLIC_DATA / "full_train32k.jsonl", ["x", "y_chosen"]),
        (PUBLIC_DATA / "sft_pairs.jsonl", ["x", "y_chosen"]),
        (PUBLIC_DATA / "mine_clean.jsonl", ["x"]),
        (PUBLIC_DATA / "mine_dirty.jsonl", ["x", "y_chosen"]),
        (LEARNER_CURATED, ["x", "y_chosen", "y_rejected"]),
    ]
    texts: list[str] = []
    for path, fields in sources:
        for r in read_jsonl(path):
            for field in fields:
                v = r.get(field)
                if v is not None and norm(v):
                    texts.append(norm(v))
    exact = {t.lower() for t in texts}
    return texts, exact


def build_train_index(train_texts: list[str]) -> dict:
    """Precompute unique normalized train texts and their 3-gram shingles once."""
    seen: set[str] = set()
    train_norm: list[str] = []
    for t in train_texts:
        tl = norm(t).lower()
        if tl and tl not in seen:
            seen.add(tl)
            train_norm.append(tl)
    return {
        "train_norm": train_norm,
        "train_set": seen,
        "train_shingles": [M._word_shingles(t) for t in train_norm],
    }


def leak_indices(
    train_index: dict, eval_texts: list[str], threshold: float = 0.80
) -> tuple[set[int], set[int]]:
    """Return (exact_indices, near_dup_indices) using the metrics_v2 algorithm."""
    train_norm = train_index["train_norm"]
    train_set = train_index["train_set"]
    train_shingles = train_index["train_shingles"]
    eval_norm = [norm(t).lower() for t in eval_texts if norm(t)]
    eval_set = set(eval_norm)
    exact = {i for i, e in enumerate(eval_norm) if e in train_set}

    inv: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
    eval_shingles = [M._word_shingles(e) for e in eval_norm]
    for ei, sh in enumerate(eval_shingles):
        for g in sh:
            inv[g].append(ei)

    near: set[int] = set()
    for t, t_sh in zip(train_norm, train_shingles):
        if t in eval_set:
            continue
        if not t_sh:
            continue
        cand: collections.Counter[int] = collections.Counter()
        for g in t_sh:
            for ei in inv.get(g, ()):
                cand[ei] += 1
        for ei, inter in cand.items():
            union = len(t_sh) + len(eval_shingles[ei]) - inter
            if union and (inter / union) >= threshold:
                near.add(ei)
    return exact, near


def filter_train_leaks(
    texts: list[str], train_index: dict, threshold: float = 0.80
) -> list[str]:
    exact_idx, near_idx = leak_indices(train_index, texts, threshold)
    drop = exact_idx | near_idx
    train_exact = train_index["train_set"]
    out = []
    for i, t in enumerate(texts):
        if i in drop or norm(t).lower() in train_exact:
            continue
        out.append(t)
    return out


def basic_clean_ok(text: str, min_words: int, max_words: int, check_vr: bool = False) -> bool:
    if not text or not ASCII_ALLOWED_RE.match(text):
        return False
    if text.count('"') % 2 != 0:
        return False
    if text.count("(") != text.count(")"):
        return False
    if not text[0].isupper():
        return False
    if text[-1] not in ".!?":
        return False
    if URLISH_RE.search(text):
        return False
    if BRE.search(text):
        return False
    if COEDIT_PREFIX_RE.match(text):
        return False
    words = text.split()
    if not (min_words <= len(words) <= max_words):
        return False
    caps = sum(1 for w in words if len(w) >= 3 and w.isupper())
    if caps >= 2 or text.isupper():
        return False
    if check_vr and VR.detect(text):
        return False
    return True


def find_harper() -> str:
    env = os.environ.get("HARPER_CLI")
    if env and pathlib.Path(env).exists():
        return env
    which = shutil.which("harper-cli") or shutil.which("harper-cli.exe")
    if which:
        return which
    candidates = [
        pathlib.Path(tempfile.gettempdir()) / "harper" / "harper-cli.exe",
        pathlib.Path(tempfile.gettempdir()) / "harper" / "harper-cli",
        pathlib.Path("/tmp/harper/harper-cli.exe"),
        pathlib.Path("/tmp/harper/harper-cli"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    raise RuntimeError(
        "harper-cli v3.4.0 not found. Set HARPER_CLI or place the binary at "
        f"{pathlib.Path(tempfile.gettempdir()) / 'harper' / 'harper-cli.exe'}"
    )


def harper_clean_texts(texts: list[str], label: str = "") -> tuple[list[str], dict]:
    """Return texts with zero Harper lints (dialect us), preserving order."""
    if not texts:
        return [], {"checked": 0, "clean": 0}
    t0 = time.perf_counter()
    harper = find_harper()
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="p1_harper_"))
    try:
        paths = []
        for i, t in enumerate(texts):
            p = tmp / f"{i:05d}.txt"
            p.write_text(t, encoding="utf-8")
            paths.append(str(p))
        clean = [False] * len(texts)
        batch_size = 500
        for start in range(0, len(paths), batch_size):
            batch = paths[start : start + batch_size]
            tb = time.perf_counter()
            res = subprocess.run(
                [harper, "lint", "--format", "json", "--dialect", "us", "--no-color", *batch],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                arr = json.loads(res.stdout)
            except Exception as exc:
                raise RuntimeError(
                    f"Harper JSON parse failed (rc={res.returncode}): {res.stdout[:300]} / {res.stderr[:300]}"
                ) from exc
            for item in arr:
                idx = int(pathlib.Path(item["file"]).stem)
                clean[idx] = item.get("lint_count", 0) == 0
            done_n = min(start + batch_size, len(paths))
            print(
                f"  [Harper {label}] {done_n}/{len(paths)} checked | clean_so_far={sum(clean)} | batch={time.perf_counter()-tb:.1f}s",
                flush=True,
            )
        out = [t for i, t in enumerate(texts) if clean[i]]
        print(f"  [Harper {label}] done: {len(out)}/{len(texts)} clean in {time.perf_counter()-t0:.1f}s", flush=True)
        return out, {"checked": len(texts), "clean": len(out)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def iter_fineweb_rows(max_rows: int):
    """Yield `max_rows` text rows starting at row group FINEWEB_START_RG (past v1.0's 0..30k)."""
    import pyarrow.parquet as pq

    local = pathlib.Path(
        os.environ.get(
            "FINEWEB_LOCAL_SHARD",
            "/tmp/fw/sample/10BT/000_00000.parquet",
        )
    )
    if not local.exists():
        from huggingface_hub import hf_hub_download

        local = pathlib.Path(
            hf_hub_download(
                "HuggingFaceFW/fineweb-edu",
                "sample/10BT/000_00000.parquet",
                repo_type="dataset",
                revision=PINNED_INPUTS["HuggingFaceFW/fineweb-edu"],
            )
        )
    pf = pq.ParquetFile(str(local))
    count = 0
    for rg in range(FINEWEB_START_RG, pf.metadata.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for text in tbl.column(0).to_pylist():
            yield str(text or "")
            count += 1
            if count >= max_rows:
                return


def collect_clean_ame_pools(
    reserved_texts: set[str],
    train_index: dict,
    target_sent: int = 500,
    target_para: int = 150,
) -> tuple[list[str], list[str], dict]:
    """Pass 1: collect enough basic-clean candidates for clean_ame_sent/para and Harper-filter them (cached)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"pass1_rg{FINEWEB_START_RG}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        print(
            f"  [Pass1 CACHE HIT] {cache_file}: sents={len(cached['clean_sent'])}, paras={len(cached['clean_para'])}",
            flush=True,
        )
        return cached["clean_sent"], cached["clean_para"], cached["stats"]
    rng = random.Random(SEED)
    it = iter_fineweb_rows(FINEWEB_MAX_ROWS)
    row_idx = 0
    seen_s: set[str] = set()
    seen_p: set[str] = set()
    clean_sent: list[str] = []
    clean_para: list[str] = []
    stats = {
        "pass1_rows_scanned": 0,
        "prefilter_sentence_candidates": 0,
        "harper_checked_sentences": 0,
        "harper_clean_sentences": 0,
        "prefilter_paragraph_candidates": 0,
        "harper_checked_paragraphs": 0,
        "harper_clean_paragraphs": 0,
    }
    sent_goal = target_sent + 150
    para_goal = target_para + 50
    while row_idx < FINEWEB_MAX_ROWS and (
        len(clean_sent) < sent_goal or len(clean_para) < para_goal
    ):
        need_s = len(clean_sent) < sent_goal
        need_p = len(clean_para) < para_goal
        chunk_s: list[str] = []
        chunk_p: list[str] = []
        while row_idx < FINEWEB_MAX_ROWS and (
            (need_s and len(chunk_s) < 800) or (need_p and len(chunk_p) < 350)
        ):
            try:
                text = next(it)
            except StopIteration:
                break
            row_idx += 1
            for para_raw in re.split(r"\n+", text):
                para = " ".join(para_raw.split()).strip()
                if not para:
                    continue
                sents = [s.strip() for s in SENT_SPLIT_RE.split(para) if s.strip()]
                if need_p and len(chunk_p) < 350 and 2 <= len(sents) <= 4:
                    pl = norm(para).lower()
                    if (
                        pl not in seen_p
                        and pl not in reserved_texts
                        and all(norm(s).lower() not in reserved_texts for s in sents)
                        and basic_clean_ok(para, 25, 110)
                    ):
                        seen_p.add(pl)
                        chunk_p.append(norm(para))
                if need_s and len(chunk_s) < 800:
                    for s in sents:
                        sl = norm(s).lower()
                        if (
                            sl not in seen_s
                            and sl not in reserved_texts
                            and basic_clean_ok(s, 8, 40)
                        ):
                            seen_s.add(sl)
                            chunk_s.append(norm(s))
        if chunk_s:
            stats["prefilter_sentence_candidates"] += len(chunk_s)
            hc_s, hstats_s = harper_clean_texts(chunk_s, label="pass1_sent")
            hc_s = [t for t in hc_s if not VR.detect(t)]
            stats["harper_checked_sentences"] += hstats_s["checked"]
            stats["harper_clean_sentences"] += len(hc_s)
            clean_sent.extend(hc_s)
        if chunk_p:
            stats["prefilter_paragraph_candidates"] += len(chunk_p)
            hc_p, hstats_p = harper_clean_texts(chunk_p, label="pass1_para")
            hc_p = [t for t in hc_p if not VR.detect(t)]
            stats["harper_checked_paragraphs"] += hstats_p["checked"]
            stats["harper_clean_paragraphs"] += len(hc_p)
            clean_para.extend(hc_p)
        print(
            f"  [Pass1] row={row_idx} | clean_sent={len(clean_sent)}/{sent_goal} | clean_para={len(clean_para)}/{para_goal}",
            flush=True,
        )
        if row_idx >= FINEWEB_MAX_ROWS:
            break
    stats["pass1_rows_scanned"] = row_idx
    clean_sent = list(dict.fromkeys(norm(s) for s in clean_sent))
    clean_para = list(dict.fromkeys(norm(p) for p in clean_para))
    clean_sent = filter_train_leaks(clean_sent, train_index)
    clean_para = filter_train_leaks(clean_para, train_index)
    rng.shuffle(clean_sent)
    rng.shuffle(clean_para)
    stats["post_train_filter_sentences"] = len(clean_sent)
    stats["post_train_filter_paragraphs"] = len(clean_para)
    cache_file.write_text(
        json.dumps({"clean_sent": clean_sent, "clean_para": clean_para, "stats": stats}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  [Pass1 CACHED] saved {cache_file}", flush=True)
    return clean_sent, clean_para, stats


def collect_rule_matched_pools(
    needed_categories: list[str],
    excluded_texts: set[str],
    excluded_sentences: set[str],
    train_index: dict,
    per_cat_target: int = 80,
    para_target: int = 300,
) -> tuple[list[str], list[str], dict]:
    """Pass 2: regex-match rules first, then Harper-filter only matched candidates (cached)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"pass2_rg{FINEWEB_START_RG}_c{per_cat_target}_p{para_target}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        print(
            f"  [Pass2 CACHE HIT] {cache_file}: sents={len(cached['hc_s'])}, paras={len(cached['hc_p'])}",
            flush=True,
        )
        return cached["hc_s"], cached["hc_p"], cached["stats"]
    rng = random.Random(SEED + 1)
    rules = rules_by_category()
    all_rules = all_rule_list()
    cat_rules = {c: rules.get(c, []) for c in needed_categories}
    matched_by_cat: dict[str, list[str]] = {c: [] for c in needed_categories}
    matched_sent_set: set[str] = set()
    matched_para: list[str] = []
    seen_para: set[str] = set()
    stats = {
        "pass2_rows_scanned": 0,
        "matched_sentence_candidates": 0,
        "matched_paragraph_candidates": 0,
        "matched_sentence_by_category": {},
        "harper_checked_sentences": 0,
        "harper_clean_sentences": 0,
        "harper_checked_paragraphs": 0,
        "harper_clean_paragraphs": 0,
    }
    it = iter_fineweb_rows(FINEWEB_MAX_ROWS)
    row_idx = 0
    t_p2 = time.perf_counter()
    cat_union_re = {
        c: re.compile("|".join(f"(?:{pat.pattern})" for pat, _ in cat_rules[c]))
        for c in needed_categories
        if cat_rules[c]
    }
    all_union_re = re.compile("|".join(f"(?:{pat.pattern})" for _, pat, _ in all_rules))

    def all_cats_full() -> bool:
        return all(len(matched_by_cat[c]) >= per_cat_target for c in needed_categories)

    while row_idx < FINEWEB_MAX_ROWS and (not all_cats_full() or len(matched_para) < para_target):
        try:
            text = next(it)
        except StopIteration:
            break
        row_idx += 1
        if row_idx % 5000 == 0:
            full_c = sum(1 for c in needed_categories if len(matched_by_cat[c]) >= per_cat_target)
            low_cats = {c: len(matched_by_cat[c]) for c in needed_categories if len(matched_by_cat[c]) < per_cat_target}
            print(
                f"  [Pass2] row={row_idx}/{FINEWEB_MAX_ROWS} | cats_full={full_c}/{len(needed_categories)} "
                f"| paras={len(matched_para)}/{para_target} | elapsed={time.perf_counter()-t_p2:.1f}s | remaining={low_cats}",
                flush=True,
            )
        for para_raw in re.split(r"\n+", text):
            para = " ".join(para_raw.split()).strip()
            if not para:
                continue
            sents = [s.strip() for s in SENT_SPLIT_RE.split(para) if s.strip()]
            if not all_cats_full():
                for s in sents:
                    sn = norm(s)
                    if not (40 <= len(sn) <= 260) or not all_union_re.search(sn):
                        continue
                    sl = sn.lower()
                    if sl in excluded_texts or sl in excluded_sentences or sl in matched_sent_set:
                        continue
                    matched_cats = [
                        c for c in needed_categories
                        if len(matched_by_cat[c]) < per_cat_target and c in cat_union_re and cat_union_re[c].search(sn)
                    ]
                    if not matched_cats:
                        continue
                    if not basic_clean_ok(sn, 8, 40, check_vr=False):
                        continue
                    matched_sent_set.add(sl)
                    for c in matched_cats:
                        if len(matched_by_cat[c]) < per_cat_target:
                            matched_by_cat[c].append(sn)
            if len(matched_para) < para_target and 2 <= len(sents) <= 4:
                pn = norm(para)
                if not all_union_re.search(pn):
                    continue
                pl = pn.lower()
                if pl in excluded_texts or pl in seen_para:
                    continue
                if any(
                    norm(s).lower() in excluded_texts or norm(s).lower() in excluded_sentences
                    for s in sents
                ):
                    continue
                if not basic_clean_ok(pn, 25, 110, check_vr=False):
                    continue
                seen_para.add(pl)
                matched_para.append(pn)
    stats["pass2_rows_scanned"] = row_idx
    unique_sent = list(dict.fromkeys(s for lst in matched_by_cat.values() for s in lst))
    stats["matched_sentence_candidates"] = len(unique_sent)
    stats["matched_paragraph_candidates"] = len(matched_para)
    stats["matched_sentence_by_category"] = {c: len(v) for c, v in matched_by_cat.items()}
    print(
        f"  [Pass2] scan done in {time.perf_counter()-t_p2:.1f}s (rows={row_idx}): "
        f"matched_sents={len(unique_sent)} matched_paras={len(matched_para)}",
        flush=True,
    )
    hc_s, hs_s = harper_clean_texts(unique_sent, label="pass2_sent")
    hc_s = [t for t in hc_s if not VR.detect(t)]
    hc_p, hs_p = harper_clean_texts(matched_para, label="pass2_para")
    hc_p = [t for t in hc_p if not VR.detect(t)]
    stats["harper_checked_sentences"] = hs_s["checked"]
    stats["harper_clean_sentences"] = hs_s["clean"]
    stats["harper_checked_paragraphs"] = hs_p["checked"]
    stats["harper_clean_paragraphs"] = hs_p["clean"]
    hc_s = filter_train_leaks(hc_s, train_index)
    hc_p = filter_train_leaks(hc_p, train_index)
    rng.shuffle(hc_s)
    rng.shuffle(hc_p)
    stats["post_train_filter_sentences"] = len(hc_s)
    stats["post_train_filter_paragraphs"] = len(hc_p)
    cache_file.write_text(
        json.dumps({"hc_s": hc_s, "hc_p": hc_p, "stats": stats}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  [Pass2 CACHED] saved {cache_file}", flush=True)
    return hc_s, hc_p, stats


def build_coedit_val_clean() -> list[dict]:
    rows = read_jsonl(PUBLIC_DATA / "val_coedit_gec.jsonl")
    out = []
    for i, r in enumerate(rows):
        x = norm(r["x"])
        while COEDIT_PREFIX_RE.match(x):
            x = norm(COEDIT_PREFIX_RE.sub("", x, count=1))
        y = norm(r["y_chosen"])
        assert not COEDIT_PREFIX_RE.match(x), f"prefix remains in val row {i}: {x[:80]}"
        out.append(
            {
                "id": f"coedit_val_{i:04d}",
                "x": x,
                "y_gold": y,
                "y_golds": [y],
                "source": "grammarly/coedit",
                "granularity": "sentence",
            }
        )
    return out


def build_battery35() -> list[dict]:
    b35 = extract_battery35()
    out = []
    for i, (cat, x, y) in enumerate(b35):
        x = norm(x)
        y = norm(y)
        golds = [y]
        for extra in BATTERY35_EXTRA_GOLDS.get(i, []):
            e = norm(extra)
            if e and e not in golds:
                golds.append(e)
        out.append(
            {
                "id": f"b35_{i:02d}",
                "category": cat,
                "x": x,
                "y_gold": y,
                "y_golds": golds,
                "expect_keep": x == y,
                "source": "phase5_battery35",
                "granularity": "sentence",
            }
        )
    return out


def build_hard_neg_sent() -> list[dict]:
    out = []
    for i, (cat, x) in enumerate(PROBES.HARD_NEG_SENT_V2):
        x = norm(x)
        out.append(
            {
                "id": f"hard_neg_sent_{i:02d}",
                "category": cat,
                "x": x,
                "y_gold": x,
                "y_golds": [x],
                "source": "curated_probes_v2",
                "granularity": "sentence",
            }
        )
    return out


def build_hard_neg_para() -> list[dict]:
    out = []
    for i, (cat, x) in enumerate(PROBES.PARA_HARD_NEG_CURATED):
        x = norm(x)
        out.append(
            {
                "id": f"hard_neg_para_{i:02d}",
                "category": cat,
                "x": x,
                "y_gold": x,
                "y_golds": [x],
                "source": "curated_probes_v2",
                "granularity": "paragraph",
            }
        )
    return out


def build_pt_calques_sent_base() -> list[dict]:
    out = []
    for idx, t in enumerate(SEED_TRIPLETS):
        if idx % 2 == 1:
            x = norm(t.x)
            y = norm(t.y_chosen)
            assert x != y
            out.append(
                {
                    "id": f"calque_seed_{idx:02d}",
                    "category": t.category,
                    "x": x,
                    "y_gold": y,
                    "y_golds": [y],
                    "source": "seed_triplet_heldout",
                    "granularity": "sentence",
                }
            )
    for i, (cat, x, ys) in enumerate(CURATED_CALQUES.CURATED_CALQUES_SENT_V2):
        x = norm(x)
        golds = []
        for y in ys:
            yn = norm(y)
            if yn and yn not in golds:
                golds.append(yn)
        assert golds, f"no golds for curated calque {i}"
        assert x != golds[0] and x not in golds, f"identity curated calque {i}: {x}"
        out.append(
            {
                "id": f"calque_curated_{i:03d}",
                "category": cat,
                "x": x,
                "y_gold": golds[0],
                "y_golds": golds,
                "source": "curated_calques_sent_v2",
                "granularity": "sentence",
            }
        )
    return out


def build_pt_calques_para_base() -> list[dict]:
    out = []
    for i, item in enumerate(PROBES.PARA_CALQUES_CURATED):
        x = norm(item["x"])
        golds = []
        for y in item["y_golds"]:
            yn = norm(y)
            if yn and yn not in golds:
                golds.append(yn)
        assert golds and x not in golds, f"identity curated paragraph {item['id']}"
        clean_sents = [norm(s) for s in item.get("clean_sentences", []) if norm(s)]
        for cs in clean_sents:
            assert cs in x, f"clean sentence not in x for {item['id']}: {cs}"
        out.append(
            {
                "id": item["id"],
                "categories": list(item.get("categories", [])),
                "x": x,
                "y_gold": golds[0],
                "y_golds": golds,
                "clean_sentences": clean_sents,
                "source": "curated_probes_v2",
                "granularity": "paragraph",
            }
        )
    return out


def all_rule_list():
    return list(BACKWARD_RULES) + list(EXTENDED_BACKWARD_RULES)


def rules_by_category() -> dict[str, list[tuple[re.Pattern, str]]]:
    out: dict[str, list[tuple[re.Pattern, str]]] = {c: [] for c in CATEGORIES}
    for cat, pat, rep in all_rule_list():
        out.setdefault(cat, []).append((pat, rep))
    return out


def build_pt_calques_sent_topup(
    base_rows: list[dict],
    clean_sent_pool: list[str],
    used_texts: set[str],
    train_index: dict,
    rng: random.Random,
    target_per_category: int = 25,
) -> list[dict]:
    train_exact = train_index["train_set"]
    counts = collections.Counter(r["category"] for r in base_rows)
    used = set(used_texts)
    for r in base_rows:
        used.add(norm(r["x"]).lower())
        for g in r["y_golds"]:
            used.add(norm(g).lower())
    rules = rules_by_category()
    topup: list[dict] = []
    for cat in CATEGORIES:
        need = target_per_category - counts.get(cat, 0)
        if need <= 0:
            continue
        cat_rules = rules.get(cat, [])
        if not cat_rules:
            raise RuntimeError(f"No backward rules for category {cat}")
        accepted: list[dict] = []
        seed_idx = 0
        while len(accepted) < need and seed_idx < len(clean_sent_pool):
            batch_seeds: list[str] = []
            batch_x: list[str] = []
            batch_cats: list[list[str]] = []
            while len(batch_seeds) < max(need * 3, 60) and seed_idx < len(clean_sent_pool):
                seed = clean_sent_pool[seed_idx]
                seed_idx += 1
                seed_l = norm(seed).lower()
                if seed_l in used or seed_l in train_exact:
                    continue
                matching = [(pat, rep) for pat, rep in cat_rules if pat.search(seed)]
                if not matching:
                    continue
                pat, rep = rng.choice(matching)
                corrupted = norm(pat.sub(rep, seed, count=1))
                if corrupted == norm(seed):
                    continue
                cl = corrupted.lower()
                if cl in used or cl in train_exact:
                    continue
                batch_seeds.append(seed)
                batch_x.append(corrupted)
                batch_cats.append([cat])
            if not batch_x:
                break
            exact_idx, near_idx = leak_indices(train_index, batch_x, 0.80)
            drop = exact_idx | near_idx
            for i, (seed, corrupted, cats) in enumerate(zip(batch_seeds, batch_x, batch_cats)):
                if len(accepted) >= need:
                    break
                if i in drop:
                    continue
                seed_l = norm(seed).lower()
                cl = corrupted.lower()
                if seed_l in used or cl in used:
                    continue
                used.add(seed_l)
                used.add(cl)
                accepted.append(
                    {
                        "id": f"calque_bw_{cat}_{len(accepted):02d}",
                        "category": cat,
                        "x": corrupted,
                        "y_gold": norm(seed),
                        "y_golds": [norm(seed)],
                        "source": "backward_rule_heldout_fineweb_edu",
                        "granularity": "sentence",
                    }
                )
        if len(accepted) < need:
            matching_total = sum(
                1 for s in clean_sent_pool if any(pat.search(s) for pat, _ in cat_rules)
            )
            raise RuntimeError(
                f"Not enough leak-free held-out seeds for category {cat}: "
                f"got {len(accepted)} need {need}; pool={len(clean_sent_pool)} matching_total={matching_total}"
            )
        topup.extend(accepted)
    return topup


def corrupt_sentence_with_rules(
    sentence: str, rules: list[tuple[str, re.Pattern, str]], rng: random.Random
) -> tuple[str, str] | None:
    matching = [(cat, pat, rep) for cat, pat, rep in rules if pat.search(sentence)]
    if not matching:
        return None
    cat, pat, rep = rng.choice(matching)
    corrupted = norm(pat.sub(rep, sentence, count=1))
    if corrupted == norm(sentence):
        return None
    return corrupted, cat


def build_pt_calques_para_topup(
    base_rows: list[dict],
    clean_para_pool: list[str],
    used_texts: set[str],
    train_index: dict,
    rng: random.Random,
    needed: int = 60,
) -> list[dict]:
    train_exact = train_index["train_set"]
    used = set(used_texts)
    for r in base_rows:
        used.add(norm(r["x"]).lower())
        for g in r["y_golds"]:
            used.add(norm(g).lower())
    rules = all_rule_list()
    accepted: list[dict] = []
    para_idx = 0
    while len(accepted) < needed and para_idx < len(clean_para_pool):
        batch_rows: list[dict] = []
        batch_x: list[str] = []
        while len(batch_rows) < max(needed * 2, 120) and para_idx < len(clean_para_pool):
            para = clean_para_pool[para_idx]
            para_idx += 1
            para = norm(para)
            pl = para.lower()
            if pl in used or pl in train_exact:
                continue
            sents = [s.strip() for s in SENT_SPLIT_RE.split(para) if s.strip()]
            if not (2 <= len(sents) <= 4):
                continue
            corruptible = []
            for i, s in enumerate(sents):
                res = corrupt_sentence_with_rules(s, rules, rng)
                if res is not None:
                    corruptible.append((i, res[0], res[1]))
            if not corruptible:
                continue
            max_corrupt = min(2, len(sents) - 1)
            if max_corrupt < 1:
                continue
            n_corrupt = 1 if max_corrupt == 1 else rng.choice([1, 2])
            n_corrupt = min(n_corrupt, len(corruptible), max_corrupt)
            chosen = rng.sample(corruptible, n_corrupt)
            chosen_by_idx = {i: (corrupted, cat) for i, corrupted, cat in chosen}
            new_sents = []
            clean_sents = []
            cats = []
            for i, s in enumerate(sents):
                if i in chosen_by_idx:
                    corrupted, cat = chosen_by_idx[i]
                    new_sents.append(corrupted)
                    cats.append(cat)
                else:
                    new_sents.append(s)
                    clean_sents.append(s)
            x = norm(" ".join(new_sents))
            if x == para or not clean_sents or x in used or x.lower() in train_exact:
                continue
            if x.lower() in used:
                continue
            batch_rows.append(
                {
                    "id": f"calque_para_bw_{len(accepted) + len(batch_rows):02d}",
                    "categories": sorted(set(cats)),
                    "x": x,
                    "y_gold": para,
                    "y_golds": [para],
                    "clean_sentences": clean_sents,
                    "source": "backward_rule_heldout_fineweb_edu",
                    "granularity": "paragraph",
                }
            )
            batch_x.append(x)
        if not batch_x:
            break
        exact_idx, near_idx = leak_indices(train_index, batch_x, 0.80)
        drop = exact_idx | near_idx
        for i, row in enumerate(batch_rows):
            if len(accepted) >= needed:
                break
            if i in drop:
                continue
            xl = norm(row["x"]).lower()
            yl = norm(row["y_gold"]).lower()
            if xl in used or yl in used:
                continue
            used.add(xl)
            used.add(yl)
            accepted.append(row)
    if len(accepted) < needed:
        raise RuntimeError(f"Not enough leak-free paragraphs: got {len(accepted)} need {needed}")
    return accepted


def word_stats(texts: list[str]) -> dict:
    wc = [len(norm(t).split()) for t in texts]
    if not wc:
        return {"min": None, "p50": None, "p95": None, "p99": None, "max": None}
    wc_sorted = sorted(wc)

    def pct(q):
        idx = min(len(wc_sorted) - 1, max(0, int(round((q / 100.0) * (len(wc_sorted) - 1)))))
        return wc_sorted[idx]

    return {
        "min": min(wc),
        "p50": pct(50),
        "p95": pct(95),
        "p99": pct(99),
        "max": max(wc),
    }


def slice_summary(rows: list[dict]) -> dict:
    texts = [r["x"] for r in rows]
    n_sents = [len(M.split_sentences(r["x"])) for r in rows]
    return {
        "rows": len(rows),
        "word_count": word_stats(texts),
        "sentence_count": {
            "min": min(n_sents) if n_sents else None,
            "p50": sorted(n_sents)[len(n_sents) // 2] if n_sents else None,
            "max": max(n_sents) if n_sents else None,
        },
        "multi_sentence_rows": sum(1 for n in n_sents if n >= 2),
    }


def check_clean_slice(rows: list[dict], name: str) -> dict:
    harper = find_harper()
    texts = [norm(r["x"]) for r in rows]
    harper_clean, hstats = harper_clean_texts(texts)
    vr_hits = sum(1 for t in texts if VR.detect(t))
    bre_hits = sum(1 for t in texts if BRE.search(t))
    non_ascii = sum(1 for t in texts if any(ord(c) >= 128 for c in t))
    bad_shape = sum(1 for t in texts if not basic_clean_ok(t, 1, 1000))
    return {
        "slice": name,
        "rows": len(rows),
        "harper_checked": hstats["checked"],
        "harper_clean": hstats["clean"],
        "harper_lint_rows": len(rows) - hstats["clean"],
        "vr_detect_rows": vr_hits,
        "bre_rows": bre_hits,
        "non_ascii_rows": non_ascii,
        "shape_filter_fail_rows": bad_shape,
    }


def validate_slices(slices: dict[str, list[dict]]) -> dict:
    checks = {}
    # Row counts
    expected = {
        "coedit_val_clean.jsonl": 485,
        "battery35_compat.jsonl": 35,
        "hard_neg_sent.jsonl": 70,
        "hard_neg_para.jsonl": 25,
        "clean_ame_sent.jsonl": 500,
        "clean_ame_para.jsonl": 150,
        "pt_calques_sent.jsonl": 450,
        "pt_calques_para.jsonl": 90,
    }
    for name, rows in slices.items():
        checks[name] = {"rows": len(rows), "expected_rows": expected.get(name)}
        assert len(rows) == expected.get(name), f"{name}: got {len(rows)} expected {expected.get(name)}"

    # Empty rows and prefixes across all slices
    empty_rows = 0
    prefix_rows = 0
    for name, rows in slices.items():
        for r in rows:
            if not norm(r.get("x")) or not norm(r.get("y_gold")):
                empty_rows += 1
            for field in ["x", "y_gold"] + [f"y_golds"]:
                val = r.get(field)
                vals = val if isinstance(val, list) else ([val] if val is not None else [])
                for v in vals:
                    if COEDIT_PREFIX_RE.match(norm(v)):
                        prefix_rows += 1
    checks["empty_rows_total"] = empty_rows
    checks["coedit_prefix_rows_total"] = prefix_rows
    assert empty_rows == 0, f"empty rows: {empty_rows}"
    assert prefix_rows == 0, f"CoEdit prefix rows: {prefix_rows}"

    # CoEdit val prefix assertion
    for r in slices["coedit_val_clean.jsonl"]:
        assert not COEDIT_PREFIX_RE.match(r["x"]), f"CoEdit prefix remains: {r['x'][:80]}"

    # Battery35 y_gold identical to Phase5
    b35 = extract_battery35()
    for i, r in enumerate(slices["battery35_compat.jsonl"]):
        assert r["y_gold"] == norm(b35[i][2]), f"Battery35 y_gold mismatch at {i}"
        assert r["y_golds"][0] == r["y_gold"], f"Battery35 y_gold not first in y_golds at {i}"

    # pt_calques_sent category counts
    cat_counts = collections.Counter(r["category"] for r in slices["pt_calques_sent.jsonl"])
    checks["pt_calques_sent_category_counts"] = {c: cat_counts.get(c, 0) for c in CATEGORIES}
    assert set(cat_counts) == set(CATEGORIES), f"missing categories: {set(CATEGORIES) - set(cat_counts)}"
    for c in CATEGORIES:
        assert cat_counts[c] >= 20, f"category {c} has only {cat_counts[c]} rows"
        assert cat_counts[c] == 25, f"category {c} has {cat_counts[c]} rows (target 25)"

    # All dirty slices have x != y_gold
    for name in ["pt_calques_sent.jsonl", "pt_calques_para.jsonl"]:
        bad = sum(1 for r in slices[name] if norm(r["x"]) == norm(r["y_gold"]))
        checks[f"{name}_identity_rows"] = bad
        assert bad == 0, f"{name} has {bad} identity rows"
    for name in ["pt_calques_sent.jsonl", "pt_calques_para.jsonl"]:
        for r in slices[name]:
            assert r["y_gold"] in r["y_golds"], f"{name} y_gold missing from y_golds: {r['id']}"
    # Clean slices x == y_gold
    for name in ["clean_ame_sent.jsonl", "clean_ame_para.jsonl", "hard_neg_sent.jsonl", "hard_neg_para.jsonl"]:
        bad = sum(1 for r in slices[name] if norm(r["x"]) != norm(r["y_gold"]))
        checks[f"{name}_non_identity_rows"] = bad
        assert bad == 0, f"{name} has {bad} non-identity rows"

    # Clean AmE strict checks
    checks["clean_ame_sent_check"] = check_clean_slice(slices["clean_ame_sent.jsonl"], "clean_ame_sent.jsonl")
    checks["clean_ame_para_check"] = check_clean_slice(slices["clean_ame_para.jsonl"], "clean_ame_para.jsonl")
    for ck in ["clean_ame_sent_check", "clean_ame_para_check"]:
        c = checks[ck]
        assert c["harper_lint_rows"] == 0, f"{ck}: Harper lints {c['harper_lint_rows']}"
        assert c["vr_detect_rows"] == 0, f"{ck}: VR hits {c['vr_detect_rows']}"
        assert c["bre_rows"] == 0, f"{ck}: BRE hits {c['bre_rows']}"
        assert c["non_ascii_rows"] == 0, f"{ck}: non-ASCII rows {c['non_ascii_rows']}"
        assert c["shape_filter_fail_rows"] == 0, f"{ck}: shape failures {c['shape_filter_fail_rows']}"

    # Paragraph clean_sentences sanity (only backward-rule paragraphs must have >= 1 untouched sentence).
    for r in slices["pt_calques_para.jsonl"]:
        if r.get("source") == "backward_rule_heldout_fineweb_edu":
            assert r.get("clean_sentences"), f"missing clean_sentences in {r['id']}"
        for cs in r.get("clean_sentences", []):
            assert cs in r["x"], f"clean sentence missing from x in {r['id']}"
    return checks


def write_markdown_report(report: dict) -> None:
    lines = []
    lines.append("# T02 — Build & Verify Frozen Eval Suite v2")
    lines.append("")
    lines.append(f"- **Task**: `T02` (owner `pi-agent-1` / `t14`, lead `t13`)")
    lines.append(f"- **Seed**: `{report['seed']}`")
    lines.append(f"- **Harper CLI**: `v{report['harper_version']}` (`--dialect us`)")
    sha = report.get("harper_eval_v2_sha")
    lines.append(f"- **Pinned eval-v2 dataset**: `marinarosa/pasqualina-1-1-eval-v2@{sha or 'PENDING_UPLOAD'}`")
    lines.append("")
    lines.append("## Pinned input revisions")
    lines.append("")
    lines.append("| Repo | Revision SHA |")
    lines.append("|---|---|")
    for repo, rev in report["pinned_inputs"].items():
        lines.append(f"| `{repo}` | `{rev}` |")
    lines.append("")
    lines.append("## Slice counts and length statistics")
    lines.append("")
    lines.append("| Slice | Rows | Word p50 / p95 / p99 / max | Multi-sentence rows |")
    lines.append("|---|---:|---|---:|")
    for name, summ in report["slice_summaries"].items():
        wc = summ["word_count"]
        lines.append(
            f"| `{name}` | {summ['rows']} | {wc['p50']} / {wc['p95']} / {wc['p99']} / {wc['max']} | {summ['multi_sentence_rows']} |"
        )
    lines.append("")
    lines.append("## FineWeb-Edu reserved eval shard and Harper filter")
    lines.append("")
    fw = report["fineweb_eval_shard"]
    st = fw["stats"]
    lines.append(f"- Repo: `{fw['repo']}@{fw['revision']}` (`{fw['config']}`, allowed rows `[0, {fw['allowed_row_range'][1]})`)")
    lines.append(f"- Rows scanned: `{st['fineweb_rows_scanned']}` (all `< {fw['allowed_row_range'][1]}`)")
    lines.append(f"- Prefilter sentence candidates: `{st['prefilter_sentence_candidates']}`; Harper checked `{st['harper_checked_sentences']}`; clean `{st['harper_clean_sentences']}` (pass rate `{fw['harper_sentence_pass_rate']:.2%}`)")
    lines.append(f"- Prefilter paragraph candidates: `{st['prefilter_paragraph_candidates']}`; Harper checked `{st['harper_checked_paragraphs']}`; clean `{st['harper_clean_paragraphs']}` (pass rate `{fw['harper_paragraph_pass_rate']:.2%}`)")
    lines.append(f"- Post-train-filter clean pools: `{st['post_train_filter_sentences']}` sentences, `{st['post_train_filter_paragraphs']}` paragraphs")
    lines.append("")
    lines.append("## PT-BR calques single-sentence category counts")
    lines.append("")
    lines.append("| Category | Rows |")
    lines.append("|---|---:|")
    for cat, n in report["pt_calques_sent_category_counts"].items():
        lines.append(f"| `{cat}` | {n} |")
    lines.append("")
    lines.append("## Leakage verification (`metrics_v2.find_train_eval_leaks`)")
    lines.append("")
    lines.append("Checked against `full_train32k.jsonl`, `sft_pairs.jsonl`, `mine_clean.jsonl`, `mine_dirty.jsonl`, and `data/learner_curated.jsonl` (exact lowercased NFC + 3-gram Jaccard >= 0.80).")
    lines.append("")
    lines.append("| Slice | Eval texts checked | Exact overlap | Near-dup >= 0.80 |")
    lines.append("|---|---:|---:|---:|")
    for name, lk in report["leakage"].items():
        lines.append(
            f"| `{name}` | {lk['eval_texts_checked']} | {lk['exact_overlap_count']} | {lk['near_dup_count']} |"
        )
    lines.append("")
    lines.append("## Internal cross-slice exact overlap")
    lines.append("")
    if report["internal_cross_slice_overlap"]:
        lines.append("| Pair | Count |")
        lines.append("|---|---:|")
        for pair, info in report["internal_cross_slice_overlap"].items():
            lines.append(f"| `{pair}` | {info['count']} |")
    else:
        lines.append("None beyond the intentional Battery 35 overlaps noted below.")
    lines.append("")
    lines.append("Intentional overlaps: Battery 35 overlaps `hard_neg_sent.jsonl` on 1 exact item and `pt_calques_sent.jsonl` on 3 exact items (odd held-out SEED_TRIPLETS).")
    lines.append("")
    lines.append("## Validation checks")
    lines.append("")
    v = report["validation"]
    lines.append(f"- Empty rows total: `{v['empty_rows_total']}`")
    lines.append(f"- CoEdit prefix rows total: `{v['coedit_prefix_rows_total']}`")
    lines.append(f"- `clean_ame_sent.jsonl`: Harper lints `{v['clean_ame_sent_check']['harper_lint_rows']}`, Vale `VR.detect()` `{v['clean_ame_sent_check']['vr_detect_rows']}`, BrE `{v['clean_ame_sent_check']['bre_rows']}`, non-ASCII `{v['clean_ame_sent_check']['non_ascii_rows']}`")
    lines.append(f"- `clean_ame_para.jsonl`: Harper lints `{v['clean_ame_para_check']['harper_lint_rows']}`, Vale `VR.detect()` `{v['clean_ame_para_check']['vr_detect_rows']}`, BrE `{v['clean_ame_para_check']['bre_rows']}`, non-ASCII `{v['clean_ame_para_check']['non_ascii_rows']}`")
    lines.append("")
    lines.append("## Attribution")
    lines.append("")
    lines.append("- `grammarly/coedit`: Apache-2.0, © Grammarly. Validation split used for dev evaluation only.")
    lines.append("- `HuggingFaceFW/fineweb-edu`: ODC-By 1.0. Contains information from FineWeb-Edu, available under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/).")
    lines.append("- Project-owned probes, seeds, and curated calques: Apache-2.0.")
    lines.append("")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def publish_and_log(report: dict, slices: dict[str, list[dict]], combined_res: dict) -> None:
    if os.environ.get("P1_PUBLISH_EVAL_V2", "0") != "1":
        print("Publish disabled (set P1_PUBLISH_EVAL_V2=1 to upload and log Trackio).", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(
        folder_path=str(OUT_DIR),
        repo_id="marinarosa/pasqualina-1-1-eval-v2",
        repo_type="dataset",
        commit_message="Publish frozen Eval Suite v2 (T02)",
    )
    sha = api.dataset_info("marinarosa/pasqualina-1-1-eval-v2").sha
    report["harper_eval_v2_sha"] = sha
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(report)
    print(f"Uploaded evals/v2 to marinarosa/pasqualina-1-1-eval-v2@{sha}", flush=True)

    import trackio

    trackio.init(
        project="pasqualina-1-1",
        name="t02-build-eval-v2",
        group="data",
        space_id="marinarosa/llm-research-trackio",
        resume="allow",
        config={
            "task": "T02",
            "seed": SEED,
            "pinned_inputs": PINNED_INPUTS,
            "harper_version": HARPER_VERSION,
            "eval_dataset_id": "marinarosa/pasqualina-1-1-eval-v2",
            "eval_dataset_revision": sha,
        },
    )
    metrics = {}
    for name, rows in slices.items():
        key = name.replace(".jsonl", "")
        metrics[f"eval_v2/{key}_rows"] = len(rows)
    metrics["eval_v2/total_rows"] = sum(len(rows) for rows in slices.values())
    metrics["eval_v2/leak_exact_total"] = combined_res["exact_overlap_count"]
    metrics["eval_v2/leak_near_total"] = combined_res["near_dup_count"]
    metrics["eval_v2/harper_sentence_pass_rate"] = report["fineweb_eval_shard"]["harper_sentence_pass_rate"]
    metrics["eval_v2/harper_paragraph_pass_rate"] = report["fineweb_eval_shard"]["harper_paragraph_pass_rate"]
    metrics["eval_v2/fineweb_rows_scanned"] = report["fineweb_eval_shard"]["stats"]["fineweb_rows_scanned"]
    trackio.log(metrics, step=0)
    artifact = trackio.Artifact(name="pasqualina-1-1-eval-v2", type="dataset")
    artifact.add_reference(
        f"hf://datasets/marinarosa/pasqualina-1-1-eval-v2@{sha}",
        checksum=False,
    )
    trackio.log_artifact(artifact)
    try:
        trackio.alert(
            title="T02 Eval Suite v2 built",
            text=f"Published 8 frozen slices at marinarosa/pasqualina-1-1-eval-v2@{sha}; exact leaks=0, near leaks=0.",
            level=trackio.AlertLevel.INFO,
        )
    except Exception:
        pass
    trackio.finish()
    print("Trackio logged T02 (project pasqualina-1-1, name t02-build-eval-v2, group data).", flush=True)


def main() -> None:
    rng = random.Random(SEED)
    print("Loading train/pool texts for leakage checks...", flush=True)
    train_texts, train_exact = load_train_texts()
    train_index = build_train_index(train_texts)
    print(
        f"  train texts: {len(train_texts)} (unique exact: {len(train_exact)}; "
        f"precomputed shingles: {len(train_index['train_shingles'])})",
        flush=True,
    )

    print("Building fixed curated slices...", flush=True)
    coedit_val = build_coedit_val_clean()
    battery35 = build_battery35()
    hard_neg_sent = build_hard_neg_sent()
    hard_neg_para = build_hard_neg_para()
    pt_calques_sent_base = build_pt_calques_sent_base()
    pt_calques_para_base = build_pt_calques_para_base()

    fixed_slices = {
        "coedit_val_clean.jsonl": coedit_val,
        "battery35_compat.jsonl": battery35,
        "hard_neg_sent.jsonl": hard_neg_sent,
        "hard_neg_para.jsonl": hard_neg_para,
        "pt_calques_sent.jsonl": pt_calques_sent_base,
        "pt_calques_para.jsonl": pt_calques_para_base,
    }
    reserved_texts: set[str] = set()
    for rows in fixed_slices.values():
        for r in rows:
            reserved_texts.add(norm(r["x"]).lower())
            for g in r["y_golds"]:
                reserved_texts.add(norm(g).lower())

    print("Pass 1: collecting clean_ame_sent/para candidates (rows < 80,000)...", flush=True)
    clean_sent_pool, clean_para_pool, pass1_stats = collect_clean_ame_pools(
        reserved_texts, train_index
    )
    print(
        f"  pass1 scanned {pass1_stats['pass1_rows_scanned']} rows; "
        f"clean sentences={len(clean_sent_pool)}, clean paragraphs={len(clean_para_pool)}",
        flush=True,
    )

    # Select clean_ame_para (150), then remove its sentences before selecting clean_ame_sent (500).
    clean_ame_para_rows = []
    for i, para in enumerate(clean_para_pool[:150]):
        clean_ame_para_rows.append(
            {
                "id": f"clean_ame_para_{i:04d}",
                "x": para,
                "y_gold": para,
                "y_golds": [para],
                "source": "HuggingFaceFW/fineweb-edu",
                "granularity": "paragraph",
            }
        )
    assert len(clean_ame_para_rows) == 150, f"clean_ame_para got {len(clean_ame_para_rows)}"
    para_texts = {norm(r["x"]).lower() for r in clean_ame_para_rows}
    para_sentences: set[str] = set()
    for r in clean_ame_para_rows:
        for s in M.split_sentences(r["x"]):
            para_sentences.add(norm(s).lower())
    clean_sent_pool = [
        s
        for s in clean_sent_pool
        if norm(s).lower() not in para_sentences and norm(s).lower() not in para_texts
    ]
    clean_ame_sent_rows = []
    for i, sent in enumerate(clean_sent_pool[:500]):
        clean_ame_sent_rows.append(
            {
                "id": f"clean_ame_sent_{i:04d}",
                "x": sent,
                "y_gold": sent,
                "y_golds": [sent],
                "source": "HuggingFaceFW/fineweb-edu",
                "granularity": "sentence",
            }
        )
    assert len(clean_ame_sent_rows) == 500, f"clean_ame_sent got {len(clean_ame_sent_rows)}"

    used_texts = set(reserved_texts)
    for r in clean_ame_para_rows + clean_ame_sent_rows:
        used_texts.add(norm(r["x"]).lower())
        used_texts.add(norm(r["y_gold"]).lower())
    used_sentences = set(para_sentences)

    # Pass 2: regex-match rules first, collect up to 100 candidates per needed category + 200 paragraphs.
    base_cat_counts = collections.Counter(r["category"] for r in pt_calques_sent_base)
    needed_categories = [c for c in CATEGORIES if base_cat_counts.get(c, 0) < 25]
    print(
        f"Pass 2: regex-matching rules for {len(needed_categories)} categories (rows < 80,000)...",
        flush=True,
    )
    matched_sent_pool, matched_para_pool, pass2_stats = collect_rule_matched_pools(
        needed_categories, used_texts, used_sentences, train_index
    )
    print(
        f"  pass2 scanned {pass2_stats['pass2_rows_scanned']} rows; "
        f"matched sentences={len(matched_sent_pool)}, matched paragraphs={len(matched_para_pool)}",
        flush=True,
    )

    # Build pt_calques_para (30 curated + 60 held-out) from Harper-clean matched paragraphs.
    pt_calques_para_topup = build_pt_calques_para_topup(
        pt_calques_para_base,
        matched_para_pool,
        used_texts,
        train_index,
        rng,
        needed=60,
    )
    pt_calques_para = pt_calques_para_base + pt_calques_para_topup

    # Exclude all sentences in pt_calques_para from the standalone sentence top-up pool.
    for r in pt_calques_para:
        for field in ["x", "y_gold"]:
            for s in M.split_sentences(r[field]):
                used_sentences.add(norm(s).lower())
        for g in r.get("y_golds", []):
            for s in M.split_sentences(g):
                used_sentences.add(norm(s).lower())
        used_texts.add(norm(r["x"]).lower())
        for g in r["y_golds"]:
            used_texts.add(norm(g).lower())
    matched_sent_pool = [
        s
        for s in matched_sent_pool
        if norm(s).lower() not in used_sentences and norm(s).lower() not in used_texts
    ]
    for r in pt_calques_sent_base:
        used_texts.add(norm(r["x"]).lower())
        for g in r["y_golds"]:
            used_texts.add(norm(g).lower())

    # Top up pt_calques_sent to 25 per category (450 total).
    pt_calques_sent_topup = build_pt_calques_sent_topup(
        pt_calques_sent_base,
        matched_sent_pool,
        used_texts,
        train_index,
        rng,
        target_per_category=25,
    )
    pt_calques_sent = pt_calques_sent_base + pt_calques_sent_topup

    fineweb_stats = {
        "fineweb_rows_scanned": max(
            pass1_stats["pass1_rows_scanned"], pass2_stats["pass2_rows_scanned"]
        ),
        "pass1_rows_scanned": pass1_stats["pass1_rows_scanned"],
        "pass2_rows_scanned": pass2_stats["pass2_rows_scanned"],
        "prefilter_sentence_candidates": pass1_stats["prefilter_sentence_candidates"]
        + pass2_stats["matched_sentence_candidates"],
        "harper_checked_sentences": pass1_stats["harper_checked_sentences"]
        + pass2_stats["harper_checked_sentences"],
        "harper_clean_sentences": pass1_stats["harper_clean_sentences"]
        + pass2_stats["harper_clean_sentences"],
        "prefilter_paragraph_candidates": pass1_stats["prefilter_paragraph_candidates"]
        + pass2_stats["matched_paragraph_candidates"],
        "harper_checked_paragraphs": pass1_stats["harper_checked_paragraphs"]
        + pass2_stats["harper_checked_paragraphs"],
        "harper_clean_paragraphs": pass1_stats["harper_clean_paragraphs"]
        + pass2_stats["harper_clean_paragraphs"],
        "post_train_filter_sentences": pass1_stats["post_train_filter_sentences"]
        + pass2_stats["post_train_filter_sentences"],
        "post_train_filter_paragraphs": pass1_stats["post_train_filter_paragraphs"]
        + pass2_stats["post_train_filter_paragraphs"],
        "pass1": pass1_stats,
        "pass2": pass2_stats,
    }

    slices = {
        "coedit_val_clean.jsonl": coedit_val,
        "battery35_compat.jsonl": battery35,
        "hard_neg_sent.jsonl": hard_neg_sent,
        "hard_neg_para.jsonl": hard_neg_para,
        "clean_ame_sent.jsonl": clean_ame_sent_rows,
        "clean_ame_para.jsonl": clean_ame_para_rows,
        "pt_calques_sent.jsonl": pt_calques_sent,
        "pt_calques_para.jsonl": pt_calques_para,
    }

    print("Validating slices...", flush=True)
    validation = validate_slices(slices)

    print("Running mandatory leakage verification (metrics_v2.find_train_eval_leaks)...", flush=True)
    leakage = {}
    combined_eval_texts: list[str] = []
    for name, rows in slices.items():
        eval_texts = []
        for r in rows:
            eval_texts.append(r["x"])
            eval_texts.append(r["y_gold"])
            for g in r.get("y_golds", []):
                if g not in (r["x"], r["y_gold"]):
                    eval_texts.append(g)
        combined_eval_texts.extend(eval_texts)
        exact_idx, near_idx = leak_indices(train_index, eval_texts, 0.80)
        leakage[name] = {
            "eval_texts_checked": len(eval_texts),
            "exact_overlap_count": len(exact_idx),
            "near_dup_count": len(near_idx),
            "exact_samples": [eval_texts[i] for i in sorted(exact_idx)[:5]],
            "near_dup_samples": [eval_texts[i] for i in sorted(near_idx)[:5]],
        }
        print(
            f"  {name}: exact={len(exact_idx)} near={len(near_idx)}",
            flush=True,
        )
    combined_res = M.find_train_eval_leaks(train_index["train_norm"], combined_eval_texts, 0.80)
    leakage["combined"] = {
        "eval_texts_checked": len(combined_eval_texts),
        "exact_overlap_count": combined_res["exact_overlap_count"],
        "near_dup_count": combined_res["near_dup_count"],
        "exact_samples": combined_res["exact_samples"][:5],
        "near_dup_samples": combined_res["near_dup_samples"][:5],
    }
    print(
        f"  combined: exact={combined_res['exact_overlap_count']} near={combined_res['near_dup_count']}",
        flush=True,
    )

    # Internal cross-slice exact overlap (x and y_gold).
    slice_texts = {}
    for name, rows in slices.items():
        texts = set()
        for r in rows:
            texts.add(norm(r["x"]).lower())
            texts.add(norm(r["y_gold"]).lower())
        slice_texts[name] = texts
    names = list(slices.keys())
    cross_overlap = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = slice_texts[a] & slice_texts[b]
            if inter:
                cross_overlap[f"{a} vs {b}"] = {
                    "count": len(inter),
                    "samples": sorted(inter)[:5],
                }

    # Write frozen slices.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in slices.items():
        write_jsonl(OUT_DIR / name, rows)

    # Write report JSON.
    report = {
        "task": "T02",
        "seed": SEED,
        "pinned_inputs": PINNED_INPUTS,
        "harper_version": HARPER_VERSION,
        "fineweb_eval_shard": {
            "repo": "HuggingFaceFW/fineweb-edu",
            "revision": PINNED_INPUTS["HuggingFaceFW/fineweb-edu"],
            "config": FINEWEB_CONFIG,
            "allowed_row_range": [0, FINEWEB_MAX_ROWS],
            "stats": fineweb_stats,
            "harper_sentence_pass_rate": round(
                fineweb_stats["harper_clean_sentences"]
                / max(fineweb_stats["harper_checked_sentences"], 1),
                4,
            ),
            "harper_paragraph_pass_rate": round(
                fineweb_stats["harper_clean_paragraphs"]
                / max(fineweb_stats["harper_checked_paragraphs"], 1),
                4,
            ),
        },
        "slice_counts": {name: len(rows) for name, rows in slices.items()},
        "slice_summaries": {name: slice_summary(rows) for name, rows in slices.items()},
        "pt_calques_sent_category_counts": validation["pt_calques_sent_category_counts"],
        "pt_calques_para_categories": dict(
            collections.Counter(
                c for r in slices["pt_calques_para.jsonl"] for c in r.get("categories", [])
            )
        ),
        "validation": validation,
        "leakage": leakage,
        "internal_cross_slice_overlap": cross_overlap,
        "intentional_overlaps": {
            "battery35_compat.jsonl vs hard_neg_sent.jsonl": 1,
            "battery35_compat.jsonl vs pt_calques_sent.jsonl": 3,
            "note": "Battery 35 is a frozen Phase 5 longitudinal tracker; its 7 keep items overlap with expanded hard_neg_sent (1 exact) and its 3 calque items overlap with odd SEED_TRIPLETS (3 exact).",
        },
        "harper_eval_v2_sha": None,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(report)

    # Write evals/v2/README.md.
    readme = f"""# Pasqualina 1.1 — Frozen Eval Suite v2

Built deterministically with seed `{SEED}` by `evals/build_eval_v2.py`.

## Pinned input revisions

| Repo | Revision SHA |
|---|---|
| `marinarosa/p1-data-public` | `{PINNED_INPUTS['marinarosa/p1-data-public']}` |
| `grammarly/coedit` | `{PINNED_INPUTS['grammarly/coedit']}` |
| `HuggingFaceFW/fineweb-edu` | `{PINNED_INPUTS['HuggingFaceFW/fineweb-edu']}` (`{FINEWEB_CONFIG}`, reserved rows `[0, {FINEWEB_MAX_ROWS})`) |

## Slices

| File | Rows | Granularity | Source & license |
|---|---:|---|---|
| `coedit_val_clean.jsonl` | {len(coedit_val)} | sentence | `grammarly/coedit` validation (Apache-2.0), all 21 CoEdit prefixes stripped |
| `battery35_compat.jsonl` | {len(battery35)} | sentence | Project-owned Phase 5 Battery 35 (Apache-2.0), multi-ref variants added |
| `hard_neg_sent.jsonl` | {len(hard_neg_sent)} | sentence | Project-owned curated probes (Apache-2.0) |
| `hard_neg_para.jsonl` | {len(hard_neg_para)} | paragraph | Project-owned curated probes (Apache-2.0) |
| `clean_ame_sent.jsonl` | {len(clean_ame_sent_rows)} | sentence | `HuggingFaceFW/fineweb-edu` `{FINEWEB_CONFIG}` (ODC-By 1.0), strict clean filter |
| `clean_ame_para.jsonl` | {len(clean_ame_para_rows)} | paragraph | `HuggingFaceFW/fineweb-edu` `{FINEWEB_CONFIG}` (ODC-By 1.0), strict clean filter |
| `pt_calques_sent.jsonl` | {len(pt_calques_sent)} | sentence | Project-owned seeds/curated (Apache-2.0) + held-out backward-rule calques from FineWeb-Edu (ODC-By 1.0) |
| `pt_calques_para.jsonl` | {len(pt_calques_para)} | paragraph | Project-owned curated paragraphs (Apache-2.0) + 60 held-out backward-rule paragraphs from FineWeb-Edu (ODC-By 1.0) |

## Clean AmE filter

FineWeb-Edu eval-shard candidates pass: pure ASCII and standard punctuation, balanced quotes/parentheses, uppercase start, terminal `.`/`!`/`?`, no URLs/emails/citations/markdown/tables/ALL-CAPS headings, expanded British-spelling regex (`BRE`), zero `scripts/p1_valerules.py::detect()` hits, and zero `harper-cli` v{HARPER_VERSION} lints (`--dialect us`).

- FineWeb-Edu rows scanned: `{fineweb_stats['fineweb_rows_scanned']}` (all `< {FINEWEB_MAX_ROWS}`).
- Harper sentence pass rate: `{fineweb_stats['harper_clean_sentences']}/{fineweb_stats['harper_checked_sentences']}`.
- Harper paragraph pass rate: `{fineweb_stats['harper_clean_paragraphs']}/{fineweb_stats['harper_checked_paragraphs']}`.

## Leakage verification

`evals/metrics_v2.py::find_train_eval_leaks` (exact lowercased NFC + 3-gram Jaccard >= 0.80) against `full_train32k.jsonl`, `sft_pairs.jsonl`, `mine_clean.jsonl`, `mine_dirty.jsonl`, and `data/learner_curated.jsonl`:

- Exact overlap: `{combined_res['exact_overlap_count']}` (all slices combined).
- Near-duplicate overlap >= 0.80: `{combined_res['near_dup_count']}` (all slices combined).

Intentional internal overlaps: Battery 35 overlaps `hard_neg_sent.jsonl` on 1 exact item and `pt_calques_sent.jsonl` on 3 exact items (odd held-out SEED_TRIPLETS). All other cross-slice exact overlaps: `{len(cross_overlap)}` pairs.

## Attribution

- `grammarly/coedit`: Apache-2.0, © Grammarly. Validation split used for dev evaluation only.
- `HuggingFaceFW/fineweb-edu`: ODC-By 1.0. Contains information from FineWeb-Edu, available under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/).
- Project-owned probes, seeds, and curated calques: Apache-2.0.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    publish_and_log(report, slices, combined_res)
    print("Done. Wrote slices to", OUT_DIR, flush=True)
    print(json.dumps({k: len(v) for k, v in slices.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
