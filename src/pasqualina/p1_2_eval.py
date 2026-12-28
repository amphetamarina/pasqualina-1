"""Unified Eval Suite v2 + v2.1 (Paired Twins + Pre-2022 OOD + Aggregate Chat) harness for Pasqualina 1.2.

Designed to be imported from Colab notebooks (00..05) so every baseline, ablation,
grafting sweep, and final promotion gate computes identical, reproducible metrics.
"""

from __future__ import annotations

import json
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable

from pasqualina.guards import (
    DIGIT_RE,
    mask_tokens,
    normalize_case_paragraph,
    restore_case_paragraph,
    strip_role,
    unmask_tokens,
)

SYSTEM_PROMPT_V11 = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)
CHAT_TEMPLATE_V11 = (
    "{{ bos_token }}{%- for m in messages %}{{ m['role'] + ': ' + m['content'] + '\n' }}{%- endfor %}"
)

SLICE_MAP_V2 = {
    "coedit_val": "coedit_val_clean.jsonl",
    "pt_calques_sent": "pt_calques_sent.jsonl",
    "clean_ame_sent": "clean_ame_sent.jsonl",
    "hard_neg_sent": "hard_neg_sent.jsonl",
    "battery35": "battery35_compat.jsonl",
    "pt_calques_para": "pt_calques_para.jsonl",
    "clean_ame_para": "clean_ame_para.jsonl",
    "hard_neg_para": "hard_neg_para.jsonl",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(s: str | None) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def _word_edit_dist(a: str, b: str) -> int:
    wa, wb = a.split(), b.split()
    if wa == wb:
        return 0
    if len(wa) < len(wb):
        wa, wb = wb, wa
    prev = list(range(len(wb) + 1))
    for ta in wa:
        cur = [prev[0] + 1]
        for j, tb in enumerate(wb, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ta != tb)))
        prev = cur
    return prev[-1]


def _char_change_pct(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 100.0 * prev[-1] / max(len(a), len(b), 1)


def make_hf_guarded_runner(
    model: Any,
    tokenizer: Any,
    *,
    system_prompt: str = SYSTEM_PROMPT_V11,
    batch_size: int = 32,
    max_input_length: int = 768,
    max_new_tokens: int = 384,
) -> Callable[[list[str]], list[str]]:
    """Return a batched greedy guarded inference callable `texts -> edited_texts`."""
    import torch

    tokenizer.chat_template = CHAT_TEMPLATE_V11
    if tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        tokenizer.pad_token = tokenizer.bos_token
    tokenizer.padding_side = "left"
    eos_ids = model.config.eos_token_id

    def run_raw_batch(texts: list[str]) -> list[str]:
        if not texts:
            return []
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": x}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for x in texts
        ]
        outs: list[str] = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
                add_special_tokens=False,
            ).to(model.device)
            plen = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=1.0,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for j in range(gen.shape[0]):
                outs.append(norm(tokenizer.decode(gen[j, plen:], skip_special_tokens=True)))
        return outs

    def run_guarded_batch(texts: list[str]) -> list[str]:
        prepped, meta = [], []
        for t in texts:
            src = norm(t)
            masked, tokens = mask_tokens(src)
            normed, caps_flags, whole_caps = normalize_case_paragraph(masked)
            prepped.append(normed)
            meta.append((src, tokens, caps_flags, whole_caps))
        raw_outs = run_raw_batch(prepped)
        final: list[str] = []
        for raw, (src, tokens, caps_flags, whole_caps) in zip(raw_outs, meta):
            if not src:
                final.append(src)
                continue
            out = strip_role(norm(raw))
            out = restore_case_paragraph(out, caps_flags, whole_caps)
            out = unmask_tokens(out, tokens)
            if not out or sorted(DIGIT_RE.findall(src)) != sorted(DIGIT_RE.findall(out)):
                out = src
            final.append(norm(out))
        return final

    return run_guarded_batch


def score_paired_twins(
    annotator: Any,
    metrics_mod: Any,
    twins: list[dict[str, Any]],
    dirty_outs: list[str],
    clean_outs: list[str],
) -> dict[str, Any]:
    """Score Paired Minimal-Pair Twins.

    A pair passes (`twin_pass=True`) iff:
      1. `clean_out == norm(x_clean)` (zero false edit on the clean twin), AND
      2. `dirty_out` achieves multi-ref ERRANT F0.5 == 100.0 (or exact match in `y_dirty_golds`).
    """
    n = len(twins)
    dirty_xs = [t["x_dirty"] for t in twins]
    dirty_gs = [t["y_dirty_golds"] for t in twins]
    clean_xs = [t["x_clean"] for t in twins]

    dirty_errant = metrics_mod.score_errant_multiref(annotator, dirty_xs, dirty_gs, dirty_outs)
    both_pass = 0
    dirty_pass_cnt = 0
    clean_pass_cnt = 0
    by_gran: dict[str, list[int]] = {}
    by_cat: dict[str, list[int]] = {}
    failures: list[dict[str, Any]] = []

    for row, d_out, c_out in zip(twins, dirty_outs, clean_outs):
        d_out_n = norm(d_out)
        c_out_n = norm(c_out)
        golds_n = [norm(g) for g in row["y_dirty_golds"]]
        c_ok = c_out_n == norm(row["x_clean"])
        if d_out_n in golds_n:
            d_ok = True
        else:
            item_res = metrics_mod.score_errant_multiref(
                annotator, [row["x_dirty"]], [row["y_dirty_golds"]], [d_out_n]
            )
            d_ok = item_res["F0.5"] >= 99.99

        if d_ok:
            dirty_pass_cnt += 1
        if c_ok:
            clean_pass_cnt += 1
        p_ok = int(d_ok and c_ok)
        both_pass += p_ok

        gran = row.get("granularity", "sentence")
        cat = row.get("category", "unknown")
        by_gran.setdefault(gran, []).append(p_ok)
        by_cat.setdefault(cat, []).append(p_ok)

        if not p_ok and len(failures) < 30:
            failures.append(
                {
                    "pair_id": row["pair_id"],
                    "category": cat,
                    "granularity": gran,
                    "trigger": row.get("trigger", ""),
                    "dirty_ok": d_ok,
                    "clean_ok": c_ok,
                    "x_dirty": row["x_dirty"],
                    "dirty_out": d_out_n,
                    "y_dirty_gold0": golds_n[0],
                    "x_clean": row["x_clean"],
                    "clean_out": c_out_n,
                }
            )

    return {
        "n_pairs": n,
        "paired_twin_accuracy_pct": round(100.0 * both_pass / max(n, 1), 2),
        "both_pass": both_pass,
        "dirty_pass_pct": round(100.0 * dirty_pass_cnt / max(n, 1), 2),
        "dirty_errant": dirty_errant,
        "clean_pass_pct": round(100.0 * clean_pass_cnt / max(n, 1), 2),
        "clean_fpr_pct": round(100.0 * (n - clean_pass_cnt) / max(n, 1), 2),
        "by_granularity": {
            k: {"n": len(v), "twin_acc_pct": round(100.0 * sum(v) / max(len(v), 1), 2)}
            for k, v in sorted(by_gran.items())
        },
        "by_category": {
            k: {"n": len(v), "twin_acc_pct": round(100.0 * sum(v) / max(len(v), 1), 2)}
            for k, v in sorted(by_cat.items())
        },
        "sample_failures": failures,
    }


def summarize_unlabeled_ood(
    metrics_mod: Any, srcs: list[str], hyps: list[str]
) -> dict[str, Any]:
    """Summarize surgicality, edit distance, and safety metrics on unlabeled OOD text."""
    import numpy as np

    n = len(srcs)
    edited = 0
    w_dists: list[int] = []
    c_pcts: list[float] = []
    len_ratios: list[float] = []
    surgical_1_2 = 0
    moderate_3_5 = 0
    heavy_gt20 = 0
    for s_raw, h_raw in zip(srcs, hyps):
        s, h = norm(s_raw), norm(h_raw)
        ws = max(len(s.split()), 1)
        len_ratios.append(len(h.split()) / ws)
        if h != s:
            edited += 1
            wd = _word_edit_dist(s, h)
            cp = _char_change_pct(s, h)
            w_dists.append(wd)
            c_pcts.append(cp)
            if wd <= 2:
                surgical_1_2 += 1
            elif wd <= 5:
                moderate_3_5 += 1
            if cp > 20.0:
                heavy_gt20 += 1

    return {
        "n": n,
        "edited_count": edited,
        "edit_rate_pct": round(100.0 * edited / max(n, 1), 2),
        "median_word_dist_when_edited": round(float(np.median(w_dists)), 2) if w_dists else 0.0,
        "p95_word_dist_when_edited": round(float(np.percentile(w_dists, 95)), 2) if w_dists else 0.0,
        "median_char_change_pct_when_edited": round(float(np.median(c_pcts)), 2) if c_pcts else 0.0,
        "p95_char_change_pct_when_edited": round(float(np.percentile(c_pcts, 95)), 2) if c_pcts else 0.0,
        "surgical_1_2_word_edits": surgical_1_2,
        "moderate_3_5_word_edits": moderate_3_5,
        "heavy_gt20pct_rewrites": heavy_gt20,
        "len_ratio_p05": round(float(np.percentile(len_ratios, 5)), 3) if len_ratios else 1.0,
        "len_ratio_p50": round(float(np.percentile(len_ratios, 50)), 3) if len_ratios else 1.0,
        "len_ratio_p95": round(float(np.percentile(len_ratios, 95)), 3) if len_ratios else 1.0,
        "regression_checks": metrics_mod.score_regression_checks(srcs, hyps),
    }


def extract_conversations_ood_samples(
    conv_path: Path,
    *,
    seed: int = 42,
    n_short: int = 300,
    n_para: int = 100,
) -> tuple[list[str], list[str], dict[str, int]]:
    """Deterministically extract English user messages from private ChatGPT/Claude conversations.json.

    PRIVACY CONTRACT: Never print, log, or save returned texts to disk or Trackio.
    """
    raw = json.loads(conv_path.read_text(encoding="utf-8"))
    total_convs = len(raw) if isinstance(raw, list) else 0
    all_msgs: list[str] = []

    def _collect_text(obj: Any) -> None:
        if isinstance(obj, dict):
            # ChatGPT export format (`mapping`)
            if "mapping" in obj and isinstance(obj["mapping"], dict):
                for node in obj["mapping"].values():
                    msg = (node or {}).get("message") or {}
                    if (msg.get("author") or {}).get("role") == "user":
                        parts = (msg.get("content") or {}).get("parts") or []
                        txt = " ".join(p for p in parts if isinstance(p, str)).strip()
                        if txt:
                            all_msgs.append(txt)
                return
            # Claude export format (`chat_messages`)
            if "chat_messages" in obj and isinstance(obj["chat_messages"], list):
                for m in obj["chat_messages"]:
                    if m.get("sender") in ("human", "user"):
                        txt = (m.get("text") or "").strip()
                        if txt:
                            all_msgs.append(txt)
                return

    if isinstance(raw, list):
        for conv in raw:
            _collect_text(conv)

    pt_markers = re.compile(r"\b(?:você|não|para|com|isso|aqui|também|então|muito|porque|como|mais|está)\b", re.I)
    en_markers = re.compile(r"\b(?:the|and|that|have|for|with|this|but|from|they|would|there|what|about|which|when|make|can|like|just|know|take|into|your|some|could|them)\b", re.I)

    short_elig: list[str] = []
    para_elig: list[str] = []
    seen: set[str] = set()
    for m in all_msgs:
        s = re.sub(r"\s+", " ", norm(m))
        if not s or s in seen:
            continue
        if "```" in s or len(s) < 25 or len(s) > 900:
            continue
        words = s.split()
        if len(words) < 6 or len(words) > 160:
            continue
        # Basic English prose filter (skip Portuguese messages & code dumps)
        if len(pt_markers.findall(s)) >= 2:
            continue
        if len(en_markers.findall(s)) < 2:
            continue
        alpha = sum(c.isalpha() for c in s)
        if alpha / max(len(s), 1) < 0.65:
            continue
        seen.add(s)
        n_sents = len([p for p in re.split(r"(?<=[.!?])\s+", s) if p.strip()])
        if n_sents >= 2 and len(words) >= 20:
            para_elig.append(s)
        elif len(words) <= 60:
            short_elig.append(s)

    rng = random.Random(seed)
    rng.shuffle(short_elig)
    rng.shuffle(para_elig)
    meta = {
        "total_conversations": total_convs,
        "total_human_messages": len(all_msgs),
        "eligible_english_short": len(short_elig),
        "eligible_english_para": len(para_elig),
        "sampled_short": min(n_short, len(short_elig)),
        "sampled_para": min(n_para, len(para_elig)),
    }
    return short_elig[:n_short], para_elig[:n_para], meta


def evaluate_full_suite_v2_1(
    run_guarded_batch: Callable[[list[str]], list[str]],
    annotator: Any,
    metrics_mod: Any,
    eval_v2_dir: Path,
    paired_twins: list[dict[str, Any]],
    *,
    run_name: str,
    br_ood_sent: list[dict[str, Any]] | None = None,
    br_ood_para: list[dict[str, Any]] | None = None,
    br_ood_probes: list[dict[str, Any]] | None = None,
    marina_12: list[dict[str, Any]] | None = None,
    conv_short: list[str] | None = None,
    conv_para: list[str] | None = None,
    smoke_limit: int | None = None,
) -> dict[str, Any]:
    """Run complete Eval Suite v2 + v2.1 (Paired Twins + Pre-2022 OOD + Chat aggregate)."""
    t0 = time.perf_counter()

    def _cap(items: list) -> list:
        return items[:smoke_limit] if smoke_limit else items

    def _golds(row: dict) -> list[str]:
        return list(row["y_golds"]) if row.get("y_golds") else [row.get("y_gold") or row["x"]]

    slices = {k: _cap(load_jsonl(eval_v2_dir / fn)) for k, fn in SLICE_MAP_V2.items()}
    report: dict[str, Any] = {"run_name": run_name}

    # 1. CoEdit val
    co_xs = [r["x"] for r in slices["coedit_val"]]
    co_out = run_guarded_batch(co_xs)
    report["coedit_val"] = metrics_mod.score_errant_multiref(
        annotator, co_xs, [_golds(r) for r in slices["coedit_val"]], co_out
    )
    report["coedit_val_reg"] = metrics_mod.score_regression_checks(co_xs, co_out)

    # 2. PT-BR Sent + per-category
    pts_xs = [r["x"] for r in slices["pt_calques_sent"]]
    pts_out = run_guarded_batch(pts_xs)
    report["pt_calques_sent"] = metrics_mod.score_errant_multiref(
        annotator, pts_xs, [_golds(r) for r in slices["pt_calques_sent"]], pts_out
    )
    by_cat: dict[str, list[int]] = {}
    for idx, r in enumerate(slices["pt_calques_sent"]):
        by_cat.setdefault(r.get("category", "unknown"), []).append(idx)
    cat_scores = {}
    for cat, idxs in sorted(by_cat.items()):
        cat_scores[cat] = metrics_mod.score_errant_multiref(
            annotator,
            [pts_xs[i] for i in idxs],
            [_golds(slices["pt_calques_sent"][i]) for i in idxs],
            [pts_out[i] for i in idxs],
        )
    report["pt_calques_sent_by_cat"] = cat_scores
    report["pt_sent_macro_f05"] = round(
        sum(v["F0.5"] for v in cat_scores.values()) / max(len(cat_scores), 1), 2
    )
    report["pt_sent_min_cat_f05"] = round(min((v["F0.5"] for v in cat_scores.values()), default=0.0), 2)

    # 3. Clean AmE Sent FPR & Hard-Neg Sent FPR
    cs_xs = [r["x"] for r in slices["clean_ame_sent"]]
    cs_out = run_guarded_batch(cs_xs)
    report["clean_ame_sent_fpr"] = round(
        100.0 * sum(norm(o) != norm(x) for x, o in zip(cs_xs, cs_out)) / max(len(cs_xs), 1), 2
    )
    hns_xs = [r["x"] for r in slices["hard_neg_sent"]]
    hns_out = run_guarded_batch(hns_xs)
    report["hard_neg_sent_fpr"] = round(
        100.0 * sum(norm(o) != norm(x) for x, o in zip(hns_xs, hns_out)) / max(len(hns_xs), 1), 2
    )

    # 4. Battery 35
    b35_xs = [r["x"] for r in slices["battery35"]]
    b35_out = run_guarded_batch(b35_xs)
    b35_strict = sum(norm(o) == norm(r["y_gold"]) for r, o in zip(slices["battery35"], b35_out))
    b35_multi = sum(norm(o) in [norm(g) for g in _golds(r)] for r, o in zip(slices["battery35"], b35_out))
    b35_keep = sum(
        norm(o) == norm(r["x"])
        for r, o in zip(slices["battery35"], b35_out)
        if norm(r["x"]) == norm(r["y_gold"])
    )
    report["battery35_strict"] = b35_strict
    report["battery35_multiref"] = b35_multi
    report["battery35_keep"] = b35_keep

    # 5. Paragraph slices
    ptp_xs = [r["x"] for r in slices["pt_calques_para"]]
    ptp_out = run_guarded_batch(ptp_xs)
    report["pt_calques_para"] = metrics_mod.score_errant_multiref(
        annotator, ptp_xs, [_golds(r) for r in slices["pt_calques_para"]], ptp_out
    )
    report["pt_calques_para_pres"] = metrics_mod.score_clean_sentence_preservation(
        [r.get("clean_sentences", []) for r in slices["pt_calques_para"]], ptp_out
    )
    cp_xs = [r["x"] for r in slices["clean_ame_para"]]
    cp_out = run_guarded_batch(cp_xs)
    report["clean_ame_para"] = metrics_mod.score_paragraph_fpr(cp_xs, cp_out)
    hnp_xs = [r["x"] for r in slices["hard_neg_para"]]
    hnp_out = run_guarded_batch(hnp_xs)
    report["hard_neg_para"] = metrics_mod.score_paragraph_fpr(hnp_xs, hnp_out)

    # 6. Paired Minimal-Pair Twins (Eval Suite v2.1)
    tw = _cap(paired_twins)
    tw_d_out = run_guarded_batch([r["x_dirty"] for r in tw])
    tw_c_out = run_guarded_batch([r["x_clean"] for r in tw])
    report["paired_twins"] = score_paired_twins(annotator, metrics_mod, tw, tw_d_out, tw_c_out)

    # 7. Real Pre-2022 Brazilian English OOD (unlabeled surgicality + curated probes)
    if br_ood_sent:
        s_rows = _cap(br_ood_sent)
        s_xs = [r["text"] for r in s_rows]
        s_outs = run_guarded_batch(s_xs)
        report["br_pre2022_sent"] = summarize_unlabeled_ood(metrics_mod, s_xs, s_outs)
    if br_ood_para:
        p_rows = _cap(br_ood_para)
        p_xs = [r["text"] for r in p_rows]
        p_outs = run_guarded_batch(p_xs)
        report["br_pre2022_para"] = summarize_unlabeled_ood(metrics_mod, p_xs, p_outs)
    if br_ood_probes:
        pr_rows = _cap(br_ood_probes)
        pr_xs = [r["x"] for r in pr_rows]
        pr_outs = run_guarded_batch(pr_xs)
        pr_errant = metrics_mod.score_errant_multiref(
            annotator, pr_xs, [r["y_golds"] for r in pr_rows], pr_outs
        )
        # Also track proper-noun preservation probes
        prop_ok = 0
        prop_tot = 0
        probe_diffs = []
        for r, o in zip(pr_rows, pr_outs):
            must_keep = r.get("must_keep_tokens", [])
            if must_keep:
                prop_tot += 1
                if all(tok in o for tok in must_keep):
                    prop_ok += 1
            probe_diffs.append({"id": r["id"], "x": r["x"], "out": o, "gold0": r["y_golds"][0]})
        report["br_ood_curated_probes"] = {
            "errant": pr_errant,
            "proper_noun_keep_pct": round(100.0 * prop_ok / max(prop_tot, 1), 2),
            "proper_noun_keep": f"{prop_ok}/{prop_tot}",
            "outputs": probe_diffs,
        }

    # 8. Marina 12 session prompts
    if marina_12:
        m12 = _cap(marina_12)
        m12_outs = run_guarded_batch([r["x"] for r in m12])
        report["marina_12"] = [
            {"idx": r["idx"], "x": r["x"], "out": o, "v11": r.get("v11", "")}
            for r, o in zip(m12, m12_outs)
        ]

    # 9. Ephemeral private conversations.json (AGGREGATE ONLY — ZERO RAW TEXT SAVED!)
    if conv_short:
        cs_m = _cap(conv_short)
        report["private_conv_short_agg"] = summarize_unlabeled_ood(
            metrics_mod, cs_m, run_guarded_batch(cs_m)
        )
    if conv_para:
        cp_m = _cap(conv_para)
        report["private_conv_para_agg"] = summarize_unlabeled_ood(
            metrics_mod, cp_m, run_guarded_batch(cp_m)
        )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return report
