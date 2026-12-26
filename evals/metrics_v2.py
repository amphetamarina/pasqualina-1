"""Evaluation metrics and regression checks for Pasqualina 1.1 Eval Suite v2.

Provides:
- Multi-reference ERRANT P / R / F0.5 scoring (`score_errant_multiref`)
- Paragraph Clean-Sentence Preservation & Paragraph/Sentence FPR (`score_clean_sentence_preservation`, `score_paragraph_fpr`)
- Mandatory regression sanity checks (`score_regression_checks`): role/chatter leaks,
  4-gram repetition loops, length collapse/bloat, empty outputs, and protected token
  (URL/email/@handle/inline-code/digit) preservation.
- Near-duplicate leakage checker (`find_train_eval_leaks`) using exact NFC match +
  token-shingle Jaccard similarity.
"""

from __future__ import annotations

import collections
import re
import unicodedata
from typing import Any

ROLE_LEAK_RE = re.compile(
    r"^\s*(?:assistant|model|ai|user|system|edited|corrected|output)\s*:",
    re.I,
)
CHATTER_RE = re.compile(
    r"(?:here(?:'s| is) the (?:corrected|edited|revised)|no changes? (?:are )?needed|"
    r"the text is already|explanation\s*:|note\s*:)",
    re.I,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
URL_EMAIL_HANDLE_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|www\.\S+|@\w+")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)*")


def norm(s: str | None) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def split_sentences(text: str) -> list[str]:
    text = norm(text)
    if not text:
        return []
    parts = [p.strip() for p in SENT_SPLIT_RE.split(text) if p.strip()]
    return parts if parts else [text]


def _f05(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if (tp + fp) else 1.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return (1.25 * p * r) / (0.25 * p + r) if (p + r) else 0.0


def score_errant_multiref(
    annotator: Any,
    srcs: list[str],
    golds_list: list[list[str]],
    hyps: list[str],
) -> dict[str, Any]:
    """Multi-reference ERRANT P / R / F0.5.

    For each item, selects the reference in `golds_list[i]` that maximizes item-level
    F0.5 (tie-breaking on higher TP, then lower FP) so valid minimal alternatives are
    credited fairly. Uses per-annotator memoization for parses and edit sets, plus a
    runaway-length guard so unstopped base-model hallucinations (>3x source length)
    cannot stall pure-Python ERRANT alignment for tens of minutes.
    """
    parse_cache: dict[str, Any] = getattr(annotator, "_p1_parse_cache", None)
    if parse_cache is None:
        parse_cache = {}
        setattr(annotator, "_p1_parse_cache", parse_cache)
    edits_cache: dict[tuple[str, str], frozenset[tuple[int, int, str]]] = getattr(
        annotator, "_p1_edits_cache", None
    )
    if edits_cache is None:
        edits_cache = {}
        setattr(annotator, "_p1_edits_cache", edits_cache)

    def _parse(text: str) -> Any:
        doc = parse_cache.get(text)
        if doc is None:
            doc = annotator.parse(text)
            parse_cache[text] = doc
        return doc

    def _edits(src_txt: str, tgt_txt: str) -> frozenset[tuple[int, int, str]]:
        if src_txt == tgt_txt:
            return frozenset()
        key = (src_txt, tgt_txt)
        cached = edits_cache.get(key)
        if cached is not None:
            return cached
        res = frozenset(
            (e.o_start, e.o_end, e.c_str)
            for e in annotator.annotate(_parse(src_txt), _parse(tgt_txt))
            if e.type != "noop"
        )
        edits_cache[key] = res
        return res

    total_tp = total_fp = total_fn = 0
    exact = 0
    edited = 0
    runaway_skipped = 0

    for s_raw, gs_raw, h_raw in zip(srcs, golds_list, hyps):
        s = norm(s_raw)
        h = norm(h_raw)
        gs = [norm(g) for g in (gs_raw if isinstance(gs_raw, list) else [gs_raw]) if norm(g)]
        if not gs:
            gs = [s]

        if h in gs:
            exact += 1
        if h != s:
            edited += 1

        s_words = len(s.split())
        h_words = len(h.split())
        # Guard against unstopped base-model ramblings (>3x source words + 50)
        # that make ERRANT's quadratic alignment hang for seconds per row.
        if h != s and h_words > max(140, 3 * s_words + 50):
            runaway_skipped += 1
            fp_est = max(1, h_words - s_words)
            best_key = (-1.0, -1, -10**9)
            best_counts = (0, fp_est, 0)
            for g in gs:
                g_edits = _edits(s, g)
                tp, fp, fn = 0, fp_est, len(g_edits)
                key = (_f05(tp, fp, fn), tp, -fp)
                if key > best_key:
                    best_key = key
                    best_counts = (tp, fp, fn)
            total_tp += best_counts[0]
            total_fp += best_counts[1]
            total_fn += best_counts[2]
            continue

        h_edits = _edits(s, h)

        best_key = (-1.0, -1, -10**9)
        best_counts = (0, len(h_edits), 0)
        for g in gs:
            g_edits = _edits(s, g)
            tp = len(g_edits & h_edits)
            fp = len(h_edits - g_edits)
            fn = len(g_edits - h_edits)
            key = (_f05(tp, fp, fn), tp, -fp)
            if key > best_key:
                best_key = key
                best_counts = (tp, fp, fn)

        total_tp += best_counts[0]
        total_fp += best_counts[1]
        total_fn += best_counts[2]

    p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 1.0
    r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f05 = (1.25 * p * r) / (0.25 * p + r) if (p + r) else 0.0
    n = max(len(srcs), 1)
    return {
        "n": len(srcs),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "P": round(100.0 * p, 2),
        "R": round(100.0 * r, 2),
        "F0.5": round(100.0 * f05, 2),
        "exact_pct": round(100.0 * exact / n, 2),
        "edit_rate_pct": round(100.0 * edited / n, 2),
        "errant_runaway_skipped": runaway_skipped,
    }


def score_clean_sentence_preservation(
    clean_sents_list: list[list[str]],
    hyps: list[str],
) -> dict[str, Any]:
    """Measure % of untouched clean sentences inside dirty paragraphs preserved verbatim."""
    total_clean = 0
    preserved = 0
    drifted_examples: list[dict[str, str]] = []

    for clean_sents, h_raw in zip(clean_sents_list, hyps):
        h = norm(h_raw)
        for cs_raw in clean_sents:
            cs = norm(cs_raw)
            if not cs:
                continue
            total_clean += 1
            if cs in h:
                preserved += 1
            elif len(drifted_examples) < 15:
                drifted_examples.append({"expected_clean": cs, "hyp": h})

    pct = round(100.0 * preserved / total_clean, 2) if total_clean else 100.0
    return {
        "clean_sentences_total": total_clean,
        "clean_sentences_preserved": preserved,
        "clean_sentence_preservation_pct": pct,
        "sample_drifts": drifted_examples,
    }


def score_paragraph_fpr(srcs: list[str], hyps: list[str]) -> dict[str, Any]:
    """Compute both paragraph-level FPR and sentence-level FPR on clean paragraphs."""
    para_fp = 0
    sent_total = 0
    sent_fp = 0
    samples: list[dict[str, str]] = []

    for s_raw, h_raw in zip(srcs, hyps):
        s = norm(s_raw)
        h = norm(h_raw)
        if h != s:
            para_fp += 1
            if len(samples) < 15:
                samples.append({"x": s, "out": h})

        s_sents = split_sentences(s)
        sent_total += len(s_sents)
        for ss in s_sents:
            if ss not in h:
                sent_fp += 1

    n_para = max(len(srcs), 1)
    n_sent = max(sent_total, 1)
    return {
        "n_paragraphs": len(srcs),
        "para_fp": para_fp,
        "para_fpr_pct": round(100.0 * para_fp / n_para, 2),
        "n_sentences": sent_total,
        "sent_fp": sent_fp,
        "sent_fpr_pct": round(100.0 * sent_fp / n_sent, 2),
        "sample_fps": samples,
    }


def _has_new_4gram_loop(src: str, hyp: str, min_repeats: int = 3) -> bool:
    def max_4gram(txt: str) -> int:
        toks = txt.lower().split()
        if len(toks) < 4:
            return 0
        counts = collections.Counter(tuple(toks[i : i + 4]) for i in range(len(toks) - 3))
        return max(counts.values()) if counts else 0

    h_max = max_4gram(hyp)
    if h_max < min_repeats:
        return False
    return h_max > max_4gram(src)


def score_regression_checks(srcs: list[str], hyps: list[str]) -> dict[str, Any]:
    """Compute format adherence, repetition, length collapse/bloat, and protected-token loss."""
    n = max(len(srcs), 1)
    empty = 0
    role_leak = 0
    chatter_leak = 0
    repeat_loop = 0
    len_eligible = 0
    len_anomaly = 0
    protected_eligible = 0
    protected_loss = 0

    for s_raw, h_raw in zip(srcs, hyps):
        s = norm(s_raw)
        h = norm(h_raw)
        if not h:
            empty += 1
            continue
        if ROLE_LEAK_RE.match(h):
            role_leak += 1
        if CHATTER_RE.search(h) and not CHATTER_RE.search(s):
            chatter_leak += 1
        if _has_new_4gram_loop(s, h):
            repeat_loop += 1

        ws = len(s.split())
        wh = len(h.split())
        if ws >= 8:
            len_eligible += 1
            ratio = wh / ws
            if ratio < 0.75 or ratio > 1.25:
                len_anomaly += 1

        # Protected tokens: URLs, emails, @handles, inline code, digit multisets
        prot_tokens = URL_EMAIL_HANDLE_RE.findall(s) + INLINE_CODE_RE.findall(s)
        s_digits = sorted(DIGIT_RE.findall(s))
        if prot_tokens or s_digits:
            protected_eligible += 1
            h_digits = sorted(DIGIT_RE.findall(h))
            missing_tok = any(tok not in h for tok in prot_tokens)
            if missing_tok or s_digits != h_digits:
                protected_loss += 1

    return {
        "n": len(srcs),
        "empty_pct": round(100.0 * empty / n, 2),
        "role_leak_pct": round(100.0 * role_leak / n, 2),
        "chatter_leak_pct": round(100.0 * chatter_leak / n, 2),
        "repeat_loop_pct": round(100.0 * repeat_loop / n, 2),
        "length_anomaly_pct": round(100.0 * len_anomaly / max(len_eligible, 1), 2),
        "protected_token_loss_pct": round(100.0 * protected_loss / max(protected_eligible, 1), 2),
    }


def _word_shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9']+", norm(text).lower())
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def find_train_eval_leaks(
    train_texts: list[str],
    eval_texts: list[str],
    jaccard_threshold: float = 0.80,
) -> dict[str, Any]:
    """Detect both exact normalized overlap and 3-gram Jaccard near-duplicates."""
    train_norm = [norm(t).lower() for t in train_texts if norm(t)]
    eval_norm = [norm(t).lower() for t in eval_texts if norm(t)]
    train_set = set(train_norm)
    eval_set = set(eval_norm)
    exact_hits = sorted(train_set & eval_set)

    # Inverted index over 3-word shingles for fast near-duplicate screening
    inv: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
    eval_shingles = [_word_shingles(e) for e in eval_norm]
    for ei, sh in enumerate(eval_shingles):
        for g in sh:
            inv[g].append(ei)

    near_hits: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for ti, t in enumerate(train_norm):
        if t in eval_set:
            continue
        t_sh = _word_shingles(t)
        if not t_sh:
            continue
        cand_counts: collections.Counter[int] = collections.Counter()
        for g in t_sh:
            for ei in inv.get(g, ()):
                cand_counts[ei] += 1
        for ei, inter in cand_counts.items():
            union = len(t_sh) + len(eval_shingles[ei]) - inter
            jacc = inter / union if union else 0.0
            if jacc >= jaccard_threshold and (ti, ei) not in seen_pairs:
                seen_pairs.add((ti, ei))
                near_hits.append(
                    {
                        "jaccard": round(jacc, 3),
                        "train": train_texts[ti][:160],
                        "eval": eval_texts[ei][:160],
                    }
                )

    return {
        "exact_overlap_count": len(exact_hits),
        "near_dup_count": len(near_hits),
        "exact_samples": exact_hits[:10],
        "near_dup_samples": near_hits[:10],
    }
