"""Edit-Level Majority Voting (k-sample consensus) for Pasqualina 1.2 document mode.

Given an original text `x` and `k` stochastic candidate edits `cands = [y_1, ..., y_k]`
(e.g., k=5 at temperature=0.35), decomposes each candidate into token-level diff operations
against `x` and applies ONLY non-overlapping edits supported by at least `min_votes`
(default: strict majority `k // 2 + 1`).

Why this works for minimal-edit GEC:
- Sporadic 1B hallucinations or stylistic rewrites appear in 1/5 or 2/5 samples -> dropped.
- Genuine grammar & PT-BR calque fixes appear consistently in >=3/5 samples -> preserved.
- Zero extra training required; acts as an inference-time precision booster.
"""

from __future__ import annotations

import collections
import difflib
import re
from typing import Sequence

_TOK_RE = re.compile(r"\S+|\s+")


def _tokenize_ws(text: str) -> list[str]:
    """Lossless whitespace-preserving tokenization so reconstruction is exact."""
    return _TOK_RE.findall(text)


def _extract_ops(src_toks: list[str], hyp_toks: list[str]) -> list[tuple[int, int, tuple[str, ...]]]:
    """Return non-equal edit spans `(i1, i2, replacement_tokens)` against `src_toks`."""
    sm = difflib.SequenceMatcher(a=src_toks, b=hyp_toks, autojunk=False)
    ops: list[tuple[int, int, tuple[str, ...]]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        ops.append((i1, i2, tuple(hyp_toks[j1:j2])))
    return ops


def majority_vote_edits(
    src: str,
    candidates: Sequence[str],
    *,
    min_votes: int | None = None,
) -> str:
    """Merge `candidates` via span-level edit majority voting against `src`."""
    if not candidates:
        return src
    k = len(candidates)
    threshold = min_votes if min_votes is not None else (k // 2 + 1)

    # Fast path: exact string consensus already meets threshold
    exact_counts = collections.Counter(candidates)
    top_str, top_cnt = exact_counts.most_common(1)[0]
    if top_cnt >= threshold:
        return top_str

    src_toks = _tokenize_ws(src)
    vote_counts: collections.Counter[tuple[int, int, tuple[str, ...]]] = collections.Counter()
    for cand in candidates:
        if cand == src:
            continue
        seen_in_cand: set[tuple[int, int, tuple[str, ...]]] = set()
        for op in _extract_ops(src_toks, _tokenize_ws(cand)):
            if op not in seen_in_cand:
                seen_in_cand.add(op)
                vote_counts[op] += 1

    # Keep ops meeting threshold, greedily resolving any span overlap by vote count
    qualifying = [
        (cnt, i1, i2, rep)
        for (i1, i2, rep), cnt in vote_counts.items()
        if cnt >= threshold
    ]
    if not qualifying:
        return src

    # Sort by highest votes, then earliest span, then shortest edit
    qualifying.sort(key=lambda item: (-item[0], item[1], item[2] - item[1]))
    chosen: list[tuple[int, int, tuple[str, ...]]] = []
    for _cnt, i1, i2, rep in qualifying:
        overlaps = False
        for c1, c2, _ in chosen:
            # Handle pure insertions (i1 == i2) vs range replacements cleanly
            if i1 == i2 and c1 == c2:
                if i1 == c1:
                    overlaps = True
                    break
            elif i1 == i2:
                if c1 <= i1 <= c2:
                    overlaps = True
                    break
            elif c1 == c2:
                if i1 <= c1 <= i2:
                    overlaps = True
                    break
            elif not (i2 <= c1 or c2 <= i1):
                overlaps = True
                break
        if not overlaps:
            chosen.append((i1, i2, rep))

    chosen.sort(key=lambda op: (op[0], op[1]))
    out_toks: list[str] = []
    cursor = 0
    for i1, i2, rep in chosen:
        out_toks.extend(src_toks[cursor:i1])
        out_toks.extend(rep)
        cursor = i2
    out_toks.extend(src_toks[cursor:])
    return "".join(out_toks)
