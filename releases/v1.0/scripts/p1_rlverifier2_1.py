#!/usr/bin/env python3
"""Pasqualina-1.1 RL verifier (v2.1):
Fixes three structural blind spots of p1_rlverifier2.py:
  1. Uses ground-truth `is_clean` (and optional `y_gold`) when provided, so Harper/Vale
     blind spots on dirty inputs are never rewarded +6.0 for no-op.
  2. Adds an edit-distance / length-ratio over-deletion guard so dirty rollouts cannot
     reward-hack by deleting clauses to clear a lint.
  3. Penalizes empty outputs, role-label leaks, and unwanted edits on verified-clean
     inputs (-1.0 vs -0.1) including mid-sentence `actually` / false-friend hard negatives.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import unicodedata
import urllib.request

_HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(_HERE), "/content", str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p1_valerules as VR

try:
    from pasqualina.calque_taxonomy import BACKWARD_RULES, EXTENDED_BACKWARD_RULES as _EBR
    _TAX = BACKWARD_RULES + _EBR
except Exception:
    _TAX = []

HARPER_URL = "https://github.com/Automattic/harper/releases/download/v3.4.0/harper-cli-x86_64-unknown-linux-gnu.tar.gz"
HARPER = "/tmp/harper-cli"
_HARPER_AVAILABLE = False


def ensure_harper(download: bool = True) -> bool:
    global _HARPER_AVAILABLE
    if os.path.exists(HARPER):
        _HARPER_AVAILABLE = True
        return True
    if not download:
        return False
    try:
        tgz = "/tmp/harper.tar.gz"
        urllib.request.urlretrieve(HARPER_URL, tgz)
        import tarfile
        with tarfile.open(tgz) as t:
            t.extractall("/tmp")
        os.chmod(HARPER, 0o755)
        _HARPER_AVAILABLE = True
        return True
    except Exception:
        _HARPER_AVAILABLE = False
        return False


DIGIT = re.compile(r"\d+(?:[.,]\d+)*")
ROLE_RE = re.compile(r"^\s*(?:assistant|model|AI|user|system)\s*:", re.I)

# Generalizable rules only (dropped verbatim personal-corpus n-grams that risked overfitting)
GENERAL_RULES = [
    (re.compile(r"^Actually[\s,]"), "cor:sentence_initial_actually"),
    (re.compile(r"\b(a)\s+(?:LLM|HTTP|SQL|API|URL|SDK|FAQ)\b"), "cor:article_acronym"),
    (re.compile(r"\b(an)\s+(?:WhatsApp|YouTube|Python|Java|Docker|Linux|Windows)\b", re.I), "cor:article_consonant"),
    (re.compile(r"\bmore\s+legible\b", re.I), "cor:more_legible"),
    (re.compile(r"\bin\s+layman\s+terms\b", re.I), "cor:layman_terms"),
    (re.compile(r"\bchains\s+of\s+thoughts\b", re.I), "cor:chains_of_thoughts"),
]


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def char_lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cnl(a: str, b: str) -> float:
    return char_lev(a, b) / max(len(a), len(b), 1)


def vale_cats(text: str) -> set[str]:
    hits = VR.detect(text)
    cats = {h["cat"] for h in hits}
    for pat, cat in GENERAL_RULES:
        if pat.search(text):
            cats.add(cat)
    for cat, pat, rep in _TAX:
        if isinstance(rep, str) and "\\" not in rep and len(rep.split()) >= 2 and rep.strip():
            if rep.lower() in text.lower():
                cats.add("taxerr:" + cat)
    return cats


from functools import lru_cache

OFF_RULES = ["MissingIndefiniteArticle"]


@lru_cache(maxsize=8192)
def _harper_lint_rules(text: str) -> frozenset[str]:
    if not _HARPER_AVAILABLE:
        return frozenset()
    p = "/tmp/_hv21.txt"
    with open(p, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    try:
        out = subprocess.run([HARPER, "lint", "--format", "json", p], capture_output=True, text=True, timeout=15)
        d = json.loads(out.stdout or "[]")
        rules = set()
        for fobj in d:
            for l in fobj.get("lints", []):
                if l.get("rule"):
                    rules.add(l["rule"])
        for rule in OFF_RULES:
            out2 = subprocess.run([HARPER, "lint", "--only", rule, "--format", "json", p], capture_output=True, text=True, timeout=15)
            d2 = json.loads(out2.stdout or "[]")
            for fobj in d2:
                for l in fobj.get("lints", []):
                    if l.get("rule") == rule:
                        rules.add(rule)
        return frozenset(rules)
    except Exception:
        return frozenset()


def reward_v21(
    x: str,
    out: str,
    is_clean: bool | None = None,
    y_gold: str | None = None,
    use_harper: bool = True,
) -> tuple[float, dict]:
    x = norm(x)
    out = norm(out)
    y_gold = norm(y_gold) if y_gold else None
    r = 0.0
    info: dict = {}

    # Hard structural guards
    if not out:
        return -3.0, {"empty": True}
    if ROLE_RE.match(out):
        r -= 2.0
        info["role_leak"] = True

    if is_clean is not None:
        dirty = not is_clean
    else:
        ci = vale_cats(x)
        rules_in = _harper_lint_rules(x) if use_harper else frozenset()
        dirty = bool(ci) or bool(rules_in)

    if not dirty:
        if out == x:
            r += 4.0
            info["clean_preserved"] = True
        else:
            co = vale_cats(out)
            r -= 1.0 + min(1.0, 2.0 * cnl(x, out))
            info["wrong_edit_on_clean"] = True
            if co:
                r -= 0.2 * len(co)
    else:
        # Length / over-deletion guard (blocks reward-hacking by deleting clauses)
        wx = max(len(x.split()), 1)
        wo = len(out.split())
        edit_dist = cnl(x, out)
        if wo < 0.65 * wx or wo > 1.40 * wx or edit_dist > 0.50:
            r -= 2.0
            info["over_edit_or_deletion"] = True

        if out == x:
            r -= 1.0
            info["noop_on_dirty"] = True
        else:
            ci = vale_cats(x)
            co = vale_cats(out)
            # Gold-anchored reward when y_gold is available (closes Harper/Vale blind spots!)
            if y_gold and y_gold != x:
                if out == y_gold:
                    r += 3.0
                    info["exact_gold"] = True
                else:
                    d_base = cnl(x, y_gold)
                    d_out = cnl(out, y_gold)
                    if d_out < d_base:
                        progress = (d_base - d_out) / max(d_base, 1e-6)
                        r += 2.0 * progress
                        info["gold_progress"] = round(progress, 3)
                    else:
                        r -= 0.5
                        info["gold_regress"] = True

            # Rule-based lint resolution (Vale + taxonomy)
            fixed = ci - co
            still = ci & co
            newc = co - ci
            if fixed:
                r += 0.6 + 0.15 * len(fixed)
                info["fixed"] = sorted(fixed)[:5]
            if still:
                r -= 0.15 * len(still)
                info["missed"] = sorted(still)[:5]
            if newc:
                r -= 0.3 * len(newc)
                info["collateral"] = sorted(newc)[:5]

            # Harper grammar resolution (cached on x, skipped if exact gold match)
            if use_harper and out != y_gold:
                rules_in = _harper_lint_rules(x)
                rules_out = _harper_lint_rules(out)
                fixedg = rules_in - rules_out
                stillg = rules_in & rules_out
                newg = rules_out - rules_in
                if fixedg:
                    r += 0.25 * len(fixedg)
                    info["harper_fixed"] = sorted(fixedg)[:5]
                if stillg:
                    r -= 0.1 * len(stillg)
                    info["harper_missed"] = sorted(stillg)[:5]
                if newg:
                    r -= 0.2 * len(newg)
                    info["harper_new"] = sorted(newg)[:5]

    # Digit invariance guard (unless gold itself changed digits, e.g. 10h -> 10 a.m. keeps '10')
    a = DIGIT.findall(x)
    b = DIGIT.findall(out)
    gold_digits = DIGIT.findall(y_gold) if y_gold else a
    if sorted(a) != sorted(b) and sorted(b) != sorted(gold_digits):
        r -= 1.0
        info["digit_changed"] = True

    return round(float(r), 4), info
