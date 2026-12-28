#!/usr/bin/env python3
"""Pasqualina-1 inference wrapper guards (Phase 4).

1. all-caps normalize: if input is >=80% uppercase letters, lowercase before inference,
   uppercase the output after (probe-verified: fixes FORTY-FIVE corruption class).
2. mask emails/URLs/@handles -> <MASK_k> before inference, restore after (README rule).
3. digit-sequence guard: digit runs must survive; if any changed, fall back to input for
   that sentence (ordinalization/corruption class) unless --allow_digit_edits.
4. role-label strip: base models may emit 'assistant:' prefix; strip leading role labels.
"""
import argparse, re, unicodedata, sys

MASK_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|www\.\S+|@\w+")
DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)*")

def normalize_case(t: str):
    letters = [c for c in t if c.isalpha()]
    if letters and sum(1 for c in letters if c.isupper()) / len(letters) >= 0.8:
        return t.lower(), True
    return t, False

def mask(t: str):
    ms = MASK_RE.findall(t)
    out = t
    for k, m in enumerate(ms):
        out = out.replace(m, f"<MASK_{k}>", 1)
    return out, ms

def unmask(t: str, ms):
    for k, m in enumerate(ms):
        t = t.replace(f"<MASK_{k}>", m, 1)
    return t

def strip_role(t: str):
    m = re.match(r"^\s*(assistant|model|AI)\s*:\s*", t)
    return t[m.end():] if m else t

def guard_edit(edit_fn, text: str, allow_digit_edits: bool = False):
    src = unicodedata.normalize("NFC", text).strip()
    if not src:
        return src
    low, was_caps = normalize_case(src)
    masked, ms = mask(low)
    out = edit_fn(masked)
    out = unmask(out, ms)
    out = strip_role(out)
    if was_caps:
        out = out.upper()
    if not allow_digit_edits:
        a = DIGIT_RE.findall(src)
        b = DIGIT_RE.findall(out)
        if sorted(a) != sorted(b):
            return src
    return out
