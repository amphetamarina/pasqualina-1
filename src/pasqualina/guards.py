"""Paragraph- and sentence-safe inference guards for Pasqualina 1.1.

Extends `examples/p1_guards.py` with:
1. Inline-code masking (`` `...` ``) alongside URLs, emails, and `@handles`.
2. Sentence-level ALL-CAPS normalization/restoration so mixed-casing paragraphs
   (e.g. a normal sentence followed by an ALL-CAPS warning sentence) stay intact.
3. Role-label stripping (`assistant:`, `Edited:`, etc.) and NFC normalization.
4. Digit-multiset preservation guard (with opt-out via `allow_digit_edits=True`).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

MASK_RE = re.compile(
    r"`[^`\n]+`|[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|www\.\S+|@\w+"
)
DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)*")
ROLE_RE = re.compile(r"^\s*(?:assistant|model|AI|edited|corrected)\s*:\s*", re.I)
SENT_SPLIT_KEEP_RE = re.compile(r"((?<=[.!?])\s+|\n+)")


def _is_all_caps_span(text: str, min_alpha: int = 4) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < min_alpha:
        return False
    return (sum(1 for c in letters if c.isupper()) / len(letters)) >= 0.8


def normalize_case_paragraph(text: str) -> tuple[str, list[bool], bool]:
    """Normalize ALL-CAPS whole-input or individual sentences inside a paragraph.

    Returns `(normalized_text, sentence_caps_flags, whole_input_caps)`.
    """
    if _is_all_caps_span(text):
        return text.lower(), [], True

    parts = SENT_SPLIT_KEEP_RE.split(text)
    if len(parts) == 1:
        return text, [], False

    out_parts: list[str] = []
    caps_flags: list[bool] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out_parts.append(part)
            continue
        is_caps = _is_all_caps_span(part)
        caps_flags.append(is_caps)
        out_parts.append(part.lower() if is_caps else part)

    return "".join(out_parts), caps_flags, False


def restore_case_paragraph(text: str, caps_flags: list[bool], whole_caps: bool) -> str:
    if whole_caps:
        return text.upper()
    if not any(caps_flags):
        return text

    parts = SENT_SPLIT_KEEP_RE.split(text)
    sent_idx = 0
    restored: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            restored.append(part)
            continue
        if sent_idx < len(caps_flags) and caps_flags[sent_idx]:
            restored.append(part.upper())
        else:
            restored.append(part)
        sent_idx += 1
    return "".join(restored)


def mask_tokens(text: str) -> tuple[str, list[str]]:
    tokens = MASK_RE.findall(text)
    out = text
    for k, tok in enumerate(tokens):
        out = out.replace(tok, f"<MASK_{k}>", 1)
    return out, tokens


def unmask_tokens(text: str, tokens: list[str]) -> str:
    for k, tok in enumerate(tokens):
        text = text.replace(f"<MASK_{k}>", tok, 1)
        text = text.replace(f"<mask_{k}>", tok, 1)
    return text


def strip_role(text: str) -> str:
    m = ROLE_RE.match(text)
    return text[m.end() :] if m else text


def guard_edit_v2(
    edit_fn: Callable[[str], str],
    text: str,
    *,
    allow_digit_edits: bool = False,
) -> str:
    """Apply paragraph-aware Pasqualina 1.1 guards around `edit_fn`."""
    src = unicodedata.normalize("NFC", text or "").strip()
    if not src:
        return src

    masked, tokens = mask_tokens(src)
    normed, caps_flags, whole_caps = normalize_case_paragraph(masked)
    out = edit_fn(normed)
    out = strip_role(unicodedata.normalize("NFC", out or "").strip())
    out = restore_case_paragraph(out, caps_flags, whole_caps)
    out = unmask_tokens(out, tokens)

    if not out:
        return src

    if not allow_digit_edits:
        a = DIGIT_RE.findall(src)
        b = DIGIT_RE.findall(out)
        if sorted(a) != sorted(b):
            return src
    return out
