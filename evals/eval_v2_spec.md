# Pasqualina 1.1 — Evaluation Suite v2 Specification

This document defines the frozen, leak-free, commercially permissible evaluation suite for **Pasqualina 1.1** (`openbmb/MiniCPM5-1B-Base`, single sentences + short multi-sentence paragraphs).

## 1. Design Principles

1. **Commercial license cleanliness**: Every evaluation slice uses Apache-2.0, MIT, ODC-By, CC-BY (with attribution logged), or project-owned text. Zero FCE, BEA-19, CoNLL-14, W&I+LOCNESS, JFLEG, Lang-8, BrACE, or LACE rows.
2. **Strict train/eval separation**: Every eval input `x` and gold `y` is checked for both **exact normalized overlap** and **near-duplicate overlap** (character/word Jaccard >= 0.80 or normalized Levenshtein <= 0.15) against all training, mining, and RL pools.
3. **Comparable baselines first**: Before any Pasqualina 1.1 training, we evaluate four baselines on the exact same suite and deterministic decoding settings (`temperature=0.0`, `repeat_penalty=1.0`, `do_sample=False`):
   - Do-nothing baseline (`out == x`)
   - Unmodified `openbmb/MiniCPM5-1B-Base` (pinned revision)
   - `marinarosa/pasqualina-b2-230m`
   - `marinarosa/pasqualina-1` (v1.0)
4. **Multi-reference minimal-edit scoring**: Where more than one minimal American English fix is equally natural (e.g., `"I've worked here since 2021."` vs `"I have worked here since 2021."` vs `"I've been working here since 2021."`), items carry `y_golds: list[str]`. ERRANT F0.5 selects the reference per item that maximizes edit match (standard multi-reference GEC scoring).
5. **Paragraph-level precision + non-drift**: Multi-sentence editing must fix erroneous sentences without rephrasing untouched clean sentences in the same paragraph.

---

## 2. Evaluation Slices (`evals/v2/`)

| Slice File | Granularity | Target Size | Source & License | Primary Metrics |
|---|---|---:|---|---|
| `coedit_val_clean.jsonl` | Single sentence | 485 | `grammarly/coedit` validation (Apache-2.0), all 21+ prefixes stripped | ERRANT `P / R / F0.5`, exact %, edit rate |
| `pt_calques_sent.jsonl` | Single sentence | ~360–450 | Balanced across all 18 PT-BR categories (`>=20/cat`), project-owned seeds + held-out backward rules on verified clean seeds, multi-ref golds | Overall + per-category ERRANT `F0.5` (macro & micro), worst-category floor |
| `clean_ame_sent.jsonl` | Single sentence | 500 | Purified clean AmE from FineWeb-Edu / Tatoeba / C4 (ODC-By / CC-BY), filtered by Vale + Harper + strict grammar/ASCII/punctuation/BrE gates | Clean FPR % (raw & guarded) ↓ |
| `hard_neg_sent.jsonl` | Single sentence | 70 | Project-owned curated hard negatives: mid-sentence `actually`, `sensible`, `in the area`, `library`, `parents`, `pretend`, `realize`, `support`, `attend`, proper nouns (`Bessin`-class), colloquial idioms (`tell on me`-class), tech jargon (`deploy`, `PR`, `p99`), numbers/dates, ALL-CAPS, inline code/URLs | Hard-Neg FPR % (raw & guarded) ↓ + per-category breakdown |
| `battery35_compat.jsonl` | Single sentence | 35 | Frozen Phase 5 Battery 35 (backwards-compatible longitudinal tracker) | Exact / acceptable / keep `7/7` |
| `pt_calques_para.jsonl` | Paragraph (2–5 sents) | 80–120 | 30 hand-crafted context-disambiguated paragraphs (project-owned, multi-ref golds) + 50–90 held-out multi-sentence FineWeb-Edu paragraphs with 1–3 localized PT-BR calques | Multi-ref ERRANT `F0.5`, **Clean-Sentence Preservation %** (untouched clean sentences inside dirty paragraphs) ↑ |
| `clean_ame_para.jsonl` | Paragraph (2–5 sents) | 150 | Purified multi-sentence clean AmE paragraphs from FineWeb-Edu (ODC-By), audited by Vale + Harper + grammar filter | Paragraph FPR % ↓, Sentence-level FPR % ↓ |
| `hard_neg_para.jsonl` | Paragraph (2–5 sents) | 25 | Project-owned tricky clean paragraphs including **context-justified sentence-initial `"Actually,"`**, proper nouns, idioms, code identifiers, Slack/email tone, dates/numbers | Paragraph Hard-Neg FPR % ↓ |

---

## 3. Regression & Safety Metrics (Logged Every Run)

In addition to ERRANT F0.5 and FPR, every evaluation logs:
- **Role-label / chatter leak rate**: fraction of outputs starting with `assistant:`, `user:`, `Edited:`, or adding explanations.
- **Repetition / degeneration rate**: fraction of outputs with 4-gram repeat loops not present in `x`.
- **Length collapse / bloat rate**: fraction of outputs where `word_count(out) / word_count(x)` falls outside `[0.75, 1.25]` (for inputs `>= 8` words).
- **Entity / digit / URL / email / inline-code invariance**: fraction of protected tokens preserved verbatim.
- **Latency & quantization parity**: GPU ms/example and CPU GGUF (`Q8_0`, `Q4_K_M`) parity across the **full** Eval Suite v2 (not just Battery 35).

---

## 4. Pinned Model-as-a-Judge Protocol (Optional Secondary Audit)

- **Judge model**: `openbmb/MiniCPM5-15B-A2.5B-SFT` (Apache-2.0, pinned revision), `temperature=0.0`.
- **Use case**:
  1. Reclassify non-exact clean-slice edits into `harmful_fp` (meaning change, entity corruption, idiom damage), `unnecessary_style_edit`, or `valid_fix_on_noisy_source`.
  2. Pairwise A/B comparison (candidate vs `pasqualina-1` v1.0) on disputed non-exact dirty edits with **swapped (A,B) and (B,A) presentation order** to cancel position bias.
- **Human audit**: Every judge pass includes a 20-item exported review table for Marina/Lead spot-checking before trusting judge deltas.

---

## 5. Pasqualina 1.1 Success Criteria & Stop Conditions

- **Primary targets vs `marinarosa/pasqualina-1` (v1.0) on Eval Suite v2**:
  - CoEdit GEC val F0.5: `>= 56.0` (up from `50.27`, primarily closing the `30.26%` recall gap without hurting precision).
  - Balanced PT-EN Calques (single-sentence) F0.5: `>= 88.0`, with **every** one of the 18 categories `>= 65.0` F0.5 (eliminating `0.0` categories).
  - Multi-sentence Paragraph Calques F0.5: `>= 82.0` with **Clean-Sentence Preservation >= 92%**.
  - Purified Clean AmE FPR: `<= 2.5%` (single-sentence) and `<= 5.0%` (paragraph).
  - Hard-Neg Clean FPR (guarded): `<= 5.0%` (single-sentence) and `<= 8.0%` (paragraph), including preserving context-justified sentence-initial `"Actually,"`.
  - GGUF `Q4_K_M` parity: `>= 95%` exact agreement with FP16 and `<= 1.0` F0.5 drop across Eval Suite v2.
- **Stop conditions**:
  - Halt any training run on NaN/Inf loss, 3 consecutive eval-loss regressions, Clean AmE FPR > 8%, or role/chatter leak > 1%.
  - Reject any post-training candidate (EPO or GRPO) that lowers either CoEdit F0.5 or PT-Calques F0.5 by > 0.5 pts, or raises Hard-Neg FPR, relative to its SFT parent.
