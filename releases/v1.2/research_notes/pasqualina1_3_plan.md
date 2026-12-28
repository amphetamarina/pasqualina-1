# Pasqualina 1.3 Research & Exploration Notes

*Captured during Pasqualina 1.2 execution (2026-12-27) based on empirical bottlenecks observed in `v1.1` / `v1.2` and live exploration of `maritaca-ai/S5-nano`.*

---

## 1. Live Exploration: `maritaca-ai/S5-nano` (4.66B, Apache-2.0)

- **HF Repo**: [`maritaca-ai/S5-nano`](https://huggingface.co/maritaca-ai/S5-nano) (`Qwen3.5-4B` continued pretraining + post-training on PT/EN, **pure Apache-2.0 license**, BF16 `9.3 GB`, FP8 `5.8 GB`, GGUF `Q8_0 4.6 GB` / `Q4_K_M 2.8 GB`).
- **Operational note**: Defaults to **Think** mode; always disable thinking (`enable_thinking=False` locally or `reasoning_effort="none"` via API) for fast deterministic editing/verification (`~200–370 ms`).
- **Commercial cleanliness**: Running the open Apache-2.0 weights directly on Colab (zero API calls) avoids proprietary API anti-distillation clauses completely while costing `$0`.

### Part A — `S5-nano` Zero-Shot as a Minimal Editor (6-Probe Stress Test)

| Probe | Input (`x`) | `S5-nano` Zero-Shot Output | Verdict |
|---|---|---|---|
| `redteam_calque_1` | `how many time left do you think?` | `how much time left do you think?` | **WIN** (beats `v1.1`) |
| `redteam_word_order` | `yes that was me testing on purpose the dogfood hook, weird, hopefully v1.2 fixes those issues` | `Yes, that was me testing on purpose the dogfood hook, weird, hopefully v1.2 fixes those issues` | **MISS** (missed PT adverb order `testing the dogfood hook on purpose`) |
| `multi_para_calque` | `Thanks for being interested on making this library better. We encourage everyone to help improving the docs with examples. Please read the style guide first so reviews go smoothly.` | `Thanks for being interested in making this library better. We encourage everyone to help improve the docs with examples. Please read the style guide first so reviews go smoothly.` | **WIN** (fixed both calques + preserved sentence 3 verbatim) |
| `proper_noun_keep` | `Martins <rafael@rafaelmartins.eng.br> This program can be distributed under the terms of the BSD License.` | Verbatim unchanged | **WIN** (`Martins` preserved; beats `v1.1`) |
| `hard_neg_actually` | `The results actually point to a much simpler explanation.` | Verbatim unchanged | **WIN** |
| `false_friend_verb` | `We pretend to migrate the billing cluster next Thursday.` | `We're going to pretend we're migrating the billing cluster next Thursday.` | **FAIL** (classic false-friend literalization — proves why a specialized PT-BR editor still beats general 4B zero-shot!) |

### Part B — `S5-nano` as a PRL Semantic Verifier / Critic (4/4 = 100% Spotless!)

Given `(ORIGINAL, REFERENCE, CANDIDATE)` with `enable_thinking=False`, `S5-nano` scored **4/4**:
1. **`good_reachable_alt`** (`pretend → plan` vs reference `intend`): `{"valid": true, "minimal": true}` — **unlocks the exact single-ref ERRANT bottleneck observed in `v1.2` Stage 2!**
2. **`lazy_identity_copy`** (`pretend` unchanged): `{"valid": false, "minimal": false}` — caught immediately.
3. **`over_rewritten`** (verbose paraphrase drifting clean sibling sentence): `{"valid": false, "minimal": false}` — caught immediately.
4. **`corrupted_proper_noun`** (`Martins → Mart` + missed `depends`): `{"valid": false, "minimal": false}` — caught both defects immediately.

---

## 2. Four Concrete Pillars for Pasqualina 1.3

1. **Forward-Consensus Pairing on `marinarosa/brazilian-english-pre2022` (Apache-2.0 / Zero-API Colab Pipeline)**
   - Load `maritaca-ai/S5-nano` (`Apache-2.0`, BF16/FP8/GGUF) directly on Colab GPU with a **PT-BR-aware system prompt** (explicitly instructing it to check PT-BR false friends like `pretend/intend`, `actually/currently`, `sensible/sensitive`!) paired with a second permissive open-weight model (`Qwen4-35B-A3B` Apache-2.0 or `DeepSeek-V4.1-Flash` MIT) + `harper-cli` US consensus to pair **20k–30k authentic pre-2022 Brazilian sentences & paragraphs** in the forward direction (`x_real → minimal y_gold`).
   - Eliminates synthetic-input bias AND harvests authentic clean Brazilian English for restraint.
2. **Semantic PRL Verifier (`S5-nano` Critic + `guards.py` inside Stage 2 PRL)**
   - Replace rigid single-ref ERRANT (`R >= 0.85`) inside Stage 2 PRL with a **hybrid verifier**: deterministic `guards.py` + sibling-sentence check + local `S5-nano` (`Q4_K_M` / `FP8`, `enable_thinking=False`) semantic-equivalence critic (`valid && minimal`).
   - Lets the privileged self-teacher $\pi_T$ freely substitute reachable, lower-surprisal American English (`plan to` vs `intend to`, `run` vs `undertake`) on single-edit AND multi-error rows — dramatically amplifying Stage 2's surprisal reduction!
3. **Casual Chat, Keyboard-Typo & Filename-Safe Hardening**
   - Upgrade `src/pasqualina/guards.py`: mask filenames with extensions (`*.csv`, `*.json`, `*.py`, `*.md`, `*.yaml`) alongside URLs/inline code, and normalize stray curly apostrophes (`’ → '`) when input uses straight ASCII `'`.
   - Add a dedicated casual-chat + keyboard-typo + mirror-image PT-BR calque slice (`how many time`, `how are we going`, `what do you think should we do`, elongated casual words like `awesomeee`, `muchhh`).
4. **4-Bit Quantization-Aware Cooldown (QAT)**
   - Run a short QAT / KL-distillation cooldown targeting 4-bit weights so `Q4_K_M` (`688 MB`) recovers the `-3.3 pt` long-paragraph CoEdit gap and matches `Q8_0` (`1.15 GB`) quality at half the disk/RAM footprint.

---

## 3. Stage 7 Recipe Simplification & Open Benchmark / Leaderboard Notes (2026-12-28)

### A. Simplified No-RL Recipe (from Stage 7 `ctrl_unfiltered_dhard`)

Stage 7 Part C showed that skipping Stage 2 online GRPO / row-level filtering altogether and combining three simple steps outperforms the 4-stage PRL pipeline on nearly every metric under clean single-BOS evaluation (`CoEdit 42.08`, `PT-BR Sent 86.33`, `PT-BR Para 90.24`, `Clean S/P FPR 14.8% / 15.3%`, `Twins 73.0%`, `BEA-19 20.01`, `CoNLL-14 43.49`):

1. **Offline Hard-Frontier Mining (1 forward pass)**: Score the training corpus under the frozen parent model to compute per-token surprisal (`-log p`) and identify hard failure/hesitation rows, while retaining an explicit share of easy single-sentence anchors so standalone clean-sentence restraint does not drift.
2. **Token-Level Surprisal Loss Masking (`tau = 8` nats)**: Run 1-epoch completion-only full fine-tuning (`lr = 8e-6`, cosine schedule, `~46-50%` clean anchors). Zero out loss on dirty completion tokens whose frozen-parent surprisal exceeds `tau = 8` nats while keeping all rows and all reachable tokens active (avoiding row-level rejection loss).
3. **Linear Weight Interpolation (WiSE-FT)**: Merge `theta = alpha * theta_new + (1 - alpha) * theta_parent`, selecting `alpha` strictly on a dedicated dev split (never on the locked held-out test set).
4. **Optional Inference-Time Restraint Gate**: Calibrate a copy-margin threshold `log p(y | x) - log p(x | x) > delta` on dev to push Clean Sent FPR below `5-8%` without retraining.

### B. Evaluation Hygiene & Open Benchmark Strategy

- **Two-tier evaluation structure**:
  - Keep frozen `Eval Suite v2 / v2.1` as an internal regression suite (with the 4 defective FineWeb-Edu sibling sentences fixed in `v2.2` and a strict dev vs. locked test split).
  - Build a **public, openly licensed benchmark (`CC-BY-4.0`)** so external models and independent evaluators can run and verify scores directly.
- **Provenance and licensing hygiene for pre-2022 web scrapes**:
  - Public GitHub repositories and mailing lists have heterogeneous licenses (including unlicensed all-rights-reserved text) and can contain PII or identifiable project strings. Do not redistribute raw scraped text publicly as a benchmark.
  - For a clean public benchmark, use only explicitly permissive sources with verified licenses and stripped PII:
    - **SciELO Brazil** English abstracts explicitly tagged `CC-BY-4.0`
    - **EF-CAMDAT** (`nationality = BR` / `L1 = Portuguese`, verify exact research/redistribution terms before bundling)
    - Strictly license-filtered `CC-BY-4.0` / `CC0` / `MIT` / `Apache-2.0` technical prose (with attribution and PII scrubbed)
    - Freshly authored or explicitly donated `CC-BY-4.0` minimal-pair twins and clean restraint controls, multi-reference human verified.
- **Academic terminology & leaderboard framing**:
  - Prefer **"L1 Brazilian Portuguese (pt-BR) English"** or **"L1-Portuguese English"** over "Brazilian English" in academic contexts (matches standard ACL/EMNLP/BEA and SLA terminology for L1 cross-linguistic transfer / interference without implying a stigmatized dialect).
  - Candidate open leaderboard concept: **Minimal-Edit GEC Leaderboard for L1 Brazilian Portuguese Writers**, scoring Correction `F0.5`, Clean Restraint (`FPR` on standalone + sibling sentences), Paired Minimal-Pair Accuracy, and Edit-Rate / Over-Editing penalty across open models.
