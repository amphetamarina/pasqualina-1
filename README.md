# Pasqualina: Minimal-Edit L2 English GEC for L1 Brazilian Portuguese Writers

**Pasqualina 1.2** is a small (**1.08B-parameter**), **Apache-2.0** minimal-edit L2 American English Grammatical Error Correction (GEC) model designed for L1 Brazilian Portuguese writers. It fixes grammar, preposition, tense, false-friend, and phrasing errors across single sentences and short paragraphs (2 to 5 sentences) using minimal changes while preserving already-natural American English and clean sentences.

- **Latest FP16 Model (Hugging Face):** [`marinarosa/pasqualina-1.2`](https://huggingface.co/marinarosa/pasqualina-1.2) (Apache-2.0, 2.16 GB)
- **Latest GGUF Models (Hugging Face):** [`marinarosa/pasqualina-1.2-GGUF`](https://huggingface.co/marinarosa/pasqualina-1.2-GGUF) (`Q8_0` 1.15 GB recommended lossless default at 96.56% full 2,005-item parity; `Q5_K_M` 787 MB compact default; `Q4_K_M` 688 MB ultra-compact)
- **Latest Model Cards:** [`releases/v1.2/MODEL_CARD_v1_2.md`](releases/v1.2/MODEL_CARD_v1_2.md) | [`releases/v1.2/MODEL_CARD_v1_2_GGUF.md`](releases/v1.2/MODEL_CARD_v1_2_GGUF.md)

---

## Quickstart (Local CPU / Mac via GGUF)

```bash
pip install llama-cpp-python huggingface_hub
python examples/inference_gguf.py "We need to discuss about this deadline until Friday. The staging tests already passed."
```

> **Important:** Always keep `repeat_penalty=1.0` and `temperature=0.0` (greedy decoding). Default `llama.cpp` repetition penalties (`1.1`) push the model to needlessly reword already-clean text.

For production inputs with inline code, URLs, emails, `@handles`, or ALL-CAPS sections, [`src/pasqualina/guards.py`](src/pasqualina/guards.py) (`guard_edit_v2`) masks technical spans before editing, normalizes sentence casing safely, preserves digit sequences, and restores everything cleanly afterward.

---

## Pasqualina 1.2 Verified Results (Single-BOS PyTorch & `llama.cpp`)

Trained from `pasqualina-1.1` on a single Colab T4 using `Corpus v2.1` (no new frontier-LLM synthetic data). Controlled Stage 7 ablations ([`08_scientific_rigor_ablations.ipynb`](releases/v1.2/notebooks/08_scientific_rigor_ablations.ipynb)) confirmed that **token-level surprisal loss masking** (`tau = 8` nats) and **linear weight interpolation** (`0.60 * new + 0.40 * v1.1`, WiSE-FT) drive the gains, while skipping Stage 2 PRL row filtering altogether (`ctrl_unfiltered_dhard`) performed even better (`CoEdit 42.08`, `PT-BR Sent 86.33`, `PT-BR Para 90.24`, `BEA-19 20.01`, `CoNLL-14 43.49`).

| Model (Runtime, verified single-BOS) | Paired Twins (Para) | PT-BR Para F0.5 (Pres.) | PT-BR Sent F0.5 | Hard-Neg S / P FPR ↓ | Clean S / P FPR ↓ | CoEdit Val F0.5 | BEA-19 Dev F0.5 (eval-only) | CoNLL-14 Test F0.5 (eval-only) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pasqualina-1.0` (HF FP16) | 40.0% (35.0%) | 80.56 (94.35%) | 74.24 | 8.57% / 12.00% | **4.8% / 18.0%** | **49.76** | 17.60 | **52.22** |
| `pasqualina-1.1` (HF FP16) | 69.0% (60.0%) | 88.85 (**98.39%**) | **86.33** | 2.86% / **0.00%** | 11.0% / **10.7%** | 38.52 | 18.69 | 41.86 |
| **`pasqualina-1.2` (HF FP16)** | **73.0%** (**65.0%**) | **89.89 (98.39%)** | 84.89 | **1.43% / 0.00%** | 15.4% / 17.3% | 41.08 | **19.95** | 43.28 (`p=0.046`) |
| `pasqualina-1.2` (3-seed mean +/- std, locked `alpha=0.60`) | **73.0% +/- 0.0%** (66.7% +/- 2.9%) | **89.89 +/- 0.72** (98.1%) | 85.13 +/- 0.58 | 3.81% / **0.00%** | 15.9% / 16.9% | 41.64 +/- 0.65 | 19.54 +/- 0.62 | 43.24 +/- 0.18 |
| `ctrl_unfiltered_dhard` (Stage 7 ablation, no PRL) | **73.0%** (65.0%) | **90.24 (98.39%)** | **86.33** | 2.86% / **0.00%** | 14.8% / 15.3% | 42.08 (`p=0.005`) | **20.01** | 43.49 (`p=0.006`) |
| **`pasqualina-1.2` (`Q8_0` GGUF)** | **73.0%** | 89.66 (**98.39%**) | 84.90 | **1.43% / 0.00%** | 15.2% / 16.7% | 41.03 | - | - |
| **`pasqualina-1.2` (`Q5_K_M` GGUF)** | **74.0%** | 89.31 (97.58%) | 84.26 | 4.29% / **0.00%** | 17.6% / 18.0% | 40.70 | - | - |

*See [`releases/v1.2/MODEL_CARD_v1_2.md`](releases/v1.2/MODEL_CARD_v1_2.md) and [`releases/v1.2/reports/stage7_rigor_ablations.json`](releases/v1.2/reports/stage7_rigor_ablations.json) for full 10,000-resample paired bootstrap 95% CIs, exact two-sided McNemar `p`-values, JFLEG GLEU, failure examples, and honest restraint trade-offs (notably standalone Clean Sent FPR `11.0% -> 15.4%`, `p < 0.001`).*

### External Open-Weight Model Comparison (Zero-Shot, `temperature=0.0`, Identical Guards)

Evaluated zero-shot on the exact same frozen Eval Suite v2 and Paired Minimal-Pair Twins v2.1 using `guard_edit_v2` (full raw predictions and samples in [`releases/v1.2/reports/stage6_external_sota.json`](releases/v1.2/reports/stage6_external_sota.json)):

| Model | Params | PT-BR Sent F0.5 | PT-BR Para F0.5 (`Pres`) | Paired Twins (Para) | Hard-Neg S / P FPR ↓ | Clean S / P FPR ↓ | CoEdit Val F0.5 | Para Med Words / Heavy (>20%) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pasqualina-1.2` (`Q8_0` GGUF)** | **1.08B** | **84.90** | **89.66 (98.4%)** | **73.0%** | **1.4% / 0.0%** | 15.2% / **16.7%** | 41.03 | **1.0 / 0**\* |
| `maritaca-ai/S5-nano` | 4.66B | 53.81 | 34.84 (58.9%) | 50.0% (30.0%) | 8.6% / 16.0% | 48.6% / 82.0% | 43.19 | 3.0 / 1 |
| `Qwen/Qwen3.5-2B` | 2.27B | 47.31 | 38.66 (75.8%) | 35.0% (20.0%) | 7.1% / **0.0%** | 33.2% / 44.0% | 39.96 | 2.0 / 1 |
| `grammarly/coedit-large` | 0.77B | 47.00 | 40.39 (66.1%) | 28.0% (5.0%) | 12.9% / 28.0% | 42.8% / 66.0% | **43.58** | 2.0 / 0 |
| `Qwen/Qwen3.5-0.8B` | 0.87B | 37.11 | 31.25 (82.3%) | 12.0% (10.0%) | **1.4%** / 4.0% | **12.0%** / 34.7% | 39.33 | 2.0 / 0 |
| `LiquidAI/LFM2.5-1.2B-Instruct` | 1.17B | 18.91 | 9.08 (29.0%) | 5.0% (0.0%) | 48.6% / 56.0% | 76.6% / 86.0% | 28.45 | 9.0 / 36 |

*\*Measured on `pasqualina-1.2` HF FP16 single-BOS (`89.89` PT-BR Para, `98.4%` Pres, `73.0%` Twins, `41.08` CoEdit). Fairness note: external baselines were evaluated zero-shot without L1-Portuguese GEC fine-tuning.*

---

## Project Lineage (Newest First)

Every iteration lives in its own self-contained folder under [`releases/`](releases/), ordered from newest to oldest, with full chronological lab notes in [`NOTES.md`](NOTES.md):

### 1. Pasqualina 1.2 (Current Release, Apache-2.0, 1.08B) -> [`releases/v1.2/`](releases/v1.2/)
- **Hugging Face:** [`marinarosa/pasqualina-1.2`](https://huggingface.co/marinarosa/pasqualina-1.2) | [`marinarosa/pasqualina-1.2-GGUF`](https://huggingface.co/marinarosa/pasqualina-1.2-GGUF)
- **What it brought:** Token-level surprisal loss masking, linear weight interpolation (WiSE-FT), verified single-BOS evaluation parity with `llama.cpp`, 3-seed replication and single-variable causal ablations (Stage 7), external open-weight comparison (Stage 6), higher `CoEdit` (`+2.56`), `BEA-19 Dev` (`19.95`), `CoNLL-14` (`43.28`, `p=0.046`), `PT-BR Para` (`89.89`), and stronger 4-bit/8-bit GGUF quantization (`Q4_K_M` `+3.18` CoEdit).
- **Inside:** [`MODEL_CARD_v1_2.md`](releases/v1.2/MODEL_CARD_v1_2.md), [`MODEL_CARD_v1_2_GGUF.md`](releases/v1.2/MODEL_CARD_v1_2_GGUF.md), [`notebooks/`](releases/v1.2/notebooks/), [`reports/`](releases/v1.2/reports/).

### 2. Pasqualina 1.1 (Apache-2.0, 1.08B) -> [`releases/v1.1/`](releases/v1.1/)
- **Hugging Face:** [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1) | [`marinarosa/pasqualina-1.1-GGUF`](https://huggingface.co/marinarosa/pasqualina-1.1-GGUF)
- **What it brought:** Clean 120k Corpus v2.1 across 18 PT-BR categories, native 2 to 5 sentence paragraph editing, full fine-tuning + precision cooldown, and bug-fixed Edit-Wise Preference Optimization (EPO).
- **Inside:** [`MODEL_CARD_v1_1.md`](releases/v1.1/MODEL_CARD_v1_1.md), [`MODEL_CARD_v1_1_GGUF.md`](releases/v1.1/MODEL_CARD_v1_1_GGUF.md), [`notebooks/`](releases/v1.1/notebooks/), [`reports/`](releases/v1.1/reports/).

### 3. Pasqualina 1.0 (Apache-2.0, 1.08B) -> [`releases/v1.0/`](releases/v1.0/)
- **Hugging Face:** [`marinarosa/pasqualina-1`](https://huggingface.co/marinarosa/pasqualina-1) | [`marinarosa/pasqualina-1-GGUF`](https://huggingface.co/marinarosa/pasqualina-1-GGUF)
- **What it brought:** First commercially licensed 1.08B `MiniCPM5-1B-Base` single-sentence minimal-edit GEC specialist.
- **Inside:** [`reports/Pasqualina1_Phase5_Report.md`](releases/v1.0/reports/Pasqualina1_Phase5_Report.md), [`scripts/`](releases/v1.0/scripts/), [`research_notes/`](releases/v1.0/research_notes/), [`p1_guards.py`](releases/v1.0/p1_guards.py).

### 4. Pasqualina b2 (Earlier Research-Only Prototype, 230M / 4B) -> [`releases/b2/`](releases/b2/)
- **Hugging Face:** [`marinarosa/pasqualina-b2-230m`](https://huggingface.co/marinarosa/pasqualina-b2-230m) ([GGUF](https://huggingface.co/marinarosa/pasqualina-b2-230m-GGUF), [ONNX](https://huggingface.co/marinarosa/pasqualina-b2-230m-ONNX)) | [`marinarosa/pasqualina-b2-4b`](https://huggingface.co/marinarosa/pasqualina-b2-4b)
- **What it brought:** Early LFM 230M and 4B fine-tuning, DPO, and ModernBERT gating experiments (archived from [`amphetamarina/pasqualina-b2`](https://github.com/amphetamarina/pasqualina-b2)) prior to the commercial Apache-2.0 rebuild.

### 5. Pasqualina Legacy (Original Rule-Based Prototype) -> [`releases/legacy/`](releases/legacy/)
- **What it brought:** The very first Vale BR rules + Harper linter-only prototype (archived from [`amphetamarina/pasqualina-legacy`](https://github.com/amphetamarina/pasqualina-legacy)) whose 203 Brazilian-English rules inspired the 18-category calque taxonomy.

---

## Repository Structure

```text
pasqualina-1/
├── README.md                 # Latest release (Pasqualina 1.2) + full project lineage
├── CITATION.cff              # Unified citation metadata
├── LICENSE / NOTICE          # Apache-2.0 license and attribution notice
├── ATTRIBUTIONS.md           # Commercial dataset, model, and teacher license audit
├── NOTES.md                  # Chronological engineering and experiment log
├── src/pasqualina/           # Shared Python package (guards, voting, calque taxonomy, eval harness)
├── evals/                    # Shared frozen Eval Suite v2 (1,805 items) & v2.1 Paired Twins
├── examples/
│   └── inference_gguf.py     # Local CPU/GPU GGUF runner (defaults to Pasqualina 1.2 Q8_0)
└── releases/
    ├── v1.2/                 # Current release: model cards, executed notebooks, raw reports
    ├── v1.1/                 # v1.1 model cards, executed notebooks, reports
    ├── v1.0/                 # v1.0 Phase 5 report, training scripts, phase notes
    ├── b2/                   # Archived pasqualina-b2 (230M LFM / 4B research prototype)
    └── legacy/               # Archived pasqualina-legacy (original Vale + Harper prototype)
```

---

## License and Attributions

Apache-2.0. See [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md) and [`NOTICE`](NOTICE) for complete dataset, base-model, and license provenance.

## Citation

If you use Pasqualina (`b2`, `1.0`, `1.1`, or `1.2`), its evaluation suites, or its training code, please cite:

```bibtex
@misc{rosa2026pasqualina,
  title        = {Pasqualina: Minimal-Edit L2 English GEC for L1 Brazilian Portuguese Writers},
  author       = {Marina Rosa},
  year         = {2026},
  howpublished = {\url{https://github.com/amphetamarina/pasqualina-1}}
}
```
