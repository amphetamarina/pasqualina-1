# Pasqualina-1 (`v1.0` & `v1.1`)

> *"Small, cool, chic — a ~680 MB boutique 1B specialist that fixes Brazilian English sentences & paragraphs with surgical restraint and runs right on your laptop."* — Marina & Antigravity

**Pasqualina 1.1** is a commercially licensed (**Apache-2.0**), **1.08B-parameter** minimal-edit American English copy-editor fine-tuned from `openbmb/MiniCPM5-1B-Base`.

It fixes real grammar, preposition, tense, and phrasing mistakes—especially common **Brazilian Portuguese → English** interference patterns (calques and false friends)—across **both single sentences and 2–5 sentence paragraphs**, using the fewest possible changes while leaving already-natural American English and clean sibling sentences untouched.

- **Latest FP16 Weights (HF):** [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1) (Apache-2.0, 2.16 GB)
- **Latest GGUF Exports (HF):** [`marinarosa/pasqualina-1.1-GGUF`](https://huggingface.co/marinarosa/pasqualina-1.1-GGUF) (**`Q8_0`** 1.15 GB lossless default at `97.01%` 1,805-item F16 parity; **`Q5_K_M`** 787 MB compact sweet spot; **`Q4_K_M`** 688 MB ultra-compact)
- **Previous release (`v1.0`):** [`marinarosa/pasqualina-1`](https://huggingface.co/marinarosa/pasqualina-1) & [`marinarosa/pasqualina-1-GGUF`](https://huggingface.co/marinarosa/pasqualina-1-GGUF)
- **Research predecessor:** [`amphetamarina/pasqualina-b2`](https://github.com/amphetamarina/pasqualina-b2) (230M / 4B research-only experiments)

---

## Quickstart

### Local CPU / Mac (GGUF — Recommended)

```bash
pip install llama-cpp-python huggingface_hub
python examples/inference_gguf.py "I intend to deliver the report until Friday. The team already reviewed the staging build."
```

> **Always keep `repeat_penalty=1.0` and `temperature=0.0`.** Default `llama.cpp` repetition penalties (`1.1`) cause unnecessary rewrites on clean text.

### Paragraph-Aware Input / Output Guards

`src/pasqualina/guards.py` (`guard_edit_v2`) extends `examples/p1_guards.py` with lightweight, zero-latency guards for both sentences and paragraphs:
- Sentence-level ALL-CAPS normalization/restoration (preserves mixed-casing paragraphs)
- Masks inline code (`` `...` ``), URLs, emails, and `@handles` before editing and restores them verbatim
- Preserves digit sequences (prevents unintended number drift)
- Strips accidental leading role labels (`assistant:`)

---

## Benchmarks (Frozen Leak-Free Eval Suite v2 — 1,805 Permissive Items)

| Model | Size | PT-BR Sent F0.5 (Macro / Min Cat) | PT-BR Para F0.5 (Clean-Sent Pres.) | Hard-Neg Para FPR ↓ | Hard-Neg Sent FPR ↓ | Clean Para FPR ↓ | Clean Sent FPR ↓ | CoEdit Val F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pasqualina-b2-230m` *(research-only)* | 230M | 79.89 (78.93 / 42.37) | 79.14 (89.52%) | 16.00% | 24.29% | 12.00% | **7.20%** | 36.04 |
| `pasqualina-1` (`v1.0`, FP16) | 1.08B | 74.02 (71.46 / 24.69) | 80.65 (91.94%) | 12.00% | 11.43% | 20.67% | 7.40% | **50.74** |
| **`pasqualina-1.1` (FP16)** | **1.08B** | **86.30 (86.53 / 72.53)** | **88.75 (98.39%)** | **0.00%** (`0/25`) | **4.29%** (`3/70`) | **13.33%** | 13.40% | 42.19 |
| `pasqualina-1.1` (`Q8_0` GGUF, 1.15 GB) | 1.08B | **86.98** (87.19 / 68.18) | **88.85 (98.39%)** | **0.00%** (`0/25`) | **2.86%** (`2/70`) | **10.67%** | 11.00% | 40.56 |
| `pasqualina-1.1` (`Q5_K_M` GGUF, 787 MB) | 1.08B | **87.43** (87.65 / 72.73) | **89.31 (98.39%)** | **0.00%** (`0/25`) | 4.29% (`3/70`) | **10.67%** | 11.20% | 40.43 |

Full plain-English training walkthrough, 18-category breakdown, and model cards:
- [`MODEL_CARD_v1_1.md`](MODEL_CARD_v1_1.md) & [`MODEL_CARD_v1_1_GGUF.md`](MODEL_CARD_v1_1_GGUF.md)
- End-to-end executed Colab notebooks in [`notebooks/`](notebooks/): `01_baselines_eval_v2.ipynb`, `02_build_corpus_v2.ipynb`, `02b_expand_corpus_v2_1.ipynb`, `03a_sft_data_ablation.ipynb`, `03b_sft_fullft_schedule.ipynb`, `04a_epo_fixed.ipynb`, `04b_grpo_v22.ipynb`, `05_gguf_export_parity.ipynb`
- Experiment reports in [`reports/p1_1/`](reports/p1_1/) (and v1.0 Phase 5 report in [`reports/phase5/Pasqualina1_Phase5_Report.md`](reports/phase5/Pasqualina1_Phase5_Report.md))

---

## Repository Structure

```text
pasqualina-1/
├── ATTRIBUTIONS.md            # Commercial dataset, model & teacher provenance audit
├── LICENSE                    # Apache-2.0
├── MODEL_CARD_v1_1.md         # Pasqualina 1.1 FP16 model card
├── MODEL_CARD_v1_1_GGUF.md    # Pasqualina 1.1 GGUF model card
├── NOTES.md                   # Chronological research log & Pasqualina 1.2 roadmap
├── evals/                     # Frozen Eval Suite v2 (1,805 rows across 8 slices) + metrics_v2.py
├── examples/
│   ├── inference_gguf.py      # Local CPU/GPU GGUF runner (with paragraph-aware guards)
│   └── p1_guards.py           # v1.0 sentence guard wrapper
├── notebooks/                 # Executed Colab notebooks (01 baselines -> 05 GGUF parity)
├── reports/
│   ├── p1_1/                  # Pasqualina 1.1 reports & raw JSONs (T01 -> T08)
│   └── phase5/                # Pasqualina 1.0 Phase 5 reports
└── src/pasqualina/
    ├── calque_taxonomy.py     # 18-category PT-BR -> EN calque taxonomy & backward rules
    └── guards.py              # Paragraph- and sentence-safe v1.1 production guards
```

## License

Apache-2.0. See [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md) for per-dataset and per-model licenses and required attribution notices.
