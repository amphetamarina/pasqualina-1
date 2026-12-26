# Pasqualina-1

**Pasqualina-1** is a commercially licensed (Apache-2.0), 1.08B-parameter minimal-edit American English editor fine-tuned from `openbmb/MiniCPM5-1B-Base`.

It fixes real grammar and phrasing mistakes—especially common **Brazilian Portuguese → English** interference patterns (calques and false friends)—using the fewest possible changes, while leaving already-natural American English untouched.

- **FP16 Weights (HF):** [`marinarosa/pasqualina-1`](https://huggingface.co/marinarosa/pasqualina-1) (Apache-2.0, 2.16 GB)
- **GGUF Quantized Exports (HF):** [`marinarosa/pasqualina-1-GGUF`](https://huggingface.co/marinarosa/pasqualina-1-GGUF) (`Q4_K_M` 688 MB recommended — 94.3% fp16 parity)
- **Research predecessor:** [`amphetamarina/pasqualina-b2`](https://github.com/amphetamarina/pasqualina-b2) (230M / 4B research-only experiments)

---

## Quickstart

### Local CPU / Mac (GGUF — Recommended)

```bash
pip install llama-cpp-python huggingface_hub
python examples/inference_gguf.py "I need to make a question about the deploy."
```

> Always keep `repeat_penalty=1.0` and `temperature=0.0`. Default `llama.cpp` repetition penalties (`1.1`) cause unnecessary rewrites on clean text.

### Input / Output Guards

`examples/p1_guards.py` provides lightweight, zero-latency production guards:
- Normalizes ALL-CAPS text before inference and restores casing afterward
- Masks emails, URLs, and `@handles` before editing and restores them verbatim
- Preserves digit sequences (prevents unintended ordinalization or number drift)
- Strips accidental leading role labels (`assistant:`)

---

## Benchmarks (Leak-Free Permissive Slices)

| Model | Size | General English Editing (CoEdit F0.5) | PT-BR → EN Calques (218, F0.5) | Clean Text False-Edit Rate (500) ↓ | Tricky Clean False-Edit Rate (35) ↓ |
|---|---:|---:|---:|---:|---:|
| `pasqualina-b2-230m` *(research-only)* | 230M | 37.54 | 81.10 | 7.0% | 34.3% (12/35) |
| **`pasqualina-1` (FP16)** | **1.08B** | **50.27** | **83.91** | **5.0%** | **8.6% (3/35)** |

Full per-category tables, RL v2.1 ablation, and GGUF parity results: [`reports/phase5/Pasqualina1_Phase5_Report.md`](reports/phase5/Pasqualina1_Phase5_Report.md).

---

## Repository Structure

```text
pasqualina-1/
├── ATTRIBUTIONS.md            # Commercial dataset & model provenance audit
├── LICENSE                    # Apache-2.0
├── examples/
│   ├── inference_gguf.py      # Local CPU/GPU GGUF runner (with p1_guards)
│   └── p1_guards.py           # Case, URL/email mask, digit, and role-label guards
├── reports/phase5/
│   ├── Pasqualina1_Phase5_Report.md
│   ├── phase5_eval.json
│   └── export_verification.json
├── research_notes/            # Phase 0–5 design docs, license audit, EPO/RL notes
├── scripts/
│   ├── smoke_test_minicpm.py  # Phase 1 MiniCPM5-1B-Base smoke test
│   ├── p1_prepare.py          # Phase 0b permissive corpus builder
│   ├── p1_templates.py        # PT-BR calque template generator
│   ├── p1_synth.py            # Teacher calque synthesis
│   ├── p1_valerules.py        # Vale BR ruleset detector + fixer (vale_rules.json)
│   ├── p1_sft.py              # Track A LoRA / Full-FT SFT
│   ├── p1_mine.py             # On-policy negative mining
│   ├── p1_dpo.py              # Edit-wise Preference Optimization (EPO)
│   ├── p1_rl.py               # GRPO RL-v5 training (p1_rlverifier.py / p1_rlverifier2.py)
│   ├── p1_rl_v11.py           # GRPO RL v2.1 ablation (p1_rlverifier2_1.py)
│   ├── p1_build_eval.py       # Leak-free permissive eval slice builder
│   ├── p1_build_rl_pool.py    # Leak-free RL prompt pool builder
│   ├── p1_eval_suite.py       # Quantitative ERRANT + Clean/Hard-Neg FPR suite
│   └── p1_export_gguf.py      # llama.cpp GGUF export + parity verifier
└── src/pasqualina/
    └── calque_taxonomy.py     # 18-category PT-BR → EN calque taxonomy & backward rules
```

## License

Apache-2.0. See [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md) for per-dataset licenses and required attribution notices.
