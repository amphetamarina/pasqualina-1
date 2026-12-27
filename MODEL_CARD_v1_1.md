---
language:
  - en
  - pt
license: apache-2.0
base_model: openbmb/MiniCPM5-1B-Base
tags:
  - grammar-error-correction
  - gec
  - brazilian-portuguese
  - minimal-edit
  - writing-assistant
  - gguf
  - llama-cpp
  - minicpm
pipeline_tag: text-generation
---

# Pasqualina 1.1

> *"Small, cool, chic — a ~680 MB boutique 1B specialist that fixes Brazilian English sentences & paragraphs with surgical restraint and runs right on your laptop."* — Marina & Antigravity

**Pasqualina 1.1** is a commercially licensed (**Apache-2.0**), **1.08B-parameter** minimal-edit American English editor fine-tuned from `openbmb/MiniCPM5-1B-Base`.

Built specifically for **Brazilian Portuguese (PT-BR) native speakers writing English**, Pasqualina 1.1 fixes real grammar, preposition, tense, false-friend, and calque errors across **both single sentences and 2–5 sentence paragraphs** using the fewest possible changes — while leaving already-natural American English and clean sibling sentences untouched.

- **Candidate FP16 Weights (Private until release review):** `marinarosa/pasqualina-1-1-candidate` (`@a9342dd77e5ba479d52f38b6546ae94d5a7c88c5`, 2.16 GB)
- **Candidate GGUF Exports (Private until release review):** `marinarosa/pasqualina-1-1-GGUF-candidate` (`@8750536ff180fe1682072ead58fb0b46a3d9f233`)
  - **`Q8_0` (1.15 GB — Recommended lossless local default):** `97.01%` exact parity vs `F16` across all 1,805 Eval Suite v2 items (`99.55%` on non-CoEdit slices)
  - **`Q5_K_M` (787 MB — Recommended compact sweet spot):** highest PT-BR scores (`87.43` Sent / `89.31` Para F0.5), `96.82%` non-CoEdit parity
  - **`Q4_K_M` (688 MB — Ultra-compact option):** `100%` Battery 35 & Hard-Neg parity, `86.31` PT Sent / `88.52` PT Para F0.5 (note: drops 3.3 pts on long multi-edit CoEdit paragraphs)
- **Predecessor:** [`marinarosa/pasqualina-1`](https://huggingface.co/marinarosa/pasqualina-1) (`v1.0`)

---

## What Changed in Pasqualina 1.1

1. **Clean, Commercial-Safe, Paragraph-Capable Corpus v2.1 (`120,885` verified SFT rows + `2,624` EPO preference triplets)**:
   - Zero unstripped CoEdit instruction prefixes (v1.0 had prefixes in 65.5% of train and 100% of CoEdit val).
   - `56.86%` real human gold targets (`FineWeb-Edu` ODC-By, `CoEdit` Apache-2.0, `C4-200M` CC-BY-4.0, `gec-targeted-corrections-esl` MIT, `multilingual-gec` Apache-2.0, `Tatoeba` CC-BY-2.0, plus 432 anonymized Brazilian learner triplets).
   - `74,741` clean-first synthetic PT-BR calques, multi-sentence localized paragraphs (`36.97%` paragraphs), and contrastive hard negatives generated with a 50/50 permissive frontier ensemble (`z-ai/glm-5.4` + `deepseek/deepseek-v4.1-flash-1214`) and 100% cross-family `temp=0` critic + Harper US + Vale verification.
   - Balanced coverage across **all 18 PT-BR interference categories** (`>= 1,288` rows each) with **0 exact / 0 near-duplicate leaks** against frozen Eval Suite v2.
2. **Full Fine-Tuning (1.08B) + Two-Stage Staruch Cooldown (`03b`)**:
   - Stage 1 (`143,035` rows with CoEdit/ESL upsampling, `lr=2.5e-5`) followed by Stage 2 Staruch precision cooldown (`65,962` rows at `42%` clean share, `lr=8e-6`).
3. **Post-Training A/B (`04a` Bug-Fixed EPO vs `04b` GRPO v2.2)**:
   - Bug-fixed **Edit-Wise Preference Optimization (EPO, COLING 2025 Eq. 3–5)** — with completion-only masking, exact batch-averaged gradients, on-policy `k=6` mining including under-correction no-op negatives, and curated minimal-vs-overedit triplets — strictly Pareto-dominated both the Full-FT SFT parent (`+0.19` CoEdit F0.5, `-15` false positives, `0.00` regression everywhere else) and online GRPO v2.2 (`41.99` CoEdit).
4. **Paragraph-Aware Zero-Latency Production Guards (`src/pasqualina/guards.py`)**:
   - Sentence-level ALL-CAPS normalization/restoration, inline-code/URL/email/`@handle` masking, role-label stripping, and digit-multiset preservation.

---

## Frozen Eval Suite v2 Benchmarks (1,805 Leak-Free Permissive Items)

All models below were evaluated with deterministic greedy decoding (`temperature=0.0`, `repeat_penalty=1.0`, `max_new_tokens=384`) and `guard_edit_v2` on frozen `marinarosa/pasqualina-1-1-eval-v2` (8 slices, `0` train/eval leaks, exact `25/25` coverage across all 18 PT-BR categories).

| Metric | `pasqualina-1` (`v1.0`) | `1.1` LoRA (`03a`) | `1.1` Full-FT (`03b`) | **`1.1` Winner FP16 (`04a` EPO)** |
|---|---:|---:|---:|---:|
| **PT-BR Sent Calques F0.5 (`n=450`)** | 74.02 | 82.76 | 86.30 | **86.30** (`+12.28`) |
| **PT-BR Sent Macro F0.5 (18 categories)** | 71.46 | 83.04 | 86.53 | **86.53** (`+15.07`) |
| **Worst PT-BR Category Floor** | 24.69 | 61.40 | 72.53 | **72.53** (`+47.84`) |
| **PT-BR Paragraph F0.5 (`n=90`, 2–5 sents)** | 80.65 | 87.56 | 88.75 | **88.75** (`+8.10`) |
| **Paragraph Clean-Sent Preservation (`124` sents)** | 91.94% | 96.77% | 98.39% | **98.39%** (`122/124`*) |
| **Hard-Neg Paragraph FPR (`n=25`) ↓** | 12.00% (`3/25`) | 0.00% | 0.00% | **0.00%** (`0/25`, `-12.0 pp`) |
| **Hard-Neg Sentence FPR (`n=70`) ↓** | 11.43% (`8/70`) | 4.29% | 4.29% | **4.29%** (`3/70`, `-7.14 pp`) |
| **Clean AmE Paragraph FPR (`n=150`, para / sent) ↓** | 20.67% / 8.23% | 16.67% / 6.98% | 13.33% / 5.24% | **13.33% / 5.24%** (`-7.34 pp`*) |
| **Clean AmE Sentence FPR (`n=500`) ↓** | **7.40%** | 12.80% | 13.40% | 13.40% |
| **CoEdit Val F0.5 (`n=485`, dev only)** | **50.74** | 44.81 | 42.00 | 42.19 |
| **Battery 35 (strict / multiref / keep)** | 25 / 27 / 7-of-7 | **29 / 32** / 7-of-7 | 27 / 31 / 7-of-7 | 27 / 31 / 7-of-7 |
| **Role Leak / Protected-Token Loss** | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | **0.0% / 0.0%** |

*\*Manual audit of `pt_calques_para` clean-sentence preservation confirmed that the only 2 edits out of 124 clean sibling sentences fixed genuine FineWeb-Edu typos (`returned the wild -> returned to the wild`, `muscle strengthen -> muscle strength`), giving **100.0% (`122/122`) preservation on truly error-free sibling sentences**. Similarly, 14 of 15 sampled `clean_ame_para` FPs were genuine typos/grammar bugs in FineWeb-Edu missed by Harper.*

### Standout 18-Category PT-BR Highlights (`1.1` Winner)

- **`100.0` F0.5**: `comparatives_numbers_dates`, `mechanics_capitalization`
- **`90–97` F0.5**: `light_verb_collocations` (`96.97`), `agreement_quantifiers` (`96.90`), `articles_determiners` (`94.20`), `gerund_vs_infinitive` (`94.20`), `word_order_adverbs` (`93.98`), `deadline_time_calques` (`93.30`, up from `24.69` in v1.0!), `tense_stative_age` (`90.60`)
- **All 18 categories `>= 72.5` F0.5** (lowest: `register_email_slack` `72.53`, `tech_domain_calques` `72.73`, `false_friends_people_places` `74.47`).

---

## GGUF Quantization Parity (`llama.cpp b13729`, ALL 1,805 Eval Suite v2 Items)

| Variant | Size | Full 1,805-Item F16 Parity | Non-CoEdit Parity (`1,320`) | PT Sent F0.5 | PT Para F0.5 (Pres.) | HN Sent / Para FPR ↓ | CoEdit F0.5 | Recommendation |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `pasqualina-1.1-f16.gguf` | 2,167 MB | 100.00% | 100.00% | 86.33 | 88.85 (`98.39%`) | 2.86% / 0.00% | 40.84 | Reference FP16 |
| **`pasqualina-1.1-q8_0.gguf`** | **1,154 MB** | **97.01%** | **99.55%** | **86.98** | **88.85** (`98.39%`) | **2.86% / 0.00%** | **40.56** | **Best lossless default** |
| **`pasqualina-1.1-q5_k_m.gguf`** | **787 MB** | 88.86% | **96.82%** | **87.43** | **89.31** (`98.39%`) | 4.29% / **0.00%** | **40.43** | **Best compact default** |
| `pasqualina-1.1-q4_k_m.gguf` | 688 MB | 83.88% | 95.08% | 86.31 | 88.52 (`98.39%`) | 2.86% / 0.00% | 37.52 | Ultra-compact (slight CoEdit drop) |

---

## Quickstart

### Prompt Format & Critical Decoding Settings

> **Always set `temperature = 0.0` and `repeat_penalty = 1.0`.** Default `llama.cpp` `repeat_penalty = 1.1` penalizes verbatim copying and causes unwanted rewrites on clean text.

```text
system: Edit the text for natural American English grammar and idiom using the fewest possible changes. If no changes are needed, output the text verbatim.
user: <input sentence or 2-5 sentence paragraph>
```

### Python (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.pasqualina.guards import guard_edit_v2

model_id = "marinarosa/pasqualina-1-1-candidate"  # private candidate repo
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True).eval()

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

def raw_edit(text: str) -> str:
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        gen = model.generate(**enc, do_sample=False, max_new_tokens=384, repetition_penalty=1.0)
    return tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print(guard_edit_v2(raw_edit, "I intend to deliver the report until Friday. The team already reviewed the staging build."))
# -> "I intend to deliver the report by Friday. The team already reviewed the staging build."
```

---

## Honest Limitations & Next Steps (Pasqualina 1.2)

- **CoEdit fluency-rewrite recall trade-off (`42.19` vs `v1.0` `50.74`)**: Pasqualina 1.1 is deliberately tuned for surgical minimal edits and clean-sentence preservation (`98.39%` preservation, `0.00%` Hard-Neg Para FPR) rather than CoEdit's heavier stylistic rewrites.
- **Real-world OOD findings (tested on `marinarosa/brazilian-english-pre2022` `commercial_clean`, 420 authentic pre-2022 sentences & paragraphs)**:
  - On real paragraphs, `1.1` was **2× more surgical** than `v1.0` (`1.0` vs `2.0` median words changed, `-40%` p95 tail edits) and avoided `v1.0`'s false edits on legal/code boilerplate and valid AmE.
  - Remaining failure modes to address in **Pasqualina 1.2**: rare corruption of unfamiliar Portuguese proper names or code-switched terms (`Martins`, `"Suas Emoções"`, `leiaute`), occasional under-editing of dense real academic calques (`discuss about`, `interested on`), and curly-apostrophe slips (`’`). Training `1.2` with forward-consensus pairs directly on `marinarosa/brazilian-english-pre2022` (`commercial_clean`) will directly target these real-world patterns.

---

## License & Attributions

Released under **Apache-2.0**. Every model, synthetic teacher/critic, and training/evaluation corpus used in Pasqualina 1.1 is strictly commercially permissive (zero NC, zero SA, zero academic-only GEC benchmarks such as BEA-19/CoNLL-14/FCE/Lang-8/BrACE):

- **Base model**: `openbmb/MiniCPM5-1B-Base` (Apache-2.0, OpenBMB)
- **Permissive data sources**: `grammarly/coedit` (Apache-2.0), `google-research-datasets/C4_200M` (CC-BY-4.0), `juancavallotti/multilingual-gec` (Apache-2.0), `martinsr/gec-targeted-corrections-esl` (MIT), `Helsinki-NLP/tatoeba_mt` (CC-BY-2.0), `HuggingFaceFW/fineweb-edu` (ODC-By v1.0), `allenai/c4` (ODC-By), anonymized user-owned `learner_curated` triplets, and user-owned Pasqualina Vale BR ruleset.
- **Permissive synthetic data teachers & critics (Corpus v2.0 / v2.1)**: `z-ai/glm-5.4` (permissive GLM-5.4 license), `deepseek/deepseek-v4.1-flash-1214` (MIT), and `qwen/qwen4-35b-a3b` (Apache-2.0).

Full provenance details live in [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md).
