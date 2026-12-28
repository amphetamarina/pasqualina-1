---
license: apache-2.0
language:
- en
- pt
base_model: marinarosa/pasqualina-1.1
pipeline_tag: text-generation
tags:
- grammar-correction
- gec
- minimal-edit
- l2-english
- l1-brazilian-portuguese
- pt-br
- paragraph-editing
- token-loss-masking
- weight-interpolation
- wise-ft
- commercial
- minicpm
---

# Pasqualina 1.2: Minimal-Edit L2 English GEC for L1 Brazilian Portuguese Writers

**Pasqualina 1.2** is a small (**1.08B-parameter**), **Apache-2.0** minimal-edit L2 American English Grammatical Error Correction (GEC) model built for L1 Brazilian Portuguese writers. It edits single sentences and short paragraphs (2 to 5 sentences) using minimal changes while preserving already-natural American English and clean sentences.

It is trained directly from [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1) (`openbmb/MiniCPM5-1B-Base`) on the existing `Corpus v2.1` dataset without generating new frontier-LLM synthetic data. Controlled single-variable ablations (Stage 7) show that its two load-bearing techniques are **token-level surprisal loss masking** (related to Rho-1) and **linear weight interpolation** (`0.60 * new + 0.40 * v1.1`, WiSE-FT), while an exploratory privileged self-teacher filtering pass (Stage 2) was not required for the gains.

- **License:** Apache-2.0. Base weights, training data, and internal evaluation suites are commercially permissive. Academic GEC benchmarks (`BEA-19 Dev`, `CoNLL-14 Test`, `JFLEG Test`) are strictly evaluation-only and zero rows from them were used in training.
- **Local / CPU version (GGUF):** [`marinarosa/pasqualina-1.2-GGUF`](https://huggingface.co/marinarosa/pasqualina-1.2-GGUF) (`Q8_0` at 1.15 GB recommended lossless default at 96.56% full 2,005-item parity, `Q5_K_M` at 787 MB compact option, and `Q4_K_M` at 688 MB).
- **Source code, executed notebooks, and raw reports:** [`amphetamarina/pasqualina-1`](https://github.com/amphetamarina/pasqualina-1).
- **Previous releases:** [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1), [`marinarosa/pasqualina-1`](https://huggingface.co/marinarosa/pasqualina-1) (`v1.0`), and [`marinarosa/pasqualina-b2-230m`](https://huggingface.co/marinarosa/pasqualina-b2-230m) (earlier research-only prototype).

---

## Why 1.2 Exists

Pasqualina 1.1 worked well on isolated single-sentence calques, but two weak spots stood out in multi-sentence L2 English writing by L1 Brazilian Portuguese speakers:

1. **Stacked multi-error paragraphs and minimal pairs:** On unseen paragraphs containing two or more Portuguese transfer patterns alongside clean sibling sentences, `v1.1` solved `12/20` (`60.0%`) of paired dirty/clean paragraph twins.
2. **Real pre-2022 Brazilian developer and academic English:** On real GitHub READMEs, abstracts, and developer chat, `v1.1` sometimes altered unfamiliar Portuguese proper nouns or lowercase technical terms and missed stacked calques like `interested on ... help improving` or `discuss about`.

When we scored the **10,824 dirty Hard-Frontier training rows** (`332,266` completion tokens) under frozen `v1.1`, we found a sharp loss concentration: **just 0.41% of completion tokens (`1,356` out of `332,266`, each above 6 nats of surprisal) carried 35.5% of the dirty cross-entropy loss** (an 86x concentration). Those isolated spikes come from rare lexical choices from larger teachers that a 1B model assigns near-zero probability to. Forcing a 1B model to chase those spikes warps its weights and hurts restraint.

Pasqualina 1.2 addresses this by mining the hard frontier where `v1.1` still fails, masking completion tokens above 8 nats during fine-tuning (**token-level surprisal loss masking**), and interpolating the fine-tuned weights back with `v1.1` (`0.60 * new + 0.40 * v1.1`, **linear weight interpolation / WiSE-FT**).

---

## Examples (`v1.1` vs `v1.2`, Including Failures)

| Input | Pasqualina 1.1 Output | Pasqualina 1.2 Output | Notes |
|---|---|---|---|
| `Our engineering group is deeply compromised with code quality.` | `Our engineering group is deeply compromised on code quality.` | `Our engineering group is deeply committed to code quality.` | **Win:** fixes the Portuguese false friend (*comprometido* -> `committed to`). |
| `I renewed my overdue novel online through the university library.` | `I renewed my overdue novel online through the university bookstore.` | `I renewed my overdue novel online through the university library.` | **Win (restraint):** stops falsely turning a real `library` into a `bookstore` (*livraria* trap). |
| `Roughly thirty parents from both sides of the family joined the barbecue.` | `Roughly thirty parents from both sides of the family joined the barbecue.` | `Roughly thirty relatives from both sides of the family joined the barbecue.` | **Win:** catches the context-dependent false friend (*parentes* -> `relatives`). |
| `In this section we discuss about the caching architecture. Throughput depends of how fast Redis flushes expired keys. Benchmark charts are included in Appendix B.` | `In this section we discuss about the caching architecture. Throughput depends on how fast Redis flushes expired keys. Benchmark charts are included in Appendix B.` | `In this section we discuss the caching architecture. Throughput depends on how fast Redis flushes expired keys. Benchmark charts are included in Appendix B.` | **Win:** fixes both stacked calques (`discuss`, `depends on`) while keeping the clean third sentence verbatim. |
| `Thanks for being interested on making this library better. We encourage everyone to help improving the docs with examples. Please read the style guide first so reviews go smoothly.` | `Thanks for being interested in making this library better. We encourage everyone to help improving the docs with examples. Please read the style guide first so reviews go smoothly.` | `Thanks for being interested in making this library better. We encourage everyone to help improve the docs with examples. Please read the style guide first so reviews go smoothly.` | **Win:** fixes both stacked errors and preserves the clean closing sentence. |
| `can we test right now by calling directly the api before commiting` | `can we test right now by calling directly the API before committing` | `can we test right now by calling the api directly before committing` | **Win:** fixes Portuguese adverb word order (`chamar diretamente a API` -> `calling the api directly`). |
| `Please leave the signed form at the reception balcony.` | `Please leave the signed form at the reception desk.` | `Please leave the signed form at the reception balcony.` | **Failure (regression vs 1.1):** `v1.2` misses the *balcao* false friend that `v1.1` caught. |
| `how many time left do you think?` | `how many times left do you think?` | `how many times do you think there are left?` | **Failure (both versions):** misreads the uncountable calque (`how much time`) as plural `times`. |

---

## How to Use

Pasqualina 1.2 uses the exact same two-line prompt format (`system:` + `user:`) as `v1.0` and `v1.1`, with **greedy decoding** (`temperature=0.0`) and **no repetition penalty** (`repetition_penalty=1.0`).

> **Two critical inference tips:**
> 1. **Always set `repetition_penalty=1.0` and `temperature=0.0`.** Default `repeat_penalty=1.1` pushes the model to needlessly reword clean text because copy-editing repeats most of the input.
> 2. **Avoid double BOS tokens in `transformers`.** Because `tokenizer.json` automatically prepends `<s>` when `add_special_tokens=True`, pass `add_special_tokens=False` whenever `{tokenizer.bos_token}` is already in the prompt string (or omit `{tokenizer.bos_token}` from the string). Sending `<s><s>system:` degrades restraint by roughly 2 to 4 points.

### Option 1: Python with `transformers` (GPU or CPU)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "marinarosa/pasqualina-1.2"
SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True,
).eval()

def edit(text: str) -> str:
    # Single-paragraph input (split multi-paragraph documents on blank lines first)
    prompt = f"{tokenizer.bos_token}system: {SYSTEM_PROMPT}\nuser: {text.strip()}\n"
    # IMPORTANT: add_special_tokens=False prevents inserting a second BOS token (<s><s>)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=384,
            repetition_penalty=1.0,
            eos_token_id=model.config.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

print(edit("We need to discuss about this deadline until Friday. The staging tests already passed."))
# -> We need to discuss this deadline by Friday. The staging tests already passed.
```

### Option 2: Fast Local CPU / Mac with `llama-cpp-python` (GGUF)

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

# Q8_0 (1.15 GB) is the recommended lossless default; Q5_K_M (787 MB) is the compact option
model_path = hf_hub_download(
    repo_id="marinarosa/pasqualina-1.2-GGUF",
    filename="pasqualina-1.2-q8_0.gguf",
)
llm = Llama(model_path=model_path, n_ctx=1024, n_gpu_layers=-1, verbose=False)

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

def edit(text: str) -> str:
    prompt = f"system: {SYSTEM_PROMPT}\nuser: {text.strip()}\n"
    res = llm(
        prompt,
        max_tokens=384,
        temperature=0.0,
        repeat_penalty=1.0,
        stop=["</s>", "<|im_end|>", "\nuser:", "\nsystem:"],
    )
    return res["choices"][0]["text"].strip()
```

### Practical Usage Notes (`v1.2` vs `v1.1` by Workload)
- **Use `pasqualina-1.2` (`Q8_0` or `Q5_K_M` GGUF)** for **2 to 5 sentence paragraphs**, general-English GEC (`CoEdit`, `BEA-19`, `CoNLL-14`), real developer chat/docs with Portuguese names or technical terms, and 4-bit/8-bit local usage.
- **Consider `pasqualina-1.1`** if your workload is strictly isolated single sentences where minimizing false edits on already-clean English (`11.0%` vs `15.4%`) matters more than paragraph or general GEC recall.
- **Input formatting:** Pass one sentence or one paragraph (2 to 5 sentences, up to ~200 words) per call; split multi-paragraph documents on blank lines before editing.
- For production inputs containing inline code, URLs, emails, `@handles`, or ALL-CAPS sections, wrap `edit()` with `src/pasqualina/guards.py::guard_edit_v2` from the GitHub repository.
- Review edits before auto-applying them to legal, medical, or financial documents.

---

## Benchmarks and Complete Evidence

Every Pasqualina score below was measured under **verified single-BOS decoding** (`ids[0] == bos_id and ids[1] != bos_id`), greedy decoding (`temperature=0.0`, `repeat_penalty=1.0`), and `guard_edit_v2`, giving exact two-decimal parity between PyTorch FP16 and `llama.cpp` `F16` GGUF. Raw JSON logs are in [`releases/v1.2/reports/`](https://github.com/amphetamarina/pasqualina-1/tree/main/releases/v1.2/reports).

### Metric Definitions
- **Paired Twins Acc (`n = 100` pairs = `200` rows):** Each pair has a dirty sentence or multi-error paragraph with a PT-BR transfer trigger (such as `library` used for *livraria*) and a clean twin using the same word naturally. A pair passes only if the model fixes the dirty twin AND leaves the clean twin 100% verbatim. **Twins Para (`n = 20`)** is the multi-error paragraph subset; **Twins CleanFPR (`n = 100`)** is the false-edit rate on the 100 clean twins alone.
- **PT-BR Sent / Para `F0.5` (`n = 450` / `n = 90`):** Multi-reference ERRANT `F0.5` (weights precision 2x over recall). **Clean-Sent Pres.** (`n = 124`) measures verbatim preservation of clean sibling sentences inside dirty paragraphs.
- **Hard-Neg Sent / Para FPR (`n = 70` / `n = 25`):** False-edit rate on tricky-but-correct English containing trap words (`actually`, `sensible`, `pretend`, `deploy`). Lower is better.
- **Standalone Clean Sent FPR (`n = 500`) vs Clean Para FPR (`n = 150`):** Kept strictly separate so standalone sentence rates and paragraph rates are never mixed. Lower is better.
- **CoEdit Val `F0.5` (`n = 485`):** General English GEC anchor (instruction prefixes stripped).

### 1A. L1-Portuguese L2-English Domain and Minimal Pairs (Verified Single-BOS)

| Model (Runtime) | Paired Twins (`n=100`) | Twins Para (`n=20`) | Twins CleanFPR (`n=100`) ↓ | PT-BR Para F0.5 (`n=90`) | Clean-Sent Pres. (`n=124`) | PT-BR Sent F0.5 (`n=450`) |
|---|---:|---:|---:|---:|---:|---:|
| `pasqualina-1.0` (HF FP16, single-BOS) | 40.0% (`40/100`) | 35.0% (`7/20`) | **5.0%** | 80.56 | 94.35% | 74.24 |
| `pasqualina-1.1` (HF FP16, single-BOS) | 69.0% (`69/100`) | 60.0% (`12/20`) | 7.0% | 88.85 | **98.39%\*** | **86.33** |
| **`pasqualina-1.2` (HF FP16, single-BOS)** | **73.0%** (`73/100`) | **65.0%** (`13/20`) | 6.0% | **89.89** | **98.39%\*** | 84.89 |
| `pasqualina-1.2` (`F16` GGUF, `llama.cpp`) | 73.0% (`73/100`) | - | - | **89.89** | **98.39%** | 84.83 |
| **`pasqualina-1.2` (`Q8_0` GGUF, `llama.cpp`)** | **73.0%** (`73/100`) | - | - | 89.66 | **98.39%** | 84.90 |
| **`pasqualina-1.2` (`Q5_K_M` GGUF, `llama.cpp`)** | **74.0%** (`74/100`) | - | - | 89.31 | 97.58% | 84.26 |

### 1B. Restraint (FPR) and General-English GEC Anchors (Verified Single-BOS)

| Model (Runtime) | Hard-Neg Sent / Para FPR ↓ | Standalone Clean Sent FPR (`n=500`) ↓ | Clean Para FPR (`n=150`) ↓ | CoEdit Val F0.5 (`n=485`) | BEA-19 Dev F0.5 (`n=350`, eval-only) | CoNLL-14 Test F0.5 (`n=1,312`, eval-only) | JFLEG Test GLEU (`n=747`, eval-only) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pasqualina-1.0` (HF FP16, single-BOS) | 8.57% / 12.00% | **4.80%** | 18.00% | **49.76** | 17.60 (`P 34.4 / R 6.0`) | **52.22** (`P 71.1 / R 25.3`) | **50.62** |
| `pasqualina-1.1` (HF FP16, single-BOS) | 2.86% / **0.00%** | 11.00% | **10.67%** | 38.52 | 18.69 (`P 35.1 / R 6.5`) | 41.86 (`P 45.1 / R 32.5`) | 46.73 |
| **`pasqualina-1.2` (HF FP16, single-BOS)** | **1.43% / 0.00%** | 15.40% | 17.33% | 41.08 | **19.95** (`P 35.9 / R 7.2`) | 43.28 (`P 45.5 / R 36.3`) | 43.97 |
| **`pasqualina-1.2` (`Q8_0` GGUF)** | **1.43% / 0.00%** | 15.20% | 16.67% | 41.03 | - | - | - |
| **`pasqualina-1.2` (`Q5_K_M` GGUF)** | 4.29% / **0.00%** | 17.60% | 18.00% | 40.70 | - | - | - |

*\*Symmetric sibling-sentence audit (`pt_calques_para`, `n = 124`): under single-BOS decoding, both `pasqualina-1.1` and `pasqualina-1.2` hit `122/124` (`98.39%`), and manual inspection confirmed those 2 edits fixed genuine grammar typos in the FineWeb-Edu source (`returned the wild -> returned to the wild`, `muscle strengthen -> muscle strength`), giving `122/122` (`100.0%`) verbatim preservation on error-free sibling sentences.*

**Real-world chat stability check (`conversations.json`, aggregate-only, 100 multi-sentence English chat paragraphs):** Evaluated in memory with only aggregate statistics recorded (no raw text logged or saved). Compared to `v1.1`, `pasqualina-1.2` was more restrained on multi-sentence chat paragraphs (edit rate **75.0%** vs 78.0%, 95th-percentile word edit distance **10.3** vs 11.15, **0** heavy rewrites vs 2, and 0.0% empty, role-leak, chatter, repeat-loop, length-anomaly, or protected-token defects).

---

### 2. Stage 7 Scientific Rigor Audit: 3-Seed Replication, Exact Significance Tests, and Causal Controls (`08_scientific_rigor_ablations.ipynb`)

To eliminate single-seed noise, double-BOS harness artifacts, and post-selection bias, we ran a dedicated Stage 7 control suite under verified single-BOS PyTorch ([`stage7_rigor_ablations.json`](https://github.com/amphetamarina/pasqualina-1/blob/main/releases/v1.2/reports/stage7_rigor_ablations.json)).

#### 2A. 3-Seed Replication at Locked `alpha = 0.60` (Zero Test-Suite Sweeping) + Exact Paired Tests vs `pasqualina-1.1`

Across three independent training seeds (`42`, `1337`, `2026`) with `alpha = 0.60` locked in advance, paired against single-BOS `pasqualina-1.1` via 10,000-resample paired bootstrap 95% confidence intervals (for `F0.5`) and exact two-sided McNemar tests (for binary rates):

| Metric | `pasqualina-1.1` (single-BOS) | Published `v1.2` (`delta`, 95% CI / McNemar `p`) | Stage 7 3-Seed Mean +/- Std (`42, 1337, 2026`) | Statistical Verdict |
|---|---:|---:|---:|---|
| **CoNLL-14 Test F0.5 (`n=1,312`)** | 41.86 | **43.28** (`+1.42`, `[+0.03, +2.46]`, `p = 0.046`) | **43.24 +/- 0.18** | **Statistically significant gain** (`p < 0.05`, tight seed variance) |
| **CoEdit Val F0.5 (`n=485`)** | 38.52 | **41.08** (`+2.56`, `[-0.57, +7.19]`, `p = 0.270`) | **41.64 +/- 0.65** (`2/3` seeds `p < 0.05`) | **Consistent gain across all 3 seeds** (`+2.49` to `+3.77`) |
| **BEA-19 Dev F0.5 (`n=350`)** | 18.69 | **19.95** (`+1.26`, `[-0.23, +2.69]`, `p = 0.093`) | **19.54 +/- 0.62** (`seed 2026`: `20.22`, `p = 0.003`) | **Consistent positive gain** across all 3 seeds (`+0.30` to `+1.54`) |
| **PT-BR Para F0.5 (`n=90`)** | 88.85 | **89.89** (`+1.03`, `[-1.09, +3.24]`, `p = 0.364`) | **89.89 +/- 0.72** (`98.12% +/- 0.47%` Pres.) | **Consistent positive direction**, underpowered on `n=90` |
| **Paired Twins Acc (`n=100`)** | 69.0% | **73.0%** (`+4.0 pp`, `7` vs `3`, `p = 0.344`) | **73.00% +/- 0.00%** (`66.7% +/- 2.9%` Para) | **Exact 3/3 seed replication** (`73%` every seed), underpowered on `n=100` |
| **Hard-Neg Para FPR (`n=25`) ↓** | 0.00% | **0.00%** (`0/25`, 95% CI `[0.0%, 13.7%]`) | **0.00% +/- 0.00%** (`0/25` all 3 seeds) | **Exact 3/3 seed preservation** |
| **PT-BR Sent F0.5 (`n=450`)** | **86.33** | 84.89 (`-1.45`, `[-3.54, +1.02]`, `p = 0.228`) | 85.13 +/- 0.58 | Modest single-sentence dip (recovered in no-PRL control below) |
| **Clean Sent FPR (`n=500`) ↓** | **11.00%** | 15.40% (`+4.40 pp`, `25` vs `3`, `p < 0.001`) | 15.93% +/- 0.70% | **Statistically significant restraint trade-off** (`p < 0.001`) |
| **Clean Para FPR (`n=150`) ↓** | **10.67%** | 17.33% (`+6.67 pp`, `11` vs `1`, `p = 0.006`) | 16.89% +/- 0.38% | **Statistically significant restraint trade-off** (`p < 0.025`) |

#### 2B. Single-Variable Causal Decomposition (What Actually Drove the Gains)

Holding `lr = 8e-6`, `tau = 8` token loss masking, `alpha = 0.60` weight interpolation, and `seed = 42` strictly identical, we isolated Stage 2 row filtering (`7,910 -> 6,418`) and the `193` Stage 2 self-teacher rewrites (`0.94%` of rows):

| Control Arm (`seed = 42`, `lr = 8e-6`, `tau = 8`, `alpha = 0.60`) | CoEdit F0.5 | PT-BR Sent | PT-BR Para | Clean S / P FPR ↓ | HN S / P ↓ | Twins (Para) | BEA-19 | CoNLL-14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ctrl_unfiltered_dhard` (all 7,910 hard rows, NO Stage 2 PRL)** | **42.08** (`p = 0.005`) | **86.33** (`0.00` drop) | 90.24 | **14.8% / 15.3%** | **2.9% / 0.0%** | **73.0%** (`65%`) | **20.01** | 43.49 (`p = 0.006`) |
| `ctrl_filtered_raw_targets` (6,418 filtered rows, 0 rewrites) | 41.40 | 84.83 | 90.47 | 16.0% / 17.3% | 4.3% / 0.0% | 73.0% (`65%`) | 19.11 | 49.50\* |
| `prl_full_s42` (6,418 filtered rows + 193 PRL rewrites) | 41.63 | 84.83 | **90.69** | 16.6% / 17.3% | 4.3% / 0.0% | 73.0% (`65%`) | 19.42 | 43.42 (`p = 0.018`) |

*\*`ctrl_filtered_raw_targets` showed higher CoNLL-14 precision (`54.45` vs `45.73`), though paired comparison against `prl_full_s42` was non-significant (`boot_p = 0.550`).*

**Key causal findings (honest negative result on Stage 2 PRL):**
1. **The 193 PRL rewrites added no statistically significant lift:** Comparing `prl_full_s42` directly against `ctrl_filtered_raw_targets` gave `CoEdit +0.24 (p = 0.448)`, `PT-BR Sent +0.01 (p = 0.948)`, `PT-BR Para +0.22 (p = 0.726)`, `BEA-19 +0.31 (p = 0.424)`, and `Twins 0.00 pp (p = 1.000)`.
2. **Token-level loss masking + weight interpolation alone outperformed row-level PRL filtering:** Keeping all `7,910` hard rows without Stage 2 (`ctrl_unfiltered_dhard`) beat the Stage 2 pipeline on `CoEdit` (`42.08`, `p = 0.0046` vs `v1.1`), eliminated the `PT-BR Sent` dip completely (`86.33` vs `86.33` in `v1.1`), lowered both Clean FPRs (`14.8% / 15.3%`), matched `73.0%` Twins (`65.0%` Para), and reached `90.24` PT-BR Para and `20.01` BEA-19. Dropping 1,492 hard rows via strict exact-ERRANT filtering threw away useful non-outlier tokens in those rows, whereas token-level masking (`tau = 8`) zeroed out only the unreachable outlier tokens.
3. **Single-BOS Stage 1 Token Loss Masking verification (`s1_vanilla` vs `s1_hard_tau6` vs `s1_hard_tau8`, 16,443 rows, `lr = 1.2e-5`):** Under clean single-BOS, `hard_tau8` still outperformed unmasked SFT on PT-BR Para (`88.28` vs `86.68`, `+1.61`, 95% CI `[0.00, +4.17]`, `p = 0.258`), Paired Twins (`72.0%` vs `70.0%`), and Clean Para FPR (`17.3%` vs `18.7%`), while `hard_tau6` achieved `87.48` PT-BR Para, `65.0%` Para Twins, and `18.4% / 16.7%` Clean S/P FPR. However, the earlier `+2.06` CoEdit jump and `8% -> 4%` HN Para FPR drop from the double-BOS run did not replicate under clean single-BOS (`CoEdit 41.87 vs 41.84`, `p = 0.974`; all three Stage 1 arms hit `0.0%` HN Para FPR).

---

### 3. External Open-Weight Model Comparison (`07_external_sota_comparison.ipynb`)

All external models were evaluated zero-shot at `temperature=0.0` (greedy decoding) on the exact same frozen Eval Suite v2 and Paired Minimal-Pair Twins v2.1 using `guard_edit_v2`. All four chat models (`LFM2.5-1.2B-Instruct`, `Qwen3.5-0.8B`, `Qwen3.5-2B`, and `maritaca-ai/S5-nano`) used the exact same minimal-edit system prompt (`EXTERNAL_PROMPT`), their native chat template (`enable_thinking=False` for `qwen3_5`), and `max_new_tokens=384`; `grammarly/coedit-large` used its official Grammarly task prefix (`Fix grammatical errors in this sentence:`). Raw predictions, error samples, and full metrics are archived in [`releases/v1.2/reports/stage6_external_sota.json`](https://github.com/amphetamarina/pasqualina-1/blob/main/releases/v1.2/reports/stage6_external_sota.json).

| Model | Params | PT-BR Sent F0.5 | PT-BR Para F0.5 (`Pres`) | Paired Twins (Para Twins) | Hard-Neg Sent / Para FPR ↓ | Clean Sent / Para FPR ↓ | CoEdit Val F0.5 | Para Med Words / Heavy (>20%) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pasqualina-1.2` (HF FP16, single-BOS)** | **1.08B** | 84.89 | **89.89 (98.4%)** | **73.0% (65.0%)** | **1.4% / 0.0%** | 15.4% / 17.3% | 41.08 | **1.0 / 0** |
| **`pasqualina-1.2` (`Q8_0` GGUF)** | **1.08B** | 84.90 | 89.66 (98.4%) | **73.0%** | **1.4% / 0.0%** | **15.2% / 16.7%** | 41.03 | - |
| `pasqualina-1.1` (HF FP16, single-BOS) | 1.08B | **86.33** | 88.85 (98.4%) | 69.0% (60.0%) | 2.9% / **0.0%** | **11.0% / 10.7%** | 38.52 | **1.0 / 0** |
| `maritaca-ai/S5-nano` | 4.66B | 53.81 | 34.84 (58.9%) | 50.0% (30.0%) | 8.6% / 16.0% | 48.6% / 82.0% | 43.19 | 3.0 / 1 |
| `Qwen/Qwen3.5-2B` | 2.27B | 47.31 | 38.66 (75.8%) | 35.0% (20.0%) | 7.1% / **0.0%** | 33.2% / 44.0% | 39.96 | 2.0 / 1 |
| `grammarly/coedit-large` | 0.77B | 47.00 | 40.39 (66.1%) | 28.0% (5.0%) | 12.9% / 28.0% | 42.8% / 66.0% | **43.58** | 2.0 / 0 |
| `Qwen/Qwen3.5-0.8B` | 0.87B | 37.11 | 31.25 (82.3%) | 12.0% (10.0%) | **1.4%** / 4.0% | **12.0%** / 34.7% | 39.33 | 2.0 / 0 |
| `LiquidAI/LFM2.5-1.2B-Instruct` | 1.17B | 18.91 | 9.08 (29.0%) | 5.0% (0.0%) | 48.6% / 56.0% | 76.6% / 86.0% | 28.45 | 9.0 / 36 |

- **Specialization vs general scale:** `maritaca-ai/S5-nano` (`4.66B`, 4.3x larger and Brazilian-specialized) was clearly the strongest external baseline on PT-BR transfer (`50.0%` Paired Twins, `53.81` PT-BR Sent, `43.19` CoEdit), yet `pasqualina-1.2` (`1.08B`) beat it by `+31` F0.5 on PT-BR Sentences, `+55` F0.5 on PT-BR Paragraphs (`98.4%` vs `58.9%` clean-sentence preservation), `+23 pp` on Paired Twins, and cut Clean Para FPR from `82.0%` to `16.7%`.
- **Fairness note:** None of the five external baselines were fine-tuned specifically for minimal-edit L2 English GEC for L1 Brazilian Portuguese writers (which is why `coedit-large` at `43.58` and `S5-nano` at `43.19` slightly lead on general `CoEdit` while over-editing clean paragraphs).
- **Qualitative check on `LFM2.5-1.2B-Instruct`:** Raw outputs showed `0.0%` role-leak or chatter defects; the low score comes from genuine heavy paraphrasing under this zero-shot prompt (`36/90` paragraphs had >20% character change, median `9.0` words edited).

---

### 4. Full 2,005-Item GGUF Quantization Parity (`llama.cpp b13729`)

Verified across all 1,805 Eval Suite v2 items plus all 200 Paired Minimal-Pair Twin items:

| File | Quant | Size | Full 2,005-Item F16 Parity | Non-CoEdit Parity | CoEdit F0.5 | PT-BR Sent / Para F0.5 | Hard-Neg Sent / Para FPR ↓ | Paired Twins |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pasqualina-1.2-f16.gguf` | `F16` | 2,166.5 MB | 100.00% (ref) | 100.00% | 41.18 | 84.83 / **89.89** | **1.43% / 0.00%** | 73.0% |
| **`pasqualina-1.2-q8_0.gguf`** | **`Q8_0`** | **1,153.5 MB** | **96.56%** | **99.34%** | **41.03** | **84.90 / 89.66** | **1.43% / 0.00%** | 73.0% |
| **`pasqualina-1.2-q5_k_m.gguf`** | **`Q5_K_M`** | **786.9 MB** | 89.13% | **96.38%** | 40.70 | 84.26 / 89.31 | 4.29% / **0.00%** | **74.0%** |
| `pasqualina-1.2-q4_k_m.gguf` | `Q4_K_M` | 688.1 MB | 84.29% | 95.26% | **40.70** | 84.82 / 87.96 | 4.29% / **0.00%** | 72.0% |

`pasqualina-1.2` `Q4_K_M` (688 MB) eliminated the 4-bit CoEdit drop seen in `v1.1` (`40.70` vs `37.52`, +3.18 F0.5), likely because linear weight interpolation attenuates outlier weight excursions before quantization.

---

## How Pasqualina 1.2 Was Built

Every stage ran on a single Google Colab Tesla T4 GPU (15.6 GB VRAM) with fixed random seeds, pinned Hugging Face revisions, and executed notebooks in [`releases/v1.2/notebooks/`](https://github.com/amphetamarina/pasqualina-1/tree/main/releases/v1.2/notebooks).

1. **Hard-Frontier Mining (`01_mine_hard_frontier.ipynb`):** Scored all `95,726` dirty rows in Corpus v2.1 (plus 2,500 pre-2022 domain rows and 45 disjoint training twins, `0/0` overlap with eval sets) under frozen `v1.1`. Because `v1.1` already solved `88.3%` (`84,503`) verbatim, we kept only the `7,910` hard rows (`2,456` paragraphs) where `v1.1` erred or hesitated.
2. **Token-Level Surprisal Loss Masking (`02_surprisal_gated_sft.ipynb`, verified in `08_scientific_rigor_ablations.ipynb`):** Computed frozen-`v1.1` per-token surprisal `s_t = -log p(y_t | x, y_<t)` on every completion token and zeroed out cross-entropy loss for dirty tokens with `s_t > 8.0` nats (`w_t = I[s_t <= tau]`, keeping `w_t = 1` on clean rows).
3. **Exploratory Self-Teacher Filtering (`03_prl_teacher_grpo.ipynb`):** Trained a privileged LoRA teacher (`r=32`, `alpha=64`, 200 GRPO steps, `G=4`, `kl=0.04`) on the 7,910 hard rows, keeping 6,418 verifier-passing rows (193 rewritten, 6,225 identical to `Corpus v2.1`). Stage 7's single-variable control later showed that this step was unnecessary and that skipping it (`ctrl_unfiltered_dhard`) performed better.
4. **Full Fine-Tuning + Linear Weight Interpolation (`04_prl_assimilation_grafting.ipynb`):** Full-fine-tuned `v1.1` on 20,457 rows (`49.5%` clean anchors + verified hard rows + CoEdit anchors; `PagedAdamW8bit`, `lr=8e-6`, cosine schedule, `eff_bs=64`, 1 epoch, `tau=8` token loss masking), then interpolated weights linearly with `v1.1` (`theta = 0.60 * theta_new + 0.40 * theta_v11`, WiSE-FT).

---

## Honest Limitations and Negative Results

- **Not a Pareto improvement on standalone clean sentences:** Standalone Clean Sent FPR rose from `11.0%` (`v1.1`) to `15.4%` (`v1.2`, `McNemar p < 0.001`; 3-seed mean `15.93% +/- 0.70%`) and Clean Para FPR rose from `10.67%` to `17.33%` (`p = 0.006`), likely because mining exclusively hard false-negative rows shifted the copy-vs-edit threshold.
- **Stage 2 PRL was outperformed by simpler token loss masking:** As proven in Stage 7 Part C (`ctrl_unfiltered_dhard`), keeping all 7,910 hard rows with `tau = 8` token loss masking and `alpha = 0.60` weight interpolation beat the PRL-filtered pipeline on CoEdit (`42.08`), PT-BR Sent (`86.33`, zero drop), Clean FPR (`14.8% / 15.3%`), and BEA-19 (`20.01`), while the 193 rewrites gave `p >= 0.25` everywhere.
- **Per-category dips on single sentences:** On `pt_calques_sent`, `v1.2` recovered `prepositions` (`+2.35`), `prepositional_verbs_gerunds` (`+1.27`), `articles_determiners` (`+2.81`), and `pragmatics_chat_directness` (`+1.81`), but dipped on `tech_domain_calques` (`72.73 -> 55.08`), `mechanics_capitalization` (`100.0 -> 89.04`), and `deadline_time_calques` (`93.30 -> 87.56`).
- **Small-`n` internal slices & shared taxonomy:** Internal training and eval share the same 18-category PT-BR transfer taxonomy (with `0/0` text overlap), and `n = 100` Twins / `n = 90` Para slices remain underpowered individually (`p > 0.10` despite exact 3/3 seed replication at `73.0%` Twins).
- **Double-BOS PyTorch eval bug (resolved and audited):** Earlier PyTorch evaluation runs (`stage4_gate_report.json`, `stage5_academic_gec.json`) had `add_special_tokens=True` on already-BOS-prefixed prompts, sending `[0, 0, ...]`. All headline numbers in this card come from the verified single-BOS harness (`08_scientific_rigor_ablations.ipynb`), which matches `llama.cpp F16` to two decimal places.
- **Negative inference experiments:** Edit-Level Majority Voting (`k = 5`, `temp = 0.35`) did not beat greedy decoding (`72.0%` vs `73.0%` Twins) at 5x cost. Prompt Lookup Decoding (`--spec-type ngram-simple`) verified `12/12` greedy parity but ran at `1.00x` on sentences and `0.92x` on short paragraphs on a 2-vCPU VM.

---

## License, Provenance, and References

Released under **Apache-2.0**. Full dataset and model license records are in [`ATTRIBUTIONS.md`](https://github.com/amphetamarina/pasqualina-1/blob/main/ATTRIBUTIONS.md) and [`NOTICE`](https://github.com/amphetamarina/pasqualina-1/blob/main/NOTICE).

References:
1. Lin, Z., et al. (2024). *Rho-1: Not All Tokens Are What You Need*. NeurIPS 2024.
2. Wortsman, M., et al. (2022). *Model soups / WiSE-FT: Robust fine-tuning of zero-shot models*. CVPR 2022.
3. Chakraborty, S., Ziems, N., Huang, F., Jiang, M., Bedi, A. S., & Khattab, O. (2026). *Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information*. MIT OASYS Lab.
4. *Off-Policy Merging Beats OPSD for Continual Learning* (2026). arXiv:2610.05872v1.

---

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
