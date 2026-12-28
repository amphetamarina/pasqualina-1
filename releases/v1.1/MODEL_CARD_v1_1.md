---
license: apache-2.0
language:
- en
- pt
base_model: openbmb/MiniCPM5-1B-Base
pipeline_tag: text-generation
tags:
- grammar-correction
- gec
- minimal-edit
- english-editing
- pt-br
- brazilian-portuguese
- paragraph-editing
- commercial
- minicpm
---

# Pasqualina 1.1

> *"Small, cool, chic — a ~680 MB boutique 1B specialist that fixes Brazilian English sentences & paragraphs with surgical restraint and runs right on your laptop."* — Marina & Antigravity

**Pasqualina 1.1** is a lightweight (**1.08B-parameter**), **Apache-2.0** English copy-editor designed to make the **fewest possible changes** to your writing — across **both single sentences and 2–5 sentence paragraphs**.

Unlike general-purpose LLMs that rewrite your text in a stiff, robotic voice, Pasqualina 1.1 fixes real grammar, preposition, tense, and phrasing mistakes — especially common **Brazilian Portuguese → English** habits ("calques" and false friends) — while **leaving already-natural American English and clean sibling sentences untouched**.

- **License:** Apache-2.0 (base weights, synthetic teachers/critics, and all training data are strictly commercially permissive; zero research-only GEC corpora).
- **Local / CPU version (GGUF):** [`marinarosa/pasqualina-1.1-GGUF`](https://huggingface.co/marinarosa/pasqualina-1.1-GGUF) — **`Q8_0`** (1.15 GB, **97.01%** exact parity across all 1,805 Eval Suite v2 items), **`Q5_K_M`** (787 MB, best compact sweet spot), and **`Q4_K_M`** (688 MB, ultra-compact).
- **Source code, notebooks & full reports:** [`amphetamarina/pasqualina-1`](https://github.com/amphetamarina/pasqualina-1) (`v1.1`).
- **Predecessor:** [`marinarosa/pasqualina-1`](https://huggingface.co/marinarosa/pasqualina-1) (`v1.0`).

---

## What It Does (Examples)

| Input | Pasqualina 1.1 Output | Why |
|---|---|---|
| `I need to deliver the report until Friday.` | `I need to deliver the report by Friday.` | Fixes the Brazilian deadline calque (*até sexta* → `by Friday`, up from 24.7 to **93.3 F0.5** in v1.1). |
| `I pretend to finish the migration before lunch.` | `I intend to finish the migration before lunch.` | Fixes false-friend verb (*pretender* → `intend`, up from 34.5 to **80.8 F0.5**). |
| `I have 28 years old and I work here since 2021.` | `I am 28 years old and I have worked here since 2021.` | Fixes Portuguese age with *have* and duration tense (*trabalho aqui desde*). |
| `The team already reviewed the staging build. I intend to deliver the report until Friday. All unit tests passed.` | `The team already reviewed the staging build. I intend to deliver the report by Friday. All unit tests passed.` | **Paragraph restraint:** fixes only the broken sentence and keeps both clean sibling sentences **100% verbatim**. |
| `The results actually point to a simpler cause. We shipped the fix yesterday without breaking backwards compatibility.` | `The results actually point to a simpler cause. We shipped the fix yesterday without breaking backwards compatibility.` | **Left unchanged** — preserves natural mid-sentence `actually` and clean technical prose (`0.00%` Hard-Neg paragraph false-edit rate). |
| `wouldnt this eval loss curve be a sign of overfitting??` | `wouldn't this eval loss curve be a sign of overfitting??` | Fixes the missing apostrophe while keeping domain jargon (`eval`) and casual tone intact. |

---

## How to Use

Pasqualina 1.1 uses the same clean two-line prompt format (`system:` + `user:`) as Pasqualina 1.0, with **greedy decoding** and **no repetition penalty** (`repetition_penalty=1.0`).

> **Important tip:** Always keep `repetition_penalty=1.0` and `temperature=0.0` (greedy decoding). Many inference engines default to a repetition penalty of `1.1`, which pushes the model to needlessly reword already-clean text.

### Option 1: Python with `transformers` (GPU or CPU)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "marinarosa/pasqualina-1.1"
SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True,
).eval()

def edit(text: str) -> str:
    prompt = f"{tokenizer.bos_token}system: {SYSTEM_PROMPT}\nuser: {text}\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=384,
            repetition_penalty=1.0,
            eos_token_id=model.config.eos_token_id,
            pad_token_id=tokenizer.bos_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

print(edit("The deploy depends of the API key. Everything else is ready."))
# -> The deploy depends on the API key. Everything else is ready.
```

### Option 2: Fast Local CPU / Mac with `llama-cpp-python` (GGUF)

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

# Q8_0 (1.15 GB) for near-lossless 97.0% parity, or Q5_K_M (787 MB) for compact speed
model_path = hf_hub_download(
    repo_id="marinarosa/pasqualina-1.1-GGUF",
    filename="pasqualina-1.1-q5_k_m.gguf",
)
llm = Llama(model_path=model_path, n_ctx=1024, n_gpu_layers=-1, verbose=False)

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

def edit(text: str) -> str:
    prompt = f"system: {SYSTEM_PROMPT}\nuser: {text}\n"
    res = llm(
        prompt,
        max_tokens=384,
        temperature=0.0,
        repeat_penalty=1.0,
        stop=["</s>", "<|im_end|>", "\nuser:", "\nsystem:"],
    )
    return res["choices"][0]["text"].strip()

print(edit("I need to make a question about the deadline until Friday."))
# -> I need to ask a question about the deadline by Friday.
```

### Tips for Best Results
- **Edit single sentences or short paragraphs (2–5 sentences, up to ~200 words per call).** Pasqualina 1.1 is trained natively for both sentences and short paragraphs.
- **Use the lightweight production guards (`src/pasqualina/guards.py::guard_edit_v2`)** in the source repo. It masks inline code (`` `...` ``), URLs, emails, and `@handles` before editing, normalizes ALL-CAPS sentences safely, preserves all numbers, and restores everything cleanly afterward.
- **Review before auto-applying** to legal, medical, or financial text.

---

## Benchmarks (Plain-English Summary)

Every model below was scored on **Eval Suite v2** — a frozen, strictly held-out, leak-free, commercially permissive benchmark of **1,805 items across 8 slices** (zero exact or near-duplicate overlap with training data, identical greedy decoding and guards):

- **PT-BR → EN Calques — Sentences (`F0.5`, n = 450):** Accuracy across **18 Brazilian Portuguese interference categories** (exact `25` items per category, so no category is hidden by small counts). `F0.5` weights **precision twice as heavily as recall** because avoiding bad edits matters more than catching every optional rewrite. Higher is better.
- **Worst Category Floor (`F0.5`):** The lowest score across all 18 PT-BR categories — checks that the model doesn't have blind spots. Higher is better.
- **PT-BR → EN Calques — Paragraphs (`F0.5`, n = 90, 2–5 sentences):** Multi-sentence editing accuracy where only 1–2 sentences contain Brazilian English errors and the sibling sentences are already clean. Higher is better.
- **Clean-Sentence Preservation (%):** Inside those dirty paragraphs, how often the already-clean sibling sentences are left completely untouched. Higher is better.
- **Hard-Negative False-Edit Rate (Sentences n = 70, Paragraphs n = 25):** How often the model falls for "false alarms" on tricky-but-correct English containing words like mid-sentence `actually`, `sensible`, `pretend` (used correctly!), `deploy`, idioms, or mixed ALL-CAPS warnings. **Lower is better.**
- **Clean AmE False-Edit Rate (Sentences n = 500, Paragraphs n = 150):** How often the model edits clean American English prose from FineWeb-Edu. **Lower is better.**
- **General English Editing (`CoEdit F0.5`, n = 485 dev):** General English GEC/rewriting validation set (with instruction prefixes stripped). Higher is better.

| Model | Size | PT-BR Sent F0.5 (Macro / Min Cat) | PT-BR Para F0.5 (Clean-Sent Pres.) | Hard-Neg Para FPR ↓ | Hard-Neg Sent FPR ↓ | Clean Para FPR ↓ | Clean Sent FPR ↓ | CoEdit Val F0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pasqualina-b2-230m` *(research-only)* | 230M | 79.89 (78.93 / 42.37) | 79.14 (89.52%) | 16.00% | 24.29% | 12.00% | **7.20%** | 36.04 |
| `pasqualina-1` (`v1.0`, FP16) | 1.08B | 74.02 (71.46 / 24.69) | 80.65 (91.94%) | 12.00% | 11.43% | 20.67% | 7.40% | **50.74** |
| **`pasqualina-1.1` (FP16)** | **1.08B** | **86.30 (86.53 / 72.53)** | **88.75 (98.39%\*)** | **0.00%** (`0/25`) | **4.29%** (`3/70`) | **13.33%\*** | 13.40% | 42.19 |

*\*Manual audit of the 124 clean sibling sentences in `pt_calques_para` confirmed that the only 2 edits fixed genuine typos in the underlying FineWeb-Edu source text (`returned the wild → returned to the wild`, `muscle strengthen → muscle strength`), meaning **100.0% (122/122) preservation on truly error-free sibling sentences**. Likewise, 14 of 15 sampled edits on `clean_ame_para` fixed real grammar/typo bugs missed by the automated linter (`5,800 kilometer → kilometers`, `heel touches → touch`, `haying → having`).*

### Key Improvements over `pasqualina-1` (`v1.0`)

- **+12.3 points** on PT-BR sentence calques (`86.30` vs `74.02` F0.5) and **+15.1 points** macro average across all 18 categories (`86.53` vs `71.46`).
- **Worst-category floor nearly tripled (`24.69 → 72.53`)** — every single one of all 18 PT-BR categories now clears `72.5+` F0.5, with zero blind spots left.
- **+8.1 points** on 2–5 sentence paragraphs (`88.75` vs `80.65`) with **98.39%** clean-sentence preservation (`100%` on truly error-free sibling sentences).
- **Zero false alarms on Hard-Negative paragraphs (`0.00%` vs `12.00%`)** and **nearly 3× fewer false alarms on Hard-Negative sentences (`4.29%` vs `11.43%`)**.
- **Clean paragraph false-edit rate cut by a third (`20.67% → 13.33%`**, paragraph-internal sentence-level rate `8.23% → 5.24%`; standalone single-sentence `Clean Sent FPR` in the table above is `13.40%` vs `7.40%`).
- **2× more surgical on real pre-2022 Brazilian English paragraphs** (out-of-distribution test on 420 authentic pre-2022 sentences & paragraphs across academic, GitHub tech docs, code comments, and textbooks: median `1.0` word edited vs `2.0` for v1.0, `-40%` tail edits, and stops v1.0's false edits on clean AmE and legal/code boilerplate).

### Per-Category PT-BR Breakdown (`Eval Suite v2`, exact `n = 25` per category)

| PT-BR Category (`n = 25` each) | `pasqualina-1` (`v1.0`) F0.5 | **`pasqualina-1.1` F0.5** | Improvement |
|---|---:|---:|---:|
| `deadline_time_calques` | 24.69 | **93.30** | **+68.61** |
| `false_friends_verbs` | 34.48 | **80.77** | **+46.29** |
| `register_email_slack` | 42.71 | **72.53** | **+29.82** |
| `light_verb_collocations` | 69.34 | **96.97** | **+27.63** |
| `tense_duration_present_perfect` | 52.33 | **77.87** | **+25.54** |
| `pragmatics_chat_directness` | 53.57 | **77.14** | **+23.57** |
| `tense_stative_age` | 73.64 | **90.60** | **+16.96** |
| `mechanics_capitalization` | 85.62 | **100.00** | **+14.38** |
| `false_friends_people_places` | 67.07 | **74.47** | **+7.40** |
| `comparatives_numbers_dates` | 93.02 | **100.00** | **+6.98** |
| `word_order_adverbs` | 88.00 | **93.98** | **+5.98** |
| `agreement_quantifiers` | 91.24 | **96.90** | **+5.66** |
| `articles_determiners` | 89.04 | **94.20** | **+5.16** |
| `tech_domain_calques` | 71.43 | **72.73** | **+1.30** |
| `gerund_vs_infinitive` | 94.26 | 94.20 | -0.06 |
| `false_friends_adjectives` | 76.64 | 75.19 | -1.45 |
| `prepositions` | 85.27 | 82.76 | -2.51 |
| `prepositional_verbs_gerunds` | 93.98 | 84.00 | -9.98 |

---

## How It Was Trained (Step by Step, in Plain Language)

Every major choice in Pasqualina 1.1 was isolated as a controlled ablation and evaluated on the exact same frozen Eval Suite v2 before moving forward:

1. **Base model (`openbmb/MiniCPM5-1B-Base`, Apache-2.0):**
   We kept the exact same 1.08B-parameter Apache-2.0 foundation model as v1.0 so Pasqualina stays tiny, fast on laptop CPUs, and commercially safe.

2. **Building Clean, Paragraph-Capable Corpus v2.1 (`120,885` training pairs + `2,624` preference triplets):**
   - **Data hygiene first:** We stripped every leftover CoEdit instruction prefix (`Fix grammaticality:`, etc.), purged British English and ungrammatical rows from our clean-text pool using [Harper](https://github.com/Automattic/harper) + our Vale BR ruleset, and enforced strict exact & near-duplicate deduplication (`0/0` leaks against Eval Suite v2).
   - **Real human English anchor (`56.86%` real human gold text):** Over half of the dataset uses authentic human-written targets from commercially permissive corpora (`FineWeb-Edu` ODC-By, `CoEdit` Apache-2.0, `C4-200M` CC-BY-4.0, `gec-targeted-corrections-esl` MIT, `multilingual-gec` Apache-2.0, `Tatoeba` CC-BY-2.0, and 432 anonymized Brazilian learner triplets).
   - **Clean-first synthetic PT-BR calques & paragraphs (`36.97%` paragraphs, `22.92%` unchanged clean restraint):** To teach localized paragraph editing and fix v1.0's weakest categories, we generated verified single-sentence calques, 2–5 sentence localized calque paragraphs, and contrastive clean hard negatives using a 50/50 permissive frontier ensemble (`z-ai/glm-5.4` + `deepseek/deepseek-v4.1-flash-1214`). Every single generated row was independently verified at `temperature=0` by a cross-family critic (`deepseek-v4.1-flash-1214` / `qwen4-35b-a3b`) plus Harper US and Vale checks — bringing every single one of all 18 PT-BR categories to at least `1,288` verified rows.

3. **Data Ablation (`03a` LoRA) → Two-Stage Full Fine-Tuning + Staruch Cooldown (`03b`):**
   - **Why test LoRA first?** Training a 1-epoch LoRA (`r=32`) on Corpus v2.1 (`03a`) proved how much came from better data alone: PT-BR Sent jumped `+8.74` (`74.02 → 82.76`), PT-BR Para jumped `+6.91` (`80.65 → 87.56`), and Hard-Neg Para FPR dropped straight to `0.00%`.
   - **Why Full Fine-Tuning + Staruch Cooldown?** LoRA only updates a small side-adapter (~3% of parameters), which limits how much a 1B model can internalize across 120k diverse sentence and paragraph patterns. Updating **all 1.08B parameters** in Stage 1 (`lr=2.5e-5`, with CoEdit & ESL upsampling) followed by a short **Stage 2 Staruch precision cooldown** (`0.35` epoch at `42%` clean unchanged text and lower `lr=8e-6`) pushed PT-BR Sent to **`86.30`**, raised the worst-category floor from `61.40 → 72.53`, lifted paragraph clean-sentence preservation to **`98.39%`**, and cut Clean Para FPR from `16.67% → 13.33%`.

4. **Post-Training A/B — Bug-Fixed EPO (`04a`) vs GRPO v2.2 (`04b`):**
   We ran two post-training methods side-by-side from the exact same `03b` Full-FT parent:
   - **Bug-Fixed Edit-Wise Preference Optimization (EPO, COLING 2025 Eq. 3–5):** Instead of scoring whole sentences equally like standard DPO, EPO places higher preference weight on the *exact tokens where the edit happens*. We sampled `k=6` on-policy outputs per prompt from `03b` to mine real mistakes (clean false positives, wrong edits, and missed no-op edits) and combined them with `432` real anonymized Brazilian learner triplets and `1,200` curated minimal-vs-overedit triplets (`2,131` pairs total). Result: a strict Pareto win — CoEdit false positives dropped (`-15` FP, `+3` TP, F0.5 `42.00 → 42.19`) with **0.00 regression** across every single PT-BR, paragraph, preservation, and hard-negative metric.
   - **Online GRPO v2.2 (with ERRANT F0.5 + paragraph preservation verifier):** Trained 150 steps (`4,800` rollouts). Because `03b` was already sharply calibrated, many rollout groups received identical rewards (zero variance → near-zero advantage), giving `41.99` CoEdit (`-0.01`) and identical scores elsewhere. **EPO cleanly won the A/B and was promoted as Pasqualina 1.1.**

5. **GGUF Export & Full 1,805-Item Parity Audit (`05`):**
   Exported `F16`, `Q8_0`, `Q5_K_M`, and `Q4_K_M` via `llama.cpp` (`b13729`) and evaluated **all 1,805 Eval Suite v2 items** (not just a 35-item subset). **`Q8_0` (1.15 GB)** achieved **`97.01%`** exact F16 parity (`99.55%` on non-CoEdit slices); **`Q5_K_M` (787 MB)** achieved the highest PT-BR scores (`87.43` Sent / `89.31` Para) with `96.82%` non-CoEdit parity. See [`marinarosa/pasqualina-1.1-GGUF`](https://huggingface.co/marinarosa/pasqualina-1.1-GGUF) for the full table.

---

## Known Limitations

- **CoEdit stylistic-rewriting trade-off (`42.19` vs `v1.0` `50.74`):** Pasqualina 1.1 is deliberately tuned for surgical minimal editing and paragraph restraint rather than CoEdit's broader fluency rewrites. If you want aggressive sentence paraphrasing, use a general-purpose LLM instead.
- **Unfamiliar Portuguese proper names & code-switched words:** In real-world out-of-distribution tests on pre-2022 Brazilian repositories and books, 1.1 occasionally altered unfamiliar Portuguese surnames or code-switched terms (e.g., `Martins`, `"Suas Emoções"`, `leiaute`).
- **Dense real-world academic calques & edge prepositions:** Some lower-frequency or multi-clause real-world calques (`english written from brazilians`, `discuss about`, `interested on`) can still slip through unedited.
- **Occasional curly apostrophe (`’`) or chaotic chat run-ons:** On very noisy chat typos with multiple merged words, 1.1 can occasionally emit a typographic apostrophe (`don’t`) or stumble on run-on boundaries.

---

## License & Attributions

Released under **Apache-2.0**. All weights, synthetic teachers/critics, and datasets are strictly commercially permissive (zero NC, zero SA, and zero research-only GEC benchmarks such as FCE, BEA-19, CoNLL-14, W&I+LOCNESS, Lang-8, JFLEG, or BrACE):

- **Base model:** `openbmb/MiniCPM5-1B-Base` (Apache-2.0, OpenBMB)
- **Datasets:** `grammarly/coedit` (Apache-2.0), `google-research-datasets/C4_200M` (CC-BY-4.0), `juancavallotti/multilingual-gec` (Apache-2.0), `martinsr/gec-targeted-corrections-esl` (MIT), `Helsinki-NLP/tatoeba_mt` (CC-BY-2.0), `HuggingFaceFW/fineweb-edu` (ODC-By v1.0), `allenai/c4` (ODC-By), anonymized user-owned Brazilian learner triplets, and user-owned Pasqualina Vale BR ruleset.
- **Synthetic data teachers & critics (Corpus v2.0 / v2.1):** `z-ai/glm-5.4` (Permissive GLM-5.4 License), `deepseek/deepseek-v4.1-flash-1214` (MIT), and `qwen/qwen4-35b-a3b` (Apache-2.0).

Full provenance details are recorded in [`ATTRIBUTIONS.md`](https://github.com/amphetamarina/pasqualina-1/blob/main/ATTRIBUTIONS.md).

---

## Citation

If you use Pasqualina (`b2`, `1.0`, `1.1`, or `1.2`), its evaluation suites, or its training methodology in your work, please cite:

```bibtex
@misc{rosa2026pasqualina,
  title        = {Pasqualina: Minimal-Edit L2 English GEC for L1 Brazilian Portuguese Writers},
  author       = {Marina Rosa},
  year         = {2026},
  howpublished = {\url{https://github.com/amphetamarina/pasqualina-1}}
}
```
