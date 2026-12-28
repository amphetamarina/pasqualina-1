---
license: apache-2.0
language:
- en
- pt
base_model: marinarosa/pasqualina-1.1
pipeline_tag: text-generation
tags:
- minimal-edit
- gec
- grammar-correction
- english-editing
- pt-br
- brazilian-portuguese
- paragraph-editing
- commercial
- gguf
- llama-cpp
---

# Pasqualina 1.1 (GGUF)

> *"Small, cool, chic — a ~680 MB boutique 1B specialist that fixes Brazilian English sentences & paragraphs with surgical restraint and runs right on your laptop."* — Marina & Antigravity

GGUF quantized exports of [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1) (**Apache-2.0**, 1.08B `LlamaForCausalLM` based on `openbmb/MiniCPM5-1B-Base`) for fast local CPU/GPU inference via `llama.cpp` and `llama-cpp-python`.

Pasqualina 1.1 is a commercially licensed minimal-edit American English copy-editor specialized for **Brazilian Portuguese → English** writing across **both single sentences and 2–5 sentence paragraphs**. It makes the fewest possible changes and copies already-natural American English and clean sibling sentences verbatim.

---

## Available Quantizations & Full 1,805-Item Parity Verification

Converted with `llama.cpp` (`b13729`, `convert_hf_to_gguf.py` + `llama-quantize`) and verified against the unquantized `F16` GGUF reference across **all 8 slices (1,805 items) of frozen Eval Suite v2** (`temperature=0.0`, `repeat_penalty=1.0`, wrapped in `src/pasqualina/guards.py::guard_edit_v2`):

| File | Quant | Size | Full 1,805-Item F16 Parity | Non-CoEdit Parity (`1,320`) | PT-BR Sent F0.5 | PT-BR Para F0.5 (Pres.) | Hard-Neg Sent / Para FPR ↓ | CoEdit F0.5 | Recommendation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`pasqualina-1.1-q8_0.gguf`** | **`Q8_0`** | **1,153.5 MB** | **97.01%** | **99.55%** | **86.98** | **88.85** (`98.39%`) | **2.86% / 0.00%** | **40.56** | **Recommended lossless default** (clears `>= 95%` full-suite parity gate) |
| **`pasqualina-1.1-q5_k_m.gguf`** | **`Q5_K_M`** | **786.9 MB** | 88.86% | **96.82%** | **87.43** | **89.31** (`98.39%`) | 4.29% / **0.00%** | **40.43** | **Recommended compact sweet spot** (highest PT-BR scores, saves 367 MB) |
| `pasqualina-1.1-q4_k_m.gguf` | `Q4_K_M` | 688.1 MB | 83.88% | 95.08% | 86.31 | 88.52 (`98.39%`) | **2.86% / 0.00%** | 37.52 | Ultra-compact (`100%` Battery 35 & Hard-Neg parity; `-3.3` pts on long CoEdit) |
| `pasqualina-1.1-f16.gguf` | `F16` | 2,166.5 MB | 100.00% (ref) | 100.00% | 86.33 | 88.85 (`98.39%`) | 2.86% / 0.00% | 40.84 | Unquantized FP16 GGUF reference |

> **Why we recommend `Q8_0` or `Q5_K_M` over `Q4_K_M`:** Testing all 1,805 items (instead of only 35 sentences) showed that while `Q4_K_M` (688 MB) still scores `100%` parity on Battery 35 and Hard-Negatives and keeps strong PT-BR accuracy (`86.31` Sent / `88.52` Para), 4-bit quantization loses 3.3 F0.5 points on long multi-edit CoEdit paragraphs. **`Q5_K_M` (787 MB)** and **`Q8_0` (1.15 GB)** avoid that drop completely.

---

## Quickstart (`llama-cpp-python`)

> **Important:** Always set `repeat_penalty=1.0` and `temperature=0.0`. The default `llama.cpp` repetition penalty (`1.1`) causes unnecessary rewrites on clean text.

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

model_path = hf_hub_download(
    repo_id="marinarosa/pasqualina-1.1-GGUF",
    filename="pasqualina-1.1-q5_k_m.gguf",  # or "pasqualina-1.1-q8_0.gguf"
)
llm = Llama(model_path=model_path, n_ctx=1024, n_gpu_layers=-1, verbose=False)

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

def edit(text: str) -> str:
    prompt = f"system: {SYSTEM_PROMPT}\nuser: {text}\n"
    out = llm(
        prompt,
        max_tokens=384,
        temperature=0.0,
        repeat_penalty=1.0,
        stop=["</s>", "<|im_end|>", "\nuser:", "\nsystem:"],
    )
    return out["choices"][0]["text"].strip()

print(edit("I intend to deliver the report until Friday. The team already reviewed the staging build."))
# -> I intend to deliver the report by Friday. The team already reviewed the staging build.
```

For production use, wrap `edit()` with the zero-latency paragraph-aware guards in [`src/pasqualina/guards.py`](https://github.com/amphetamarina/pasqualina-1/blob/main/src/pasqualina/guards.py) (sentence-level ALL-CAPS normalization, inline-code/URL/email/`@handle` masking, digit preservation, and role-label stripping).

---

## Evaluation Summary (FP16 Reference on Frozen Eval Suite v2)

See [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1) for the full 18-category breakdown and plain-English training walkthrough:
- **PT-BR → EN Sentence Calques (`n = 450`, 18 categories):** **86.30 F0.5** (`+12.28` vs v1.0; macro **86.53**, worst category **72.53** vs `24.69` in v1.0)
- **PT-BR → EN Paragraph Calques (`n = 90`, 2–5 sentences):** **88.75 F0.5** (`+8.10` vs v1.0) with **98.39%** clean-sentence preservation (`100%` on truly error-free sibling sentences)
- **Hard-Negative Paragraph FPR (`n = 25`):** **0.00%** (`0/25`, down from `12.00%` in v1.0)
- **Hard-Negative Sentence FPR (`n = 70`):** **4.29%** (`3/70` FP16; **2.86%** `2/70` on `F16`/`Q8_0`/`Q4_K_M` GGUF)
- **Clean AmE Paragraph FPR (`n = 150`):** **13.33%** FP16 / **10.67%** `Q8_0` & `Q5_K_M` (down from `20.67%` in v1.0)

---

## License & Attributions

Apache-2.0. Quantized from [`marinarosa/pasqualina-1.1`](https://huggingface.co/marinarosa/pasqualina-1.1) (fine-tuned from `openbmb/MiniCPM5-1B-Base`, Apache-2.0, on strictly commercially permissive datasets and synthetic teachers/critics only). See [`ATTRIBUTIONS.md`](https://github.com/amphetamarina/pasqualina-1/blob/main/ATTRIBUTIONS.md) for complete provenance notices.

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
