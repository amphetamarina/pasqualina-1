---
license: apache-2.0
language:
- en
- pt
base_model: marinarosa/pasqualina-1.2
pipeline_tag: text-generation
tags:
- minimal-edit
- gec
- grammar-correction
- l2-english
- l1-brazilian-portuguese
- pt-br
- paragraph-editing
- token-loss-masking
- weight-interpolation
- commercial
- gguf
- llama-cpp
---

# Pasqualina 1.2 (GGUF): Minimal-Edit L2 English GEC for L1 Brazilian Portuguese Writers

GGUF quantized exports of [`marinarosa/pasqualina-1.2`](https://huggingface.co/marinarosa/pasqualina-1.2) (**Apache-2.0**, 1.08B `LlamaForCausalLM` derived from `openbmb/MiniCPM5-1B-Base`) for fast local CPU and GPU inference with `llama.cpp` and `llama-cpp-python`.

Pasqualina 1.2 is a minimal-edit L2 American English Grammatical Error Correction (GEC) model for L1 Brazilian Portuguese writers. It edits single sentences and short paragraphs (2 to 5 sentences) using minimal changes while preserving clean American English, trained with token-level surprisal loss masking and linear weight interpolation (WiSE-FT).

---

## Available Quantizations and Full 2,005-Item Parity Audit

Converted with pinned `llama.cpp` (`b13729`, `convert_hf_to_gguf.py` + `llama-quantize`) and evaluated against the unquantized `F16` GGUF reference across **all 2,005 items** of frozen Eval Suite v2 (1,805 items across 8 slices) plus Paired Minimal-Pair Twins v2.1 (100 dirty/clean pairs = 200 items), using `temperature=0.0`, `repeat_penalty=1.0`, and `guard_edit_v2`:

| File | Quant | Size | Full 2,005-Item F16 Parity | Non-CoEdit Parity (`1,520`) | CoEdit Val F0.5 | PT-BR Sent F0.5 | PT-BR Para F0.5 (Clean-Sent Pres.) | Hard-Neg Sent / Para FPR ↓ | Standalone Clean Sent FPR ↓ | Paired Twins | Recommendation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`pasqualina-1.2-q8_0.gguf`** | **`Q8_0`** | **1,153.5 MB** | **96.56%** | **99.34%** | **41.03** | **84.90** | **89.66 (98.39%)** | **1.43% / 0.00%** | **15.20%** | 73.0% | **Recommended lossless default** (clears 95% full-suite parity gate) |
| **`pasqualina-1.2-q5_k_m.gguf`** | **`Q5_K_M`** | **786.9 MB** | 89.13% | **96.38%** | 40.70 | 84.26 | 89.31 (97.58%) | 4.29% / **0.00%** | 17.60% | **74.0%** | **Recommended compact default** (highest Paired Twins, saves 367 MB) |
| `pasqualina-1.2-q4_k_m.gguf` | `Q4_K_M` | 688.1 MB | 84.29% | 95.26% | **40.70** | 84.82 | 87.96 (97.58%) | 4.29% / **0.00%** | 16.00% | 72.0% | Ultra-compact (fixes `v1.1` `Q4_K_M` CoEdit drop: `37.52 -> 40.70`) |
| `pasqualina-1.2-f16.gguf` | `F16` | 2,166.5 MB | 100.00% (ref) | 100.00% | 41.18 | 84.83 | **89.89 (98.39%)** | **1.43% / 0.00%** | 15.40% | 73.0% | Unquantized FP16 GGUF reference |

### Key GGUF Improvements over `pasqualina-1.1-GGUF`
- **`Q8_0` (`1.15 GB`)** beats `v1.1 Q8_0` on PT-BR Paragraphs (`89.66` vs `88.85`), CoEdit (`41.03` vs `40.56`), and Hard-Neg Sent FPR (`1.43%` = `1/70` vs `2.86%`), while holding `0.00%` Hard-Neg Para FPR and `98.39%` clean-sentence preservation.
- **`Q5_K_M` (`787 MB`)** reaches **74.0%** Paired Minimal-Pair Twin accuracy (+5.0 pp over `v1.1` FP16's 69.0%) with `0.00%` Hard-Neg Para FPR.
- **`Q4_K_M` (`688 MB`)** jumps **+3.18 F0.5** on CoEdit (`37.52 -> 40.70`), removing the 4-bit quantization degradation seen on long multi-edit sentences in `v1.1`.

---

## Quickstart (`llama-cpp-python`)

> **Important:** Always set `repeat_penalty=1.0` and `temperature=0.0`. The default `llama.cpp` repetition penalty (`1.1`) causes unnecessary rewrites on clean text.

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

model_path = hf_hub_download(
    repo_id="marinarosa/pasqualina-1.2-GGUF",
    filename="pasqualina-1.2-q8_0.gguf",  # or "pasqualina-1.2-q5_k_m.gguf"
)
llm = Llama(model_path=model_path, n_ctx=1024, n_gpu_layers=-1, verbose=False)

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

def edit(text: str) -> str:
    prompt = f"system: {SYSTEM_PROMPT}\nuser: {text.strip()}\n"
    out = llm(
        prompt,
        max_tokens=384,
        temperature=0.0,
        repeat_penalty=1.0,
        stop=["</s>", "<|im_end|>", "\nuser:", "\nsystem:"],
    )
    return out["choices"][0]["text"].strip()

print(edit("We need to discuss about this deadline until Friday. The staging tests already passed."))
# -> We need to discuss this deadline by Friday. The staging tests already passed.
```

For production inputs containing inline code, URLs, emails, `@handles`, or ALL-CAPS headings, wrap `edit()` with [`src/pasqualina/guards.py::guard_edit_v2`](https://github.com/amphetamarina/pasqualina-1/blob/main/src/pasqualina/guards.py).

### Decoding Notes
- **Use greedy decoding (`temperature=0.0`).** Edit-Level Majority Voting (`k = 5`, `temp = 0.35`) was 5x slower and did not beat greedy decoding (`72.0%` vs `73.0%` Paired Twins).
- **Prompt Lookup Decoding (`--spec-type ngram-simple`):** Verified `12/12` exact greedy parity on sentences and paragraphs, but ran at `1.00x` on short sentences (`1365` vs `1370 ms`) and `0.92x` on short paragraphs (`4530` vs `4161 ms`) on a 2-vCPU Colab VM.

---

## License and Attributions

Apache-2.0. Quantized from [`marinarosa/pasqualina-1.2`](https://huggingface.co/marinarosa/pasqualina-1.2). See [`ATTRIBUTIONS.md`](https://github.com/amphetamarina/pasqualina-1/blob/main/ATTRIBUTIONS.md) and [`NOTICE`](https://github.com/amphetamarina/pasqualina-1/blob/main/NOTICE) for complete provenance records.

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
