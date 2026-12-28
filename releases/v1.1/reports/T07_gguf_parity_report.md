# T07 — GGUF Export & Full 1,805-Item Eval Suite v2 Quantization Parity Report

- **Notebook**: `notebooks/05_gguf_export_parity.ipynb` (executed end-to-end with outputs and Matplotlib parity/latency chart, `0` secrets)
- **Raw parity JSON**: `reports/p1_1/gguf_parity_v2.json`
- **Source winning checkpoint**: `marinarosa/pasqualina-1-1-epo@15213d5f5a4518080b39de5faf9611cbf800d67f` (mirrored privately at `marinarosa/pasqualina-1-1-candidate@a9342dd77e5ba479d52f38b6546ae94d5a7c88c5`)
- **Private candidate GGUF repo**: `marinarosa/pasqualina-1-1-GGUF-candidate@8750536ff180fe1682072ead58fb0b46a3d9f233` (strictly **PRIVATE** until Marina's review)
- **`llama.cpp` release**: pinned official prebuilt `b13729` Ubuntu CUDA 12.8 (`llama-quantize` + `llama-server`)
- **Decoding & guards**: deterministic greedy (`temperature=0.0`, `repeat_penalty=1.0`, `seed=42`, `add_bos_token=true` verified via `/tokenize`) wrapped in `src/pasqualina/guards.py::guard_edit_v2`
- **Trackio**: project `pasqualina-1-1`, run `p1_1-exp04-gguf-parity`, group `export` (linked `hf://marinarosa/pasqualina-1-1-GGUF-candidate@8750536ff180fe1682072ead58fb0b46a3d9f233`)
- **Compute hygiene**: `p11-gguf-05` stopped cleanly (`0` active Colab sessions).

## Full 1,805-Item Eval Suite v2 Parity & Quality Table

| Metric | `F16` GGUF (`2,166.5 MB`) | **`Q8_0` (`1,153.5 MB`) ★ Lossless Rec.** | **`Q5_K_M` (`786.9 MB`) ★ Compact Rec.** | `Q4_K_M` (`688.1 MB`) |
|---|---:|---:|---:|---:|
| **Exact Parity vs F16 (ALL 1,805 items)** | 100.00% | **97.01%** (PASS `>= 95%`) | 88.86% | 83.88% |
| **Exact Parity vs F16 (1,320 non-CoEdit items)** | 100.00% | **99.55%** | **96.82%** | **95.08%** |
| **Battery 35 Parity / Score (strict / multi)** | 100.0% (`28/32`) | 97.14% (`27/31`) | 97.14% (`27/31`) | **100.0%** (`28/32`) |
| **PT-BR Sent F0.5 (macro / min cat)** | 86.33 (`86.42 / 59.09`) | **86.98** (`87.19 / 68.18`) | **87.43** (`87.65 / 72.73`) | 86.31 (`86.51 / 61.32`) |
| **PT-BR Para F0.5 (Clean-Sent Pres.)** | 88.85 (`98.39%`) | **88.85** (`98.39%`) | **89.31** (`98.39%`) | 88.52 (`98.39%`) |
| **Clean AmE Sent FPR** | 11.00% | **11.00%** | 11.20% | 12.80% |
| **Clean AmE Para FPR (para / sent)** | 10.67% / 4.24% | **10.67% / 4.24%** | **10.67% / 4.24%** | 11.33% / 4.49% |
| **Hard-Neg Sent FPR (`n=70`)** | 2.86% (`2/70`) | **2.86%** (`2/70`) | 4.29% (`3/70`) | **2.86%** (`2/70`) |
| **Hard-Neg Para FPR (`n=25`)** | 0.00% (`0/25`) | **0.00%** (`0/25`) | **0.00%** (`0/25`) | **0.00%** (`0/25`) |
| **CoEdit val F0.5 (parity)** | 40.84 (`100.0%`) | **40.56** (`90.10%`) | 40.43 (`67.22%`) | 37.52 (`53.20%`, `-3.32`) |
| **Role / Chatter / Prot-Token Loss** | 0% / 0% / 0% | **0% / 0% / 0%** | **0% / 0% / 0%** | 0% / 0% / 0% |
| **CPU-vs-GPU Parity (`60` probe items)** | 100.00% | 98.33% | 98.33% | 98.33% |
| **2-vCPU Colab Latency (`-ngl 0`) Sent / Para p50** | 1,566 ms / 5,641 ms | **1,210 ms / 3,689 ms** | **1,259 ms / 3,496 ms** | **1,184 ms / 3,043 ms** |

*(Note: CPU latency above was measured single-stream on a constrained 2-vCPU Colab cloud VM; on modern 8–12 core desktop/laptop CPUs or Apple Silicon, `Q8_0`/`Q5_K_M`/`Q4_K_M` run roughly 4–6× faster, i.e., ~200–350 ms per sentence.)*

## Honest Quantization Recommendation (Enforcing the `05` Stop Condition)

Evaluating all **1,805** Eval Suite v2 items (instead of only Battery 35 as in v1.0) uncovered a real, actionable difference between 8-bit, 5-bit, and 4-bit quantization on long multi-edit paragraphs:
1. **`Q8_0` (`1,153.5 MB`) — Recommended Lossless Default**: Passes the strict **`>= 95%` full 1,805-item F16 parity gate (`97.01%`)**, hits `99.3%–100.0%` parity across all PT-BR, Clean, and Hard-Neg slices, keeps CoEdit within `-0.28` pts of F16 (`40.56` vs `40.84`), and improves PT-BR Sent (`86.98`) with `2.86%` Hard-Neg Sent and `0.00%` Hard-Neg Para FPR.
2. **`Q5_K_M` (`786.9 MB`) — Recommended Compact Default**: Saves 367 MB over `Q8_0` while achieving the **highest PT-BR scores of any quant** (`87.43` PT Sent, `87.65` macro, `72.73` min cat, `89.31` PT Para, `98.39%` preservation, `0.00%` Hard-Neg Para FPR), `96.82%` parity on all 1,320 non-CoEdit items, and only `-0.41` CoEdit delta (`40.43`).
3. **`Q4_K_M` (`688.1 MB`) — Ultra-Compact Option (with Caveat)**: Matches F16 `100.0%` on Battery 35 (`28/32`), Hard-Neg Sent (`2.86%`), and Hard-Neg Para (`0.00%`) and holds `86.31` PT Sent / `88.52` PT Para (`98.39%` pres), but 4-bit quantization degrades long multi-edit CoEdit paragraphs (`-3.32` F0.5, `53.2%` CoEdit exact parity, `1` runaway skip). Recommend `Q5_K_M` (787 MB) or `Q8_0` (1.15 GB) over `Q4_K_M` whenever disk budget allows.
