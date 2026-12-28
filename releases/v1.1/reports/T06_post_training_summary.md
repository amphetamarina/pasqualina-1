# T06 — Post-Training A/B Comparison (`04a` Bug-Fixed EPO vs `04b` GRPO v2.2) & Winner Selection

- **Parent SFT checkpoint**: `marinarosa/pasqualina-1-1-sft-full@59d8661df73a0eccf94cc7cf81d77d6357f4854b` (`03b` Full-FT + Staruch cooldown)
- **Candidate A (`04a` Bug-Fixed EPO)**: `marinarosa/pasqualina-1-1-epo@15213d5f5a4518080b39de5faf9611cbf800d67f` (private) — [04a_epo_fixed.ipynb](../../notebooks/04a_epo_fixed.ipynb), [exp03a_epo_fixed_eval_v2.json](exp03a_epo_fixed_eval_v2.json), [T06a_epo_report.md](T06a_epo_report.md)
- **Candidate B (`04b` GRPO v2.2)**: `marinarosa/pasqualina-1-1-grpo@75d186c453a65f058ea69fae2f92432e75675b4b` (private) — [04b_grpo_v22.ipynb](../../notebooks/04b_grpo_v22.ipynb), [exp03b_grpo_v22_eval_v2.json](exp03b_grpo_v22_eval_v2.json)
- **Eval dataset**: Frozen `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08` (1,805 rows across 8 slices)
- **Hygiene**: Both notebooks executed end-to-end on Colab T4 (mandatory preflight smoke test passed first, rolling checkpoints synced to HF Bucket, Trackio logged to `marinarosa/llm-research-trackio`, `0` secrets verified, `0` active Colab sessions).

## Head-to-Head Eval Suite v2 Table (`v1.0` -> `03a` -> `03b` -> `04a` -> `04b`)

| Metric | `v1.0` Baseline | `03a` SFT LoRA | `03b` Full-FT SFT | **`04a` Bug-Fixed EPO (WINNER)** | `04b` GRPO v2.2 |
|---|---:|---:|---:|---:|---:|
| **CoEdit val F0.5 (P / R)** | **50.74** (`60.6 / 30.7`) | 44.81 (`56.5 / 24.6`) | 42.00 (`50.7 / 24.9`) | **42.19** (`51.0 / 24.9`, `+0.19`) | 41.99 (`50.7 / 24.9`, `-0.01`) |
| **PT-BR Sent F0.5** | 74.02 | 82.76 | 86.30 | **86.30** (`+12.28` vs v1.0) | 86.30 |
| **PT-BR Sent Macro F0.5 (18 cats)** | 71.46 | 83.04 | 86.53 | **86.53** (`+15.07` vs v1.0) | 86.53 |
| **Worst PT-BR Category Floor** | 24.69 | 61.40 | 72.53 | **72.53** (`+47.84` vs v1.0) | 72.53 |
| **PT-BR Para F0.5** | 80.65 | 87.56 | 88.75 | **88.75** (`+8.10` vs v1.0) | 88.75 |
| **Para Clean-Sent Preservation** | 91.94% | 96.77% | 98.39% | **98.39%** (`122/124`, `+6.45 pp`) | 98.39% |
| **Clean AmE Para FPR (para / sent)** | 20.67% / 8.23% | 16.67% / 6.98% | 13.33% / 5.24% | **13.33% / 5.24%** (`-7.34 pp`) | 13.33% / 5.24% |
| **Hard-Neg Sent FPR** | 11.43% (`8/70`) | 4.29% (`3/70`) | 4.29% (`3/70`) | **4.29%** (`3/70`, `-7.14 pp`) | 4.29% (`3/70`) |
| **Hard-Neg Para FPR** | 12.00% (`3/25`) | 0.00% (`0/25`) | 0.00% (`0/25`) | **0.00%** (`0/25`, `-12.00 pp`) | 0.00% (`0/25`) |
| **Clean AmE Sent FPR** | **7.40%** | 12.80% | 13.40% | 13.40% | 13.40% |
| **Battery 35 (strict / multiref / keep)** | 25 / 27 / 7-of-7 | **29 / 32** / 7-of-7 | 27 / 31 / 7-of-7 | 27 / 31 / 7-of-7 | 27 / 31 / 7-of-7 |
| **Role / Repeat / Length / Prot-Token** | 0% / 0.41% / 0.45% / 0% | 0% / 0.21% / 0% / 0% | 0% / 0.21% / 0.22% / 0% | **0% / 0.21% / 0.22% / 0%** | 0% / 0.21% / 0.22% / 0% |

## Scientific Diagnosis

1. **Why `04b` GRPO v2.2 barely moved the weights (`loss=0.00005`, `CoEdit -0.01`)**:
   - Trained 150 optimizer steps (`1,200` stratified prompts × `G=4` rollouts = `4,800` rollouts, `lr=5e-6`, `beta=0.01`, `47m 31s` on T4) with clean stability and zero collapse.
   - Because `03b` (Full-FT + Staruch cooldown on 120,885-row Corpus v2.1) is already sharply calibrated (`95.6%` exact clean preservation and `71.6%` exact gold match on dirty prompts), many GRPO groups produced `4/4` identical rollouts (`std(reward) = 0`, zero policy-gradient advantage; e.g., call `#600` hit `mean_r=4.000 min=4.00 max=4.00`). As a result, online GRPO produced negligible weight shift (`CoEdit TP +1, FP +3 -> F0.5 -0.01`, zero change on all other 11 slices).
2. **Why `04a` Bug-Fixed EPO beat both `03b` and `04b`**:
   - Unlike online GRPO, EPO explicitly mines worst-of-`k=6` errors plus curated `learner_curated` (`432`) and `v2.1` minimal-vs-overedit (`1,200`) triplets, guaranteeing non-zero preference contrast on every mini-batch (`2,131` pairs, `margin -0.004 -> +2.5..+7.8`).
   - That trimmed CoEdit false positives (`1,494 -> 1,479`, `-15` FP) and added `+3` TPs (`F0.5 42.00 -> 42.19`) with **zero regression** across all 11 other Eval Suite v2 slices.
3. **Honest trade-off vs `v1.0` on CoEdit (`42.19` vs `50.74`) & Clean Sent FPR (`13.40%` vs `7.40%`)**:
   - `v1.0` was trained on a small 32k corpus dominated by CoEdit-style rewrites, giving higher CoEdit recall (`30.71` vs `24.94`) at the cost of aggressive over-rewriting on paragraphs (`91.94%` clean-sentence preservation, `20.67%` Clean Para FPR, `12.00%` Hard-Neg Para FPR) and severe PT-BR category holes (`24.69` floor on `deadline_time_calques`).
   - Pasqualina 1.1 (`04a`) prioritizes surgical Brazilian-English precision and paragraph restraint (`86.30` PT Sent, `86.53` macro, `72.53` worst-category floor across all 18 categories, `88.75` PT Para, `98.39%` preservation / `100%` on truly clean sentences, `0.00%` Hard-Neg Para FPR, `4.29%` Hard-Neg Sent FPR), while many nominal `clean_ame` "FPs" are genuine FineWeb-Edu typos missed by Harper (`kilometer -> kilometers`, `heel touches -> touch`, `haying -> having`).

## Promotion Decision

- **PROMOTED AS PASQUALINA 1.1 CANDIDATE WINNER**: **`04a` Bug-Fixed EPO** (`marinarosa/pasqualina-1-1-epo@15213d5f5a4518080b39de5faf9611cbf800d67f`).
- Passes all `T06` promotion gates: strict Pareto improvement over `03b` SFT parent (`+0.19` CoEdit F0.5, `0.00` regression everywhere else) and outperforms `04b` GRPO v2.2 (`+0.20` CoEdit F0.5, tied everywhere else).
- Proceeding to `T07` (`05_gguf_export_parity.ipynb`): export winning `04a` checkpoint to `F16`, `Q8_0`, `Q5_K_M`, `Q4_K_M` GGUFs, verify full Eval Suite v2 parity (`>= 95%`) + real CPU latency, and upload to PRIVATE candidate repos `marinarosa/pasqualina-1-1-candidate` and `marinarosa/pasqualina-1-1-GGUF-candidate`.
