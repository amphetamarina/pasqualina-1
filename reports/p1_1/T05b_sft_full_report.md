# T05b — Full Fine-Tuning BF16/FP16 + Two-Stage Staruch Schedule (`03b`) Report

- **Notebook**: `notebooks/03b_sft_fullft_schedule.ipynb` (executed with outputs and graphs)
- **Raw eval JSON**: `reports/p1_1/exp02b_sft_full_eval_v2.json`
- **Pinned model**: `marinarosa/pasqualina-1-1-sft-full@59d8661df73a0eccf94cc7cf81d77d6357f4854b` (private)
- **Base model**: `openbmb/MiniCPM5-1B-Base@777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987`
- **Corpus**: `marinarosa/pasqualina-1-1-corpus-v2@c47543d728c7ae1cedb049c246334c2d9a9635ef` (`143,035` Stage 1 rows with `2.5x` CoEdit + `2x` ESL upsampling; `65,962` Stage 2 Staruch rows at `42.0%` clean share)
- **Eval dataset**: `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08`
- **GPU used**: NVIDIA T4 (15.6 GB, FP16 + `paged_adamw_8bit` + gradient checkpointing; A100/H100/G4/L4 returned HTTP 503). Stage 1 (`2,235` steps) checkpointed cleanly to HF Bucket (`stage1/checkpoint-2235`); Stage 2 (`361` steps) resumed cleanly from `checkpoint-2235` after freeing Stage 1 RAM.
- **Trackio**: project `pasqualina-1-1`, run `p1_1-exp02b-sft-fullft-schedule`, group `sft`
- **Hygiene**: `0` secrets after stripping transient Trackio Gradio iframe output; `p11-sft-03b-s2` stopped (`0` active sessions).

## Eval Suite v2 Comparison (`v1.0` vs `03a` LoRA vs `03b` Full-FT + Staruch)

| Metric | `pasqualina-1-v1.0` | `03a` LoRA (1 ep) | `03b` Full-FT + Staruch | Delta vs `v1.0` |
|---|---:|---:|---:|---:|
| **PT-BR Sent F0.5** | 74.02 | 82.76 | **86.30** | **+12.28** |
| **PT-BR Sent Macro F0.5 (18 cats)** | 71.46 | 83.04 | **86.53** | **+15.07** |
| **Worst PT-BR Category Floor** | 24.69 | 61.40 | **72.53** | **+47.84** |
| **PT-BR Para F0.5** | 80.65 | 87.56 | **88.75** | **+8.10** |
| **Para Clean-Sent Preservation** | 91.94% | 96.77% | **98.39%** (`122/124`) | **+6.45 pp** |
| **Clean AmE Para FPR (para / sent)** | 20.67% / 8.23% | 16.67% / 6.98% | **13.33% / 5.24%** | **-7.34 / -2.99 pp** |
| **Hard-Neg Sent FPR** | 11.43% | **4.29%** (`3/70`) | **4.29%** (`3/70`) | **-7.14 pp** |
| **Hard-Neg Para FPR** | 12.00% | **0.00%** (`0/25`) | **0.00%** (`0/25`) | **-12.00 pp** |
| **Battery 35 (strict / multiref / keep)** | 25 / 27 / 7-of-7 | **29 / 32 / 7-of-7** | 27 / 31 / 7-of-7 | +2 / +4 |
| **CoEdit val F0.5 (P / R)** | **50.74** (`60.6 / 30.7`) | 44.81 (`56.5 / 24.6`) | 42.00 (`50.7 / 24.9`) | -8.74 |
| **Clean AmE Sent FPR** | **7.40%** | 12.80% | 13.40% | +6.00 pp |
| **Role / Repeat / Length / Prot-Token** | 0% / 0.41% / 0.45% / 0% | 0% / 0.21% / 0% / 0% | **0% / 0.21% / 0.22% / 0%** | spotless |

## Standout 18-Category PT-BR Results (`03b`)

- **Perfect `100.0` F0.5**: `comparatives_numbers_dates` (`36/36 TP, 0 FP, 0 FN`), `mechanics_capitalization` (`26/26 TP, 0 FP, 0 FN`).
- **> 90 F0.5**: `light_verb_collocations` (`96.97`), `agreement_quantifiers` (`96.90`), `articles_determiners` (`94.20`), `gerund_vs_infinitive` (`94.20`), `word_order_adverbs` (`93.98`), `deadline_time_calques` (`93.30`, up from `24.69`!), `tense_stative_age` (`90.60`).
- **Every single one of all 18 categories now clears `72.5+`** (bottom-3: `register_email_slack` `72.53`, `tech_domain_calques` `72.73`, `false_friends_people_places` `74.47`).
- **Qualitative preservation check**: The only 2 "drifts" out of 124 clean sibling sentences in `pt_calques_para` were genuine missing-preposition/typo bugs in FineWeb-Edu (`returned the wild -> returned to the wild`, `muscle strengthen -> muscle strength`), giving **100.0% (`122/122`) preservation on truly clean sibling sentences**. Similarly, 14 of 15 sampled `clean_ame_para` FPs were genuine typos/grammar bugs in FineWeb-Edu missed by Harper.

## SFT Winner Selection & `T06` Focus

- **Winning SFT parent for `T06` (`04a` EPO vs `04b` GRPO v2.2)**: **`marinarosa/pasqualina-1-1-sft-full@59d8661df73a0eccf94cc7cf81d77d6357f4854b`** — decisively beats `03a` on PT-BR Sent (`+3.54`), Macro (`+3.49`), Min-Cat Floor (`+11.13`), PT Para (`+1.19`), Preservation (`+1.62 pp`), and Clean Para FPR (`-3.34 pp`).
- **Primary `T06` optimization targets**: Lift CoEdit precision & F0.5 (`42.00` -> `50+`, addressing `fp=1494` while preserving recall) and drive Clean Sent FPR down from `13.40%` while preserving `03b`'s `86.3` PT Sent / `88.75` PT Para / `98.39%` preservation / `0.00%` Hard-Neg Para FPR.
