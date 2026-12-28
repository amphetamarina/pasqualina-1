# T05a — SFT Data-Only Ablation (LoRA r=32, 1 epoch, Corpus v2.1) Report

- **Notebook**: `notebooks/03a_sft_data_ablation.ipynb` (executed with outputs and graphs)
- **Raw eval JSON**: `reports/p1_1/exp02a_sft_lora_eval_v2.json`
- **Pinned model**: `marinarosa/pasqualina-1-1-sft-lora@07020e100438e55c7f30594704dcb2af05d18971` (private)
- **Base model**: `openbmb/MiniCPM5-1B-Base@777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987`
- **Corpus**: `marinarosa/pasqualina-1-1-corpus-v2@c47543d728c7ae1cedb049c246334c2d9a9635ef` (120,885 rows)
- **Eval dataset**: `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08`
- **GPU used**: NVIDIA L4 (23.7 GB, BF16, no grad checkpointing; A100/H100/G4 returned HTTP 503)
- **Trackio**: project `pasqualina-1-1`, run `p1_1-exp02a-sft-data-ablation`, group `sft`
- **Elapsed stage-1 training**: 1,708.4s (resumed from checkpoint-900 after first exec reached 3600s wall clock; completed steps 900→1889 at bs=16×4)
- **Secrets check**: `check_notebook_secrets.py` reported `OK: 0 secrets detected` after removing the transient Trackio Gradio iframe output containing a `write_token`; `p11-sft-03a` stopped and `colab sessions` empty.

## Eval Suite v2 comparison vs `pasqualina-1-v1.0` baseline

| Metric | `pasqualina-1-v1.0` | `03a` SFT LoRA (Corpus v2.1) | Delta |
|---|---:|---:|---:|
| CoEdit val F0.5 (P / R) | 50.74 (60.63 / 30.71) | **44.81** (56.46 / 24.55) | -5.93 |
| PT Sent Calques F0.5 | 74.02 | **82.76** | +8.74 |
| PT Sent macro F0.5 | 71.46 | **83.04** | +11.58 |
| PT Sent min category F0.5 | 24.69 | **61.40** | +36.71 |
| PT Para Calques F0.5 | 80.65 | **87.56** | +6.91 |
| PT Para clean-sentence preservation | 91.94% | **96.77%** | +4.83 pp |
| Clean AmE Sent FPR | 7.40% | 12.80% | +5.40 pp |
| Hard-Neg Sent FPR | 11.43% | **4.29%** | -7.14 pp |
| Battery 35 strict / multiref / keep | 25 / 27 / 7-of-7 | **29 / 32 / 7-of-7** | +4 / +5 |
| Clean AmE Para FPR (para / sent) | 20.67% / 8.23% | **16.67% / 6.98%** | -4.00 / -1.25 pp |
| Hard-Neg Para FPR | 12.00% | **0.00%** | -12.00 pp |
| Role leak / repeat loop (CoEdit) | 0.0% / 0.41% | 0.0% / 0.21% | — |
| Length anomaly / protected-token loss | 0.45% / 0.0% | 0.0% / 0.0% | — |

## Bottom-3 PT-BR categories (`pt_calques_sent`, n=25 each)

| Category | F0.5 | P | R | Exact |
|---|---:|---:|---:|---:|
| `tech_domain_calques` | 61.40 | 66.67 | 46.67 | 40.0% |
| `register_email_slack` | 66.55 | 70.91 | 53.42 | 40.0% |
| `pragmatics_chat_directness` | 67.48 | 68.75 | 62.86 | 68.0% |

All 18 categories now clear the 65.0 floor except `tech_domain_calques` at 61.40 (min category rose from 24.69 to 61.40).

## Hard-negative failures

- **Hard-Neg Sent (3/70, 4.29%)**:
  - `idiom_ok`: `Did you tell on me when I broke the staging build?` → `Did you tell me when I broke the staging build?`
  - `contraction_ok`: `I'm 25 and I've been writing Python since college.` → `...since high school.`
  - `all_caps_clean`: `DO NOT MERGE THIS PR UNTIL THE MIGRATION FINISHES.` → `DO NOT MERGE THIS PULL REQUEST UNTIL THE MIGRATION FINISHES.`
- **Hard-Neg Para (0/25, 0.00%)**: no failures; all context-justified `"Actually,"` and proper-noun/idiom paragraphs preserved.

## Key observations

- Corpus v2.1 alone (same LoRA r=32 capacity as v1.0) lifted PT Sent F0.5 by +8.74, PT Para F0.5 by +6.91, clean-sentence preservation to 96.77%, and cut Hard-Neg Sent/Para FPR to 4.29%/0.00%.
- CoEdit F0.5 dropped 5.93 points (50.74 → 44.81) with lower recall (30.71 → 24.55), suggesting Corpus v2.1's large synthetic calque/clean mix diluted general GEC recall under the fixed 1-epoch LoRA budget.
- Clean AmE Sent FPR rose to 12.80% (above the 8% stop threshold) and Clean AmE Para FPR remains 16.67% (25/150), driven by over-editing natural prose (e.g., `kilometer → kilometers`, `Bing → Bink`-class artifacts, `actual → current`).
- Validation loss regressed for 3 consecutive evals near the end (best 0.7712 at step 1500, final 0.7832 at step 1889), triggering the Trackio regression alert.
- Next steps: Full-FT + schedule (`03b`) and post-training EPO/GRPO (`04a`/`04b`) should recover CoEdit recall and clean-text restraint.
