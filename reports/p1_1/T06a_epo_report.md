# T06a — Bug-Fixed Edit-Wise Preference Optimization (`04a_epo_fixed`) Report

- **Notebook**: `notebooks/04a_epo_fixed.ipynb` (executed with outputs and graphs)
- **Raw eval JSON**: `reports/p1_1/exp03a_epo_fixed_eval_v2.json`
- **Pinned model**: `marinarosa/pasqualina-1-1-epo@15213d5f5a4518080b39de5faf9611cbf800d67f` (private)
- **Parent SFT checkpoint**: `marinarosa/pasqualina-1-1-sft-full@59d8661df73a0eccf94cc7cf81d77d6357f4854b`
- **Corpus**: `marinarosa/pasqualina-1-1-corpus-v2@c47543d728c7ae1cedb049c246334c2d9a9635ef` (`epo_learner_triplets.jsonl` + `epo_triplets_v2_1.jsonl` + on-policy mining)
- **Eval dataset**: `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08`
- **GPU used**: NVIDIA T4 (15.6 GB, FP16 + gradient checkpointing; A100/H100/G4/L4 returned HTTP 503). Preflight smoke test passed first, then full run finished cleanly in ~1h 35m (`1,598s` mining + `1,873s` training + eval).
- **Trackio**: project `pasqualina-1-1`, run `p1_1-exp03a-epo-fixed`, group `post-training`
- **Hygiene**: `0` secrets verified via `check_notebook_secrets.py`; adapter synced to `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/exp03a-epo-fixed/checkpoint-134`; `p11-epo-04a` stopped (`0` active sessions).

## On-Policy Mining & Training Summary

- **Mined & curated EPO pool (`2,131` preference pairs)**:
  - Clean on-policy (`1,000` prompts, `k=6`, `T=0.85`): `956` verbatim OK (`95.6%`), `44` clean false-positive negatives (`clean_fp`).
  - Dirty on-policy (`1,600` prompts, `40%` CoEdit-weighted, `k=6`): `1,145` exact OK, `387` wrong-edit negatives (`dirty_wrong_neg`), `68` under-correction no-op negatives (`dirty_noop_neg`).
  - Real anonymized Brazilian learner triplets (`learner_curated`): `432`.
  - Curated v2.1 triplets (`1,200` cap): `813` `noop_dirty_triplet`, `197` `openrouter_glm54_overedit_triplet`, `190` `openrouter_ds41f_overedit_triplet`.
- **Optimization curve (`134` steps, 1 epoch, `bs=16`, `lr=1e-6`, `beta=0.5`, `alpha=8.0`, `gamma=4.0`, `lam=1.0`, LoRA `r=32`)**:
  - Clean monotonic convergence: EPO loss `1.3168 -> 0.5682..0.6353`; weighted preference reward margin `-0.004 -> +2.52..+7.82` (exceeding target `lam=1.0`).

## Eval Suite v2 Comparison (`v1.0` vs `03b` SFT Parent vs `04a` Bug-Fixed EPO)

| Metric | `pasqualina-1-v1.0` | `03b` Full-FT SFT Parent | `04a` Bug-Fixed EPO | Delta vs `03b` | Delta vs `v1.0` |
|---|---:|---:|---:|---:|---:|
| **CoEdit val F0.5 (P / R)** | **50.74** (`60.63 / 30.71`) | 42.00 (`50.71 / 24.89`) | **42.19** (`51.01 / 24.94`) | **+0.19** (`-15 FP, +3 TP`) | -8.55 |
| **PT-BR Sent F0.5** | 74.02 | 86.30 | **86.30** | 0.00 | **+12.28** |
| **PT-BR Sent Macro F0.5 (18 cats)** | 71.46 | 86.53 | **86.53** | 0.00 | **+15.07** |
| **Worst PT-BR Category Floor** | 24.69 | 72.53 | **72.53** | 0.00 | **+47.84** |
| **PT-BR Para F0.5** | 80.65 | 88.75 | **88.75** | 0.00 | **+8.10** |
| **Para Clean-Sent Preservation** | 91.94% | 98.39% (`122/124`) | **98.39%** (`122/124`) | 0.00 pp | **+6.45 pp** |
| **Clean AmE Sent FPR** | **7.40%** | 13.40% | 13.40% | 0.00 pp | +6.00 pp |
| **Clean AmE Para FPR (para / sent)** | 20.67% / 8.23% | 13.33% / 5.24% | **13.33% / 5.24%** | 0.00 pp | **-7.34 / -2.99 pp** |
| **Hard-Neg Sent FPR** | 11.43% | 4.29% (`3/70`) | **4.29%** (`3/70`) | 0.00 pp | **-7.14 pp** |
| **Hard-Neg Para FPR** | 12.00% | 0.00% (`0/25`) | **0.00%** (`0/25`) | 0.00 pp | **-12.00 pp** |
| **Battery 35 (strict / multiref / keep)** | 25 / 27 / 7-of-7 | 27 / 31 / 7-of-7 | **27 / 31 / 7-of-7** | 0 / 0 | +2 / +4 |
| **Role / Repeat / Length / Prot-Token** | 0% / 0.41% / 0.45% / 0% | 0% / 0.21% / 0.22% / 0% | **0% / 0.21% / 0.22% / 0%** | spotless | spotless |

## Key Observations

- **Strict Pareto improvement over `03b` SFT parent**: Bug-fixed EPO improved CoEdit precision (`50.71 -> 51.01`, `-15` false positives), recall (`24.89 -> 24.94`, `+3` true positives), and F0.5 (`42.00 -> 42.19`) with **zero regression** across every PT-BR sentence, paragraph, preservation, clean-restraint, and hard-negative slice.
- **Conservative step size diagnosis**: At `lr=1e-6` for 134 steps with `clip_grad_norm_=1.0` (unclipped gradient norms averaged `26–55`), the LoRA update stayed deliberately conservative — shifting CoEdit edits slightly in the right direction without perturbing `03b`'s calibrated PT-BR/paragraph boundaries.
- **Next step**: Run `04b_grpo_v22.ipynb` (online Verifier v2.2 GRPO at `lr=5e-6`, `beta=0.01`) from the exact same `03b` SFT parent (`59d8661`) for a clean head-to-head `T06` A/B comparison.
