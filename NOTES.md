# Pasqualina 1.1 Research Notes

This file records experiment hypotheses, decisions, negative results, and observations in date order on branch `pasqualina-1-1`. Timestamps use the local time offset.

## Baseline Reference (`pasqualina-1` v1.0, `main` @ `a269529`)

- **Base model**: `openbmb/MiniCPM5-1B-Base` (Apache-2.0, 1.08B params)
- **Published weights**: `marinarosa/pasqualina-1` (FP16) and `marinarosa/pasqualina-1-GGUF` (`Q4_K_M`, 688 MB)
- **Phase 5 permissive metrics (v1.0)**:
  - CoEdit GEC val (485, prefixes stripped): `50.27 F0.5` (`P 60.24 / R 30.26`)
  - Held-out PT-EN Calques (218): `83.91 F0.5` (`P 85.84 / R 76.98`)
  - Clean AmE FPR (500): `5.0%`
  - Hard-Neg Clean FPR (35, guarded): `8.57%` (`3/35`)
  - Battery 35: `25/35` exact, `7/7` keep
- **Known v1.0 bottlenecks targeted in Pasqualina 1.1**:
  1. Unstripped CoEdit instruction prefixes in training (`full_train32k.jsonl`) and SFT validation (`val_coedit_gec.jsonl`).
  2. Ungrammatical and BrE sentences mixed into the `multilingual-gec` clean identity pool and Clean AmE eval slice.
  3. Zero/low recall on `false_friends_verbs`, `deadline_time_calques`, `tense_stative_age`, `pragmatics_chat_directness`, and `register_email_slack`, plus tiny eval counts (`n=1..3`) in 5 of 18 categories.
  4. SFT limited to 1-epoch fp32 LoRA; EPO gradient-averaging/prompt-masking/no-op-negative bugs; RL v1.0 `+6.0` no-op reward bug and RL v1.1 under-trained 60-step schedule.
  5. Single-sentence-only scope; Pasqualina 1.1 expands to short multi-sentence paragraphs (2–5 sentences) while staying strictly on 1B.

## Log

- **2026-12-26T14:09:00-03:00**: Branched `pasqualina-1-1` from `main` (`a269529`) inside `D:\Workspace\llm-research\pasqualina-1`. Adopted the `llm-research` harness standards (`notebooks/`, `evals/`, `marinarosa/llm-research-trackio`, HF Buckets via `harness/hf_bucket_checkpoint_callback.py`, and pre-push secret scanning via `harness/check_notebook_secrets.py`). Established Lead (`t13` Antigravity) + Worker (`t14` `pi-agent-1`) coordination protocol in `TASK_BOARD.md` and dispatched `T01` (HF data & environment audit).
- **2026-12-26T14:15:00-03:00**: Compute policy updated per Marina: unlimited Colab credits authorized; always select the most effective GPU available (`H100` / `A100` / `L4` with native BF16 tensor cores) rather than throttling to T4 FP32 LoRA, while keeping preflight smoke tests and strict `colab stop -s <name>` hygiene.
- **2026-12-26T14:20:00-03:00**: Completed `T01` (`reports/p1_1/T01_data_env_audit.md` and `.json`) via `pi-agent-1` (`t14`). Pinned exact HF commit SHAs for all base/reference models and datasets. Confirmed `marinarosa/p1-data-private` duplicates 3 public files byte-for-byte, and Marina placed the standalone `learner_curated.jsonl` (432 dirty rows with `y_rejected` triplets, 27 multi-sentence) at `data/learner_curated.jsonl` (strictly gitignored). Verified all 432/432 rows were already oversampled into `full_train32k.jsonl` (785 rows), so `learner_curated.jsonl` stays train-only. Key bottlenecks confirmed quantitatively: 65.5% of CoEdit train rows (`2,763/4,219`) and 100% of `val_coedit_gec.jsonl` (`485/485`) carried unstripped instruction prefixes; `val_coedit_gec.jsonl` has word length `p50=46 / p95=106 / max=179`, meaning v1.0's `max_new_tokens=128` truncated the longest ~10–15% of validation outputs; `mine_clean.jsonl` and `full_train32k` identity rows contain Vale hits, British spellings (`65/2000`), non-Latin scripts, and unbalanced quotes. HF, Colab, and private `marinarosa/llm-research-trackio` are all live and reachable.
- **2026-12-26T14:33:30-03:00**: Added strict Local Machine Safety Policy per Marina: never run intensive CPU/RAM/disk operations on the local Windows device; offload all heavy data streaming/filtering, evals, teacher synthesis, training, and GGUF export/verification to Google Colab VMs using the best available GPU.
- **2026-12-26T16:02:00-03:00**: Completed `T02` (`evals/v2/`, `reports/p1_1/T02_eval_v2_report.{md,json}`) on Colab (`p11-eval-v2`, stopped cleanly). Built 1,805 rows across 8 frozen slices (`coedit_val_clean=485`, `battery35_compat=35`, `hard_neg_sent=70`, `hard_neg_para=25`, `clean_ame_sent=500`, `clean_ame_para=150`, `pt_calques_sent=450` with exact `25/25` across all 18 categories, `pt_calques_para=90`). Root cause of earlier slowness & high leak drop found and fixed: moved `VR.detect()` post-Harper, compiled single union regexes per category, added `/tmp/eval_v2_cache/` disk caching, and shifted FineWeb-Edu eval shard to row group `40..120` (skipping v1.0's `0..30k` `pt_backward_rule_fw` rows; Corpus v2 starts at `150k+`). Verified `0` exact leaks, `0` near-duplicate leaks (`Jaccard >= 0.80`), `0` CoEdit prefixes, and `0` Harper/Vale/BrE/non-ASCII hits on both clean AmE slices. Published private dataset `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08`, created private checkpoint bucket `marinarosa/pasqualina-1-1-checkpoints`, and logged `t02-build-eval-v2` to `marinarosa/llm-research-trackio`. Pinned `eval-v2` SHA across all 7 Colab notebooks (`01`–`05`) and dispatching `T03` (4-way baselines on Colab `H100`/`A100`).
