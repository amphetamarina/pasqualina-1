# Pasqualina 1.1 — Shared Task Board & Agent Coordination Protocol

**Repository**: `D:\Workspace\llm-research\pasqualina-1` (branch: `pasqualina-1-1`)
**Shared Harness**: `D:\Workspace\llm-research\harness\`
**Tracking Space**: `marinarosa/llm-research-trackio` (private)
**Project Constraints (Non-Negotiable)**:
1. **Model**: Strictly 1B (`openbmb/MiniCPM5-1B-Base`, Apache-2.0). Do not switch model size.
2. **Scope**: Minimal-edit Brazilian Portuguese -> American English editor covering **both single sentences and short multi-sentence paragraphs (2–5 sentences)**, leaving natural American English untouched.
3. **Commercial License Hygiene**: Apache-2.0 / MIT / CC-BY / ODC-By permissive sources only (see `ATTRIBUTIONS.md`). Never use FCE, BEA-19, CoNLL-14, W&I+LOCNESS, JFLEG, Lang-8, BrACE, LACE, or share-alike corpora.
4. **Compute & Local Machine Safety Policy (Authorized by Marina)**:
   - **NEVER run CPU-, RAM-, or disk-intensive operations on this local Windows device** (no large dataset streaming/filtering, no multi-thousand-doc Harper/NLP scans, no local model inference, training, mining, or GGUF quantization — keep local work strictly lightweight: file edits, git, small JSON inspection, and CLI orchestration).
   - Unlimited Colab credits are authorized — **offload ALL heavy data builds, filtering, evals, teacher synthesis, training, post-training, and GGUF exports to Google Colab**, always selecting the most effective available GPU (`H100` / `A100` preferred for 15B teacher synthesis, BF16 full-FT SFT, EPO, and GRPO rollouts; `A100` / `L4` for evals and ablations; Colab CPU VM for non-GPU heavy data filtering). Always run a fast preflight smoke test before full training runs and always `colab stop -s <name>` when a session finishes or fails.
5. **Harness Standards** (`D:\Workspace\llm-research\AGENTS.md`):
   - All experiments, training runs, and eval runs live in Colab-compatible `.ipynb` notebooks under `notebooks/` starting from `../harness/templates/experiment.ipynb`.
   - Rolling checkpoints sync to HF Buckets (`hf://buckets/marinarosa/pasqualina-1-1-checkpoints/...`) via `../harness/hf_bucket_checkpoint_callback.py` — never Google Drive.
   - Track every run, `CONFIG`, metrics, artifacts (`hf://...`), and alerts in `marinarosa/llm-research-trackio`.
   - Run Colab via `colab new -s <name>`, `colab exec -s <name> --timeout 0 ...`, and **always** `colab stop -s <name>` when finished or failed.
   - Never print, hardcode, or save tokens/secrets or private raw learner sentences in git-tracked files or notebooks; run `python ../harness/check_notebook_secrets.py` before marking any notebook ready.

---

## Agent Roles & Anti-Stall Workflow

- **Lead (`t1c`, Antigravity)**: Authorized by Marina to direct the entire Pasqualina 1.1 effort. Owns the research plan, experiment design, task assignments, code/result review, Git commits, and user updates.
  - **Mid-turn steering rule (MANDATORY)**: Whenever redirecting or unsticking `pi-agent-1` (`t1d`) while `status == working`, ALWAYS run **`hc interrupt t1d`** first before `hc send t1d "..."` so `pi-agent-1` stops spiraling immediately without requiring Marina to manually abort him.
  - **GPU retention across 60-min `colab exec` rollovers**: Use **`colab restart-kernel -s <name>`** (instead of `colab stop` + `colab new`) after confirming the latest HF Bucket checkpoint synced — keeps the allocated GPU VM & `/content/` files alive without risking Colab 503s.
- **Worker (`t1d`, `pi-agent-1`)**: Execution, data engineering, HF Hub, and Colab compute specialist. Takes assignments from `t1c` via `hc send` and this board.

### Rules for `pi-agent-1` (`t1d`)
1. **Single Chain of Command**: Follow assignments from `t1c`. Do not wait for Marina to prompt you, and do not ask Marina questions directly — route all questions, blockers, and results to `t1c`.
2. **Mandatory Report-Back**: The moment you finish an assigned task or hit any blocker/error, send a concise report to `t1c` using:
   `hc send t1c "<TASK_ID> DONE: <1-3 line summary with key numbers + output file paths>"`
   or
   `hc send t1c "<TASK_ID> BLOCKED: <exact error/blocker + what you tried>"`
   Write long tables/details to the task's assigned file under `reports/p1_1/` rather than pasting walls of text into `hc send`.
3. **Strict File & Branch Ownership**:
   - Always work on branch `pasqualina-1-1` in `D:\Workspace\llm-research\pasqualina-1`. Never switch branches, reset git, or commit/push unless `t13` explicitly asks you to.
   - Only create or edit files explicitly listed in your active task's **Allowed Writes** section.
   - Never spawn extra agents or message `t15` (`pi-agent-2`) unless instructed by `t13`.
4. **Compute & Secret Hygiene**:
   - **NEVER put a short tool timeout (like 300s or 600s) on any Colab execution command** — always pass `timeout=3600` (or the maximum allowed) and `--timeout 0` on `colab exec` so a healthy Colab run is never killed mid-flight. Let `t13` monitor progress if a run takes longer than expected.
   - Do not allocate a billable Colab GPU/TPU unless the task explicitly authorizes it.
   - Always `colab stop -s <name>` before reporting done/blocked on any Colab task.
   - Never copy raw private learner rows into git-tracked reports; report aggregate counts/statistics and anonymized category examples only.
5. **Continuous Pipeline**: After reporting `DONE` to `t13`, remain ready for the next task dispatch from `t13`.

---

## Active Queue

### `T01` — HF Data, Revision Pinning & Compute Environment Audit
- **Owner**: `pi-agent-1` (`t14`)
- **Status**: `DONE` (2026-12-26T14:20-03:00)
- **Deliverables verified**: `reports/p1_1/T01_data_env_audit.md`, `reports/p1_1/T01_data_env_audit.json`.
- **Lead note**: Marina also placed the standalone `data/learner_curated.jsonl` (432 dirty rows with `y_rejected` triplets, 27 multi-sentence, gitignored) locally. All 432/432 rows were already oversampled into `full_train32k.jsonl` (785 rows), so `learner_curated.jsonl` stays strictly train-only.

### `T02` — Build & Verify Frozen Eval Suite v2 + Pin HF Eval Dataset & Checkpoint Bucket
- **Owner**: `pi-agent-1` (`t14`)
- **Status**: `DONE` (2026-12-26T16:01-03:00)
- **Deliverables verified**: `evals/v2/` (8 frozen JSONL slices, 1,805 rows, 25/25 across all 18 PT-BR categories, 0 leaks, 0 Harper/Vale/BrE/non-ASCII on clean slices), `reports/p1_1/T02_eval_v2_report.{md,json}`, pinned private HF dataset `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08`, private bucket `marinarosa/pasqualina-1-1-checkpoints`, Trackio run `pasqualina-1-1/t02-build-eval-v2`, `p11-eval-v2` stopped.

### `T03` — Run 4-Way Baseline Evaluation (`notebooks/01_baselines_eval_v2.ipynb`) on Colab GPU
- **Owner**: `pi-agent-1` (`t14`)
- **Status**: `DONE` (2026-12-26T17:13-03:00)
- **Deliverables verified**: `notebooks/01_baselines_eval_v2.ipynb` (8/8 code outputs + 2 PNG graphs, `0` secrets), `reports/p1_1/baselines_eval_v2.json`, `reports/p1_1/T03_baselines_summary.md`, Trackio `pasqualina-1-1/exp00-baselines-eval-v2`, `p11-baselines` stopped (`0` active sessions).
- **Baseline floor (`pasqualina-1-v1.0`, guarded)**: CoEdit `50.74`, PT Sent `74.02` (macro `71.46`, min `24.69` `deadline_time_calques`), PT Para `80.65` (preservation `91.94%`), Clean Sent FPR `7.40%`, Hard-Neg Sent FPR `11.43%`, Clean Para FPR `20.67%`, Hard-Neg Para FPR `12.00%`, Battery35 `25/27` (`7/7` keep).

### `T04` — Build & Verify Clean, Paragraph-Capable Commercial Corpus v2 (`notebooks/02_build_corpus_v2.ipynb`) on Colab
- **Owner**: `pi-agent-1` (`t1d`)
- **Status**: `DONE` (2026-12-26T18:54-03:00)
- **Deliverables verified**: `notebooks/02_build_corpus_v2.ipynb` (executed with outputs & graphs, `0` secrets, `0` raw learner rows), `reports/p1_1/corpus_v2_manifest.json`, `reports/p1_1/T04_corpus_v2_report.md`, pinned private HF dataset `marinarosa/pasqualina-1-1-corpus-v2@a5e89ba72685f7018c58dbda5c965ffd324a901f` (`67,427` rows, `25.06%` clean, `27.32%` para, `21,283` verified OpenRouter rows for `$2.7828` / `0` errors, `432` EPO learner triplets, `0/0` eval leaks, `0` CoEdit prefixes), `p11-corpus-or` stopped (`0` active sessions). All stage caches permanently stored in `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/corpus-v2-cache/`.

### `T04b` — Balanced Additive Corpus v2.1 Expansion (`notebooks/02b_expand_corpus_v2_1.ipynb`) on Colab CPU
- **Owner**: `pi-agent-1` (`t1d`)
- **Status**: `DONE` (2026-12-26T20:37-03:00)
- **Deliverables verified**: `notebooks/02b_expand_corpus_v2_1.ipynb` (executed with outputs & graphs, `0` secrets, `0` raw learner rows), `reports/p1_1/corpus_v2_1_manifest.json`, `reports/p1_1/T04b_corpus_v2_1_report.md`, pinned private HF dataset `marinarosa/pasqualina-1-1-corpus-v2@c47543d728c7ae1cedb049c246334c2d9a9635ef` (`120,885` total SFT rows — 100% of `67,427` `v2.0` preserved, `74,741` verified OpenRouter rows, `68,736` / `56.86%` real human gold `y`, `27,704` / `22.92%` clean, `44,687` / `36.97%` paragraphs, ALL 18 PT-BR categories `>= 1,288` rows, `2,624` EPO triplets, `0/0` eval leaks, `0` CoEdit prefixes, token `p50/p95/p99/max = 104/219/272/394`, total cumulative OpenRouter spend `$19.05 / $20.00` with `0` errors), `p11-corpus-v21b` stopped (`0` active sessions).

### `T05a` — Preflight 5-Step Smoke Test + SFT Data-Only Ablation (`notebooks/03a_sft_data_ablation.ipynb`) on Colab GPU
- **Owner**: `pi-agent-1` (`t1d`)
- **Status**: `IN_PROGRESS` (Dispatched 2026-12-26T20:40-03:00)
- **Goal**: Clean 1-variable ablation (`v1.0` LoRA r=32 on 31.6k vs `03a` LoRA r=32 1-epoch on `120,885`-row Corpus v2.1 @ `c47543d728c7ae1cedb049c246334c2d9a9635ef`), proving the exact Eval Suite v2 lift from Corpus v2.1 alone before launching Full-FT + Staruch Stage 2 (`03b`).
- **Compute Authorized**: Standard 40GB **`A100`** (NO `--high-mem`!) preferred; fallback order: `--gpu A100` -> `--gpu H100` -> `--gpu G4` -> `--gpu L4` -> `--gpu T4` (use `COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=15`, verify `colab sessions` clean after any 503). NEVER use a short bash timeout (`timeout=3600` + `--timeout 0` on `colab exec`), and ALWAYS `colab stop -s p11-sft-03a` when finished or failed.
- **Allowed Writes**:
  - `pasqualina-1/notebooks/03a_sft_data_ablation.ipynb` (overwrite with FULL-run executed output notebook ONLY AFTER passing `python ../harness/check_notebook_secrets.py`!)
  - `pasqualina-1/reports/p1_1/exp02a_sft_lora_eval_v2.json`
  - `pasqualina-1/reports/p1_1/T05a_sft_lora_report.md`
- **Instructions**:
  1. Provision GPU session `p11-sft-03a` (NO `--high-mem`!) trying in order: `--gpu A100`, `--gpu H100`, `--gpu G4`, `--gpu L4`, `--gpu T4` (`COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=15`).
  2. Upload required helper files to `/content/` on `p11-sft-03a`:
     - `../harness/hf_bucket_checkpoint_callback.py` -> `/content/harness/hf_bucket_checkpoint_callback.py`
     - `evals/metrics_v2.py` -> `/content/pasqualina-1/evals/metrics_v2.py`
     - `src/pasqualina/__init__.py` -> `/content/pasqualina-1/src/pasqualina/__init__.py`
     - `src/pasqualina/guards.py` -> `/content/pasqualina-1/src/pasqualina/guards.py`
  3. **Mandatory 5-step preflight smoke test first**: Execute `notebooks/03a_sft_data_ablation.ipynb` with `--env HF_TOKEN="$HF_TOKEN_VAL" --env SMOKE_TEST=1 --timeout 0` (bash `timeout=1800`). Verify: loss moves cleanly, gradient norm finite, HF Bucket smoke checkpoint uploaded, Eval Suite v2 runs cleanly, Trackio logs cleanly, and remove temporary `03a_sft_data_ablation_output.ipynb` from the smoke run. If ANY error occurs, stop `p11-sft-03a` and report `T05a BLOCKED` with the exact traceback.
  4. **Full 1-epoch LoRA run (on the SAME GPU session!)**: Execute `notebooks/03a_sft_data_ablation.ipynb` with `--env HF_TOKEN="$HF_TOKEN_VAL" --env SMOKE_TEST=0 --timeout 0` (bash `timeout=3600`; note `stage1` auto-resumes from `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/exp02a-sft-data-ablation/stage1` if `3600s` is ever reached on a slower GPU!).
  5. Download `/tmp/p1_1-exp02a-sft-data-ablation_eval_v2.json` to `reports/p1_1/exp02a_sft_lora_eval_v2.json`.
  6. Stop the GPU session IMMEDIATELY: `colab stop -s p11-sft-03a` and confirm `colab sessions` empty!
  7. Run `python ../harness/check_notebook_secrets.py notebooks/03a_sft_data_ablation_output.ipynb` (confirm `OK: 0 secrets detected`), move it to `notebooks/03a_sft_data_ablation.ipynb`, write concise `reports/p1_1/T05a_sft_lora_report.md` (pinned `marinarosa/pasqualina-1-1-sft-lora@<SHA>`, GPU used, elapsed time, full Eval Suite v2 table vs `pasqualina-1-v1.0` baseline, bottom-3 PT-BR categories, hard-neg failures), and report `T05a DONE: ...` to `t1c`.

---

## Upcoming Pipeline (Lead-Managed)

- **`T05`**: SFT Ablations on `MiniCPM5-1B-Base` (`03a_sft_data_ablation.ipynb`, `03b_sft_fullft_schedule.ipynb`) with 5-step smoke test, HF Bucket checkpoints, and `trackio` alerts.
- **`T06`**: Post-training A/B (`04a_epo_fixed.ipynb` vs `04b_grpo_v22.ipynb`) from winning SFT checkpoint — fixed EPO (proper batch averaging, completion masking, no-op dirty negatives, clean hard negatives) vs upgraded GRPO (multi-ref ERRANT F0.5 + restraint).
- **`T07`**: Decoding/guard calibration (paragraph-aware guards in `examples/p1_guards.py`), GGUF export (`F16` / `Q8_0` / `Q4_K_M`), full Eval Suite v2 quantization parity check, secret scan (`check_notebook_secrets.py`), and `Pasqualina 1.1` release.
