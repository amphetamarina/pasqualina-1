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
- **Status**: `IN_PROGRESS`
- **RESUME NOTE (2026-12-26T18:31 — OpenRouter GLM-5.4 + DeepSeek-V4.1-Flash + Qwen4 Critic Mode Approved by Marina)**:
  - Streams 1–5 (`17.0 MB`, `46,144` rows) and `epo_learner_triplets.jsonl` (`169 KB`) are ALREADY verified in `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/corpus-v2-cache/`.
  - `notebooks/02_build_corpus_v2.ipynb` now uses OpenRouter's frontier commercial-permissive open-weight ensemble (`z-ai/glm-5.4` + `deepseek/deepseek-v4.1-flash-1214` 50/50 clean-first across 86 rotated subpatterns + 10 contrastive clean trap types, 100% cross-family `temp=0` critic with `deepseek/deepseek-v4.1-flash-1214` & `qwen/qwen4-35b-a3b`, hard `$18` cap, target **22,000 verified rows**: `9,000` sent calques + `7,500` localized para calques + `5,500` contrastive clean hard negatives) — **NO GPU NEEDED!**
  - **Run on a Colab CPU High-RAM VM**: `colab new -s p11-corpus-or --high-mem` (do NOT allocate a GPU!).
  - Upload the 6 helper/data files listed below to `/content/pasqualina-1/` on `p11-corpus-or`.
  - Load `HF_TOKEN` via `hf auth token` and load `OPENROUTER_API_KEY` quietly from `D:/Workspace/.env` (NEVER echo, print, or save `OPENROUTER_API_KEY` anywhere in logs or files!).
  - Execute `notebooks/02_build_corpus_v2.ipynb` via `colab exec -s p11-corpus-or --timeout 0 --env HF_TOKEN="$HF_TOKEN_VAL" --env OPENROUTER_API_KEY="$OR_KEY_VAL" -f notebooks/02_build_corpus_v2.ipynb` with bash `timeout=3600`.
  - Download `/tmp/corpus_v2/manifest.json` to `reports/p1_1/corpus_v2_manifest.json`, immediately `colab stop -s p11-corpus-or` (verify `colab sessions` empty), run `python ../harness/check_notebook_secrets.py notebooks/02_build_corpus_v2_output.ipynb` (confirm `0` secrets and zero raw learner rows) and move it to `notebooks/02_build_corpus_v2.ipynb`, write `reports/p1_1/T04_corpus_v2_report.md`, and report `T04 DONE` with pinned `marinarosa/pasqualina-1-1-corpus-v2@<SHA>` and total USD spend to `t1c`.
- **Compute Authorized**: Standard 40GB **`A100`** (High-RAM OFF — do NOT pass `--high-mem`!) preferred; fallback order: `--gpu A100` -> `--gpu H100` -> `--gpu G4` -> `--gpu L4`. Use `COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=15` so allocation attempts don't hang for 3.5 min each.
  - **Fallback if ALL 4 GPUs still return HTTP 503**: Provision a Colab CPU VM (`colab new -s p11-corpus-cpu --high-mem`), run Cells 1–5 of `notebooks/02_build_corpus_v2.ipynb` (or a small driver calling the exact cell code) to build and sync Streams 1–5 + `epo_learner_triplets.jsonl` to `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/corpus-v2-cache`, stop the CPU VM, and report `T04 BLOCKED (Streams 1-5 cached; GPUs still 503)` to `t13` so zero time is wasted!
  - NEVER use a short bash timeout (always `timeout=3600` + `--timeout 0` on `colab exec`). Always `colab stop -s <name>` when finished or failed.
- **Allowed Writes**:
  - `pasqualina-1/notebooks/02_build_corpus_v2.ipynb` (overwrite with executed output notebook containing all cell outputs and graphs, ONLY AFTER passing `python ../harness/check_notebook_secrets.py`!)
  - `pasqualina-1/reports/p1_1/corpus_v2_manifest.json`
  - `pasqualina-1/reports/p1_1/T04_corpus_v2_report.md`
- **Instructions**:
  1. Try allocating Colab GPU session `p11-corpus-v2` in order (Standard shape, NO `--high-mem`): `--gpu A100`, then `--gpu H100`, then `--gpu G4`, then `--gpu L4` (with `COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=15`). Check `colab sessions` after any 503 to make sure no orphan leaked!
  2. Upload required helper files + train-only local `learner_curated.jsonl` (NEVER print raw learner rows!) to `/content/pasqualina-1/` on the VM:
     - `evals/metrics_v2.py` -> `/content/pasqualina-1/evals/metrics_v2.py`
     - `src/pasqualina/__init__.py` -> `/content/pasqualina-1/src/pasqualina/__init__.py`
     - `src/pasqualina/calque_taxonomy.py` -> `/content/pasqualina-1/src/pasqualina/calque_taxonomy.py`
     - `scripts/p1_valerules.py` -> `/content/pasqualina-1/scripts/p1_valerules.py`
     - `scripts/vale_rules.json` -> `/content/pasqualina-1/scripts/vale_rules.json`
     - `data/learner_curated.jsonl` -> `/content/pasqualina-1/data/learner_curated.jsonl`
  3. Execute `notebooks/02_build_corpus_v2.ipynb` via `colab exec -s p11-corpus-v2 --timeout 0 --env HF_TOKEN=<token> -f notebooks/02_build_corpus_v2.ipynb` (bash `timeout=3600`, NEVER short timeout!).
     - Note: Streams 1–5, 6a, 6b, and 6c auto-cache & auto-resume via `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/corpus-v2-cache`. If any cell hits an error (e.g., `gptqmodel` needed on L4), fix cleanly and resume — cached streams will NOT be recomputed!
  4. Download `/tmp/corpus_v2/manifest.json` to `pasqualina-1/reports/p1_1/corpus_v2_manifest.json`.
  5. Stop the Colab VM immediately: `colab stop -s p11-corpus-v2` and verify `colab sessions` shows 0 active sessions.
  6. Run `python ../harness/check_notebook_secrets.py notebooks/02_build_corpus_v2_output.ipynb` — verify `OK: 0 secrets detected` AND verify zero raw `learner_curated` sentences appear in outputs, then move `02_build_corpus_v2_output.ipynb` to `notebooks/02_build_corpus_v2.ipynb`.
  7. Write a concise summary report `reports/p1_1/T04_corpus_v2_report.md` with exact pinned `marinarosa/pasqualina-1-1-corpus-v2@<SHA>`, stream counts, clean %, paragraph %, per-category counts across all 18 PT-BR categories, token-length percentiles, EPO triplet count, and leakage check (`0` exact, `0` near-dup, `0` CoEdit prefixes).
  8. Report back via `hc send t13` (`T04 DONE: ...` with pinned SHA and headline counts).

---

## Upcoming Pipeline (Lead-Managed)

- **`T05`**: SFT Ablations on `MiniCPM5-1B-Base` (`03a_sft_data_ablation.ipynb`, `03b_sft_fullft_schedule.ipynb`) with 5-step smoke test, HF Bucket checkpoints, and `trackio` alerts.
- **`T06`**: Post-training A/B (`04a_epo_fixed.ipynb` vs `04b_grpo_v22.ipynb`) from winning SFT checkpoint — fixed EPO (proper batch averaging, completion masking, no-op dirty negatives, clean hard negatives) vs upgraded GRPO (multi-ref ERRANT F0.5 + restraint).
- **`T07`**: Decoding/guard calibration (paragraph-aware guards in `examples/p1_guards.py`), GGUF export (`F16` / `Q8_0` / `Q4_K_M`), full Eval Suite v2 quantization parity check, secret scan (`check_notebook_secrets.py`), and `Pasqualina 1.1` release.
