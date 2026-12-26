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

- **Lead (`t13`, Antigravity)**: Authorized by Marina to direct the entire Pasqualina 1.1 effort. Owns the research plan, experiment design, task assignments, code/result review, Git commits, and user updates.
- **Worker (`t14`, `pi-agent-1`)**: Execution, data engineering, HF Hub, and Colab compute specialist. Takes assignments from `t13` via `hc send` and this board.

### Rules for `pi-agent-1` (`t14`)
1. **Single Chain of Command**: Follow assignments from `t13`. Do not wait for Marina to prompt you, and do not ask Marina questions directly — route all questions, blockers, and results to `t13`.
2. **Mandatory Report-Back**: The moment you finish an assigned task or hit any blocker/error, send a concise report to `t13` using:
   `hc send t13 "<TASK_ID> DONE: <1-3 line summary with key numbers + output file paths>"`
   or
   `hc send t13 "<TASK_ID> BLOCKED: <exact error/blocker + what you tried>"`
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

### `T03` — Run 4-Way Baseline Evaluation (`notebooks/01_baselines_eval_v2.ipynb`) on Colab H100/A100
- **Owner**: `pi-agent-1` (`t14`)
- **Status**: `IN_PROGRESS`
- **Compute Authorized**: Best available Colab GPU (`--gpu H100`, falling back to `--gpu A100`, then `--gpu L4`). NEVER use short timeouts (use `timeout=3600` + `--timeout 0` on `colab exec`). Always `colab stop -s p11-baselines` when finished or failed.
- **Allowed Writes**:
  - `pasqualina-1/notebooks/01_baselines_eval_v2.ipynb` (overwrite with executed output notebook containing all cell outputs and Matplotlib graphs, ONLY AFTER passing `python ../harness/check_notebook_secrets.py`!)
  - `pasqualina-1/reports/p1_1/baselines_eval_v2.json`
  - `pasqualina-1/reports/p1_1/T03_baselines_summary.md`
- **Instructions**:
  1. Provision best available Colab GPU: try `colab new -s p11-baselines --gpu H100`; if unavailable try `--gpu A100`; if unavailable try `--gpu L4`.
  2. Upload tiny helper files to `/content/pasqualina-1/` on the VM:
     - `evals/metrics_v2.py` -> `/content/pasqualina-1/evals/metrics_v2.py`
     - `src/pasqualina/__init__.py` -> `/content/pasqualina-1/src/pasqualina/__init__.py`
     - `src/pasqualina/guards.py` -> `/content/pasqualina-1/src/pasqualina/guards.py`
  3. Execute `notebooks/01_baselines_eval_v2.ipynb` via `colab exec -s p11-baselines --timeout 0 --env HF_TOKEN=<token> -f notebooks/01_baselines_eval_v2.ipynb` (bash `timeout=3600`, NEVER short timeout!).
     - Note: `colab exec -f` writes the executed notebook to `notebooks/01_baselines_eval_v2_output.ipynb`.
     - If any cell errors (e.g. `transformers` version or `pasqualina-b2-230m` loading quirk), fix cleanly, re-run on the same VM, and note the fix.
  4. Download `/tmp/baselines_eval_v2.json` from `p11-baselines` to `pasqualina-1/reports/p1_1/baselines_eval_v2.json`.
  5. Stop the Colab GPU immediately: `colab stop -s p11-baselines` and confirm `colab sessions` shows 0 active sessions.
  6. Run `python ../harness/check_notebook_secrets.py notebooks/01_baselines_eval_v2_output.ipynb` — verify `OK: 0 secrets detected`, then move `01_baselines_eval_v2_output.ipynb` into `notebooks/01_baselines_eval_v2.ipynb` as the canonical executed notebook record!
  7. Write a concise Markdown summary table comparing all 4 baselines (`do-nothing`, `minicpm5-1b-base`, `pasqualina-b2-230m`, `pasqualina-1-v1.0`) across all 8 slices + bottom-5 PT-BR categories + key paragraph failure modes to `reports/p1_1/T03_baselines_summary.md`.
  8. Report back via `hc send t13` (`T03 DONE: ...` with headline v1.0 numbers across CoEdit, PT Sent, PT Para, Clean/Hard-Neg FPR, and confirming Trackio + `colab stop` + `0` secrets).

---

## Upcoming Pipeline (Lead-Managed)

- **`T04`**: Notebook `02_build_corpus_v2.ipynb` — build Clean Commercial Corpus v2 on Colab `H100`/`A100` (all 21+ CoEdit prefixes stripped, purified identity pool, balanced 18-category PT-BR calques + `MiniCPM5-15B-A2.5B-SFT` synthetic calques & paired hard negatives + 2–5 sentence paragraphs with 0/1/2+ localized edits, HF Bucket stage caching, exact + near-duplicate leakage checks vs Eval Suite v2) and publish versioned HF dataset `marinarosa/pasqualina-1-1-corpus-v2`.
- **`T05`**: SFT Ablations on `MiniCPM5-1B-Base` (`03a_sft_data_ablation.ipynb`, `03b_sft_fullft_schedule.ipynb`) with 5-step smoke test, HF Bucket checkpoints, and `trackio` alerts.
- **`T06`**: Post-training A/B (`04a_epo_fixed.ipynb` vs `04b_grpo_v22.ipynb`) from winning SFT checkpoint — fixed EPO (proper batch averaging, completion masking, no-op dirty negatives, clean hard negatives) vs upgraded GRPO (multi-ref ERRANT F0.5 + restraint).
- **`T07`**: Decoding/guard calibration (paragraph-aware guards in `examples/p1_guards.py`), GGUF export (`F16` / `Q8_0` / `Q4_K_M`), full Eval Suite v2 quantization parity check, secret scan (`check_notebook_secrets.py`), and `Pasqualina 1.1` release.
