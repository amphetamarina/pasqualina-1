# Pasqualina 1.1 — Shared Task Board & Agent Coordination Protocol

**Repository**: `D:\Workspace\llm-research\pasqualina-1` (branch: `pasqualina-1-1`)
**Shared Harness**: `D:\Workspace\llm-research\harness\`
**Tracking Space**: `marinarosa/llm-research-trackio` (private)
**Project Constraints (Non-Negotiable)**:
1. **Model**: Strictly 1B (`openbmb/MiniCPM5-1B-Base`, Apache-2.0). Do not switch model size.
2. **Scope**: Minimal-edit Brazilian Portuguese -> American English editor covering **both single sentences and short multi-sentence paragraphs (2–5 sentences)**, leaving natural American English untouched.
3. **Commercial License Hygiene**: Apache-2.0 / MIT / CC-BY / ODC-By permissive sources only (see `ATTRIBUTIONS.md`). Never use FCE, BEA-19, CoNLL-14, W&I+LOCNESS, JFLEG, Lang-8, BrACE, LACE, or share-alike corpora.
4. **Harness Standards** (`D:\Workspace\llm-research\AGENTS.md`):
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
   - Do not allocate a billable Colab GPU/TPU unless the task explicitly authorizes it.
   - Always `colab stop -s <name>` before reporting done/blocked on any Colab task.
   - Never copy raw private learner rows into git-tracked reports; report aggregate counts/statistics and anonymized category examples only.
5. **Continuous Pipeline**: After reporting `DONE` to `t13`, remain ready for the next task dispatch from `t13`.

---

## Active Queue

### `T01` — HF Data, Revision Pinning & Compute Environment Audit
- **Owner**: `pi-agent-1` (`t14`)
- **Status**: `IN_PROGRESS`
- **Compute Authorized**: Local only + read-only HF/Colab status checks (**NO billable Colab VM allocation**).
- **Allowed Writes**:
  - `pasqualina-1/data/p1_audit/` (gitignored scratch download folder)
  - `pasqualina-1/reports/p1_1/T01_data_env_audit.md`
  - `pasqualina-1/reports/p1_1/T01_data_env_audit.json`
- **Instructions**:
  1. **Environment check (read-only)**:
     - Run `hf auth whoami`, `colab sessions`, and `colab whoami` (note auth state, active Colab sessions if any, and whether `marinarosa/llm-research-trackio` is reachable).
     - List HF datasets and buckets under `marinarosa` related to Pasqualina (`hf datasets ls --author marinarosa`, `hf buckets ls` — check `--help` first per `hf-cli` skill). Check whether `learner_curated.jsonl` or any other PT-BR dataset exists in any `marinarosa` repo or bucket, AND check whether `D:\Workspace` has any local `pasqualina` / `learner_curated.jsonl` references (read-only search inside `D:\Workspace\llm-research` only unless otherwise accessible).
  2. **Pin exact HF commit SHAs**:
     Record exact current `sha` (revision) for:
     - `openbmb/MiniCPM5-1B-Base`
     - `openbmb/MiniCPM5-15B-A2.5B-SFT` and `openbmb/MiniCPM5-15B-A2.5B-GPTQ` (if exists)
     - `marinarosa/pasqualina-1`
     - `marinarosa/pasqualina-b2-230m`
     - `marinarosa/p1-data-public`
     - `marinarosa/p1-data-private`
     - `grammarly/coedit`
     - `juancavallotti/multilingual-gec`
     - `martinsr/gec-targeted-corrections-esl`
     - `HuggingFaceFW/fineweb-edu`
  3. **Download & audit `marinarosa/p1-data-public` and `marinarosa/p1-data-private`** into `pasqualina-1/data/p1_audit/public/` and `pasqualina-1/data/p1_audit/private/`:
     - Check whether the overlapping files in `p1-data-private` (`pilot_train8k.jsonl`, `sft_pairs.jsonl`, `val_coedit_gec.jsonl`) are byte-identical to `p1-data-public` or differ.
     - For every `.jsonl` file in both repos, compute:
       - Row count, column keys, and `source` / `task` / `category` value counts (crucially: check whether `learner_curated`, `pt_templates`, `pt_calques`, `pt_calques_fw`, or `teacher_calques` appear inside `full_train32k.jsonl` or any other file!).
       - Count of rows with `x == y_chosen` (identity share) and empty/malformed rows.
       - Count of rows whose `x` still matches `COEDIT_PREFIX_RE` (from `scripts/p1_build_eval.py`) — broken down by prefix pattern!
       - Word-count percentiles (`p50`, `p95`, `p99`, max) and fraction of multi-sentence inputs (2+ sentences).
       - Exact (lowercased NFC) train/val overlap across `full_train32k.jsonl`, `sft_pairs.jsonl`, `mine_clean.jsonl`, `mine_dirty.jsonl`, and `val_coedit_gec.jsonl`.
       - Cleanliness audit on `mine_clean.jsonl` and identity rows in `full_train32k.jsonl`: how many trigger `scripts/p1_valerules.py::detect()`, British spelling regex (`BRE` from `scripts/p1_prepare.py`), non-Latin scripts (CJK/Cyrillic/etc.), unbalanced quotes, or missing terminal punctuation.
  4. **Write reports**:
     - Save structured JSON to `pasqualina-1/reports/p1_1/T01_data_env_audit.json`.
     - Save a clear, concise Markdown summary with tables to `pasqualina-1/reports/p1_1/T01_data_env_audit.md` (do NOT include any tokens or private raw learner sentences).
  5. **Report back**: Run `hc send t13 "T01 DONE: ..."` with the key findings (especially where `learner_curated` lives, prefix leak counts, clean-pool defect rate, and Colab/HF readiness).

---

## Upcoming Pipeline (Lead-Managed)

- **`T02`**: Design & build **Eval Suite v2** (`evals/`) — leak-free single-sentence + short multi-sentence paragraph slices (2–5 sentences), balanced across all 18 PT-BR categories (≥20/cat), purified Clean AmE FPR (single + paragraph), expanded Hard-Negatives (proper nouns, idioms, mid-sentence `actually`, tech/code, numbers), multi-reference golds, and pinned Apache-2.0 judge rubric.
- **`T03`**: Notebook `01_baselines_eval_v2.ipynb` — run and log do-nothing, raw `MiniCPM5-1B-Base`, `pasqualina-b2-230m`, and `marinarosa/pasqualina-1` (v1.0) on Eval Suite v2 in `marinarosa/llm-research-trackio`.
- **`T04`**: Notebook `02_build_corpus_v2.ipynb` — build Clean Commercial Corpus v2 (all 21+ CoEdit prefixes stripped, purified identity pool, balanced 18-category PT-BR calques + `MiniCPM5-15B-A2.5B-SFT` synthetic calques & paired hard negatives + short multi-sentence paragraphs with 0/1/2+ localized edits, exact + near-duplicate leakage checks vs Eval Suite v2) and publish versioned HF dataset revision.
- **`T05`**: SFT Ablations on `MiniCPM5-1B-Base` (`03a_sft_data_ablation.ipynb`, `03b_sft_fullft_schedule.ipynb`) with 5-step smoke test, HF Bucket checkpoints, and `trackio` alerts.
- **`T06`**: Post-training A/B (`04a_epo_fixed.ipynb` vs `04b_grpo_v22.ipynb`) from winning SFT checkpoint — fixed EPO (proper batch averaging, completion masking, no-op dirty negatives, clean hard negatives) vs upgraded GRPO (multi-ref ERRANT F0.5 + restraint).
- **`T07`**: Decoding/guard calibration (paragraph-aware guards in `examples/p1_guards.py`), GGUF export (`F16` / `Q8_0` / `Q4_K_M`), full Eval Suite v2 quantization parity check, secret scan (`check_notebook_secrets.py`), and `Pasqualina 1.1` release.
