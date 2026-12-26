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
- **Status**: `IN_PROGRESS`
- **Compute Authorized**: Local + HF Hub repo/bucket creation. If Harper CLI Windows binary is unavailable or streaming FineWeb-Edu is faster in Colab, a quick ephemeral Colab CPU session is authorized (must `colab stop -s <name>` immediately after).
- **Allowed Writes**:
  - `pasqualina-1/evals/build_eval_v2.py`
  - `pasqualina-1/evals/v2/` (frozen `.jsonl` slices + `README.md` with ODC-By/Apache-2.0 attributions & pinned SHAs)
  - `pasqualina-1/reports/p1_1/T02_eval_v2_report.md`
  - `pasqualina-1/reports/p1_1/T02_eval_v2_report.json`
- **Pinned Input Revisions (from `T01`)**:
  - `marinarosa/p1-data-public@1c72c4f2342c9f38846900f5c45736851cfbf527`
  - `grammarly/coedit@e9a255c33ef910bc33a9d2b522653fa87521583e`
  - `HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (`sample-10BT`, streaming)
- **Instructions**:
  1. **Create private HF resources**:
     - Create private checkpoint bucket `marinarosa/pasqualina-1-1-checkpoints` (`hf buckets create marinarosa/pasqualina-1-1-checkpoints --private`).
     - Create private dataset repo `marinarosa/pasqualina-1-1-eval-v2` (we will upload the frozen `evals/v2/` slices at the end and pin its commit SHA!).
  2. **Write `pasqualina-1/evals/build_eval_v2.py`** (deterministic seed `42`, pure Python + `datasets`/`huggingface_hub`, importing `evals/curated_probes_v2.py`, `evals/curated_calques_sent_v2.py`, `evals/metrics_v2.py`, `src/pasqualina/calque_taxonomy.py`, and `scripts/p1_valerules.py`) to build all **8 frozen slices** under `pasqualina-1/evals/v2/`:
     - `coedit_val_clean.jsonl` (485 rows): from `data/p1_audit/public/val_coedit_gec.jsonl` with all 21+ `COEDIT_PREFIX_RE` prefixes stripped (assert `0` remaining prefixes!). Fields: `id, x, y_gold, y_golds, source, granularity`.
     - `battery35_compat.jsonl` (35 rows): exact Phase 5 Battery 35 from `scripts/p1_build_eval.py`, keeping `y_gold` identical PLUS multi-ref `y_golds` for obvious valid minimal variants (e.g. `b35_15`, `b35_16`, `b35_09`).
     - `hard_neg_sent.jsonl` (70 rows): from `evals/curated_probes_v2.py::HARD_NEG_SENT_V2`.
     - `hard_neg_para.jsonl` (25 rows): from `evals/curated_probes_v2.py::PARA_HARD_NEG_CURATED`.
     - **FineWeb-Edu reserved eval shard** (stream `HuggingFaceFW/fineweb-edu` `sample-10BT` at pinned SHA, **strictly using rows `[0 .. 80,000)` only** — Corpus v2 will start at row `100,000+`!):
       - Apply **strict Clean AmE filter** to candidate sentences and contiguous 2–4 sentence paragraphs: pure ASCII + standard English punctuation, balanced quotes/parens, starts uppercase, ends `.`/`!`/`?`, no URLs/emails/citations `[1]`/markdown/tables/ALL-CAPS headings, zero British spellings (`BRE` expanded), zero `VR.detect()` hits, AND **zero Harper (`harper-cli` v3.4.0) grammar/spelling lints**! (Check if Windows `harper-cli` zip exists on GitHub releases for v3.4.0; if not, run the Harper filtering step on a quick Colab CPU session and `colab stop` immediately.)
       - `clean_ame_sent.jsonl` (500 rows): Harper-clean 1-sentence inputs, `8 <= words <= 40`.
       - `clean_ame_para.jsonl` (150 rows): Harper-clean contiguous 2–4 sentence paragraphs, `25 <= words <= 110`.
     - `pt_calques_sent.jsonl` (balanced across ALL 18 categories, **every category `n >= 20`**):
       - Start with the 18 odd-indexed held-out `SEED_TRIPLETS` + all 150 rows from `evals/curated_calques_sent_v2.py` (NOTE: verify `x != y_gold` for every curated item — skip/fix any typo like `he prefers that we keep` or `locked up` if `x in y_golds`!).
       - Top up every category to `target = 25` (minimum `>= 20`) using `BACKWARD_RULES + EXTENDED_BACKWARD_RULES` applied to held-out Harper-clean FineWeb-Edu eval-shard sentences (disjoint from `clean_ame_sent.jsonl`).
     - `pt_calques_para.jsonl` (90 rows, 2–4 sentences each):
       - Start with all 30 hand-crafted paragraphs from `evals/curated_probes_v2.py::PARA_CALQUES_CURATED` (keeping `y_golds` and `clean_sentences`).
       - Add 60 held-out Harper-clean 2–4 sentence FineWeb-Edu paragraphs (disjoint from `clean_ame_para.jsonl` and `pt_calques_sent.jsonl`) where 1–2 sentences are corrupted via `BACKWARD_RULES + EXTENDED_BACKWARD_RULES` while the other 1–3 sentences remain untouched and recorded in `clean_sentences`.
  3. **Mandatory Leakage & Quality Verification**:
     - Run `evals/metrics_v2.py::find_train_eval_leaks` checking ALL `evals/v2/*.jsonl` (`x` and `y_gold`) against `full_train32k.jsonl`, `sft_pairs.jsonl`, `mine_clean.jsonl`, `mine_dirty.jsonl`, and `data/learner_curated.jsonl` (exact overlap MUST be `0`, and inspect/remove any near-dup >= `0.80` Jaccard!).
     - Also check internal cross-slice overlap (no sentence/paragraph duplicated between `clean_ame_*`, `pt_calques_*`, and `hard_neg_*`, except intentional Battery 35 overlap with `hard_neg_sent` noted explicitly).
     - Verify every single one of the 18 categories in `pt_calques_sent.jsonl` has `n >= 20`, `0` empty rows, `0` CoEdit prefixes, and `0` Harper/Vale hits on `clean_ame_sent.jsonl` & `clean_ame_para.jsonl`.
  4. **Publish & Report**:
     - Write `evals/v2/README.md` with per-slice counts, source licenses/ODC-By attribution, and pinned input SHAs.
     - Upload `evals/v2/` to private HF dataset `marinarosa/pasqualina-1-1-eval-v2` and record its pinned commit SHA.
     - Write `reports/p1_1/T02_eval_v2_report.md` and `.json` summarizing all slice counts, per-category counts, length percentiles, Harper filter pass rates, leakage check counts (`0`), and the pinned `marinarosa/pasqualina-1-1-eval-v2` SHA.
     - Report back via `hc send t13` (`T02 DONE: ...` or `T02 BLOCKED: ...`).

---

## Upcoming Pipeline (Lead-Managed)

- **`T03`**: Notebook `01_baselines_eval_v2.ipynb` (on Colab A100/L4) — run and log do-nothing, raw `MiniCPM5-1B-Base`, `pasqualina-b2-230m`, and `marinarosa/pasqualina-1` (v1.0) on Eval Suite v2 in `marinarosa/llm-research-trackio`.
- **`T04`**: Notebook `02_build_corpus_v2.ipynb` — build Clean Commercial Corpus v2 (all 21+ CoEdit prefixes stripped, purified identity pool, balanced 18-category PT-BR calques + `MiniCPM5-15B-A2.5B-SFT` synthetic calques & paired hard negatives + short multi-sentence paragraphs with 0/1/2+ localized edits, exact + near-duplicate leakage checks vs Eval Suite v2) and publish versioned HF dataset revision.
- **`T05`**: SFT Ablations on `MiniCPM5-1B-Base` (`03a_sft_data_ablation.ipynb`, `03b_sft_fullft_schedule.ipynb`) with 5-step smoke test, HF Bucket checkpoints, and `trackio` alerts.
- **`T06`**: Post-training A/B (`04a_epo_fixed.ipynb` vs `04b_grpo_v22.ipynb`) from winning SFT checkpoint — fixed EPO (proper batch averaging, completion masking, no-op dirty negatives, clean hard negatives) vs upgraded GRPO (multi-ref ERRANT F0.5 + restraint).
- **`T07`**: Decoding/guard calibration (paragraph-aware guards in `examples/p1_guards.py`), GGUF export (`F16` / `Q8_0` / `Q4_K_M`), full Eval Suite v2 quantization parity check, secret scan (`check_notebook_secrets.py`), and `Pasqualina 1.1` release.
