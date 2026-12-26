# T01 — HF Data, Revision Pinning & Compute Environment Audit

- **Task**: `T01` (owner `pi-agent-1` / `t14`, lead `t13`)
- **Date**: 2026-12-26 (local)
- **Branch**: `pasqualina-1-1`
- **Scope**: Read-only HF/Colab checks, local-only audit of `marinarosa/p1-data-public` and `marinarosa/p1-data-private` at pinned revisions. No billable Colab VM was allocated.
- **Structured data**: `reports/p1_1/T01_data_env_audit.json`
- **Scratch downloads (gitignored)**: `data/p1_audit/public/`, `data/p1_audit/private/`

## 1. Environment and access status

| Check | Result |
|---|---|
| `hf auth whoami` | `user=marinarosa`; orgs: `discord-community`, `context-course`, `build-small-hackathon`, `ICML-2026-agent-repro` |
| `colab sessions` | No active sessions on server |
| `colab whoami` | OAuth2, `marinaleitecabrera@gmail.com`; token expires in 59m at check time |
| `marinarosa/llm-research-trackio` (Space) | Reachable, private, `RUNNING` on `cpu-basic`, revision `6ae8b16afdc04d62cbcaaaf78c0c0650fb947e55` |
| `marinarosa/llm-research-trackio` (Bucket) | Reachable, private, 2 files (`trackio/pi-agent-traces.db`, `-journal`) |
| `marinarosa/pi-agent-traces` (Bucket) | Reachable, private, 15 files |
| Pasqualina checkpoint bucket | `marinarosa/pasqualina-1-1-checkpoints` does not exist yet (only the two buckets above are listed) |
| `learner_curated.jsonl` standalone | Not found in any `marinarosa` dataset, bucket, or local `D:\Workspace` / home search. Embedded as `source="learner_curated"` in `full_train32k.jsonl` (785 rows). |

`marinarosa` datasets relevant to Pasqualina:

- `marinarosa/p1-data-public` (public)
- `marinarosa/p1-data-private` (private)
- Other PT-BR datasets exist but are unrelated to Pasqualina: `prose-ptbr-phase16-data`, `minicpm5-vivamais-text-sft-v1/v3/v4`, `vivamais-synthetic-ptbr`, and one GSM8K eval dataset. None contains `learner_curated.jsonl`.

## 2. Pinned HF commit SHAs

### Models

| Repo | Revision SHA | Private |
|---|---|---|
| `openbmb/MiniCPM5-1B-Base` | `777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987` | No |
| `openbmb/MiniCPM5-15B-A2.5B-SFT` | `8c67b8f45f65a06d42fffa3eba82ae4d59d52a9c` | No |
| `openbmb/MiniCPM5-15B-A2.5B-GPTQ` | `5f1cb9bfee0a7fbb373f0afd1d17ab69c507ce42` | No |
| `marinarosa/pasqualina-1` | `e5b81cd9619aa504f8e8ce50ff17f69b3269da8e` | No |
| `marinarosa/pasqualina-b2-230m` | `e5b5dd523875edd836ea76889f0a48b5cb6ccb29` | No |
| `marinarosa/pasqualina-b2-4b` (extra) | `b0f5c71c1ee546e32b875eac0c1d0d3e303ba04e` | No |

### Datasets

| Repo | Revision SHA | Private |
|---|---|---|
| `marinarosa/p1-data-public` | `1c72c4f2342c9f38846900f5c45736851cfbf527` | No |
| `marinarosa/p1-data-private` | `ee865257254bbebf72ee5fc64f5a3245a1f7aa6e` | Yes |
| `grammarly/coedit` | `e9a255c33ef910bc33a9d2b522653fa87521583e` | No |
| `juancavallotti/multilingual-gec` | `3a92822cb07f4d7d054896232fd8869a13d15d81` | No |
| `martinsr/gec-targeted-corrections-esl` | `cc2b557a020885dd9878d7a2746dadbdd2d8d1da` | No |
| `HuggingFaceFW/fineweb-edu` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | No |

## 3. `p1-data-public` vs `p1-data-private`

The three overlapping files are byte-identical (SHA-256):

| File | SHA-256 (both repos) | Byte-identical |
|---|---|---|
| `pilot_train8k.jsonl` | `d30dfc686a6b694b092a283e40acb3ef101fc95c8e079623bdcafe908022c55a` | Yes |
| `sft_pairs.jsonl` | `1d60d0bee64d13c8dc346740505d0afc11ea6617510aa389fc0307236eb82325` | Yes |
| `val_coedit_gec.jsonl` | `14c8363588122e26decb2cc54239683b641338f0aad473a7776bb95946f8d701` | Yes |

`p1-data-private` contains only those three `.jsonl` files (plus `.gitattributes`); `p1-data-public` additionally contains `full_train32k.jsonl`, `mine_clean.jsonl`, `mine_dirty.jsonl`, and `mine_pairs.jsonl`.

## 4. Per-file audit

All files have 0 malformed JSON rows and 0 blank lines. `x == y_chosen` is exact identity; `prefix` is rows whose `x` still matches `COEDIT_PREFIX_RE` from `scripts/p1_build_eval.py`.

| File | Rows | Columns | Identity (`x==y`) | Prefix leak | Word count p50 / p95 / p99 / max | Multi-sentence (2+) |
|---|---:|---|---:|---:|---|---:|
| `public/full_train32k.jsonl` | 31,604 | `source, task, x, y_chosen` | 8,053 (25.48%) | 2,763 (8.74%) | 12 / 32 / 40 / 68 | 697 (2.21%) |
| `public/sft_pairs.jsonl` (= private) | 71,434 | `source, task, x, y_chosen` | 9,172 (12.84%) | 9,189 (12.86%) | 12 / 32 / 41 / 68 | 1,746 (2.44%) |
| `public/pilot_train8k.jsonl` (= private) | 8,000 | `source, task, x, y_chosen` | 992 (12.40%) | 1,051 (13.14%) | 12 / 32 / 41 / 65 | 213 (2.66%) |
| `public/val_coedit_gec.jsonl` (= private) | 485 | `x, y_chosen` | 0 (0%) | 485 (100%) | 46 / 106 / 151 / 179 | 51 (10.52%) |
| `public/mine_clean.jsonl` | 2,000 | `x` | n/a | 0 (0%) | 8 / 23 / 32 / 44 | 41 (2.05%) |
| `public/mine_dirty.jsonl` | 20,000 | `x, y_chosen` | 55 (0.28%) | 2,916 (14.58%) | 12 / 32 / 42 / 68 | 473 (2.37%) |
| `public/mine_pairs.jsonl` | 1,574 | `kind, x, y_chosen, y_rejected` (+ `edit_mask`, `edit_mask_rej` on 1,534) | 174 (11.05%) | 375 (23.82%) | 15 / 36 / 45 / 57 | 44 (2.80%) |

`mine_pairs.jsonl` `kind` counts: `dirty_neg=1,401`, `clean_fp=122`, `clean_fp_legit=51`.

### Source / task composition

`full_train32k.jsonl` `source` counts: `multilingual-gec=14,270`, `multilingual-gec-clean=8,000`, `coedit=4,219`, `pt_backward_rule_fw=3,021`, `learner_curated=785`, `gec-targeted-esl=589`, `pt_template=480`, `pt_backward_rule=157`, `teacher=65`, `pt_template_extra=18`.

`full_train32k.jsonl` by source:

| Source | Rows | Identity | Prefix leak | Multi-sentence | Word p50 / p95 / max |
|---|---:|---:|---:|---:|---|
| `multilingual-gec` | 14,270 | 18 (0.13%) | 0 | 383 | 10 / 27 / 48 |
| `multilingual-gec-clean` | 8,000 | 8,000 (100%) | 0 | 224 | 9 / 25 / 48 |
| `coedit` | 4,219 | 0 | 2,763 (65.49%) | 65 | 23 / 40 / 68 |
| `pt_backward_rule_fw` | 3,021 | 0 | 0 | 0 | 22 / 37 / 41 |
| `learner_curated` | 785 | 0 | 0 | 20 | 15 / 27 / 30 |
| `gec-targeted-esl` | 589 | 35 (5.94%) | 0 | 0 | 10 / 14 / 16 |
| `pt_template` | 480 | 0 | 0 | 0 | 8 / 10 / 11 |
| `pt_backward_rule` | 157 | 0 | 0 | 4 | 13 / 31 / 39 |
| `teacher` | 65 | 0 | 0 | 1 | 7 / 16 / 19 |
| `pt_template_extra` | 18 | 0 | 0 | 0 | 8 / 10 / 10 |

`full_train32k.jsonl` `task` counts include: `gec_synth=14,270`, `identity=8,000`, `gec=4,219`, `pt_calque=3,741`, `learner=785`, plus 15 ESL categories (`Collocation=64`, `Pronoun=59`, `Conditional=58`, `Tense=53`, `Gerund/Infinitive=51`, `Article=38`, `Passive Voice=35`, `Noun Number=33`, `Overcorrection Prevention=32`, `Double Negative=32`, and smaller categories).

`sft_pairs.jsonl` `source` counts: `multilingual-gec=46,342`, `coedit=14,100`, `multilingual-gec-clean=9,000`, `gec-targeted-esl=1,992`. Identity by source: `multilingual-gec-clean=9,000`, `gec-targeted-esl=107`, `multilingual-gec=65`, `coedit=0`. Prefix leak by source: `coedit=9,189` only.

### Special label presence

| Label | `full_train32k.jsonl` metadata | Other files metadata | Text mentions (`x`/`y_chosen`) |
|---|---:|---:|---:|
| `learner_curated` | 785 | 0 | 0 |
| `pt_templates` (literal) | 0 | 0 | 0 |
| `pt_calques` (literal) | 0 | 0 | 0 |
| `pt_calques_fw` (literal) | 0 | 0 | 0 |
| `teacher_calques` (literal) | 0 | 0 | 0 |

The actual source labels used are `pt_template`, `pt_template_extra`, `pt_backward_rule`, `pt_backward_rule_fw`, and `teacher` (see composition above). None of the literal strings `pt_templates`, `pt_calques`, `pt_calques_fw`, or `teacher_calques` appears anywhere.

### CoEdit prefix leak breakdown (all 18 patterns)

| Prefix pattern | `full_train32k` | `val_coedit_gec` | `sft_pairs` | `pilot_train8k` | `mine_dirty` | `mine_pairs` |
|---|---:|---:|---:|---:|---:|---:|
| `Fix grammar errors` | 198 | 0 | 639 | 59 | 211 | 22 |
| `Fix grammaticality` | 190 | 39 | 645 | 68 | 200 | 28 |
| `Fix grammatical errors` | 189 | 54 | 579 | 72 | 202 | 31 |
| `Fix all grammatical errors` | 188 | 0 | 593 | 60 | 214 | 26 |
| `Make the sentence fluent` | 184 | 32 | 549 | 54 | 190 | 25 |
| `Fix grammar` | 183 | 30 | 680 | 81 | 197 | 25 |
| `Fix the grammatical mistakes` | 176 | 0 | 549 | 57 | 179 | 29 |
| `Grammar improvements` | 161 | 0 | 594 | 78 | 168 | 22 |
| `Fix grammar in the sentence` | 151 | 43 | 463 | 49 | 141 | 15 |
| `Make the sentence grammatical` | 147 | 42 | 463 | 59 | 154 | 20 |
| `Remove grammar mistakes` | 144 | 0 | 525 | 66 | 150 | 19 |
| `Improve the grammar of this text` | 142 | 0 | 439 | 56 | 135 | 22 |
| `Fix grammaticality of the sentence` | 136 | 49 | 428 | 47 | 147 | 15 |
| `Fix grammar in this sentence` | 135 | 28 | 493 | 63 | 146 | 20 |
| `Fix disfluencies in the sentence` | 132 | 27 | 456 | 60 | 144 | 10 |
| `Fix grammaticality in this sentence` | 128 | 45 | 411 | 47 | 144 | 17 |
| `Fix grammatical errors in this sentence` | 90 | 36 | 352 | 33 | 96 | 15 |
| `Fix grammatical mistakes in this sentence` | 89 | 60 | 331 | 42 | 98 | 14 |

All 485 `val_coedit_gec.jsonl` rows still have a prefix (100%), and 2,763 of 4,219 `coedit` rows in `full_train32k.jsonl` (65.49%) still have a prefix.

## 5. Exact overlap (lowercased NFC `x`)

Train vs `val_coedit_gec.jsonl`: **0 overlap** on `x` or `y_chosen` for every train/pool file (`full_train32k`, `sft_pairs`, `mine_clean`, `mine_dirty`, `pilot_train8k`, `mine_pairs`).

Pairwise `x` overlaps with nonzero intersection:

| Pair | Intersection | Share of first | Share of second |
|---|---:|---:|---:|
| `full_train32k` vs `sft_pairs` | 27,091 | 85.72% | 37.92% |
| `full_train32k` vs `mine_dirty` | 15,893 | 50.29% | 79.47% |
| `full_train32k` vs `mine_pairs` | 1,120 | 3.54% | 71.17% |
| `full_train32k` vs `mine_clean` | 218 | 0.69% | 10.90% |
| `full_train32k` vs `pilot_train8k` | 3,000 | 9.49% | 37.50% |
| `sft_pairs` vs `mine_dirty` | 20,000 | 28.00% | 100.00% |
| `sft_pairs` vs `mine_clean` | 1,629 | 2.28% | 81.45% |
| `sft_pairs` vs `mine_pairs` | 1,495 | 2.09% | 95.04% |
| `sft_pairs` vs `pilot_train8k` | 8,000 | 11.20% | 100.00% |
| `pilot_train8k` vs `mine_dirty` | 2,227 | 27.84% | 11.14% |
| `pilot_train8k` vs `mine_clean` | 167 | 2.09% | 8.35% |
| `pilot_train8k` vs `mine_pairs` | 164 | 2.05% | 10.42% |
| `mine_clean` vs `mine_dirty` | 212 | 10.60% | 1.06% |
| `mine_clean` vs `mine_pairs` | 132 | 6.60% | 8.39% |
| `mine_dirty` vs `mine_pairs` | 1,415 | 7.08% | 89.96% |

`mine_dirty.jsonl` is fully contained in `sft_pairs.jsonl` `x` set (20,000/20,000), and `pilot_train8k.jsonl` is fully contained in `sft_pairs.jsonl` (8,000/8,000). `public/sft_pairs.jsonl` vs `private/sft_pairs.jsonl` differs by 1 unique `x` value (71,433 intersection out of 71,434) despite byte-identical files; this is a duplicate-row effect inside the file, not a cross-repo difference.

## 6. Cleanliness audit

| Slice | Rows | `VR.detect()` rows | British spelling (`BRE`) | Non-Latin script rows | Unbalanced quotes | Missing terminal punctuation |
|---|---:|---:|---:|---:|---:|---:|
| `mine_clean.jsonl` | 2,000 | 16 (0.80%) | 65 (3.25%) | 4 (0.20%) | 21 (1.05%) | 6 (0.30%) |
| `full_train32k.jsonl` identity rows | 8,053 | 120 (1.49%) | 0 | 11 (0.14%) | 80 (0.99%) | 24 (0.30%) |
| `full_train32k.jsonl` all rows | 31,604 | 1,512 (4.78%) | 37 (0.12%) | 31 (0.10%) | 490 (1.55%) | 2,075 (6.57%) |
| `full_train32k.jsonl` `learner_curated` rows | 785 | 14 (1.78%) | 0 | 0 | 7 (0.89%) | 310 (39.49%) |

Top `VR.detect()` categories:

- `mine_clean.jsonl`: `Syntax.yml=3`, `Complements/Phrases.yml=3`, `Grammar.yml=2`, `Collocations/SayMe.yml=2`, `FalseFriends/College.yml=2`.
- `full_train32k.jsonl` identity rows: `Syntax.yml=27`, `Grammar.yml=21`, `Articles/TheCountry.yml=13`, `Complements/Phrases.yml=9`, `Relatives/Phrases.yml=6`.
- `full_train32k.jsonl` all rows: `Syntax.yml=305`, `Capitalization.yml=215`, `Degree/Phrases.yml=118`, `Complements/Phrases.yml=83`, `Grammar.yml=66`.
- `learner_curated` rows: `Capitalization.yml=14`, `Degree/Phrases.yml=2`, `Prepositions/Phrases.yml=2`.

## 7. Key findings and implications

1. **`learner_curated` is not a standalone file.** It exists only as 785 rows with `source="learner_curated"` inside `full_train32k.jsonl`. `p1-data-private` does not add private learner data; it duplicates three public files byte-for-byte.
2. **CoEdit prefixes are still widespread in training data.** 8.74% of `full_train32k.jsonl` (2,763 rows, all `source="coedit"`) and 100% of `val_coedit_gec.jsonl` (485 rows) still match `COEDIT_PREFIX_RE`. `sft_pairs.jsonl` has 9,189 prefixed rows (12.86%), `pilot_train8k.jsonl` 1,051 (13.14%), `mine_dirty.jsonl` 2,916 (14.58%), and `mine_pairs.jsonl` 375 (23.82%).
3. **`mine_clean.jsonl` is not clean enough for a purified Clean AmE pool.** 16 rows trigger `VR.detect()`, 65 have British spellings, 4 contain non-Latin scripts, 21 have unbalanced quotes, and 6 lack terminal punctuation. `full_train32k` identity rows have similar defects (120 `VR.detect()`, 11 non-Latin, 80 unbalanced quotes, 24 missing terminal punctuation).
4. **`learner_curated` rows are mostly informal/unpunctuated.** 310/785 (39.49%) lack terminal punctuation; 14 trigger `VR.detect()` (mostly capitalization). Use with care in Clean AmE / restraint mixes.
5. **No train/val leakage on exact lowercased NFC `x` or `y_chosen`.** All six train/pool files have 0 intersection with `val_coedit_gec.jsonl`.
6. **Large internal duplication.** `full_train32k` overlaps `sft_pairs` on 27,091 unique `x` values (85.72% of `full_train32k`); `mine_dirty` and `pilot_train8k` are fully contained in `sft_pairs`. Any corpus v2 build must deduplicate across pools.
7. **Validation is out-of-distribution in length.** `val_coedit_gec.jsonl` has word-count p50 46 / p95 106 / max 179 and 10.52% multi-sentence rows, while training pools have p50 ~12 and ~2–3% multi-sentence. This matches the v1.0 bottleneck and supports the T02 Eval Suite v2 design.
8. **Environment readiness.** HF auth works for `marinarosa`; Colab auth works and no sessions are active; the private `llm-research-trackio` Space and bucket are reachable. The Pasqualina 1.1 checkpoint bucket does not exist yet and must be created before training tasks.
