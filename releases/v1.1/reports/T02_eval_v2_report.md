# T02 — Build & Verify Frozen Eval Suite v2

- **Task**: `T02` (owner `pi-agent-1` / `t14`, lead `t13`)
- **Seed**: `42`
- **Harper CLI**: `v3.4.0` (`--dialect us`)
- **Pinned eval-v2 dataset**: `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08`

## Pinned input revisions

| Repo | Revision SHA |
|---|---|
| `marinarosa/p1-data-public` | `1c72c4f2342c9f38846900f5c45736851cfbf527` |
| `grammarly/coedit` | `e9a255c33ef910bc33a9d2b522653fa87521583e` |
| `HuggingFaceFW/fineweb-edu` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |

## Slice counts and length statistics

| Slice | Rows | Word p50 / p95 / p99 / max | Multi-sentence rows |
|---|---:|---|---:|
| `coedit_val_clean.jsonl` | 485 | 40 / 101 / 146 / 174 | 58 |
| `battery35_compat.jsonl` | 35 | 7 / 9 / 10 / 10 | 0 |
| `hard_neg_sent.jsonl` | 70 | 10 / 13 / 14 / 15 | 2 |
| `hard_neg_para.jsonl` | 25 | 22 / 26 / 27 / 27 | 25 |
| `clean_ame_sent.jsonl` | 500 | 17 / 31 / 36 / 39 | 0 |
| `clean_ame_para.jsonl` | 150 | 44 / 78 / 99 / 101 | 150 |
| `pt_calques_sent.jsonl` | 450 | 13 / 31 / 38 / 41 | 0 |
| `pt_calques_para.jsonl` | 90 | 38 / 80 / 88 / 97 | 90 |

## FineWeb-Edu reserved eval shard and Harper filter

- Repo: `HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (`sample-10BT`, allowed rows `[0, 80000)`)
- Rows scanned: `80000` (all `< 80000`)
- Prefilter sentence candidates: `2977`; Harper checked `2977`; clean `2115` (pass rate `71.04%`)
- Prefilter paragraph candidates: `1000`; Harper checked `1000`; clean `398` (pass rate `39.80%`)
- Post-train-filter clean pools: `2088` sentences, `394` paragraphs

## PT-BR calques single-sentence category counts

| Category | Rows |
|---|---:|
| `false_friends_people_places` | 25 |
| `false_friends_adjectives` | 25 |
| `false_friends_verbs` | 25 |
| `tech_domain_calques` | 25 |
| `light_verb_collocations` | 25 |
| `prepositions` | 25 |
| `prepositional_verbs_gerunds` | 25 |
| `tense_duration_present_perfect` | 25 |
| `tense_stative_age` | 25 |
| `articles_determiners` | 25 |
| `agreement_quantifiers` | 25 |
| `gerund_vs_infinitive` | 25 |
| `word_order_adverbs` | 25 |
| `deadline_time_calques` | 25 |
| `register_email_slack` | 25 |
| `pragmatics_chat_directness` | 25 |
| `mechanics_capitalization` | 25 |
| `comparatives_numbers_dates` | 25 |

## Leakage verification (`metrics_v2.find_train_eval_leaks`)

Checked against `full_train32k.jsonl`, `sft_pairs.jsonl`, `mine_clean.jsonl`, `mine_dirty.jsonl`, and `data/learner_curated.jsonl` (exact lowercased NFC + 3-gram Jaccard >= 0.80).

| Slice | Eval texts checked | Exact overlap | Near-dup >= 0.80 |
|---|---:|---:|---:|
| `coedit_val_clean.jsonl` | 970 | 0 | 0 |
| `battery35_compat.jsonl` | 79 | 0 | 0 |
| `hard_neg_sent.jsonl` | 140 | 0 | 0 |
| `hard_neg_para.jsonl` | 50 | 0 | 0 |
| `clean_ame_sent.jsonl` | 1000 | 0 | 0 |
| `clean_ame_para.jsonl` | 300 | 0 | 0 |
| `pt_calques_sent.jsonl` | 987 | 0 | 0 |
| `pt_calques_para.jsonl` | 197 | 0 | 0 |
| `combined` | 3723 | 0 | 0 |

## Internal cross-slice exact overlap

| Pair | Count |
|---|---:|
| `battery35_compat.jsonl vs hard_neg_sent.jsonl` | 1 |
| `battery35_compat.jsonl vs pt_calques_sent.jsonl` | 5 |

Intentional overlaps: Battery 35 overlaps `hard_neg_sent.jsonl` on 1 exact item and `pt_calques_sent.jsonl` on 3 exact items (odd held-out SEED_TRIPLETS).

## Validation checks

- Empty rows total: `0`
- CoEdit prefix rows total: `0`
- `clean_ame_sent.jsonl`: Harper lints `0`, Vale `VR.detect()` `0`, BrE `0`, non-ASCII `0`
- `clean_ame_para.jsonl`: Harper lints `0`, Vale `VR.detect()` `0`, BrE `0`, non-ASCII `0`

## Attribution

- `grammarly/coedit`: Apache-2.0, © Grammarly. Validation split used for dev evaluation only.
- `HuggingFaceFW/fineweb-edu`: ODC-By 1.0. Contains information from FineWeb-Edu, available under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/).
- Project-owned probes, seeds, and curated calques: Apache-2.0.
