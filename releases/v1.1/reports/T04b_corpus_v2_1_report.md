# T04b — Balanced Corpus v2.1 Expansion Report

- **Notebook**: `notebooks/02b_expand_corpus_v2_1.ipynb` (executed with outputs and graphs)
- **Manifest**: `reports/p1_1/corpus_v2_1_manifest.json`
- **Pinned HF dataset**: `marinarosa/pasqualina-1-1-corpus-v2@c47543d728c7ae1cedb049c246334c2d9a9635ef` (private)
- **Trackio**: project `pasqualina-1-1`, run `exp01b-expand-corpus-v2-1`, group `data`
- **Compute**: Colab CPU High-RAM session `p11-corpus-v21b` (stopped; `colab sessions` empty)
- **Secrets check**: `check_notebook_secrets.py` reported `OK: 0 secrets detected`; verified 0 raw `learner_curated` sentences in notebook outputs.

## Headline counts

| Metric | Value |
|---|---:|
| Corpus version | 2.1 |
| Total SFT rows | 120,885 |
| Corpus v2.0 base rows preserved | 67,427 |
| Total OpenRouter SFT rows | 74,741 |
| Real human gold `y` rows | 68,736 (56.86%) |
| Clean rows (`x == y_chosen`) | 27,704 (22.92%) |
| Paragraph rows (2–5 sentences) | 44,687 (36.97%) |
| Sentence rows | 76,198 |
| Token length p50 / p95 / p99 / max | 104 / 219 / 272 / 394 |
| Eval exact leaks (`x` / `y`) | 0 / 0 |
| Eval near-duplicate leaks >= 0.80 (`x` / `y`) | 0 / 0 |
| CoEdit prefix leaks | 0 |
| EPO triplets v2.1 total | 2,624 |
| T04b OpenRouter spend (Part 1 `7a+7b` + Part 2 `7c+7d+8`) | $11.3503 + $4.9168 = $16.2671 |
| Cumulative Corpus v2.0 + v2.1 OpenRouter spend (verified via `/api/v1/key`) | $19.0500 / $20.00 |
| T04b OpenRouter calls / errors | 8,007 / 0 |

## EPO triplet counts

| Kind | Triplets |
|---|---:|
| `learner_curated_triplet` | 432 |
| `noop_dirty_triplet` | 1,500 |
| `openrouter_glm54_overedit_triplet` | 364 |
| `openrouter_ds41f_overedit_triplet` | 328 |
| **Total** | **2,624** |

## Per-category counts across all 18 PT-BR categories

| Category | Rows |
|---|---:|
| `false_friends_people_places` | 1,346 |
| `false_friends_adjectives` | 1,288 |
| `false_friends_verbs` | 3,808 |
| `tech_domain_calques` | 1,444 |
| `light_verb_collocations` | 1,941 |
| `prepositions` | 5,029 |
| `prepositional_verbs_gerunds` | 2,036 |
| `tense_duration_present_perfect` | 1,961 |
| `tense_stative_age` | 1,490 |
| `articles_determiners` | 3,496 |
| `agreement_quantifiers` | 3,241 |
| `gerund_vs_infinitive` | 1,611 |
| `word_order_adverbs` | 3,413 |
| `deadline_time_calques` | 2,658 |
| `register_email_slack` | 2,499 |
| `pragmatics_chat_directness` | 2,466 |
| `mechanics_capitalization` | 1,960 |
| `comparatives_numbers_dates` | 2,095 |

All 18 PT-BR categories now have at least 1,288 rows; `prepositional_verbs_gerunds` rose from 136 in v2.0 to 2,036.

## New v2.1 OpenRouter source counts

| Source | Rows |
|---|---:|
| `openrouter_glm54_fw_gec_sent` | 6,333 |
| `openrouter_ds41f_fw_gec_sent` | 4,949 |
| `openrouter_glm54_fw_gec_para` | 7,254 |
| `openrouter_ds41f_fw_gec_para` | 4,056 |
| `openrouter_glm54_pt_ext_sent` | 5,495 |
| `openrouter_ds41f_pt_ext_sent` | 5,505 |
| `openrouter_glm54_pt_ext_para` | 2,310 |
| `openrouter_ds41f_pt_ext_para` | 2,671 |
| `openrouter_glm54_multi_para` | 2,206 |
| `openrouter_ds41f_multi_para` | 1,870 |
| `openrouter_glm54_clean_hard_neg_v21` | 4,808 |
| `openrouter_ds41f_clean_hard_neg_v21` | 6,001 |

OpenRouter model call counts for T04b: `deepseek/deepseek-v4.1-flash-1214` 3,998; `z-ai/glm-5.4` 2,856; `qwen/qwen4-35b-a3b` 1,153.

## Build notes

- Additive on top of 100% of Corpus v2.0 (`streams_1_to_6.jsonl` = 67,427 rows, including all 21,283 verified OpenRouter v2.0 rows) with zero v2.0 rows discarded.
- Streams 7a/7b resumed from HF Bucket caches (`or_7a_sent_kept.jsonl`, `or_7a_para_kept.jsonl`, `or_7b_sent_kept.jsonl`, `or_7b_para_kept.jsonl`); 7c, 7d, and 8_epo ran on `p11-corpus-v21b` and synced to `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/corpus-v2-cache/`.
- Actual kept counts were below the aspirational targets for some substreams (e.g., 7c 4,076 vs 7,500 target; 7d 10,809 vs 12,000 target; EPO over-edit 692 vs 6,500 target), yielding 120,885 total rows and 2,624 EPO triplets.
- Published files in `marinarosa/pasqualina-1-1-corpus-v2@c47543d728c7ae1cedb049c246334c2d9a9635ef`: `train_corpus_v2.jsonl`, `epo_learner_triplets.jsonl`, `epo_triplets_v2_1.jsonl`, `manifest.json`.
