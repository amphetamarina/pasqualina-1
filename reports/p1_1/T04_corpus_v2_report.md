# T04 — Clean Commercial Corpus v2 Build Report

- **Notebook**: `notebooks/02_build_corpus_v2.ipynb` (executed with outputs and graphs)
- **Manifest**: `reports/p1_1/corpus_v2_manifest.json`
- **Pinned HF dataset**: `marinarosa/pasqualina-1-1-corpus-v2@a5e89ba72685f7018c58dbda5c965ffd324a901f` (private)
- **Trackio**: project `pasqualina-1-1`, run `exp01-build-corpus-v2`, group `data`
- **Compute**: Colab CPU High-RAM session `p11-corpus-or` (stopped; `colab sessions` empty)
- **Secrets check**: `check_notebook_secrets.py` reported `OK: 0 secrets detected`; verified 0 raw `learner_curated` sentences in notebook outputs.

## Headline counts

| Metric | Value |
|---|---:|
| Total training rows | 67,427 |
| Clean rows (`x == y_chosen`) | 16,895 (25.06%) |
| Paragraph rows (2–5 sentences) | 18,419 (27.32%) |
| EPO learner triplets | 432 |
| Token length p50 / p95 / p99 / max | 94 / 188 / 246 / 374 |
| Eval exact leaks (`x` / `y`) | 0 / 0 |
| Eval near-duplicate leaks >= 0.80 (`x` / `y`) | 0 / 0 |
| CoEdit prefix leaks | 0 |
| OpenRouter total spend | $2.7828 |
| OpenRouter calls | 9,291 |
| OpenRouter errors | 0 |

## Source counts

| Source | Rows |
|---|---:|
| `coedit_clean` | 13,500 |
| `multilingual_gec_clean_tgt` | 11,000 |
| `gec_targeted_esl` | 1,900 |
| `learner_curated` (2x oversampled) | 846 |
| `fineweb_clean_sent` | 8,000 |
| `fineweb_clean_para` | 3,292 |
| `pt_bw_sent` | 4,500 |
| `pt_bw_para` | 3,106 |
| `openrouter_glm54_sent` | 4,837 |
| `openrouter_ds41f_sent` | 4,163 |
| `openrouter_glm54_para` | 3,694 |
| `openrouter_ds41f_para` | 3,089 |
| `openrouter_glm54_hard_neg` | 2,566 |
| `openrouter_ds41f_hard_neg` | 2,934 |

OpenRouter model call counts: `deepseek/deepseek-v4.1-flash-1214` 4,629; `z-ai/glm-5.4` 3,163; `qwen/qwen4-35b-a3b` 1,499.

## Per-category counts across all 18 PT-BR categories

| Category | Rows |
|---|---:|
| `false_friends_people_places` | 1,132 |
| `false_friends_adjectives` | 1,288 |
| `false_friends_verbs` | 2,350 |
| `tech_domain_calques` | 1,444 |
| `light_verb_collocations` | 1,941 |
| `prepositions` | 991 |
| `prepositional_verbs_gerunds` | 136 |
| `tense_duration_present_perfect` | 1,300 |
| `tense_stative_age` | 1,490 |
| `articles_determiners` | 1,120 |
| `agreement_quantifiers` | 1,094 |
| `gerund_vs_infinitive` | 1,611 |
| `word_order_adverbs` | 1,062 |
| `deadline_time_calques` | 1,825 |
| `register_email_slack` | 1,655 |
| `pragmatics_chat_directness` | 2,035 |
| `mechanics_capitalization` | 613 |
| `comparatives_numbers_dates` | 638 |

Note: 17 of 18 categories exceed 300 rows; `prepositional_verbs_gerunds` has 136 rows (above the earlier T04 minimum but below the notebook's stated >=300 aspiration). It remains the smallest PT-BR category.

## Additional category counts (non-18-category groups)

- Identity / clean restraint: `identity` 11,292; `clean_hard_neg_sent` 677; contrastive clean categories: `until_duration_clean` 529, `library_parents_area_clean` 578, `sensible_realize_support_clean` 570, `proper_noun_intl_clean` 587, `actually_initial_clean` 549, `actually_mid_clean` 610, `pretend_legit_clean` 564, `american_idiom_clean` 505, `tech_code_numbers_clean` 331.
- General GEC / ESL categories: `general_gec` 24,500, plus ESL category labels (`Gerund/Infinitive` 182, `Tense` 184, `Pronoun` 197, `Collocation` 194, `Conditional` 190, `Article` 94, `Subject` 95, `Word Form` 94, `Preposition` 96, `Passive Voice` 98, `Double Negative` 97, `Overcorrection Prevention` 96, `Vocabulary` 93, `Comparative` 93, `Noun Number` 97, and smaller labels).

## Build notes

- Streams 1–5 resumed from `hf://buckets/marinarosa/pasqualina-1-1-checkpoints/corpus-v2-cache/streams_1_to_5.jsonl` (46,144 rows) and `epo_learner_triplets.jsonl` (432 triplets).
- Stream 6 used the clean-first OpenRouter ensemble: `z-ai/glm-5.4` and `deepseek/deepseek-v4.1-flash-1214` generators, cross-family critics `deepseek/deepseek-v4.1-flash-1214` and `qwen/qwen4-35b-a3b`, followed by Harper (`--dialect us`) + Vale purification.
- Stage caches `or_6a_kept.jsonl`, `or_6b_kept.jsonl`, `or_6c_kept.jsonl`, and `streams_1_to_6.jsonl` were synced to the HF Bucket.
- Dataset uploaded to private `marinarosa/pasqualina-1-1-corpus-v2` with `train_corpus_v2.jsonl`, `epo_learner_triplets.jsonl`, and `manifest.json`; pinned revision `a5e89ba72685f7018c58dbda5c965ffd324a901f`.
