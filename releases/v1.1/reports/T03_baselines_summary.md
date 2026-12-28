# T03 — 4-Way Baseline Evaluation on Eval Suite v2

- **Notebook**: `notebooks/01_baselines_eval_v2.ipynb` (executed with outputs and graphs)
- **Raw results**: `reports/p1_1/baselines_eval_v2.json`
- **Dataset**: `marinarosa/pasqualina-1-1-eval-v2@df7bba41a053ca3ed9ed7e8c00f1cc2d80f9ff08`
- **Trackio**: project `pasqualina-1-1`, run `exp00-baselines-eval-v2`, group `baselines`
- **Compute**: Colab Tesla T4 (H100/A100/L4 returned 503 capacity errors), native FP16, batch size 32, `max_input_length=768`, `max_new_tokens=384`, greedy decoding (`temperature=0.0`, `repetition_penalty=1.0`)
- **Secrets check**: `check_notebook_secrets.py` reported `OK: 0 secrets detected`; Colab session `p11-baselines` stopped and `colab sessions` confirmed 0 active sessions.

## Headline results (guarded outputs)

| Baseline | CoEdit F0.5 (P / R) | PT Sent F0.5 (macro / min cat) | PT Para F0.5 | Clean-Sent Preservation | Clean Sent FPR | Hard-Neg Sent FPR | Battery 35 strict / multiref / keep | Clean Para FPR (para / sent) | Hard-Neg Para FPR |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `do-nothing` | 0.00 (100.00 / 0.00) | 0.00 (0.00 / 0.00) | 0.00 | 100.00% | 0.00% | 0.00% | 7 / 7 / 7 of 7 | 0.00% / 0.00% | 0.00% |
| `minicpm5-1b-base` | 0.16 (0.13 / 1.44) | 0.01 (0.01 / 0.00) | 0.02 | 48.39% | 77.20% | 80.00% | 0 / 0 / 0 of 7 | 66.00% / 45.89% | 44.00% |
| `pasqualina-b2-230m` | 36.04 (41.90 / 23.11) | 79.89 (78.93 / 42.37) | 79.14 | 89.52% | 7.20% | 24.29% | 22 / 24 / 2 of 7 | 12.00% / 4.74% | 16.00% |
| `pasqualina-1-v1.0` | **50.74** (60.63 / 30.71) | **74.02** (71.46 / 24.69) | **80.65** | **91.94%** | **7.40%** | **11.43%** | **25 / 27 / 7 of 7** | **20.67% / 8.23%** | **12.00%** |

## Per-slice details (guarded)

| Slice | `do-nothing` | `minicpm5-1b-base` | `pasqualina-b2-230m` | `pasqualina-1-v1.0` |
|---|---:|---:|---:|---:|
| CoEdit val (n=485) F0.5 | 0.00 | 0.16 | 36.04 | 50.74 |
| PT Calques Sent (n=450) F0.5 | 0.00 | 0.01 | 79.89 | 74.02 |
| PT Calques Para (n=90) F0.5 | 0.00 | 0.02 | 79.14 | 80.65 |
| Clean AmE Sent (n=500) FPR | 0.00% | 77.20% | 7.20% | 7.40% |
| Hard-Neg Sent (n=70) FPR | 0.00% | 80.00% | 24.29% | 11.43% |
| Battery 35 exact strict / multiref | 7 / 7 | 0 / 0 | 22 / 24 | 25 / 27 |
| Clean AmE Para (n=150) para FPR | 0.00% | 66.00% | 12.00% | 20.67% |
| Clean AmE Para sentence FPR | 0.00% | 45.89% | 4.74% | 8.23% |
| Hard-Neg Para (n=25) para FPR | 0.00% | 44.00% | 16.00% | 12.00% |
| PT Para clean-sentence preservation | 100.00% | 48.39% | 89.52% | 91.94% |

Regression checks for `pasqualina-1-v1.0`: role leak `0.0%`, chatter leak `0.0%`, repeat loop `0.41%` (CoEdit), length anomaly `0.45%` (CoEdit), protected-token loss `0.0%`. `minicpm5-1b-base` shows severe degeneration: role leak `15.05%`, chatter `27.22%`, repeat loops `53.20%`, length anomalies `65.40%`.

## Bottom-5 PT-BR categories for `pasqualina-1-v1.0`

| Category (n=25 each) | F0.5 | P | R | Exact |
|---|---:|---:|---:|---:|
| `deadline_time_calques` | 24.69 | 44.44 | 8.89 | 8.0% |
| `false_friends_verbs` | 34.48 | 50.00 | 15.38 | 16.0% |
| `register_email_slack` | 42.71 | 54.84 | 22.67 | 16.0% |
| `tense_duration_present_perfect` | 52.33 | 64.29 | 30.00 | 20.0% |
| `pragmatics_chat_directness` | 53.57 | 63.16 | 33.33 | 36.0% |

For comparison, `pasqualina-b2-230m` bottom-5: `tech_domain_calques` 42.37, `false_friends_people_places` 51.72, `register_email_slack` 59.63, `pragmatics_chat_directness` 59.70, `tense_duration_present_perfect` 70.09.

## Key paragraph and clean-text failure modes (`pasqualina-1-v1.0`)

- **Clean paragraph over-editing (20.67% para FPR / 8.23% sent FPR)**: v1.0 edits natural prose unnecessarily, e.g. `kilometer -> kilometers`, `Bing -> Bink`, `leaves -> leave`, and adds comma/punctuation changes. Clean single-sentence FPR is 7.40% (37/500).
- **Clean-sentence drift in dirty paragraphs (91.94% preservation, 8.06% drift)**: in multi-sentence calque paragraphs, v1.0 sometimes changes untouched clean sentences, e.g. `used -> use`, `already dropped -> have already dropped`, `is -> are`.
- **Hard-negative paragraph failures (3/25, 12.0%)**: drops mid-sentence `actually` (`The metrics actually look cleaner -> The metrics look cleaner`), changes `actually caught ... on step two -> in step two`, and changes `Heads up -> Head up` in a mixed ALL-CAPS paragraph.
- **Hard-negative single-sentence failures (8/70, 11.43%)**: `actually -> currently` in mid-sentence context, `Bessin -> Besson` proper-noun corruption, `tell on me -> tell me`, `out of left field -> out of the left field`, `wards -> ward`, and unnecessary `grab lunch -> grab some lunch`.
- **PT paragraph calque recall/precision**: F0.5 80.65 (P 80.15 / R 82.68); fails on context-disambiguated items such as `sensible -> sensitive` (para_calq_03) and drifts on clean sentences inside dirty paragraphs.

## Takeaways for Pasqualina 1.1

1. v1.0 is the strongest baseline on CoEdit (50.74) and paragraph calques (80.65), but remains far from the v1.1 targets (CoEdit >= 56.0, PT Sent >= 88.0, PT Para >= 82.0, Clean Sent FPR <= 2.5%, Clean Para FPR <= 5.0%).
2. Balanced Eval Suite v2 exposes severe recall gaps in `deadline_time_calques`, `false_friends_verbs`, `register_email_slack`, `tense_duration_present_perfect`, and `pragmatics_chat_directness` (min category 24.69 vs target >= 65.0).
3. Clean-text restraint is the largest gap: v1.0 over-edits purified clean sentences (7.40%) and paragraphs (20.67%), and corrupts proper nouns/idioms in hard negatives.
4. Corpus v2 should target the bottom-5 categories, add clean-paragraph restraint/hard-negative data, and preserve clean sentences inside multi-sentence paragraphs.
