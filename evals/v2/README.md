# Pasqualina 1.1 — Frozen Eval Suite v2

Built deterministically with seed `42` by `evals/build_eval_v2.py`.

## Pinned input revisions

| Repo | Revision SHA |
|---|---|
| `marinarosa/p1-data-public` | `1c72c4f2342c9f38846900f5c45736851cfbf527` |
| `grammarly/coedit` | `e9a255c33ef910bc33a9d2b522653fa87521583e` |
| `HuggingFaceFW/fineweb-edu` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (`sample-10BT`, reserved rows `[0, 80000)`) |

## Slices

| File | Rows | Granularity | Source & license |
|---|---:|---|---|
| `coedit_val_clean.jsonl` | 485 | sentence | `grammarly/coedit` validation (Apache-2.0), all 21 CoEdit prefixes stripped |
| `battery35_compat.jsonl` | 35 | sentence | Project-owned Phase 5 Battery 35 (Apache-2.0), multi-ref variants added |
| `hard_neg_sent.jsonl` | 70 | sentence | Project-owned curated probes (Apache-2.0) |
| `hard_neg_para.jsonl` | 25 | paragraph | Project-owned curated probes (Apache-2.0) |
| `clean_ame_sent.jsonl` | 500 | sentence | `HuggingFaceFW/fineweb-edu` `sample-10BT` (ODC-By 1.0), strict clean filter |
| `clean_ame_para.jsonl` | 150 | paragraph | `HuggingFaceFW/fineweb-edu` `sample-10BT` (ODC-By 1.0), strict clean filter |
| `pt_calques_sent.jsonl` | 450 | sentence | Project-owned seeds/curated (Apache-2.0) + held-out backward-rule calques from FineWeb-Edu (ODC-By 1.0) |
| `pt_calques_para.jsonl` | 90 | paragraph | Project-owned curated paragraphs (Apache-2.0) + 60 held-out backward-rule paragraphs from FineWeb-Edu (ODC-By 1.0) |

## Clean AmE filter

FineWeb-Edu eval-shard candidates pass: pure ASCII and standard punctuation, balanced quotes/parentheses, uppercase start, terminal `.`/`!`/`?`, no URLs/emails/citations/markdown/tables/ALL-CAPS headings, expanded British-spelling regex (`BRE`), zero `scripts/p1_valerules.py::detect()` hits, and zero `harper-cli` v3.4.0 lints (`--dialect us`).

- FineWeb-Edu rows scanned: `80000` (all `< 80000`).
- Harper sentence pass rate: `2115/2977`.
- Harper paragraph pass rate: `398/1000`.

## Leakage verification

`evals/metrics_v2.py::find_train_eval_leaks` (exact lowercased NFC + 3-gram Jaccard >= 0.80) against `full_train32k.jsonl`, `sft_pairs.jsonl`, `mine_clean.jsonl`, `mine_dirty.jsonl`, and `data/learner_curated.jsonl`:

- Exact overlap: `0` (all slices combined).
- Near-duplicate overlap >= 0.80: `0` (all slices combined).

Intentional internal overlaps: Battery 35 overlaps `hard_neg_sent.jsonl` on 1 exact item and `pt_calques_sent.jsonl` on 3 exact items (odd held-out SEED_TRIPLETS). All other cross-slice exact overlaps: `2` pairs.

## Attribution

- `grammarly/coedit`: Apache-2.0, © Grammarly. Validation split used for dev evaluation only.
- `HuggingFaceFW/fineweb-edu`: ODC-By 1.0. Contains information from FineWeb-Edu, available under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/).
- Project-owned probes, seeds, and curated calques: Apache-2.0.
