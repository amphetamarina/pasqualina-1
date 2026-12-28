# ATTRIBUTIONS — Pasqualina-1B commercial data & model provenance

Compiled 2026-12-24 from HF/GitHub API license checks (see research_notes/license_audit.md).
Goal: Apache-2.0 weights, commercially usable, attribution-complete.

## Pasqualina BR Vale ruleset (user-owned)
- styles/BR in ~/Projects/pasqualina (203 rule files, user-created, github user-owned): GRANTED by owner for Pasqualina-1 training/eval use.
  Repo itself has no LICENSE file; this grant note is the license record. Converted table scripts/p1_valerules.py (rule table /tmp generated from styles/BR).

## Permissive IN (train + dev)
| Source | License | Attribution | Notes |
|---|---|---|---|
| grammarly/coedit (train + validation.jsonl) | Apache-2.0 (repo-wide, no per-split clause) | none required (notice appreciated) | GEC simplification/formality; card omits ~13k train/1.5k val instances "due to licensing restrictions" - do NOT use omitted splits; GitHub vipulraheja/coedit unlicensed - use HF repo only |
| google-research-datasets/C4_200M-synthetic-dataset-for-grammatical-error-correction | CC-BY-4.0 (GitHub API spdx cc-by-4.0) | credit licensor, license copy, changes noted | synthetic GEC pairs; keep attribution in ATTRIBUTIONS + model card |
| juancavallotti/multilingual-gec | Apache-2.0 | none | verify English subset coverage before use |
| martinsr/gec-targeted-corrections-esl | MIT | copyright notice preserve | ESL targeted corrections |
| Helsinki-NLP/tatoeba_mt EN sentences | CC-BY-2.0 (tatoeba.org ToS 6.2) | author name cited per sentence | commercial OK w/ attribution; per-sentence licenses vary - check export license field before bulk use |
| openbmb/MiniCPM5-1B-Base weights | Apache-2.0 (OpenBMB LICENSE, no revenue cap; grep clean) | copyright OpenBMB notice preserve | student base |
| openbmb/MiniCPM5-15B-A2.5B-SFT weights | Apache-2.0 (same) | same | v1.0 teacher/judge; outputs usable commercially (rejected for v1.1 due to template collapse) |
| z-ai/glm-5.4 (via OpenRouter) | Permissive GLM-5.4 License | credit Z.ai | Pasqualina 1.1 Corpus v2.0 / v2.1 50% frontier teacher ensemble |
| deepseek/deepseek-v4.1-flash-1214 (via OpenRouter) | MIT | copyright notice preserve | Pasqualina 1.1 Corpus v2.0 / v2.1 50% frontier teacher ensemble + cross-family critic |
| qwen/qwen4-35b-a3b (via OpenRouter) | Apache-2.0 | notice preserve | Pasqualina 1.1 Corpus v2.0 / v2.1 independent cross-family critic |
| answerdotai/ModernBERT-base | Apache-2.0 (HF+GitHub verified) | notice preserve | optional gate classifier |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | MIT | copyright notice | NLI filter (tooling, not training data) |
| BAAI/bge-small-en-v1.5 | MIT | copyright notice | embedding filter (tooling) |
| OWN: data/curated/learner_curated.jsonl (432 rows anonymized) | own copyright | n/a | L1-adaptation core; placeholders only |
| marinarosa/brazilian-english-pre2022 (commercial_clean subset) | CC-BY / MIT / Apache-2.0 / ODC-By (per-source verified) | preserve upstream attributions | Pre-2022 Brazilian English OOD evaluation split + 2,500 disjoint domain rows for v1.2 Stage 0 mining (strict doc-ID isolation) |
| OWN: evals/paired_twins_v2_1.py (100 held-out eval twins + 45 disjoint train twins + 40 PT proper-noun hard negatives) | Apache-2.0 (own copyright) | n/a | Pasqualina 1.2 minimal-pair contrast evaluation and disjoint training anchors |

## Clean AmE sources (filter first - none curated)
- allenai/c4 ODC-By + CommonCrawl ToU: commercial OK, attribution ODC-By wording ("Contains information from ... available under the ODC Attribution License"), web pages keep own copyright -> filter boilerplate/PII.
- HuggingFaceFW/fineweb-edu ODC-By v1.0 same terms.
- Project Gutenberg English (US public domain, "almost no restrictions"); outside US check local law; HF mirror sedthh/gutenberg_english MIT package; PG trademark rules if charging fees.
EXCLUDED share-alike: WikiText-103 (CC-BY-SA-3.0+GFDL), databricks-dolly-15k (CC-BY-SA-3.0), Wikipedia dumps (GFDL+CC-BY-SA-4.0). OpenSubtitles skip (ToS/unclear).

## EXCLUDE from ALL training (0 rows ever used) - research-only or blocked
FCE (clause 4 derived-info in sold products), W&I+LOCNESS, CoNLL-2014/NUCLE, CoNLL-2013, BEA-2019, Lang-8, JFLEG (CC-BY-NC-SA), EFCAMDAT, mEdIT (CC-BY-NC).
BrACE, LACE: unlicensed releases (zip no LICENSE; repo license null; paper "open to other researchers" not commercial grant; underlying SciELO per-journal licenses vary) - NOT cleared.
EUR-Lex PT->EN 260k release (pt-es-en-parallel-corpus.csv.zip): zip/repo unlicensed; MT outputs no grant -> exclude until clarified. Underlying EUR-Lex reuse OK per Commission Decision 2011/833/EU Art.4/6 (acknowledge source, no distortion, non-liability) if rebuilt from original.
chandar-lab/CoPeP HF = protein dataset, not GEC - ignore.
*(Note: In Pasqualina 1.2 Stage 5, BEA-19 Dev, CoNLL-14 Test, and JFLEG Test were run strictly as zero-shot, evaluation-only academic reference benchmarks; zero rows from any of them were ever used in training, mining, or tuning.)*

## Eval (commercial-safe internal + dev anchors)
- Own PT-EN calque test (project-owned, Apache code) - keep.
- Tatoeba EN held-out slice w/ attribution logged.
- Clean AmE FPR slice from C4/FineWeb-Edu filtered (ODC-By attribution in eval artifacts).
- CoEdit validation.jsonl as dev/general-GEC anchor only (Apache repo-wide; not an independent blind test set).
- ERRANT MIT scorer OK; report do-nothing baseline.
