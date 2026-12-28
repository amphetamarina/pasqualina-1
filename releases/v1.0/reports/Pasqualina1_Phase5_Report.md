# Pasqualina-1 — Phase 5 Quantitative Evaluation, RL v1.1 Ablation & GGUF Verification

Compiled 2026-12-26 from leak-free permissive evaluation slices (`data/p1_eval/`), Colab T4 GPU runs (`phase5_eval.json`, `export_verification.json`).

## 1. Key Findings

1. **`pasqualina-1` (MiniCPM5-1B, Apache-2.0) decisively outperforms `pasqualina-b2-230m` on every permissive slice:**
   - **CoEdit GEC val (485 rows, prefixes stripped):** **50.27 F0.5** (`P 60.24 / R 30.26`) vs `37.54` (`P 44.47 / R 23.13`) — **+12.73 F0.5**.
   - **Held-out PT-EN Calques (218 rows, 18 categories):** **83.91 F0.5** (`P 85.84 / R 76.98`) vs `81.10` (`P 82.20 / R 76.98`) — **+2.81 F0.5**.
   - **Clean AmE FPR (500 leak-free rows):** **5.0%** vs `7.0%` (-2.0 pts).
   - **Hard-Negative Clean FPR (35 curated probes):** **8.57% (3/35 guarded)** vs `34.29% (12/35)` — **4× fewer hard-negative false positives**, including **9/10** mid-sentence `actually` sentences preserved verbatim.
   - **Battery 35 probes:** **25/35 exact** (27/35 acceptable), **7/7 keep** vs `22/35 exact`, `2/7 keep`.

2. **Data-hygiene bug caught before evaluation:**
   100% of `data/p1/val_coedit_gec.jsonl` (485/485) and thousands of rows in `full_train32k.jsonl` / `mine_dirty.jsonl` still carried 12 CoEdit instruction prefixes (e.g., `Fix grammaticality:`, `Fix grammatical errors:`). All prefixes were stripped cleanly in `scripts/p1_build_eval.py` and `scripts/p1_build_rl_pool.py`.

3. **RL v1.1 ablation (`p1_rlverifier2_1.py` + `p1_rl_v11.py`):**
   Training 1 epoch of GRPO (480 stratified prompts, 60 steps, `lr=2e-6`, `beta=0.02`) from `marinarosa/pasqualina-1` produced near-identical metrics (`50.26` CoEdit, `83.62` Calques, `5.2%` Clean FPR, `3/35` Hard-Neg, `25/35` Battery35). The conservative KL/LR schedule barely moved the weights (`loss=-0.00042`). **`marinarosa/pasqualina-1` (v1.0) remains the winning checkpoint.** Adapter backup saved locally at `models/p1_v11_adapter.tar.gz`.

4. **GGUF export (`Q4_K_M` recommended):**
   `pasqualina-1-q4_k_m.gguf` (**688.06 MB**) achieved **33/35 (94.3%) exact parity** with fp16 on Battery 35 with **7/7 keep** and zero new false positives (the 2 diffs are conservative no-ops).

---

## 2. Main Quantitative Comparison (Permissive Held-Out Slices)

| Model | Params | CoEdit val F0.5 (P / R) | PT Calques F0.5 (P / R) | Clean AmE FPR (500) | Hard-Neg FPR (35, guarded) | Battery 35 (Exact / Keep) | T4 GPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Do-nothing baseline | — | 0.00 (100.0 / 0.0) | 0.00 (100.0 / 0.0) | 0.0% | 0.0% | 7/35 / 7/7 | — |
| `pasqualina-b2-230m` | 230M | 37.54 (44.47 / 23.13) | 81.10 (82.20 / 76.98) | 7.0% | 34.29% (12/35) | 22/35 / 2/7 | 141.5 ms/sent |
| **`pasqualina-1` (v1.0)** | **1.08B** | **50.27 (60.24 / 30.26)** | **83.91 (85.84 / 76.98)** | **5.0%** | **8.57% (3/35)** | **25/35 / 7/7** | 255.9 ms/sent |
| `pasqualina-1.1` (RL v2.1 ablation) | 1.08B | 50.26 (60.25 / 30.22) | 83.62 (85.46 / 76.98) | 5.2% | 8.57% (3/35) | 25/35 / 7/7 | 252.0 ms/sent |

---

## 3. Held-Out PT-EN Calques by Category (n = 218)

| Category | n | `pasqualina-1` F0.5 | `pasqualina-1` P / R | `pasqualina-b2-230m` F0.5 | Delta |
|---|---:|---:|---:|---:|---:|
| `false_friends_adjectives` | 17 | **97.4** | 100.0 / 88.2 | 94.1 | +3.3 |
| `prepositions` | 26 | **92.6** | 92.6 / 92.6 | 89.9 | +2.7 |
| `comparatives_numbers_dates` | 20 | **92.1** | 93.3 / 87.5 | 86.2 | +5.9 |
| `mechanics_capitalization` | 26 | **89.4** | 87.1 / 100.0 | 84.9 | +4.5 |
| `agreement_quantifiers` | 26 | 85.6 | 83.3 / 96.2 | **90.6** | -5.0 |
| `light_verb_collocations` | 8 | **83.3** | 88.9 / 66.7 | 50.0 | +33.3 |
| `articles_determiners` | 26 | **81.3** | 83.3 / 74.1 | 77.8 | +3.5 |
| `word_order_adverbs` | 18 | **80.8** | 80.0 / 84.2 | 77.7 | +3.1 |
| `tech_domain_calques` | 6 | **71.4** | 71.4 / 71.4 | 48.4 | +23.0 |
| `prepositional_verbs_gerunds` | 4 | **100.0** | 100.0 / 100.0 | 75.0 | +25.0 |
| `gerund_vs_infinitive` | 2 | **100.0** | 100.0 / 100.0 | 100.0 | 0.0 |
| `tense_duration_present_perfect` | 1 | **100.0** | 100.0 / 100.0 | 100.0 | 0.0 |
| `register_email_slack` | 3 | 66.7 | 80.0 / 40.0 | **80.0** | -13.3 |
| `false_friends_people_places` | 12 | **62.5** | 80.0 / 33.3 | 41.7 | +20.8 |
| `pragmatics_chat_directness` | 13 | 60.3 | 63.6 / 50.0 | **64.3** | -4.0 |
| `tense_stative_age` | 5 | 45.5 | 50.0 / 33.3 | **57.7** | -12.2 |
| `deadline_time_calques` | 2 | 0.0 | 100.0 / 0.0 | **100.0** | -100.0 |
| `false_friends_verbs` | 3 | 0.0 | 100.0 / 0.0 | **100.0** | -100.0 |

---

## 4. GGUF Export & Parity Verification (`marinarosa/pasqualina-1`)

Exported via `llama.cpp` (`convert_hf_to_gguf.py` + `llama-quantize`) and verified on Battery 35 with `examples/p1_guards.py` (`repeat_penalty=1.0`, `temperature=0.0`, 2-core Colab CPU):

| Quant | Size (MB) | Battery 35 Exact | Keep Probes | FP16 Parity | CPU P50 (2-core) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `f16` | 2,166.54 | 25/35 (ref) | 7/7 | 35/35 | — | Reference weights |
| `q8_0` | 1,153.52 | 23/35 | 6/7 | 32/35 (91.4%) | 1,308.9 ms | 1 mid-sentence `actually` flip (`b35_28`) |
| **`q4_k_m`** | **688.06** | **24/35** | **7/7** | **33/35 (94.3%)** | **970.4 ms** | **Recommended; 2 conservative no-op diffs only** |
