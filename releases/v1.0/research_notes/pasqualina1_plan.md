# Pasqualina-1B plan — commercially viable MiniCPM5-1B-Base editor

Goal: commercial minimal-edit American-English editor, Apache-2.0 base, permissive data only.
Environment: Colab CLI (2,948 compute units balance) for L4 GPU steps; `uvx hf` for HF hub;
atomic commits + research notes per phase. NOT pushed until release decision.

## Phase 0 — License audit + permissive corpus rebuild (commit 0.1)
Verified permissive (from research_notes/digest_*.md): Grammarly CoEdit GEC subset Apache-2.0;
C4_200M synthetic GEC CC-BY-4.0 (Stahlberg & Kumar BEA-2021); juancavallotti/multilingual-gec
Apache-2.0; martinsr/gec-targeted-corrections-esl MIT; Tatoeba CC-BY-2.0FR/CC0; ERRANT MIT;
own 432-row anonymized stream (own copyright, placeholders only).
TODO verify before use: BrACE / LACE / CoPEP / EN_PT-EN licenses; Dolly-15k commercial terms;
FineWeb-Edu ODC-By attribution; WikiText CC-BY-SA attribution (compatible w/ attribution file).
EXCLUDE entirely (train AND eval citations): FCE, W&I+LOCNESS, CoNLL-2014/NUCLE, CoNLL-2013,
BEA-2019, Lang-8, JFLEG, EFCAMDAT, mEdIT. FCE clause 4 blocks derived info in sold products.
Rebuild eval slices permissively: CoEdit split (verify license covers eval), Tatoeba EN,
own PT-EN calque test (project-owned), clean AmE from attribution-compatible sources.
Deliverable: ATTRIBUTIONS.md (per-dataset license + clause + attribution), permissive corpus
manifest; commit.

## Phase 1 — Base swap engineering (commit 1.1)
- Download openbmb/MiniCPM5-1B-Base via `uvx hf download` (Apache-2.0, LlamaForCausalLM,
  24L/1536h GQA-2KV, 131k ctx, vocab 130,560, BF16, transformers 5.6.2).
- Rewrite scripts/smoke_test_lfm25.py -> scripts/smoke_test_minicpm.py: special tokens
  bos=0, eos=[1,130073] MULTI-eos (stop on any), pad=1; right/left padding finite-loss checks;
  vLLM LlamaForCausalLM swap; simple SYSTEM_PROMPT chat contract (no tool template).
- Stack: torch cu130, transformers>=5.6, trl, peft, vllm matching MiniCPM5 support.
- Smoke on Colab L4 (`colab run scripts/smoke_test_minicpm.py`), commit.

## Phase 2 — Pilot A/B (commit 2.1) before full pipeline
SFT MiniCPM5-1B-Base on permissive SFT slice (8k pairs, 1 epoch, LR sweep 2e-5/5e-5/1e-4)
vs pasqualina-b2-230m outputs on the permissive eval slices (internal comparison only).
Gate decision: 1B vs 2B (MiniCPM5-2B Apache-2.0) vs 15B-A2.5B MoE if quality-first.
Evidence to date: Qwen2.5-1.5B ~53-54 BEA-dev vs Gemma-2-9B 77.41 w/ error-rate schedule
(Staruch BEA25 Table 3) -> family+recipe dominate; do NOT assume 1B wins by size alone.
Commit pilot results note.

## Phase 3 — Full recipe (Colab, L4, atomic commits per track)
Track A SFT (32k permissive pairs, 25% identity, 2 ep, full-FT if VRAM allows else LoRA r16)
-> on-policy mining (scripts/06b pattern, leak-free vs permissive eval)
-> Track B2 DPO+SFT **replaced by EPO edit-token-weighted preference optimization**
  (COLING 2025 2025.coling-main.229: best single LLM CoNLL-14 70.26; weight edit tokens not
  sentences) + SFT anchor w=[1.0,0.5] lr~2e-6 lesson from 230M ablation; beta 0.2.
- Error-rate adaptation schedule (Staruch BEA25): progressively raise unedited-pair share
  (ONLY-ERRONEOUS P60.74 -> UNCHANGED P68.99 -> AUGMENTED P71.42; dial mix, recall falls).
- Synthetic errors tagged + category-distribution matched to permissive dev per category
  (SYNTGEN arXiv 2105.13318 untagged R4.0 vs tagged R20.2; TCM 2021.bea-1.4).
- L1 adaptation core: 432-row anonymized stream + PT-EN backward rules on permissive seeds
  (Nadejde & Tetreault: +15.9 F0.5 PT-L1 w/ few thousand sentences).
- Optional rule-reward RL pass (arXiv 2508.18780 rewards clean-preserved=6 wrong=-0.1 missed=-0.05).
Commit per track with train_summary.json pattern + research note.

## Phase 4 — Inference guards (no-retrain levers, commit 4.1)
- repetition penalty r tuned on permissive dev: F0.5 optimum ~0.97 class; recall start r 1.01-1.05
  (arXiv 2610.41698); NEVER inherit 1.05 blindly (README warning).
- batching B=15 sentences/context (131k ctx allows it) -> untouched 43.8%->80.7% class gains
  (arXiv 2609.10810); F0.5-optimum shallow B.
- all-caps normalize pre / restore post (probe-verified); number/date/time mask+verify;
  proper-noun/compound lock (photofinish class); post-edit grammar safety net.
- optional PoCO two-pass server-side (trigger overcorrection -> small post-corrector).
Commit guard code in examples/ + note.

## Phase 5 — Exports + verification (commit 5.1)
GGUF via llama.cpp (Llama arch native; repeat_penalty=1.0 default in runner), ONNX genai,
regression suite built from permissive sources only (no FCE/CoNLL/BEA slices in commercial
artifacts), T4/L4 latency + cost table per README pattern but commercial-priced.
Commit export_verification.json + note.

## Phase 6 — Release checklist (commit 6.1)
ATTRIBUTIONS.md final; model card Apache-2.0 weights + attribution; HF publish via `uvx hf`
(upload, create repo marinarosa/pasqualina-1 family); name pasqualina-1 (or -1B).
License summary table in README replacing research-only warning; commercial eval slices only.

## Budget estimate (Colab units)
Smoke+pilot ~3-5; SFT ~8-12; mining ~4-6; DPO/EPO ~6-10; evals+NLI ~6-8; exports verify ~3.
Total ~30-45 units of 2,948 balance. L4 24GB: 1B full-FT peak VRAM estimate ~14-20GB OK;
if OOM -> LoRA r16 alpha32 (4B study pattern).


## Phase 2b — Teacher model (your suggestion, accepted)
Teacher for on-policy distillation / synthetic data / eval-judge: **openbmb/MiniCPM5-15B-A2.5B-SFT**
(2026-12-14, Apache-2.0 verified; MoE 15B total / **2.5B active**, 28L hidden 2048 GQA-2KV,
**524k context**, vocab 130,560, eos [1,130073]; MiniCPM5MoEForCausalLM, transformers 5.6.2).
- Active 2.5B = fast teacher; 15B total BF16 ~30GB > L4 24GB -> run **GPTQ 4-bit**
  (openbmb/MiniCPM5-15B-A2.5B-GPTQ exists, Apache-2.0 verified) via vLLM on L4, or GGUF CPU fallback.
- Reuse scripts/02_teacher_pilot.py pattern: zero-shot minimal-edit prompt pilot vs old teacher
  (RedHatAI Qwen3-30B-A3B w4a16) before committing; keep teacher outputs license-clean
  (Apache-2.0 model outputs are yours to use commercially).
- Roles: (1) on-policy mistake mining teacher alternative / distillation source (teacher-cleaned
  data lifts small students +14.5 class evidence, Rothe); (2) synthetic error generation
  (LLM fine-tuned-error-generator class, generators as small as 1.2-1.3B nearly match Llama-7B);
  (3) eval judge for FP_oc/FP_noc reclassification (JELV arXiv 2511.21700 pattern, LLM-judge 90%
  agreement class) and SEEDA-style meta-eval.
- Optional second judge: openbmb/MiniCPM-o-4_5 (Apache-2.0, reasoning-class, Nov 2026) for
  contradiction/human-preference judging; verify GEC-usefulness in pilot.
- Flags: MoE arch support in vLLM/transformers 5.6.2 (MiniCPM5MoEForCausalLM) - smoke first;
  teacher GEC zero-shot quality unmeasured - pilot decides; 15B-A2.5B-Base/SFT/Midtrain variants
  all Apache-2.0 (Midtrain Dec 14 intermediate checkpoint not needed).
