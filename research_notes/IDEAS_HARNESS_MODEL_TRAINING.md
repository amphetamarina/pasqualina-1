# IDEAS_HARNESS_MODEL_TRAINING — GPU-ops discipline for model training at scale

Goal: make GPU juggling, session expiries, and firefighting unable to distract the agent or lose work.
Applies whenever we train "a LOT of models". Checklist items are scripted where marked.

## Before any run (preflight)
1. **Source-histogram diff** (scripted: scripts/p1_preflight.py) — read the training jsonl, print source/task
   counts, FAIL if a plan-required stream (e.g. learner_curated PT-L1 core) is missing or under-weighted.
   The v2 miss (personal corpus left out of Pasqualina-1 pool) would have been caught in 5 seconds.
2. **One-session discipline** — stop the previous session before requesting the next; "too many active
   sessions" precondition ate retries. Queue runs serially; never launch while firefighting another failure.
3. **Mount Drive BEFORE launch** and verify the exact paths the run will read/write (exec a 5-line
   existence check). Mounts on expired sessions silently do nothing.

## During runs (failures must not lose work)
4. **Auto-backup hooks in every training script** — after save_pretrained/merge, copy adapter+merged to
   Drive AND upload small artifacts (jsonls, logs, summaries) to the HF dataset inside the script itself.
   No human-in-the-loop copy step to forget.
5. **--keep always**; download small files immediately while session lives; big files ride Drive, never the
   tunnel (tunnel read-timeouts >~100 MB). colab download single files only for <100 MB.
6. Print step losses to stdout every N steps (exec timeout kills silent kernels; 30s default).

## Ops layer
7. **Session-ops checklist** (research_notes/ops_checklist.md, committed with each run note): mount Drive ->
   verify paths -> preflight -> launch -> backup -> release. Checked off each run.
8. **Dedicated ops subagent per long training run** — watches log, pages on crash/OOM/kernel-restart,
   triggers retry-with-fix while the orchestrator stays on decisions.

## Known traps (from Pasqualina-1 Phase 3, 2026-12-24)
- kept sessions expire unpredictably -> copy merged to Drive immediately (adapter survived; merged folder vanished)
- L4/A100/H100 503 capacity; T4 fp32 LoRA works 8 GB peak but slow; fp16 scaler/sparse-grad bugs;
  vLLM float32 unsupported on Turing -> fp16 conversion before vLLM mining
- colab exec cannot pass script args -> bake defaults + parse_known_args (done for p1_* scripts)
- EPO must init policy+ref from the fine-tuned Track A checkpoint, not raw base
- clean pools contain ungrammatical rows -> audit clean-FP negatives before trusting restraint training
