# Phase 3 EPO pilot notes (2026-12-24)

Mining (p1_mine on Track A LoRA merged, beam-10 temp .8, negative argmax tok-lev to gold, x!=neg):
3090 pairs = 516 clean_fp + 2574 dirty_neg; verbatim_ok 1426 skipped. Pairs on HF p1-data-public mine_pairs.jsonl.
Caveat: clean pool (multilingual-gec en sentence) contains some ungrammatical sentences (e.g. "hasn't ... drank")
-> some clean_fp negatives punish genuine fixes; flagged, filtered none yet.

EPO pilot1 bug: started from raw base (policy+ref) -> collapse (empty/role-echo/copy-all). Fixed policy_merged=Track A.
EPO pilot2 (alpha4 gamma2 lam0.5 beta.5 lr5e-7 1ep LoRA r32a64 from Track A): loss ~0.88-0.99, weak effect;
behavior identical to Track A baseline on probes: all-caps FORTY-FIVE preserved, actually-FP fixed? baseline also preserved,
make-a-question missed both, deploy->deployment inflation persists, photofinish no-edit both.
Track A baseline itself under-corrects make-a-question on MiniCPM (pasqualina-230m fixed it) -> data/recipe gap.
EPO pilot3 running: paper hyperparams alpha10 gamma5 lam1.5 beta.5 3ep from Track A.
