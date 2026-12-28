# Phase 3 v3c milestone + EPO v3/v4 (2026-12-25)
ROOT CAUSE of all weak evals: p1_sft load_best_model_at_end=True saved early underfit checkpoint; final model was never evaluated.
Fixed load_best=False; v3c final (1ep LoRA, PT templates 498 + rules 3021 + teacher 65 + curated 785) needle moved:
make a question->ask ✓, combine a time->set up ✓, with doubt->have a question ✓, server fell->went down ✓,
sentence-initial Actually->Currently ✓, parents->relatives ✓, deploy inflation gone ✓, all-caps preserved ✓.
Remaining FPs: mid-sentence correct actually->currently, in the area->field (pasqualina failure #1/2 legacy).
EPO v3 from v3c (1523 pairs transformers mining k3): photofinish focused on ✓, deploy kept ✓, make question ✓,
but actually FP remains -> added 11 legitimate-use hard negatives (actually mid-sentence, in the area) to pairs,
EPO v4 rerun in flight.
