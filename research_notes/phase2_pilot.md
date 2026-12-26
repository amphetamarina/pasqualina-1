# Phase 2 pilot — MiniCPM5-1B-Base LoRA SFT on permissive 8k (T4, 2026-12-24)

colab run --gpu T4 scripts/p1_sft.py ... --lora (r16 alpha32) --lr 1e-4 epochs 1 batch4 accum8 fp32
- train_loss 0.19684 | eval_loss 0.66933 (CoEdit val gec 485) | peak VRAM 7.75 GB | 1291.7 s.
- Stack validated end-to-end: EDIT_CHAT_TEMPLATE prompt/completion format, HF data auto-fetch from marinarosa/p1-data-public, TRL SFTTrainer on Llama arch.
- T4 fp16 scaler sparse-grad error; fp32 full-FT OOM 16GB -> LoRA fp32 fits (7.75GB). L4 full-FT bf16 is the target path when capacity frees (503s intermittent); grad_ckpt+fp16 combos failed on scaler.
- eval_loss 0.67 high: 1 epoch LoRA only; full pipeline (32k, 2 ep, full-FT bf16 L4) expected lower. LR sweep next on L4.
