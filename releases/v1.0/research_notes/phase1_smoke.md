# Phase 1 smoke — MiniCPM5-1B-Base on L4 (2026-12-24)

colab run --gpu L4 scripts/smoke_test_minicpm.py --check_vllm
- transformers 5.24.1 / torch 2.14.1+cu130; model_type llama, LlamaForCausalLM, params 1,080,632,832 (1.08B).
- tokens bos <s>=0, eos </s>=1, pad set to bos(0) since pad==eos in config; config eos_token_id [1, 130073] used as stop list in generate.
- EDIT_CHAT_TEMPLATE renders: "<s>system: ...\nuser: <sent>\n" (Base ships no chat template; we own the format).
- right-pad forward loss 6.02279 finite; left-pad 6.68067 finite; logits finite both. PASS.
- HF generate greedy 96 tok: base model is chatty - emits "assistant:" role label and continues user turns. Expected for Base pre-SFT.
  -> inference wrapper must strip a leading role label; fine-tune completion_only_loss on y_chosen directly (no assistant label in prompt).
- vLLM NOT preinstalled on Colab VM (ModuleNotFoundError) -> pip install vllm==0.35.0 inside run scripts (matches pasqualina eval stack) before --check_vllm / latency steps.
- CPU smoke also passed both paddings earlier (loss 6.04/6.71).
Next: Phase 0b permissive corpus prep; Phase 2 pilot SFT.
