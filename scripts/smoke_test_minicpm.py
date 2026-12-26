#!/usr/bin/env python3
"""Colab pre-flight smoke test for openbmb/MiniCPM5-1B-Base (Pasqualina-1B student base).

Verifies before spending training compute:
  1. transformers version and model_type / architecture / parameter count (~1B)
  2. Tokenizer bos/eos/pad IDs and multi-eos stop ids [1, 130073]; pad==eos handled
  3. Our EDIT_CHAT_TEMPLATE renders (Base ships no chat template - we own the format)
  4. Finite forward pass under BOTH right-padding (SFT) and left-padding (DPO)
  5. Deterministic greedy generation on 2 Pasqualina test sentences, stops on any eos
  6. Optional vLLM load + generation check (--check_vllm)
"""

import argparse
import inspect
import json
import pathlib
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)

EDIT_CHAT_TEMPLATE = (
    "{{ bos_token }}{%- for m in messages %}{{ m['role'] + ': ' + m['content'] + '\n' }}{%- endfor %}"
)

TEST_SENTENCES = [
    "Can you make a question about the deploy?",
    "The deployment completed successfully.",
]


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def test_padded_forward(model, tokenizer, padding_side: str) -> dict:
    old_side = tokenizer.padding_side
    tokenizer.padding_side = padding_side
    try:
        batch_texts = [
            "Short sentence.",
            "This is a significantly longer sentence meant to trigger padding mask propagation through attention blocks.",
        ]
        enc = tokenizer(batch_texts, padding=True, return_tensors="pt").to(model.device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        with torch.inference_mode():
            out = model(**enc, labels=labels)
        return {
            "padding_side": padding_side,
            "seq_len": int(enc["input_ids"].shape[1]),
            "loss": round(float(out.loss.detach().float().item()), 5),
            "loss_finite": bool(torch.isfinite(out.loss).item()),
            "logits_finite": bool(torch.isfinite(out.logits).all().item()),
        }
    finally:
        tokenizer.padding_side = old_side


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openbmb/MiniCPM5-1B-Base")
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--check_vllm", action="store_true", default=False)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.float16 if args.fp16 else torch.bfloat16) if device == "cuda" else torch.float32

    print(f"[SmokeTest] transformers={transformers.__version__} torch={torch.__version__} device={device} dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        # pad==eos is legal but DPO left-padding wants a distinct pad; use bos as pad here
        tok.pad_token = tok.bos_token
    tok.chat_template = EDIT_CHAT_TEMPLATE

    eos_ids = getattr(tok, "eos_token_ids", None) or [tok.eos_token_id]
    sample_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TEST_SENTENCES[0]},
    ]
    rendered = tok.apply_chat_template(sample_msgs, tokenize=False, add_generation_prompt=True)

    print(f"[SmokeTest] bos={tok.bos_token!r}({tok.bos_token_id}) eos={tok.eos_token!r}({tok.eos_token_id}) pad={tok.pad_token!r}({tok.pad_token_id}) eos_ids={eos_ids}", flush=True)
    print(f"[SmokeTest] rendered chat prompt:\n{rendered!r}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto" if device == "cuda" else "cpu",
        trust_remote_code=True,
        **_dtype_kwarg(dtype),
    ).eval()

    n_params = sum(p.numel() for p in model.parameters())
    leaf_linear_names = sorted(
        {name.split(".")[-1] for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    )
    eos_stop = model.config.eos_token_id
    if not isinstance(eos_stop, list):
        eos_stop = [eos_stop]
    print(f"[SmokeTest] model_type={model.config.model_type} arch={model.config.architectures} params={n_params:,}", flush=True)
    print(f"[SmokeTest] linear leaf modules: {leaf_linear_names}", flush=True)
    print(f"[SmokeTest] eos_stop_ids={eos_stop}", flush=True)

    fwd_right = test_padded_forward(model, tok, "right")
    fwd_left = test_padded_forward(model, tok, "left")
    print(f"[SmokeTest] right-pad forward: {fwd_right}", flush=True)
    print(f"[SmokeTest] left-pad forward:  {fwd_left}", flush=True)

    hf_gens = []
    for sent in TEST_SENTENCES:
        p = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sent}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = tok(p, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inp, max_new_tokens=96, do_sample=False,
                eos_token_id=eos_stop,
            )
        gen = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        hf_gens.append({"input": sent, "output": gen})
        print(f"[SmokeTest][HF] {sent!r} -> {gen!r}", flush=True)

    report = {
        "model": args.model,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "model_type": model.config.model_type,
        "architectures": model.config.architectures,
        "params": n_params,
        "linear_leaf_modules": leaf_linear_names,
        "tokens": {"bos": [tok.bos_token, tok.bos_token_id], "eos": [tok.eos_token, tok.eos_token_id], "pad": [tok.pad_token, tok.pad_token_id], "eos_ids": eos_ids},
        "rendered_prompt": rendered,
        "forward_right_pad": fwd_right,
        "forward_left_pad": fwd_left,
        "hf_generations": hf_gens,
    }
    if args.check_vllm:
        try:
            from vllm import LLM, SamplingParams
            llm = LLM(model=args.model, trust_remote_code=True, gpu_memory_utilization=0.85)
            sp = SamplingParams(temperature=0.0, max_tokens=96, skip_special_tokens=True)
            outs = llm.chat([sample_msgs], sp)
            report["vllm_generation"] = outs[0].outputs[0].text.strip() if outs and outs[0].outputs else None
            print(f"[SmokeTest][vLLM] {report['vllm_generation']!r}", flush=True)
        except Exception as exc:  # pragma: no cover
            report["vllm_error"] = repr(exc)
            print(f"[SmokeTest][vLLM] FAILED {exc!r}", flush=True)
    print(json.dumps(report, indent=1, default=str), flush=True)
    if args.out_json:
        pathlib.Path(args.out_json).write_text(json.dumps(report, indent=1, default=str))
    print("[SmokeTest] DONE", flush=True)


if __name__ == "__main__":
    main()
