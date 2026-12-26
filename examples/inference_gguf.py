#!/usr/bin/env python3
"""Run Pasqualina-1 locally via GGUF (Q4_K_M 688 MB default) with p1_guards.

Install:
    pip install llama-cpp-python huggingface_hub

Usage:
    python examples/inference_gguf.py "I need to make a question about the deploy."
    python examples/inference_gguf.py --quant q8_0 "The server fell yesterday."
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import unicodedata

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from p1_guards import guard_edit

REPO_ID = "marinarosa/pasqualina-1-GGUF"
QUANT_FILES = {
    "q4_k_m": "pasqualina-1-q4_k_m.gguf",
    "q8_0": "pasqualina-1-q8_0.gguf",
    "f16": "pasqualina-1-f16.gguf",
}
SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="Sentence(s) to edit")
    ap.add_argument("--quant", choices=list(QUANT_FILES), default="q4_k_m")
    ap.add_argument("--model_path", default=None, help="Optional local GGUF path")
    ap.add_argument("--n_gpu_layers", type=int, default=-1)
    ap.add_argument("--no_guards", action="store_true", help="Disable p1_guards wrapper")
    args = ap.parse_args()

    path = args.model_path or hf_hub_download(repo_id=REPO_ID, filename=QUANT_FILES[args.quant])
    llm = Llama(
        model_path=path,
        n_ctx=512,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )

    def raw_edit(text: str) -> str:
        prompt = f"system: {SYSTEM_PROMPT}\nuser: {text}\n"
        out = llm(
            prompt,
            max_tokens=128,
            temperature=0.0,
            repeat_penalty=1.0,
            stop=["</s>", "<|im_end|>", "\nuser:", "\nsystem:"],
        )
        return unicodedata.normalize("NFC", out["choices"][0]["text"]).strip()

    inputs = [" ".join(args.text)] if args.text else [
        "I need to make a question about the deploy.",
        "The server fell yesterday during the deploy.",
        "The results actually point to a much simpler explanation.",
    ]

    for s in inputs:
        t0 = time.perf_counter()
        out = raw_edit(s) if args.no_guards else guard_edit(raw_edit, s)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"IN : {s}")
        print(f"OUT: {out}  ({ms:.0f} ms)\n")


if __name__ == "__main__":
    main()
