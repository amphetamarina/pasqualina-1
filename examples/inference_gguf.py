#!/usr/bin/env python3
"""Run Pasqualina 1.1 locally via GGUF (Q5_K_M 787 MB compact default, Q8_0 1.15 GB lossless) with paragraph-aware guards.

Install:
    pip install llama-cpp-python huggingface_hub

Usage:
    python examples/inference_gguf.py "I intend to deliver the report until Friday. The team already reviewed the staging build."
    python examples/inference_gguf.py --quant q8_0 "The server fell yesterday."
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import unicodedata
from pathlib import Path

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if REPO_SRC.exists() and str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

try:
    from pasqualina.guards import guard_edit_v2 as guard_edit
except ImportError:
    from p1_guards import guard_edit  # type: ignore[no-redef]

REPO_ID = "marinarosa/pasqualina-1.1-GGUF"
QUANT_FILES = {
    "q8_0": "pasqualina-1.1-q8_0.gguf",
    "q5_k_m": "pasqualina-1.1-q5_k_m.gguf",
    "q4_k_m": "pasqualina-1.1-q4_k_m.gguf",
    "f16": "pasqualina-1.1-f16.gguf",
}
SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="Sentence or short paragraph (2-5 sentences) to edit")
    ap.add_argument("--quant", choices=list(QUANT_FILES), default="q5_k_m")
    ap.add_argument("--model_path", default=None, help="Optional local GGUF path")
    ap.add_argument("--n_gpu_layers", type=int, default=-1)
    ap.add_argument("--no_guards", action="store_true", help="Disable guard_edit_v2 wrapper")
    args = ap.parse_args()

    path = args.model_path or hf_hub_download(repo_id=REPO_ID, filename=QUANT_FILES[args.quant])
    llm = Llama(
        model_path=path,
        n_ctx=1024,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )

    def raw_edit(text: str) -> str:
        prompt = f"system: {SYSTEM_PROMPT}\nuser: {text}\n"
        out = llm(
            prompt,
            max_tokens=384,
            temperature=0.0,
            repeat_penalty=1.0,
            stop=["</s>", "<|im_end|>", "\nuser:", "\nsystem:"],
        )
        return unicodedata.normalize("NFC", out["choices"][0]["text"]).strip()

    inputs = [" ".join(args.text)] if args.text else [
        "I need to make a question about the deploy.",
        "I intend to deliver the report until Friday. The team already reviewed the staging build.",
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
