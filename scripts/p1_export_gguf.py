#!/usr/bin/env python3
"""Phase 5 GGUF export (F16, Q8_0, Q4_K_M) + Battery35 parity verification for marinarosa/pasqualina-1."""
import json
import os
import pathlib
import subprocess
import sys
import time
import unicodedata

from huggingface_hub import snapshot_download

sys.path.insert(0, "/content")
try:
    import p1_guards as GUARDS
except Exception:
    GUARDS = None

MODEL_ID = "marinarosa/pasqualina-1"
HF_DIR = "/tmp/p1_hf"
GGUF_DIR = pathlib.Path("/tmp/p1_gguf")
GGUF_DIR.mkdir(parents=True, exist_ok=True)
LLAMA_DIR = pathlib.Path("/tmp/llama.cpp")

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    t0 = time.perf_counter()
    print(f"[GGUF] Downloading {MODEL_ID} -> {HF_DIR}", flush=True)
    snapshot_download(repo_id=MODEL_ID, local_dir=HF_DIR)

    # Ensure gguf python package + llama.cpp
    sh([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"])
    if not LLAMA_DIR.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_DIR)])

    # Build llama-quantize (CPU only, fast ~45s)
    build_dir = LLAMA_DIR / "build"
    qbin = build_dir / "bin" / "llama-quantize"
    if not qbin.exists():
        sh(["cmake", "-B", str(build_dir), "-S", str(LLAMA_DIR), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF"])
        sh(["cmake", "--build", str(build_dir), "--target", "llama-quantize", "-j", str(os.cpu_count() or 4)])

    f16_path = GGUF_DIR / "pasqualina-1-f16.gguf"
    q8_path = GGUF_DIR / "pasqualina-1-q8_0.gguf"
    q4_path = GGUF_DIR / "pasqualina-1-q4_k_m.gguf"

    sh([sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"), HF_DIR, "--outfile", str(f16_path), "--outtype", "f16"])
    sh([str(qbin), str(f16_path), str(q8_path), "Q8_0"])
    sh([str(qbin), str(f16_path), str(q4_path), "Q4_K_M"])

    sizes = {
        "f16_mb": round(f16_path.stat().st_size / 1e6, 2),
        "q8_0_mb": round(q8_path.stat().st_size / 1e6, 2),
        "q4_k_m_mb": round(q4_path.stat().st_size / 1e6, 2),
    }
    print("[GGUF] Exported sizes (MB):", sizes, flush=True)

    # Install llama-cpp-python CPU wheel for fast parity verification
    sh([
        sys.executable, "-m", "pip", "install", "-q",
        "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cpu",
        "llama-cpp-python>=0.3.38",
    ])
    from llama_cpp import Llama

    b35 = [json.loads(l) for l in open("/content/p1_eval/battery35_eval.jsonl", encoding="utf-8") if l.strip()]
    fp16_ref = {}
    if os.path.exists("/tmp/p1_phase5_eval.json"):
        ev = json.load(open("/tmp/p1_phase5_eval.json", encoding="utf-8"))
        for r in ev["models"]["pasqualina-1"]["battery35"]["rows"]:
            fp16_ref[r["id"]] = r["out"]

    verify = {"model_id": MODEL_ID, "sizes_mb": sizes, "quants": {}}
    for qname, qpath in [("q8_0", q8_path), ("q4_k_m", q4_path)]:
        llm = Llama(model_path=str(qpath), n_ctx=512, n_threads=os.cpu_count() or 4, n_gpu_layers=0, verbose=False)

        def edit_one(text: str) -> str:
            prompt = f"system: {SYSTEM_PROMPT}\nuser: {text}\n"
            out = llm(prompt, max_tokens=128, temperature=0.0, repeat_penalty=1.0, stop=["</s>", "<|im_end|>", "\nuser:", "\nsystem:"])
            return norm(out["choices"][0]["text"])

        exact_gold = 0
        parity_fp16 = 0
        keep_ok = 0
        keep_tot = 0
        lats = []
        diffs = []
        for r in b35:
            ts = time.perf_counter()
            if GUARDS is not None:
                pred = GUARDS.guard_edit(edit_one, r["x"])
            else:
                pred = edit_one(r["x"])
            lats.append((time.perf_counter() - ts) * 1000.0)
            if norm(pred) == norm(r["y_gold"]):
                exact_gold += 1
            if r["expect_keep"]:
                keep_tot += 1
                if norm(pred) == norm(r["x"]):
                    keep_ok += 1
            ref = fp16_ref.get(r["id"])
            if ref is not None:
                if norm(pred) == norm(ref):
                    parity_fp16 += 1
                else:
                    diffs.append({"id": r["id"], "x": r["x"], "fp16": ref, qname: pred})
        lats.sort()
        verify["quants"][qname] = {
            "size_mb": sizes[f"{qname}_mb"],
            "battery35_exact_gold": f"{exact_gold}/{len(b35)}",
            "battery35_keep": f"{keep_ok}/{keep_tot}",
            "fp16_parity": f"{parity_fp16}/{len(b35)}" if fp16_ref else "n/a",
            "cpu_p50_ms": round(lats[len(lats) // 2], 1),
            "cpu_p95_ms": round(lats[int(0.95 * len(lats))], 1),
            "fp16_diffs": diffs[:10],
        }
        print(f"[GGUF] {qname}: exact={exact_gold}/35 keep={keep_ok}/{keep_tot} fp16_parity={parity_fp16}/35 cpu_p50={verify['quants'][qname]['cpu_p50_ms']}ms", flush=True)
        del llm

    verify["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = pathlib.Path("/tmp/p1_export_verification.json")
    out_p.write_text(json.dumps(verify, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GGUF] Wrote {out_p} in {verify['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
