#!/usr/bin/env python3
"""Phase 5 Quantitative Evaluation Suite on leak-free permissive slices.

Evaluates one or more models (e.g. pasqualina-1, pasqualina-1.1, pasqualina-b2-230m)
on:
  1. coedit_val_clean.jsonl  (485 rows) -> ERRANT P / R / F0.5, exact match, edit rate
  2. pt_calque_eval.jsonl    (218 rows) -> ERRANT P / R / F0.5 overall + per-category
  3. clean_ame_eval.jsonl    (500 rows) -> Clean FPR (raw & guarded), preservation %
  4. hard_neg_clean.jsonl    (35 rows)  -> Hard-negative FPR (raw & guarded) by category
  5. battery35_eval.jsonl    (35 rows)  -> Exact / acceptable probe pass table
"""
import argparse
import collections
import json
import os
import pathlib
import subprocess
import sys
import time
import unicodedata

for mod in ["errant", "spacy"]:
    try:
        __import__(mod)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", mod], check=False)

try:
    import spacy
    spacy.load("en_core_web_sm")
except Exception:
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"], check=False)

import errant
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
if "__file__" in globals():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "examples"))
try:
    import p1_guards as GUARDS
except Exception:
    GUARDS = None

SYSTEM_PROMPT = (
    "Edit the text for natural American English grammar and idiom using the fewest "
    "possible changes. If no changes are needed, output the text verbatim."
)
MINICPM_TPL = "{{ bos_token }}{%- for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{%- endfor %}"


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def score_errant(annotator, srcs: list[str], golds: list[str], hyps: list[str]) -> dict:
    tp = fp = fn = 0
    exact = 0
    edited = 0
    for s, g, h in zip(srcs, golds, hyps):
        s, g, h = norm(s), norm(g), norm(h)
        if h == g:
            exact += 1
        if h != s:
            edited += 1
        os_ = annotator.parse(s)
        og_ = annotator.parse(g)
        oh_ = annotator.parse(h)
        g_edits = {(e.o_start, e.o_end, e.c_str) for e in annotator.annotate(os_, og_) if e.type != "noop"}
        h_edits = {(e.o_start, e.o_end, e.c_str) for e in annotator.annotate(os_, oh_) if e.type != "noop"}
        tp += len(g_edits & h_edits)
        fp += len(h_edits - g_edits)
        fn += len(g_edits - h_edits)
    p = tp / (tp + fp) if (tp + fp) else 1.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f05 = (1.25 * p * r) / (0.25 * p + r) if (p + r) else 0.0
    n = max(len(srcs), 1)
    return {
        "n": len(srcs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "P": round(100.0 * p, 2),
        "R": round(100.0 * r, 2),
        "F0.5": round(100.0 * f05, 2),
        "exact_pct": round(100.0 * exact / n, 2),
        "edit_rate_pct": round(100.0 * edited / n, 2),
    }


def make_generator(model_id: str, batch_size: int = 16):
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    is_minicpm = "pasqualina-1" in model_id or "p1_" in model_id or "MiniCPM" in model_id
    if is_minicpm or not getattr(tok, "chat_template", None):
        tok.chat_template = MINICPM_TPL
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        tok.pad_token = tok.bos_token if tok.bos_token else tok.eos_token
    tok.padding_side = "left"

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, dtype=dtype, device_map="auto"
    ).eval()
    eos_ids = model.config.eos_token_id
    print(f"[Eval] Loaded {model_id} in {time.perf_counter()-t0:.1f}s | dtype={dtype} | eos={eos_ids}", flush=True)

    def run_batch(texts: list[str]) -> tuple[list[str], float]:
        prompts = []
        for x in texts:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": x}]
            try:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(p)
        outs = []
        ts = time.perf_counter()
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=320).to(model.device)
            plen = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=128,
                    repetition_penalty=1.0,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
            for j in range(gen.shape[0]):
                txt = tok.decode(gen[j, plen:], skip_special_tokens=True)
                outs.append(norm(txt))
        elapsed = time.perf_counter() - ts
        return outs, elapsed

    def cleanup():
        nonlocal model
        model.to("cpu")
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    return run_batch, cleanup


def apply_guards_batch(run_batch, texts: list[str]) -> list[str]:
    if GUARDS is None:
        outs, _ = run_batch(texts)
        return outs
    prepped = []
    meta = []
    for t in texts:
        src = norm(t)
        low, was_caps = GUARDS.normalize_case(src)
        masked, ms = GUARDS.mask(low)
        prepped.append(masked)
        meta.append((src, was_caps, ms))
    raw_outs, _ = run_batch(prepped)
    final = []
    for out, (src, was_caps, ms) in zip(raw_outs, meta):
        out = GUARDS.unmask(out, ms)
        out = GUARDS.strip_role(out)
        if was_caps:
            out = out.upper()
        a = GUARDS.DIGIT_RE.findall(src)
        b = GUARDS.DIGIT_RE.findall(out)
        if sorted(a) != sorted(b):
            out = src
        final.append(norm(out))
    return final


def eval_model(name: str, model_id: str, eval_dir: pathlib.Path, annotator, batch_size: int) -> dict:
    run_batch, cleanup = make_generator(model_id, batch_size=batch_size)
    res = {"name": name, "model_id": model_id}

    # 1. CoEdit GEC val (cleaned)
    coedit = load_jsonl(eval_dir / "coedit_val_clean.jsonl")
    xs = [r["x"] for r in coedit]
    gs = [r["y_gold"] for r in coedit]
    hyps, dt = run_batch(xs)
    res["coedit_val_raw"] = score_errant(annotator, xs, gs, hyps)
    res["coedit_val_raw"]["ms_per_sent"] = round(1000.0 * dt / len(xs), 1)
    print(f"  [{name}] CoEdit val (485): F0.5={res['coedit_val_raw']['F0.5']} P={res['coedit_val_raw']['P']} R={res['coedit_val_raw']['R']} ({res['coedit_val_raw']['ms_per_sent']} ms/sent)", flush=True)

    # 2. PT-EN Calques held-out (218)
    calq = load_jsonl(eval_dir / "pt_calque_eval.jsonl")
    cxs = [r["x"] for r in calq]
    cgs = [r["y_gold"] for r in calq]
    chyps, _ = run_batch(cxs)
    res["pt_calque_raw"] = score_errant(annotator, cxs, cgs, chyps)
    by_cat = collections.defaultdict(lambda: ([], [], []))
    for r, h in zip(calq, chyps):
        by_cat[r["category"]][0].append(r["x"])
        by_cat[r["category"]][1].append(r["y_gold"])
        by_cat[r["category"]][2].append(h)
    res["pt_calque_by_cat"] = {
        cat: score_errant(annotator, s, g, h) for cat, (s, g, h) in sorted(by_cat.items())
    }
    print(f"  [{name}] PT Calques (218): F0.5={res['pt_calque_raw']['F0.5']} P={res['pt_calque_raw']['P']} R={res['pt_calque_raw']['R']} exact={res['pt_calque_raw']['exact_pct']}%", flush=True)

    # 3. Clean AmE FPR (500) — raw & guarded
    clean = load_jsonl(eval_dir / "clean_ame_eval.jsonl")
    cl_xs = [r["x"] for r in clean]
    cl_raw, _ = run_batch(cl_xs)
    cl_grd = apply_guards_batch(run_batch, cl_xs)
    fp_raw = sum(1 for x, h in zip(cl_xs, cl_raw) if norm(h) != norm(x))
    fp_grd = sum(1 for x, h in zip(cl_xs, cl_grd) if norm(h) != norm(x))
    res["clean_ame"] = {
        "n": len(cl_xs),
        "fp_raw": fp_raw,
        "fpr_raw_pct": round(100.0 * fp_raw / len(cl_xs), 2),
        "fp_guarded": fp_grd,
        "fpr_guarded_pct": round(100.0 * fp_grd / len(cl_xs), 2),
        "sample_fps": [{"x": x, "out": h} for x, h in zip(cl_xs, cl_grd) if norm(h) != norm(x)][:15],
    }
    print(f"  [{name}] Clean AmE (500): FPR raw={res['clean_ame']['fpr_raw_pct']}% | guarded={res['clean_ame']['fpr_guarded_pct']}%", flush=True)

    # 4. Hard-negative clean (35) — raw & guarded
    hn = load_jsonl(eval_dir / "hard_neg_clean.jsonl")
    hn_xs = [r["x"] for r in hn]
    hn_raw, _ = run_batch(hn_xs)
    hn_grd = apply_guards_batch(run_batch, hn_xs)
    hn_fp_raw = sum(1 for x, h in zip(hn_xs, hn_raw) if norm(h) != norm(x))
    hn_fp_grd = sum(1 for x, h in zip(hn_xs, hn_grd) if norm(h) != norm(x))
    hn_by_cat = collections.defaultdict(lambda: {"n": 0, "fp_raw": 0, "fp_grd": 0})
    hn_details = []
    for r, hr, hg in zip(hn, hn_raw, hn_grd):
        c = r["category"]
        hn_by_cat[c]["n"] += 1
        if norm(hr) != norm(r["x"]):
            hn_by_cat[c]["fp_raw"] += 1
        if norm(hg) != norm(r["x"]):
            hn_by_cat[c]["fp_grd"] += 1
            hn_details.append({"cat": c, "x": r["x"], "out_raw": hr, "out_grd": hg})
    res["hard_neg_clean"] = {
        "n": len(hn),
        "fp_raw": hn_fp_raw,
        "fpr_raw_pct": round(100.0 * hn_fp_raw / len(hn), 2),
        "fp_guarded": hn_fp_grd,
        "fpr_guarded_pct": round(100.0 * hn_fp_grd / len(hn), 2),
        "by_cat": dict(hn_by_cat),
        "failures": hn_details,
    }
    print(f"  [{name}] Hard-Neg Clean (35): FP raw={hn_fp_raw}/35 ({res['hard_neg_clean']['fpr_raw_pct']}%) | guarded={hn_fp_grd}/35 ({res['hard_neg_clean']['fpr_guarded_pct']}%)", flush=True)

    # 5. Battery 35 — guarded
    b35 = load_jsonl(eval_dir / "battery35_eval.jsonl")
    b35_xs = [r["x"] for r in b35]
    b35_grd = apply_guards_batch(run_batch, b35_xs)
    b35_rows = []
    exact_ok = 0
    keep_ok = 0
    keep_tot = 0
    edit_ok = 0
    edit_tot = 0
    for r, hg in zip(b35, b35_grd):
        is_exact = norm(hg) == norm(r["y_gold"])
        if is_exact:
            exact_ok += 1
        if r["expect_keep"]:
            keep_tot += 1
            if norm(hg) == norm(r["x"]):
                keep_ok += 1
        else:
            edit_tot += 1
            if norm(hg) != norm(r["x"]):
                edit_ok += 1
        b35_rows.append({
            "id": r["id"],
            "cat": r["category"],
            "x": r["x"],
            "gold": r["y_gold"],
            "out": hg,
            "exact": is_exact,
        })
    res["battery35"] = {
        "n": len(b35),
        "exact_match": exact_ok,
        "keep_ok": f"{keep_ok}/{keep_tot}",
        "edit_triggered": f"{edit_ok}/{edit_tot}",
        "rows": b35_rows,
    }
    print(f"  [{name}] Battery35: exact={exact_ok}/35 | keep={keep_ok}/{keep_tot} | edit_triggered={edit_ok}/{edit_tot}", flush=True)

    cleanup()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="/content/p1_eval")
    ap.add_argument("--out_json", default="/tmp/p1_phase5_eval.json")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument(
        "--models",
        default="pasqualina-1=marinarosa/pasqualina-1,pasqualina-1.1=/tmp/p1_v11_merged,pasqualina-b2-230m=marinarosa/pasqualina-b2-230m",
    )
    args, _ = ap.parse_known_args()

    annotator = errant.load("en")
    eval_dir = pathlib.Path(args.eval_dir)

    # Also compute do-nothing baseline on CoEdit val & PT calques
    coedit = load_jsonl(eval_dir / "coedit_val_clean.jsonl")
    calq = load_jsonl(eval_dir / "pt_calque_eval.jsonl")
    report = {
        "baselines": {
            "coedit_val_noop": score_errant(annotator, [r["x"] for r in coedit], [r["y_gold"] for r in coedit], [r["x"] for r in coedit]),
            "pt_calque_noop": score_errant(annotator, [r["x"] for r in calq], [r["y_gold"] for r in calq], [r["x"] for r in calq]),
        },
        "models": {},
    }

    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.models.split(","):
        if "=" not in spec:
            continue
        name, mid = spec.split("=", 1)
        name, mid = name.strip(), mid.strip()
        if mid.startswith("/") and not os.path.exists(mid):
            print(f"[Eval] Skipping {name} ({mid} not found)", flush=True)
            continue
        report["models"][name] = eval_model(name, mid, eval_dir, annotator, args.batch_size)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Eval] Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
