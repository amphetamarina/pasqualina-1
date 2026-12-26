#!/usr/bin/env python3
"""Pasqualina-1 on-policy mining (EPO-style): beam-10 samples from Track A, negative =
argmax edit-distance to gold among samples; clean-FP negatives on clean pool."""
import argparse, json, pathlib, random, time, unicodedata, subprocess, sys
for mod in ["vllm","errant"]:
    try: __import__(mod)
    except Exception: subprocess.run([sys.executable,"-m","pip","install","-q","vllm==0.35.0"],check=False) if mod=="vllm" else subprocess.run([sys.executable,"-m","pip","install","-q",mod],check=False)
from rapidfuzz.distance import Levenshtein
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer as _AT
import urllib.request, os

SYSTEM_PROMPT = "Edit the text for natural American English grammar and idiom using the fewest possible changes. If no changes are needed, output the text verbatim."
DATA_REPO = "marinarosa/p1-data-public"

def norm(s): return unicodedata.normalize("NFC", s).strip()
def load(p):
    return [json.loads(l) for l in open(p).read().splitlines() if l.strip()]
def fetch(name):
    dst="/tmp/"+name
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{DATA_REPO}/resolve/main/{name}", dst)
    return dst
def tok_lev(a,b): return Levenshtein.distance(a.split(), b.split())

def word_edit_mask(rej: str, cho: str):
    """word-level difflib opcodes between rejected and chosen; mask on CHOSEN tokens:
    1=pivot first token of each edit run, 2=inner edit tokens, 0=other."""
    import difflib
    rw = rej.split(); cw = cho.split()
    sm = difflib.SequenceMatcher(None, rw, cw, autojunk=False)
    mask = [0]*len(cw)
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag in ("replace","insert"):
            for k in range(j1,j2):
                mask[k] = 2
            if j1 < len(cw): mask[j1] = 1
        elif tag == "delete":
            pass
    return mask

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track_a_merged", default="/tmp/p1_merged_v3c")
    ap.add_argument("--clean_pool", default="mine_clean.jsonl")
    ap.add_argument("--dirty_pool", default="mine_dirty.jsonl")
    ap.add_argument("--out_pairs", default="/tmp/mine_pairs.jsonl")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max_rows", type=int, default=3000)
    args, _ = ap.parse_known_args()
    t0=time.perf_counter()
    clean_rows = load(fetch(args.clean_pool))[:1000]
    dirty_rows = load(fetch(args.dirty_pool))[:3000]
    print(f"[Mine] clean={len(clean_rows)} dirty={len(dirty_rows)}", flush=True)
    tok = _AT.from_pretrained(args.track_a_merged, trust_remote_code=True)
    llm = AutoModelForCausalLM.from_pretrained(args.track_a_merged, trust_remote_code=True, dtype=torch.float16).eval().cuda()
    tok.chat_template = "{{ bos_token }}{%- for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{%- endfor %}"
    def fmt(texts):
        return [tok.apply_chat_template([{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":x}], tokenize=False, add_generation_prompt=True) for x in texts]

    def gen_samples(t_, k):
        p_=fmt([t_])[0]
        enc=tok(p_, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            o=llm.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=k, max_new_tokens=128, eos_token_id=llm.config.eos_token_id)
        return [tok.decode(o[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for j in range(o.shape[0])]
    pairs=[]; stats={"clean_fp":0,"dirty_neg":0,"verbatim_ok":0}
    rng = random.Random(7)
    # clean pool: chosen=verbatim x; rejected=model's beam sample that differs (unwanted edit)
    batch=256
    for i in range(0, len(clean_rows), batch):
        chunk=clean_rows[i:i+batch]
        texts=[r["x"] for r in chunk]
        outs=[type("R",(),{"outputs":[type("S",(),{"text":x})() for x in gen_samples(t_, args.k)]})() for t_ in texts]
        for r_, o in zip(chunk, outs):
            x=norm(r_["x"])
            samples=[norm(s.text) for s in o.outputs]
            bad=[s for s in samples if s and s != x]
            if bad:
                neg=max(bad, key=lambda s: tok_lev(s, x))
                pairs.append({"x":x,"y_chosen":x,"y_rejected":neg,"kind":"clean_fp",
                             "edit_mask":word_edit_mask(neg,x),"edit_mask_rej":word_edit_mask(x,neg)})
                stats["clean_fp"]+=1
    # dirty pool: chosen gold; negative argmax edit-distance to gold among k samples
    dirty=dirty_rows[:args.max_rows]
    for i in range(0, len(dirty), batch):
        chunk=dirty[i:i+batch]
        texts=[r["x"] for r in chunk]
        outs=[type("R",(),{"outputs":[type("S",(),{"text":x})() for x in gen_samples(t_, args.k)]})() for t_ in texts]
        for r_, o in zip(chunk, outs):
            x=norm(r_["x"]); y=norm(r_["y_chosen"])
            samples=[norm(s.text) for s in o.outputs]
            cand=[s for s in samples if s and s != y and s != x]
            if cand:
                neg=max(cand, key=lambda s: tok_lev(s, y))
                pairs.append({"x":x,"y_chosen":y,"y_rejected":neg,"kind":"dirty_neg",
                             "edit_mask":word_edit_mask(neg,y),"edit_mask_rej":word_edit_mask(y,neg)})
                stats["dirty_neg"]+=1
            else:
                stats["verbatim_ok"]+=1
    random.shuffle(pairs)
    pathlib.Path(args.out_pairs).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_pairs,"w") as f:
        for p in pairs: f.write(json.dumps(p, ensure_ascii=False)+"\n")
    print("[Mine] pairs", len(pairs), stats, "elapsed", round(time.perf_counter()-t0), "s", flush=True)
if __name__=="__main__":
    main()
