#!/usr/bin/env python3
"""Pasqualina-1 EPO DPO (own implementation of COLING 2025 main.229 Eq.3-5).
Weighted logprobs over completion tokens: pivot(1)=ALPHA, edit-inner(2)=GAMMA, other=1.
loss = -logsigmoid(BETA*((pw_c - pw_r) - (rw_c - rw_r)) - LAMBDA), pw = weighted policy logps.
Rows jsonl: {x,y_chosen,y_rejected,edit_mask(completion tokens of chosen),edit_mask_rej(...rejected)}
"""
import argparse, json, math, random, subprocess, sys, time
for mod in ["torch","peft","transformers"]:
    try: __import__(mod)
    except Exception: subprocess.run([sys.executable,"-m","pip","install","-q",mod],check=False)
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

SYSTEM_PROMPT = "Edit the text for natural American English grammar and idiom using the fewest possible changes. If no changes are needed, output the text verbatim."
TPL = "{{ bos_token }}{%- for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{%- endfor %}}"

def build(tok, x, y):
    msgs=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":x}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids_p = tok(p, add_special_tokens=False)["input_ids"]
    ids_y = tok(y, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return ids_p, ids_y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="/content/drive/MyDrive/pasqualina1/mine_pairs.jsonl")
    ap.add_argument("--base_model", default="openbmb/MiniCPM5-1B-Base")
    ap.add_argument("--policy_merged", default="/tmp/p1_merged_v3c")
    ap.add_argument("--out_dir", default="/tmp/p1_epo_v5_adapter")
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--lam", type=float, default=1.5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--maxlen", type=int, default=320)
    ap.add_argument("--fp32", action="store_true", default=False)
    args, _ = ap.parse_known_args()
    torch.manual_seed(42); random.seed(42)
    device="cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if args.fp32 else torch.float16
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tok.chat_template = TPL
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        tok.pad_token = tok.bos_token
    import os as _os, urllib.request as _ur
    _p=args.pairs
    if not _os.path.exists(_p):
        _name=_os.path.basename(_p)
        _dst="/tmp/"+_name
        if not _os.path.exists(_dst):
            _ur.urlretrieve("https://huggingface.co/datasets/marinarosa/p1-data-public/resolve/main/"+_name, _dst)
        _p=_dst
    rows=[json.loads(l) for l in open(_p).read().splitlines() if l.strip()]
    data=[]
    for r in rows:
        ipc, iyc = build(tok, r["x"], r["y_chosen"])
        ipr, iyr = build(tok, r["x"], r["y_rejected"])
        import difflib as _dl
        def tok_mask(a, b):
            sm=_dl.SequenceMatcher(None, a, b, autojunk=False)
            mk=[0]*len(b)
            for tag,i1,i2,j1,j2 in sm.get_opcodes():
                if tag in ("replace","insert"):
                    for k in range(j1,j2): mk[k]=2
                    if j1<len(mk): mk[j1]=1
            return mk
        mc = tok_mask(iyr, iyc)
        mr = tok_mask(iyc, iyr)
        data.append((ipc,iyc,mc,ipr,iyr,mr))
    ref = AutoModelForCausalLM.from_pretrained(args.policy_merged or args.base_model, trust_remote_code=True, dtype=dtype).eval().to(device)
    for p in ref.parameters(): p.requires_grad_(False)
    pol_path = args.policy_merged or args.base_model
    pol = AutoModelForCausalLM.from_pretrained(pol_path, trust_remote_code=True, dtype=dtype)
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    pol = get_peft_model(pol, lora).to(device)
    opt = torch.optim.AdamW(pol.parameters(), lr=args.lr, weight_decay=0.0)
    steps_per = math.ceil(len(data)/args.batch)*args.epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.1*steps_per), num_training_steps=steps_per)
    pol.train()
    t0=time.perf_counter(); gstep=0
    for ep in range(int(args.epochs)):
        random.shuffle(data)
        for i in range(0, len(data), args.batch):
            chunk=data[i:i+args.batch]
            tot=None
            for ipc,iyc,mc,ipr,iyr,mr in chunk:
                pass
            # forward chosen & rejected concatenated per item, accumulate mean loss
            losses=[]
            for ipc,iyc,mc,ipr,iyr,mr in chunk:
                L=max(len(ipc)+len(iyc), len(ipr)+len(iyr))+1
                L=min(L, args.maxlen)
                def run(ids_p, ids_y, mask):
                    ids=ids_p+ids_y
                    ids=ids[:args.maxlen]
                    x=torch.tensor([ids], device=device)
                    with torch.no_grad():
                        rl=ref(x).logits[0]
                    pl=pol(x).logits[0]
                    def wlogps(logits):
                        lp=F.log_softmax(logits[:-1].float(), dim=-1)
                        tgt=torch.tensor(ids[1:], device=device)
                        sel=lp[torch.arange(len(tgt),device=device), tgt]
                        mfull=[0]*len(ids_p)+list(mask)
                        mseg=mfull[1:len(ids)]
                        mseg=mseg+[0]*(len(sel)-len(mseg))
                        wm=torch.tensor([1.0 if v==0 else (args.alpha if v==1 else args.gamma) for v in mseg[:len(sel)]], device=device)
                        return (sel*wm).sum()
                    pc=wlogps(pl); rc=wlogps(rl)
                    return pc, rc
                pc_c, rc_c = run(ipc,iyc,mc)
                pc_r, rc_r = run(ipr,iyr,mr)
                logits=(pc_c-pc_r)-(rc_c-rc_r)
                loss=-F.logsigmoid(args.beta*logits-args.lam)
                loss.backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            gstep+=1
            if gstep%20==0:
                print(f"[EPO] step {gstep} loss {loss.item():.4f} elapsed {time.perf_counter()-t0:.0f}s", flush=True)
    pol.save_pretrained(args.out_dir)
    print("[EPO] saved", args.out_dir, flush=True)
    import shutil as _sh, os as _o
    try:
        if _o.path.exists("/content/drive/MyDrive"):
            _sh.copytree(args.out_dir, "/content/drive/MyDrive/pasqualina1/p1_epo_v5_adapter", dirs_exist_ok=True)
            print("[Backup] adapter to Drive", flush=True)
    except Exception as _e:
        print("[Backup] adapter skip", _e, flush=True)
if __name__=="__main__":
    main()
