#!/usr/bin/env python3
"""Pasqualina RL verifier v2 full: Vale+taxonomy+Harper with correct dirty/clean classification."""
import json, os, re, subprocess, sys, urllib.request
sys.path.insert(0, "/content")
import p1_valerules as VR
try:
    from pasqualina.calque_taxonomy import BACKWARD_RULES, EXTENDED_BACKWARD_RULES as _EBR
    _TAX = BACKWARD_RULES + _EBR
except Exception:
    _TAX = []
HARPER_URL="https://github.com/Automattic/harper/releases/download/v3.4.0/harper-cli-x86_64-unknown-linux-gnu.tar.gz"
HARPER="/tmp/harper-cli"
def ensure_harper():
    if os.path.exists(HARPER): return
    tgz="/tmp/harper.tar.gz"
    urllib.request.urlretrieve(HARPER_URL, tgz)
    import tarfile
    with tarfile.open(tgz) as t: t.extractall("/tmp")
    os.chmod(HARPER, 0o755)
ensure_harper()
DIGIT=re.compile(r"\d+(?:[.,]\d+)*")
def norm(s): return __import__("unicodedata").normalize("NFC", s).strip()
import pathlib as _pl
try:
    _CR=json.load(open(str(_pl.Path(__file__).parent / "corpus_rules.json")))
except Exception:
    _CR=json.load(open("/tmp/corpus_rules.json")) if __import__("os").path.exists("/tmp/corpus_rules.json") else []
def vale_cats(text):
    hits=VR.detect(text); cats={h["cat"] for h in hits}
    import re as _re2
    for r_ in _CR:
        try:
            if _re2.search(r_["pat"], text, _re2.I): cats.add(r_["cat"])
        except Exception: pass
    for cat,pat,rep in _TAX:
        try:
            if pat.search(text): cats.add("taxnat:"+cat)
        except Exception: pass
        if isinstance(rep,str) and "\\" not in rep and len(rep.split())>=2 and rep.strip():
            if rep.lower() in text.lower(): cats.add("taxerr:"+cat)
    return {c for c in cats if not c.startswith("taxnat")}
OFF_RULES=["MissingIndefiniteArticle"]
def harper_lints(text):
    p="/tmp/_hv2.txt"
    open(p,"w").write(text+"\n")
    try:
        out=subprocess.run([HARPER,"lint","--format","json",p],capture_output=True,text=True,timeout=60)
        d=json.loads(out.stdout or "[]")
        lints=[]
        for f in d: lints.extend(f.get("lints",[]))
        for rule in OFF_RULES:
            try:
                out2=subprocess.run([HARPER,"lint","--only",rule,"--format","json",p],capture_output=True,text=True,timeout=60)
                d2=json.loads(out2.stdout or "[]")
                for f in d2:
                    for l in f.get("lints",[]):
                        if l.get("rule")==rule: lints.append(l)
            except Exception: pass
        return lints
    except Exception: return []
def reward_v2(x,out):
    x=norm(x); out=norm(out); r=0.0; info={}
    ci=vale_cats(x); co=vale_cats(out)
    li=harper_lints(x); lo=harper_lints(out)
    dirty = bool(ci) or bool(li)
    if not dirty:
        if out==x: r+=6.0; info["clean_preserved"]=True
        else:
            r-=0.1; info["wrong_edit_on_clean"]=True
            if co: r-=0.05*len(co)
    else:
        still=ci & co
        fixed=ci - co
        if fixed: r+=1.0+0.1*len(fixed); info["fixed"]=sorted(fixed)[:5]
        if still: r-=0.05*len(still); info["missed"]=sorted(still)[:5]
        newc={c for c in (co-ci) if not c.startswith("taxnat")}
        if newc: r-=0.1*len(newc); info["collateral"]=sorted(newc)[:5]
        if out==x: r-=0.5; info["noop_on_dirty"]=True
        # harper grammar
        rules_in={l.get("rule") for l in li}
        rules_out={l.get("rule") for l in lo}
        stillg=rules_in & rules_out
        if stillg: r-=0.05*len(stillg); info["harper_missed"]=sorted(stillg)[:5]
        fixedg=rules_in - rules_out
        if fixedg: r+=0.1*len(fixedg); info["harper_fixed"]=sorted(fixedg)[:5]
        newg=rules_out - rules_in
        if newg: r-=0.05*len(newg); info["harper_new"]=sorted(newg)[:5]
    a=DIGIT.findall(x); b=DIGIT.findall(out)
    if sorted(a)!=sorted(b): r-=0.5; info["digit_changed"]=True
    return r, info
