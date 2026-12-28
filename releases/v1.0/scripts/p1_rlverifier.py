#!/usr/bin/env python3
"""Pasqualina-1 RL-v5 verified reward verifier (deterministic, no LLM judge).
Rewards per rollout (paper-shaped, arXiv 2508.18780 differentiated):
 clean_preserved +6 (input rule-clean and output verbatim NFC)
 wrong_edit_on_clean -0.1 (rule-clean input but output changed, or rule flags output edit as unnecessary)
 missed_error -0.05 (rule error pattern still present in output)
 correct_fix +1 base (rule hit on input gone in output, no collateral rule hits)
 digits/URLs masked-check: digit multiset changed -> -0.5 fallback
"""
import re, unicodedata, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import p1_valerules as VR
try:
    from pasqualina.calque_taxonomy import BACKWARD_RULES, EXTENDED_BACKWARD_RULES as _EBR
    _TAX = BACKWARD_RULES + _EBR
except Exception:
    _TAX = []

DIGIT=re.compile(r"\d+(?:[.,]\d+)*")

def norm(s): return unicodedata.normalize("NFC", s).strip()

def detect_all(text):
    hits=VR.detect(text)
    cats={h["cat"] for h in hits}
    for cat,pat,rep in _TAX:
        try:
            if pat.search(text): cats.add("taxnat:"+cat)
        except Exception: pass
        if isinstance(rep,str) and "\\" not in rep and len(rep.split())>=2 and rep.strip():
            low=text.lower()
            if rep.lower() in low: cats.add("taxerr:"+cat)
    return hits, cats

def reward(x, out):
    x=norm(x); out=norm(out)
    r=0.0; info={}
    cats_in={c for c in detect_all(x)[1] if not c.startswith("taxnat")}
    cats_out={c for c in detect_all(out)[1] if not c.startswith("taxnat")}
    if not cats_in:
        if out==x:
            r+=6.0; info["clean_preserved"]=True
        else:
            r-=0.1; info["wrong_edit_on_clean"]=True
            if cats_out: r-=0.05*len(cats_out)
    else:
        still={c for c in (cats_in & cats_out) if not c.startswith("taxnat")}
        fixed=cats_in - cats_out
        if fixed:
            r+=1.0+0.1*len(fixed); info["fixed"]=sorted(fixed)[:5]
        if still:
            r-=0.05*len(still); info["missed"]=sorted(still)[:5]
        newc={c for c in (cats_out - cats_in) if not c.startswith("taxnat")}
        if newc:
            r-=0.1*len(newc); info["collateral"]=sorted(newc)[:5]
        if out==x:
            r-=0.5; info["noop_on_dirty"]=True
    a=DIGIT.findall(x); b=DIGIT.findall(out)
    if sorted(a)!=sorted(b):
        r-=0.5; info["digit_changed"]=True
    if re.search(r"https?://|@\w+|[\w.+-]+@[\w-]+\.[\w.]+", x):
        for tok in re.findall(r"https?://\S+|@\w+|[\w.+-]+@[\w-]+\.[\w.]+", x):
            if tok not in out:
                r-=0.5; info["mask_lost"]=True
    return r, info
