#!/usr/bin/env python3
"""Pasqualina Vale BR ruleset (203-file style, user-owned) as detector+fixer.
Rule table: /tmp/vale_all_rules.json generated from ~/Projects/pasqualina/styles/BR.
detect(text)->[(category, span, matched_token_index)]
fix(text)->text with rule replacements applied per detected span (non-overlapping, first rule wins per span).
"""
import json, re

try:
    import pathlib as _pl
    _RULESP=str(_pl.Path(__file__).parent / "vale_rules.json")
except Exception:
    _RULESP="/tmp/vale_rules.json"
RULES = json.load(open(_RULESP))

def _compile(r):
    toks=[]
    for t in r["tokens"]:
        try: toks.append(re.compile(t, re.I if r.get("ignorecase") else 0))
        except Exception: pass
    reps=[]
    for rp in r.get("repls", []):
        try: reps.append((re.compile(rp["pat"], re.I if r.get("ignorecase") else 0), rp["rep"]))
        except Exception: pass
    return toks, reps

COMPILED=[(_compile(r), r) for r in RULES]

def detect(text):
    hits=[]
    for (toks,reps), r in COMPILED:
        for ti,t in enumerate(toks):
            for m in t.finditer(text):
                hits.append({"cat":r["file"],"ti":ti,"start":m.start(),"end":m.end(),"reps":reps})
    return hits

def fix(text):
    hits=detect(text)
    hits.sort(key=lambda h:h["start"])
    out=[]; pos=0; used=set()
    for h in hits:
        if h["start"]<pos: continue
        span=text[h["start"]:h["end"]]
        fixed=span
        for pat,rep in h["reps"]:
            new,n=pat.subn(rep, span, count=1)
            if n>0 and new!=span:
                fixed=new; break
        out.append(text[pos:h["start"]]); out.append(fixed); pos=h["end"]
        used.add(h["cat"])
    out.append(text[pos:])
    return "".join(out), sorted(used)
