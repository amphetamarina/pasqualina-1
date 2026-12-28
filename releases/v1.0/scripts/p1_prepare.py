#!/usr/bin/env python3
'''Phase 0b: assemble permissive Pasqualina-1 SFT pool (commercial-safe sources only).
Licenses in ATTRIBUTIONS.md. Output data/p1/ (gitignored).'''
import json, pathlib, re, unicodedata, collections, random
import pandas as pd

OUT = pathlib.Path('data/p1'); OUT.mkdir(parents=True, exist_ok=True)
BRE = re.compile(r"\b(colour\w*|favour\w*|behaviour\w*|honour\w*|labour\w*|neighbour\w*|centre\w*|theatre\w*|analyse\w*|realise\w*|organise\w*|recognise\w*|apologise\w*|programme\w*|travell(?:ed|ing|er|ers)|whilst|catalogue\w*|defence|licence)\b", re.I)

def lev(a,b):
    if a==b: return 0
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1):
            cur.append(min(prev[j]+1,cur[j-1]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]
def cnl(a,b):
    sa=unicodedata.normalize("NFC",a); sb=unicodedata.normalize("NFC",b)
    return lev(sa,sb)/max(len(sa),len(sb),1)

rows=[]; stats=collections.Counter(); seen=set()
def add(x,y,source,task):
    x=unicodedata.normalize("NFC",x).strip(); y=unicodedata.normalize("NFC",y).strip()
    if not x or not y: stats['empty']+=1; return
    w=len(x.split())
    if w<4 or w>70: stats['len']+=1; return
    if BRE.search(x) or BRE.search(y): stats['bre']+=1; return
    d=cnl(x,y)
    lim = 0.50 if w<10 else 0.35
    if d>lim: stats['lev']+=1; return
    key=(x.lower(),y.lower())
    if key in seen: stats['dup']+=1; return
    seen.add(key)
    rows.append({"x":x,"y_chosen":y,"source":source,"task":task})
    stats['kept']+=1

# 1 CoEdit gec train
prefixes = ["Remove all grammatical errors from this text: ","Improve the grammaticality of this sentence: ","Improve the grammaticality: "]
n=0
for line in open('/tmp/coedit_train.jsonl'):
    r=json.loads(line)
    if r['task']!='gec': continue
    src=r['src']; tgt=r['tgt']
    for p in prefixes:
        if src.startswith(p): src=src[len(p):]; break
    add(src,tgt,'coedit','gec'); n+=1
print('coedit gec processed',n,'cumulative kept',stats['kept'], flush=True)

# 2 multilingual-gec en destroyer pairs: modified(corrupted, strip 'fix grammar: ') -> sentence(clean)
df=pd.read_parquet('/tmp/mg.parquet')
en=df[df.lang=='en']
m=0
for _,r_ in en.iterrows():
    mod=str(r_['modified']); sent=str(r_['sentence'])
    if mod.startswith('fix grammar: '): mod=mod[len('fix grammar: '):]
    add(mod,sent,'multilingual-gec','gec_synth'); m+=1
print('mg en processed',m,'cumulative kept',stats['kept'], flush=True)

# 3 ESL targeted corrections
df2=pd.read_parquet('/tmp/esl.parquet')
e=0
for _,r_ in df2.iterrows():
    add(str(r_['src']),str(r_['tgt']),'gec-targeted-esl',str(r_['category'])[:40]); e+=1
print('esl processed',e,'cumulative kept',stats['kept'], flush=True)

# 4 identity clean pool from mg en clean sentences
random.seed(42)
cleans=[str(s) for s in en.sentence.dropna().unique()]
random.shuffle(cleans)
ident=0
for s in cleans:
    if stats['kept'] and ident >= 9000: break
    s2=unicodedata.normalize("NFC",s).strip()
    w=len(s2.split())
    if w<4 or w>70 or BRE.search(s2): continue
    if (s2.lower(),s2.lower()) in seen: continue
    seen.add((s2.lower(),s2.lower()))
    rows.append({"x":s2,"y_chosen":s2,"source":"multilingual-gec-clean","task":"identity"})
    ident+=1
print('identity added',ident, flush=True)

random.shuffle(rows)
with open(OUT/'sft_pairs.jsonl','w') as f:
    for r_ in rows: f.write(json.dumps(r_)+"\n")
print('TOTAL',len(rows), dict(stats))
