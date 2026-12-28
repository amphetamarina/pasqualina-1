#!/usr/bin/env python3
"""Pasqualina-1 teacher synthesis: MiniCPM5-15B-A2.5B-SFT (GPTQ) generates PT-L1 calque examples
for target categories missed by rules. Output pairs jsonl {x,y_chosen,category}."""
import json, subprocess, sys, os, urllib.request, random
for mod in ["vllm"]:
    try: __import__(mod)
    except Exception: subprocess.run([sys.executable,"-m","pip","install","-q",mod],check=False)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CATS = {
 "light_verb_collocations": "light-verb calque e.g. 'make a question' instead of 'ask a question', 'give a look' instead of 'take a look', 'take a decision' instead of 'make a decision'",
 "false_friends_people_places": "false friend e.g. 'parents' meaning relatives, 'library' meaning bookstore, 'college' meaning high school",
 "false_friends_adjectives": "false friend adjective e.g. 'actually' for 'currently', 'sensible' for 'sensitive', 'particular' for 'private'",
 "pragmatics_chat_directness": "chat calque e.g. 'I'm with doubt' instead of 'I have a question', 'combine a time' instead of 'set up a time', 'pass you the link' instead of 'send you the link'",
 "tech_domain_calques": "tech calque e.g. 'the server fell' instead of 'went down', 'subir' style 'upload' misuse, 'suportar' style 'support' for 'tolerate'",
 "articles_determiners": "missing/wrong article e.g. 'It is computer architecture' instead of 'a computer architecture'",
 "register_email_slack": "stiff translated email opening e.g. 'I'm writing to inform that' instead of 'Quick update'",
 "prepositional_verbs_gerunds": "preposition calque e.g. 'focused in a point' instead of 'focused on a point'",
}
TOPICS = ["a software deploy","a pull request review","a team meeting","an API outage","a code refactor","a hiring process","a data migration","a design critique","a customer demo","a security patch"]
PROMPT = """You are simulating a Brazilian Portuguese native speaker writing English. Produce ONE realistic non-native English sentence containing exactly the error category described, on the given topic, together with the minimal natural American English fix.

Error category: {cat}
Topic: {topic}

Return ONLY valid JSON: {{"x": "<non-native sentence with the error>", "y": "<minimal idiomatic fix keeping every other word identical>"}}"""

def main():
    tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-2B-SFT", trust_remote_code=True)
    llm = AutoModelForCausalLM.from_pretrained("openbmb/MiniCPM5-2B-SFT", trust_remote_code=True, dtype=torch.float16).eval().cuda()
    rows=[]
    tasks=[]
    random.seed(3)
    for cat,desc in CATS.items():
        for t in TOPICS:
            for rep in range(4):
                tasks.append((cat,desc,t))
    prompts=[PROMPT.format(cat=CATS[c]+" ("+c+")", topic=t) for c,d,t in tasks]
    outs=[]
    B=2
    for i in range(0, len(prompts), B):
        chunk=prompts[i:i+B]
        enc=tok(chunk, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            out=llm.generate(**enc, max_new_tokens=160, do_sample=True, temperature=0.9, top_p=0.95, eos_token_id=llm.config.eos_token_id)
        for j in range(len(chunk)):
            txt=tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            outs.append(type("O",(),{"outputs":[type("S",(),{"text":txt})()]})())
    ok=0
    import re as _re
    for (c,d,t), o in zip(tasks, outs):
        txt=o.outputs[0].text.strip()
        m=_re.search(r'\{.*\}', txt, _re.S)
        if not m: continue
        try: j=json.loads(m.group(0))
        except Exception: continue
        x=str(j.get("x") or "").strip(); y=str(j.get("y") or "").strip()
        if not x or not y or x==y: continue
        rows.append({"x":x,"y_chosen":y,"category":c,"topic":t})
        ok+=1
        if ok%50==0: print("[Synth] progress", ok, flush=True)
    random.shuffle(rows)
    with open("/tmp/teacher_calques.jsonl","w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False)+"\n")
    print("[Synth] generated", len(rows), "of", len(tasks), flush=True)
if __name__=="__main__":
    main()
