#!/usr/bin/env python3
"""Targeted PT-calque templates: sentences built around trigger phrases, corrupted by taxonomy rules."""
import json, random, re, unicodedata
from pasqualina.calque_taxonomy import BACKWARD_RULES, EXTENDED_BACKWARD_RULES

TOPICS = ["the deploy","the pull request","the API outage","the code refactor","the team meeting","the data migration","the customer demo","the security patch","the onboarding doc","the release notes","the invoice","the training session","the interview loop","the design review","the incident report"]
random.seed(17)
rules = BACKWARD_RULES + EXTENDED_BACKWARD_RULES
bycat={}
for cat,pat,rep in rules: bycat.setdefault(cat,[]).append((pat,rep))

TEMPLATES = {
 "light_verb_collocations": ["Please ask a question about {t}.","Could you take a look at {t}?","We need to make a decision about {t}.","They throw a party for {t}.","I take a course on {t}.","She takes an exam on {t}.","Please do me a favor with {t}.","The kids do homework about {t}.","Let's take a photo of {t}.","We take a trip to {t}.","He takes a step toward {t}.","The server throws an error on {t}.","Let's go for a walk around {t}."],
 "false_friends_people_places": ["All my relatives came to the party about {t}.","The bookstore near {t} closed.","I bought this at the bookstore for {t}.","The college offers a course on {t}.","The faculty discussed {t}."],
 "pragmatics_chat_directness": ["I have a question about {t}.","Do you have any questions about {t}?","Please tell me about {t}.","I think so about {t}."],
 "tech_domain_calques": ["The server went down during {t}.","The service will go down for {t}.","I work in this field for {t}.","I work in the field of {t}.","Pass me the USB stick for {t}.","I am working from home on {t}."],
 "register_email_slack": ["Please give me some feedback on {t}.","The hiring process for {t} starts Monday.","At first I liked {t}."],
 "articles_determiners": ["We need some information about {t}.","I have feedback about {t}.","The team bought equipment for {t}.","Please share advice on {t}.","The vendor released software for {t}.","It is a simple fix for {t}.","This is a bug in {t}."],
 "prepositional_verbs_gerunds": ["I am focused on {t}.","The report is based on {t}.","I am interested in {t}.","We are responsible for {t}.","I am thinking of building {t}.","I am thinking about shipping {t}."],
}
rows=[]
seen=set()
for cat, tmpls in TEMPLATES.items():
    items=bycat.get(cat,[])
    for tmpl in tmpls:
        for t in TOPICS:
            base=tmpl.format(t=t)
            if len(base.split())<4: continue
            corrupted=base
            cats=[]
            r2=random.Random(hash((cat,tmpl,t))%1000)
            for pat,rep in items:
                new,n=pat.subn(rep,corrupted,count=1)
                if n>0 and new!=corrupted:
                    corrupted=new; cats.append(cat); break
            if corrupted==base: continue
            if (corrupted.lower(),base.lower()) in seen: continue
            seen.add((corrupted.lower(),base.lower()))
            rows.append({"x":corrupted,"y_chosen":base,"category":cat,"source":"pt_template"})
# custom phrases not in rules
EXTRA=[(r"\bset up a time\b","combine a time","pragmatics_chat_directness"),
(r"\bsend you the link\b","pass you the link","pragmatics_chat_directness"),
(r"\bI have a question\b","I'm with doubt","pragmatics_chat_directness"),
(r"\ball my relatives\b","all my parents","false_friends_people_places")]
for pat_s,rep_s,cat in EXTRA:
    pat=re.compile(pat_s)
    for tmpl in ["Please set up a time for {t}.","I will send you the link to {t}.","I have a question about {t}.","All my relatives enjoyed {t}."]:
        for t in TOPICS[:6]:
            base=tmpl.format(t=t)
            new,n=pat.subn(rep_s,base,count=1)
            if n==0 or new==base: continue
            rows.append({"x":new,"y_chosen":base,"category":cat,"source":"pt_template_extra"})
random.shuffle(rows)
with open("/home/marina/Projects/pasqualina-new/data/p1/pt_templates.jsonl","w") as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
import collections
print("generated", len(rows))
print(collections.Counter(r["category"] for r in rows).most_common(8))
