#!/usr/bin/env python3
"""Build leak-free RL v1.1 prompt pool with ground-truth is_clean + y_gold.
Strictly disjoint from data/p1_eval/*.jsonl. Strips all CoEdit instruction prefixes."""
import collections
import json
import pathlib
import random
import re
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p1_valerules as VR
from p1_build_eval import strip_coedit_prefix, norm

OUT = ROOT / "data" / "p1" / "rl_v11_pool.jsonl"

# Training hard negatives — strictly distinct sentences from data/p1_eval/hard_neg_clean.jsonl & battery35
TRAIN_HARD_NEGS = [
    "He actually solved the problem before anyone noticed it.",
    "The benchmark actually ran faster on the smaller GPU.",
    "I actually thought the meeting was moved to Thursday.",
    "That patch actually fixed two unrelated regressions.",
    "She actually wrote the parser from scratch over a weekend.",
    "They actually preferred the simpler design after testing both.",
    "The logs actually show that the timeout happened upstream.",
    "We actually have enough memory to keep the index in RAM.",
    "Did you actually reproduce the crash on Linux?",
    "It was actually a typo in the environment variable name.",
    "The new caching layer actually reduced p95 latency by half.",
    "I didn't actually expect the build to pass on the first try.",
    "Most users actually ignore that warning dialog.",
    "The documentation actually mentions this edge case in section three.",
    "That error message is actually coming from the proxy, not our service.",
    "Choosing a sensible batch size avoids out-of-memory errors.",
    "That seems like a sensible trade-off for a first release.",
    "He gave a very sensible explanation during the postmortem.",
    "There is a quiet park in the area where people walk their dogs.",
    "Several tech startups opened offices in the area last year.",
    "Parking in the area gets difficult after six in the evening.",
    "The city library stays open until nine on weekdays.",
    "We switched to a faster JSON parsing library last month.",
    "Her parents drove three hours to attend the graduation ceremony.",
    "My parents still live in the same house where I grew up.",
    "We shouldn't pretend the legacy API will disappear overnight.",
    "I just realized we forgot to update the changelog.",
    "Does this database engine support partial indexes?",
    "Over two hundred developers attended the virtual workshop.",
    "The deploy finished in under ninety seconds with zero downtime.",
    "Can you kick off the deploy once the reviewer approves?",
    "After the deploy, check the error rate dashboard for ten minutes.",
    "The study compares modern computer architecture with older RISC designs.",
    "Her thesis focuses on computer architecture and memory hierarchies.",
    "A photofinish judge reviewed the replay frame by frame.",
    "The rollout takes 3 to 5 business days across all regions.",
    "We recorded 4,200 active connections at 2:15 p.m. EST.",
    "Release v2.4.1 includes 14 bug fixes and 2 security patches.",
    "THE PIPELINE TIMED OUT AFTER TWENTY-FIVE MINUTES.",
    "I'm 32 and I've been maintaining open-source tools for a decade.",
]


def load_eval_xs() -> set[str]:
    xs = set()
    for p in (ROOT / "data" / "p1_eval").glob("*.jsonl"):
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            xs.add(norm(r.get("x", "")).lower())
            if r.get("y_gold"):
                xs.add(norm(r["y_gold"]).lower())
    return xs


def main():
    rng = random.Random(101)
    eval_xs = load_eval_xs()
    seen = set()
    rows = []

    def add(x: str, is_clean: bool, y_gold: str, source: str):
        x = norm(x)
        y_gold = norm(y_gold)
        if not x or not y_gold:
            return False
        if x.lower() in eval_xs or y_gold.lower() in eval_xs:
            return False
        if x.lower() in seen:
            return False
        if len(x.split()) < 3 or len(x.split()) > 65:
            return False
        seen.add(x.lower())
        rows.append({"x": x, "is_clean": is_clean, "y_gold": y_gold, "source": source})
        return True

    # 1. Hard-negative clean AmE (all 40)
    for s in TRAIN_HARD_NEGS:
        add(s, True, s, "hard_neg_clean")

    # 2. Verified-clean AmE from mine_clean[:450] (no Vale hits)
    mc = [json.loads(l)["x"] for l in (ROOT / "data/p1/mine_clean.jsonl").read_text().splitlines() if l.strip()][:450]
    rng.shuffle(mc)
    n_clean = 0
    for s in mc:
        if n_clean >= 360:
            break
        if VR.detect(s):
            continue
        if add(s, True, s, "mine_clean_verified"):
            n_clean += 1

    # 3. Cleaned dirty GEC from mine_dirty.jsonl (prefixes stripped!)
    md = [json.loads(l) for l in (ROOT / "data/p1/mine_dirty.jsonl").read_text().splitlines() if l.strip()]
    rng.shuffle(md)
    n_dirty = 0
    for r in md:
        if n_dirty >= 550:
            break
        x = strip_coedit_prefix(r["x"])
        y = norm(r["y_chosen"])
        if x == y:
            continue
        if add(x, False, y, "mine_dirty_cleanpref"):
            n_dirty += 1

    # 4. PT-BR calque stream (pt_templates + pt_calques + learner_curated + pt_calques_fw)
    pt_pool = []
    for fn, src in [
        ("data/p1/pt_templates.jsonl", "pt_templates"),
        ("data/p1/pt_calques.jsonl", "pt_calques"),
        ("data/curated/learner_curated.jsonl", "learner_curated"),
        ("data/p1/pt_calques_fw.jsonl", "pt_calques_fw"),
    ]:
        p = ROOT / fn
        if not p.exists():
            continue
        items = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(items)
        cap = 100 if src != "pt_calques_fw" else 120
        for r in items[:cap]:
            x = norm(r.get("x", ""))
            y = norm(r.get("y_chosen", r.get("y", "")))
            if x and y and x != y:
                pt_pool.append((x, y, src))
    rng.shuffle(pt_pool)
    n_pt = 0
    for x, y, src in pt_pool:
        if n_pt >= 250:
            break
        if add(x, False, y, src):
            n_pt += 1

    rng.shuffle(rows)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    hist = collections.Counter(r["source"] for r in rows)
    clean_cnt = sum(1 for r in rows if r["is_clean"])
    print(f"Built {OUT}: total={len(rows)} (clean={clean_cnt}, dirty={len(rows)-clean_cnt})")
    for k, v in hist.most_common():
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()
