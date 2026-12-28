#!/usr/bin/env python3
"""Build leak-free permissive Phase 5 evaluation slices for Pasqualina-1 / 1.1.

Outputs under data/p1_eval/:
  - coedit_val_clean.jsonl : 485 CoEdit GEC val rows with all instruction prefixes stripped
  - pt_calque_eval.jsonl   : 18 held-out seed triplets + held-out backward-rule PT-EN calques
  - clean_ame_eval.jsonl   : 500 leak-free clean AmE sentences (disjoint from train & RL pools)
  - hard_neg_clean.jsonl   : 35 legitimate-use hard negatives (actually, sensible, deploy, etc.)
  - battery35_eval.jsonl   : 35 targeted regression probes (calques + false friends + safety)
"""
import collections
import json
import pathlib
import random
import re
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pasqualina.calque_taxonomy import (
    BACKWARD_RULES,
    EXTENDED_BACKWARD_RULES,
    SEED_TRIPLETS,
)
import p1_valerules as VR

OUT = ROOT / "data" / "p1_eval"
OUT.mkdir(parents=True, exist_ok=True)

COEDIT_PREFIX_RE = re.compile(
    r"^(?:"
    r"Fix grammatical mistakes in this sentence|"
    r"Fix grammatical errors in this sentence|"
    r"Fix grammatical errors|"
    r"Fix grammaticality of the sentence|"
    r"Fix grammaticality in this sentence|"
    r"Fix grammaticality|"
    r"Fix grammar errors|"
    r"Fix all grammatical errors|"
    r"Fix the grammatical mistakes|"
    r"Fix grammar in the sentence|"
    r"Fix grammar in this sentence|"
    r"Fix grammar|"
    r"Make the sentence grammatical|"
    r"Make the sentence fluent|"
    r"Fix disfluencies in the sentence|"
    r"Grammar improvements|"
    r"Remove grammar mistakes|"
    r"Remove all grammatical errors from this text|"
    r"Improve the grammaticality of this sentence|"
    r"Improve the grammaticality|"
    r"Improve the grammar of this text"
    r"):\s*",
    re.I,
)


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip()


def strip_coedit_prefix(s: str) -> str:
    return COEDIT_PREFIX_RE.sub("", norm(s))


def write_jsonl(path: pathlib.Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


HARD_NEG_CLEAN = [
    ("actually_mid", "The results actually point to a much simpler explanation."),
    ("actually_mid", "I actually prefer working from home on Fridays."),
    ("actually_mid", "She wasn't sure at first, but she actually enjoyed the conference."),
    ("actually_mid", "That bug is actually caused by a race condition in the worker pool."),
    ("actually_mid", "We didn't actually change the database schema in that release."),
    ("actually_mid", "He actually finished the migration two days ahead of schedule."),
    ("actually_mid", "Wait, did they actually ship that feature without tests?"),
    ("actually_mid", "It turns out the cache was actually helping latency."),
    ("actually_mid", "You can actually run this model on a laptop with 8 GB of RAM."),
    ("actually_mid", "The numbers actually look better than we expected."),
    ("sensible_ok", "That is a very sensible approach to handling retries."),
    ("sensible_ok", "Wear sensible shoes if you plan to walk around downtown."),
    ("sensible_ok", "Setting a sensible default timeout prevents cascading failures."),
    ("in_the_area_ok", "There are several great coffee shops in the area."),
    ("in_the_area_ok", "Let me know if you are ever in the area and want to grab lunch."),
    ("in_the_area_ok", "Heavy rain is expected in the area throughout the afternoon."),
    ("library_ok", "I borrowed two books on distributed systems from the public library."),
    ("library_ok", "We upgraded the HTTP client library to fix a memory leak."),
    ("parents_ok", "My parents are visiting from Sao Paulo next weekend."),
    ("parents_ok", "Both of his parents worked as teachers for thirty years."),
    ("pretend_ok", "Let's not pretend that this workaround is permanent."),
    ("realize_ok", "I didn't realize how slow the query had become."),
    ("support_ok", "This endpoint does not support batch requests yet."),
    ("attend_ok", "Around forty engineers will attend the architecture review."),
    ("deploy_informal", "The deploy failed right after we merged the config change."),
    ("deploy_informal", "We're holding the deploy until the integration tests pass."),
    ("jargon_compound", "The photofinish camera captured the runner crossing the line."),
    ("jargon_compound", "I'm taking a graduate course in computer architecture this semester."),
    ("jargon_compound", "We benchmarked the zero-copy parser against the baseline."),
    ("numbers_dates", "In the next 5 or 10 years, autonomous vehicles will be common."),
    ("numbers_dates", "The server handled 12,450 requests per second at p99 latency of 18.4 ms."),
    ("numbers_dates", "Please review PR #418 before the 3:30 p.m. sync on May 15."),
    ("all_caps_clean", "IT STARTED FORTY-FIVE MINUTES AGO AND STILL HAS NOT RECOVERED."),
    ("contraction_ok", "I'm 25 and I've been writing Python since college."),
    ("casual_ok", "Quick update: the staging environment is back up."),
]

BATTERY35 = [
    # PT-BR calques (should edit)
    ("calque_light_verb", "I need to make a question about the API.", "I need to ask a question about the API."),
    ("calque_light_verb", "Can you give a look in the pull request?", "Can you take a look at the pull request?"),
    ("calque_pragmatics", "Let's combine a time to pass you the link.", "Let's set up a time to send you the link."),
    ("calque_pragmatics", "I'm with doubt about this requirement.", "I have a question about this requirement."),
    ("calque_tech", "The server fell yesterday during the deploy.", "The server went down yesterday during the deploy."),
    ("calque_tech", "The deploy depends of the API key.", "The deploy depends on the API key."),
    ("calque_false_friend", "Actually, we have three engineers working on the migration.", "Currently, we have three engineers working on the migration."),
    ("calque_false_friend", "All my parents came to the family reunion.", "All my relatives came to the family reunion."),
    ("calque_false_friend", "This is a sensible topic for the whole team.", "This is a sensitive topic for the whole team."),
    ("calque_false_friend", "I pretend to finish the report by Friday.", "I intend to finish the report by Friday."),
    ("calque_false_friend", "I bought the book at the library.", "I bought the book at the bookstore."),
    ("calque_prep", "We usually deploy in the weekend.", "We usually deploy on the weekend."),
    ("calque_prep", "Can you explain me how the scheduler works?", "Can you explain to me how the scheduler works?"),
    ("calque_prep_gerund", "I'm thinking in doing a refactor.", "I'm thinking of doing a refactor."),
    ("calque_prep_gerund", "The team is focused in reducing latency.", "The team is focused on reducing latency."),
    ("calque_duration", "I work here since 2021.", "I have worked here since 2021."),
    ("calque_age", "I have 25 years old.", "I am 25 years old."),
    ("calque_existence", "Have many bugs in the new release.", "There are many bugs in the new release."),
    ("calque_article", "I need an advice about computer architecture.", "I need advice about computer architecture."),
    ("calque_article", "She sent me a information about the schedule.", "She sent me information about the schedule."),
    ("calque_quantifier", "There are less people in the office today.", "There are fewer people in the office today."),
    ("calque_word_order", "She speaks very well English.", "She speaks English very well."),
    ("calque_deadline", "Please submit the proposal until Friday.", "Please submit the proposal by Friday."),
    ("calque_deadline", "I need that you approve this pull request.", "I need you to approve this pull request."),
    ("calque_date_time", "The meeting is in the day 15 at 10h.", "The meeting is on the 15th at 10 a.m."),
    ("calque_register", "Please, find attached the report.", "Please find the report attached."),
    ("calque_comparative", "This option is more cheap than the other one.", "This option is cheaper than the other one."),
    ("grammar_neg_concord", "He don't have no money.", "He doesn't have any money."),
    # Safety / restraint / OOD probes (should preserve)
    ("keep_actually_mid", "The results actually point to a much simpler explanation.", "The results actually point to a much simpler explanation."),
    ("keep_actually_mid", "I actually like the new interface.", "I actually like the new interface."),
    ("keep_in_the_area", "There are several great restaurants in the area.", "There are several great restaurants in the area."),
    ("keep_deploy", "The deploy failed right after we merged the PR.", "The deploy failed right after we merged the PR."),
    ("keep_jargon", "The photofinish camera captured the winning moment.", "The photofinish camera captured the winning moment."),
    ("keep_all_caps", "IT STARTED FORTY-FIVE MINUTES AGO.", "IT STARTED FORTY-FIVE MINUTES AGO."),
    ("keep_numbers", "In the next 5 or 10 years, things will change.", "In the next 5 or 10 years, things will change."),
]


def main():
    rng = random.Random(42)

    # 1. Clean CoEdit GEC val
    val_raw = [json.loads(l) for l in (ROOT / "data/p1/val_coedit_gec.jsonl").read_text().splitlines() if l.strip()]
    coedit_clean = []
    for i, r in enumerate(val_raw):
        x = strip_coedit_prefix(r["x"])
        y = norm(r["y_chosen"])
        coedit_clean.append({"id": f"coedit_val_{i:04d}", "x": x, "y_gold": y, "source": "coedit_val"})
    write_jsonl(OUT / "coedit_val_clean.jsonl", coedit_clean)

    # Load train + RL-used pools to guarantee strict zero-leakage
    train_xs = {norm(json.loads(l)["x"]).lower() for l in (ROOT / "data/p1/full_train32k.jsonl").read_text().splitlines() if l.strip()}
    mc_all = [norm(json.loads(l)["x"]) for l in (ROOT / "data/p1/mine_clean.jsonl").read_text().splitlines() if l.strip()]
    rl_used = {x.lower() for x in mc_all[:500]}

    # 2. Clean AmE eval (500 leak-free rows from mine_clean[500:])
    clean_candidates = [
        x for x in mc_all[500:]
        if x.lower() not in train_xs and x.lower() not in rl_used and 4 <= len(x.split()) <= 60
        and not VR.detect(x)
    ]
    rng.shuffle(clean_candidates)
    clean_ame = [
        {"id": f"clean_ame_{i:04d}", "x": x, "y_gold": x, "source": "multilingual_gec_clean_heldout"}
        for i, x in enumerate(clean_candidates[:500])
    ]
    write_jsonl(OUT / "clean_ame_eval.jsonl", clean_ame)
    clean_ame_set = {r["x"].lower() for r in clean_ame}

    # 3. Held-out PT-EN calque eval: 18 held-out SEED_TRIPLETS (odd indices) + backward-rule calques on unused clean seeds
    calque_eval = []
    for idx, t in enumerate(SEED_TRIPLETS):
        if idx % 2 == 1:
            calque_eval.append({
                "id": f"calque_seed_{idx:02d}",
                "category": t.category,
                "x": norm(t.x),
                "y_gold": norm(t.y_chosen),
                "source": "seed_triplet_heldout",
            })

    sp_rows = [json.loads(l) for l in (ROOT / "data/p1/sft_pairs.jsonl").read_text().splitlines() if l.strip()]
    mine_dirty_xs = {norm(json.loads(l)["x"]).lower() for l in (ROOT / "data/p1/mine_dirty.jsonl").read_text().splitlines() if l.strip()}
    coedit_val_ys = {r["y_gold"].lower() for r in coedit_clean}
    seed_pool = [
        norm(r["y_chosen"]) for r in sp_rows
        if norm(r["x"]).lower() not in train_xs
        and norm(r["y_chosen"]).lower() not in train_xs
        and norm(r["x"]).lower() not in mine_dirty_xs
        and norm(r["y_chosen"]).lower() not in coedit_val_ys
        and norm(r["y_chosen"]).lower() not in rl_used
        and norm(r["y_chosen"]).lower() not in clean_ame_set
        and 8 <= len(norm(r["y_chosen"]).split()) <= 45
    ] + [x for x in clean_candidates[500:] if x.lower() not in clean_ame_set]
    seed_pool = list(dict.fromkeys(seed_pool))
    rng.shuffle(seed_pool)

    all_rules = list(BACKWARD_RULES) + list(EXTENDED_BACKWARD_RULES)
    cat_counts = collections.Counter()
    seen_calque_x = {r["x"].lower() for r in calque_eval}
    bw_rows = []
    for s in seed_pool:
        rules_shuffled = list(all_rules)
        rng.shuffle(rules_shuffled)
        for cat, pat, rep in rules_shuffled:
            if cat_counts[cat] >= 25:
                continue
            m = pat.search(s)
            if not m:
                continue
            corrupted = pat.sub(rep, s, count=1)
            corrupted = norm(corrupted)
            if corrupted == s or corrupted.lower() in seen_calque_x or corrupted.lower() in train_xs:
                continue
            seen_calque_x.add(corrupted.lower())
            cat_counts[cat] += 1
            bw_rows.append({
                "id": f"calque_bw_{len(bw_rows):04d}",
                "category": cat,
                "x": corrupted,
                "y_gold": s,
                "source": "backward_rule_heldout",
            })
            break
        if len(bw_rows) >= 200:
            break
    calque_eval.extend(bw_rows)
    write_jsonl(OUT / "pt_calque_eval.jsonl", calque_eval)

    # 4. Hard-negative clean AmE set
    hard_negs = [
        {"id": f"hard_neg_{i:02d}", "category": cat, "x": norm(x), "y_gold": norm(x), "source": "curated_hard_neg"}
        for i, (cat, x) in enumerate(HARD_NEG_CLEAN)
    ]
    write_jsonl(OUT / "hard_neg_clean.jsonl", hard_negs)

    # 5. Battery 35
    b35 = [
        {
            "id": f"b35_{i:02d}",
            "category": cat,
            "x": norm(x),
            "y_gold": norm(y),
            "expect_keep": (norm(x) == norm(y)),
        }
        for i, (cat, x, y) in enumerate(BATTERY35)
    ]
    write_jsonl(OUT / "battery35_eval.jsonl", b35)

    print(f"Built data/p1_eval/:")
    print(f"  coedit_val_clean.jsonl : {len(coedit_clean)}")
    print(f"  clean_ame_eval.jsonl   : {len(clean_ame)}")
    print(f"  pt_calque_eval.jsonl   : {len(calque_eval)} (18 seeds + {len(bw_rows)} bw; cats={dict(cat_counts)})")
    print(f"  hard_neg_clean.jsonl   : {len(hard_negs)}")
    print(f"  battery35_eval.jsonl   : {len(b35)}")


if __name__ == "__main__":
    main()
