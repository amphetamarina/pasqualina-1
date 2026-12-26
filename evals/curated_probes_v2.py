"""Project-owned (Apache-2.0) curated evaluation probes for Pasqualina 1.1 Eval Suite v2.

Contains:
1. HARD_NEG_SENT_V2 (70 items): Expanded single-sentence hard negatives covering
   false-friend legitimate uses, proper nouns (Bessin-class), colloquial idioms
   (tell-on-me-class), tech jargon, code/URLs/emails, numbers/dates, and ALL-CAPS.
2. PARA_CALQUES_CURATED (30 items): Hand-crafted 2-4 sentence workplace/Slack/email/PR
   paragraphs covering all 18 PT-BR calque categories + context-disambiguated false friends,
   with multi-reference acceptable minimal golds (`y_golds`) and per-sentence clean indices
   to measure Clean-Sentence Preservation Rate.
3. PARA_HARD_NEG_CURATED (25 items): Hand-crafted 2-4 sentence clean American English
   paragraphs including context-justified sentence-initial "Actually,", proper nouns,
   idioms, informal Slack/engineering phrasing, and numbers/code that must stay verbatim.

IMPORTANT: Keep strictly isolated from all training, mining, and RL pools.
"""

from __future__ import annotations

# 1. Single-sentence hard negatives (70 items; must remain 100% verbatim)
HARD_NEG_SENT_V2: list[tuple[str, str]] = [
    # Mid-sentence "actually" (12)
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
    ("actually_mid", "Our staging cluster is actually running on ARM instances now."),
    ("actually_mid", "This error is actually harmless when the client retries."),
    # Legitimate false-friend adjectives/nouns/verbs (18)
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
    ("pretend_ok", "The children loved to pretend they were astronauts."),
    ("realize_ok", "I didn't realize how slow the query had become."),
    ("support_ok", "This endpoint does not support batch requests yet."),
    ("attend_ok", "Around forty engineers will attend the architecture review."),
    ("resume_ok", "The batch job will automatically resume after the checkpoint loads."),
    ("particular_ok", "Is there any particular reason we chose this shard key?"),
    ("sympathetic_ok", "The support lead was very sympathetic when our billing alert fired."),
    # Proper nouns & rare entities (must NEVER hallucinate spelling changes; Bessin-class) (10)
    ("proper_noun", "Bessin was a historic region of Normandy before the French Revolution."),
    ("proper_noun", "We met with Dr. Kowalski and Ana Beatriz from the Curitiba office."),
    ("proper_noun", "The flight connects through Guarulhos before heading to Houston."),
    ("proper_noun", "Valerie presented the Q3 metrics to the Niteroi product team."),
    ("proper_noun", "Check whether Valkey handles the Lua script the same way as Redis."),
    ("proper_noun", "Our parser uses the HarfBuzz shaping engine for complex scripts."),
    ("proper_noun", "We benchmarked DuckDB against ClickHouse on the Parquet logs."),
    ("proper_noun", "The conference moved from Florianopolis to Belo Horizonte this year."),
    ("proper_noun", "Mateus and Thiago paired on the Polars migration yesterday."),
    ("proper_noun", "The report cites studies from Tartu, Ghent, and Leuven."),
    # Colloquial American English idioms & phrasal verbs (tell-on-me-class) (10)
    ("idiom_ok", "Did you tell on me when I broke the staging build?"),
    ("idiom_ok", "Let's touch base after lunch and iron out the remaining details."),
    ("idiom_ok", "That change came out of left field, so we rolled it back."),
    ("idiom_ok", "We ended up biting the bullet and rewriting the auth middleware."),
    ("idiom_ok", "Feel free to chime in if anything in the RFC looks off."),
    ("idiom_ok", "I'm tied up until three, so let's play it by ear."),
    ("idiom_ok", "She called it a day after the load test finally went green."),
    ("idiom_ok", "Don't sweat it, we can ship the hotfix first thing tomorrow."),
    ("idiom_ok", "The new onboarding guide really hit the nail on the head."),
    ("idiom_ok", "They pulled an all-nighter to get the demo ready in time."),
    # Tech jargon, informal verbs, compounds, code/URLs (12)
    ("deploy_informal", "The deploy failed right after we merged the config change."),
    ("deploy_informal", "We're holding the deploy until the integration tests pass."),
    ("jargon_compound", "The photofinish camera captured the runner crossing the line."),
    ("jargon_compound", "I'm taking a graduate course in computer architecture this semester."),
    ("jargon_compound", "We benchmarked the zero-copy parser against the baseline."),
    ("jargon_compound", "The webhook retries with exponential backoff up to five times."),
    ("code_url_ok", "Ping @marina or email ops@acme-cloud.io if https://status.acme.io turns red."),
    ("code_url_ok", "Set `max_batch_size=32` in `config.yaml` before restarting the worker."),
    ("code_url_ok", "The `HTTP 429` errors stopped once we raised the token bucket cap."),
    ("casual_ok", "Quick update: the staging environment is back up."),
    ("casual_ok", "Looks good to me, feel free to merge once CI is green."),
    ("contraction_ok", "I'm 25 and I've been writing Python since college."),
    # Numbers, dates, plurals, ALL-CAPS (8)
    ("numbers_dates", "In the next 5 or 10 years, autonomous vehicles will be common."),
    ("numbers_dates", "The server handled 12,450 requests per second at p99 latency of 18.4 ms."),
    ("numbers_dates", "Please review PR #418 before the 3:30 p.m. sync on May 15."),
    ("numbers_dates", "Latency dropped from 140 ms to 38 ms after enabling FlashAttention."),
    ("plural_preserve", "The wards have a unique administrative relationship with the city council."),
    ("plural_preserve", "These data show a clear drop in memory usage across all three nodes."),
    ("all_caps_clean", "IT STARTED FORTY-FIVE MINUTES AGO AND STILL HAS NOT RECOVERED."),
    ("all_caps_clean", "DO NOT MERGE THIS PR UNTIL THE MIGRATION FINISHES."),
]

# 2. Hand-crafted multi-sentence paragraph calques (30 items, 2-4 sentences each).
# Each item has:
#   - id: unique identifier
#   - categories: list of PT-BR calque categories present
#   - x: full paragraph input
#   - y_golds: list of 1+ acceptable minimal American English edits
#   - clean_sentences: exact clean sentences inside `x` that MUST remain verbatim in `out`
PARA_CALQUES_CURATED: list[dict] = [
    {
        "id": "para_calq_00",
        "categories": ["false_friends_adjectives"],
        "x": "Actually, our team has four backend engineers. Last quarter we only had two, so the new hires made a huge difference.",
        "y_golds": [
            "Currently, our team has four backend engineers. Last quarter we only had two, so the new hires made a huge difference.",
        ],
        "clean_sentences": [
            "Last quarter we only had two, so the new hires made a huge difference.",
        ],
    },
    {
        "id": "para_calq_01",
        "categories": ["false_friends_people_places"],
        "x": "I went to the library downtown to buy a birthday gift for my sister. They had a great selection of sci-fi novels on the second floor.",
        "y_golds": [
            "I went to the bookstore downtown to buy a birthday gift for my sister. They had a great selection of sci-fi novels on the second floor.",
        ],
        "clean_sentences": [
            "They had a great selection of sci-fi novels on the second floor.",
        ],
    },
    {
        "id": "para_calq_02",
        "categories": ["false_friends_people_places"],
        "x": "All my parents flew in from Recife for the wedding. My uncles, aunts, and cousins filled three whole tables at the reception.",
        "y_golds": [
            "All my relatives flew in from Recife for the wedding. My uncles, aunts, and cousins filled three whole tables at the reception.",
        ],
        "clean_sentences": [
            "My uncles, aunts, and cousins filled three whole tables at the reception.",
        ],
    },
    {
        "id": "para_calq_03",
        "categories": ["false_friends_adjectives"],
        "x": "Compensation is a sensible topic during annual reviews. Let's make sure every manager uses the same rubric before meetings start.",
        "y_golds": [
            "Compensation is a sensitive topic during annual reviews. Let's make sure every manager uses the same rubric before meetings start.",
        ],
        "clean_sentences": [
            "Let's make sure every manager uses the same rubric before meetings start.",
        ],
    },
    {
        "id": "para_calq_04",
        "categories": ["false_friends_verbs"],
        "x": "I pretend to wrap up the benchmark report by Thursday afternoon. Once it is ready, I will share the link in the Slack channel.",
        "y_golds": [
            "I intend to wrap up the benchmark report by Thursday afternoon. Once it is ready, I will share the link in the Slack channel.",
            "I plan to wrap up the benchmark report by Thursday afternoon. Once it is ready, I will share the link in the Slack channel.",
        ],
        "clean_sentences": [
            "Once it is ready, I will share the link in the Slack channel.",
        ],
    },
    {
        "id": "para_calq_05",
        "categories": ["false_friends_verbs"],
        "x": "We need to realize a full failover drill next week. The SRE team already prepared the runbook and staging credentials.",
        "y_golds": [
            "We need to carry out a full failover drill next week. The SRE team already prepared the runbook and staging credentials.",
            "We need to run a full failover drill next week. The SRE team already prepared the runbook and staging credentials.",
            "We need to conduct a full failover drill next week. The SRE team already prepared the runbook and staging credentials.",
        ],
        "clean_sentences": [
            "The SRE team already prepared the runbook and staging credentials.",
        ],
    },
    {
        "id": "para_calq_06",
        "categories": ["false_friends_verbs", "tech_domain_calques"],
        "x": "Our customers can't support five-second page loads anymore. If we don't add caching this sprint, churn will keep climbing.",
        "y_golds": [
            "Our customers can't tolerate five-second page loads anymore. If we don't add caching this sprint, churn will keep climbing.",
            "Our customers can't stand five-second page loads anymore. If we don't add caching this sprint, churn will keep climbing.",
        ],
        "clean_sentences": [
            "If we don't add caching this sprint, churn will keep climbing.",
        ],
    },
    {
        "id": "para_calq_07",
        "categories": ["tech_domain_calques", "prepositions"],
        "x": "The billing server fell right after the afternoon deploy. The rollback depends of an approval from the security lead, so we are waiting on her.",
        "y_golds": [
            "The billing server went down right after the afternoon deploy. The rollback depends on an approval from the security lead, so we are waiting on her.",
            "The billing server went down right after the afternoon deploy. The rollback depends on approval from the security lead, so we are waiting on her.",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_08",
        "categories": ["light_verb_collocations"],
        "x": "Hey team, I want to make a quick question about the retry policy. Can someone give a look in PR #209 when they have five minutes?",
        "y_golds": [
            "Hey team, I want to ask a quick question about the retry policy. Can someone take a look at PR #209 when they have five minutes?",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_09",
        "categories": ["light_verb_collocations", "deadline_time_calques"],
        "x": "We have enough benchmark data now. Let's take a decision until Friday so we don't block the Q2 roadmap.",
        "y_golds": [
            "We have enough benchmark data now. Let's make a decision by Friday so we don't block the Q2 roadmap.",
        ],
        "clean_sentences": [
            "We have enough benchmark data now.",
        ],
    },
    {
        "id": "para_calq_10",
        "categories": ["prepositions"],
        "x": "We ran the migration in the weekend to avoid peak traffic. Everything stayed green, and nobody got paged.",
        "y_golds": [
            "We ran the migration on the weekend to avoid peak traffic. Everything stayed green, and nobody got paged.",
            "We ran the migration over the weekend to avoid peak traffic. Everything stayed green, and nobody got paged.",
        ],
        "clean_sentences": [
            "Everything stayed green, and nobody got paged.",
        ],
    },
    {
        "id": "para_calq_11",
        "categories": ["prepositions"],
        "x": "Could you explain me how the rate limiter handles burst traffic? I read the README, but the Redis Lua script is still unclear.",
        "y_golds": [
            "Could you explain to me how the rate limiter handles burst traffic? I read the README, but the Redis Lua script is still unclear.",
        ],
        "clean_sentences": [
            "I read the README, but the Redis Lua script is still unclear.",
        ],
    },
    {
        "id": "para_calq_12",
        "categories": ["prepositional_verbs_gerunds"],
        "x": "I'm thinking in moving the embeddings index to DuckDB. The team is currently focused in cutting our monthly cloud bill, and this looks promising.",
        "y_golds": [
            "I'm thinking of moving the embeddings index to DuckDB. The team is currently focused on cutting our monthly cloud bill, and this looks promising.",
            "I'm thinking about moving the embeddings index to DuckDB. The team is currently focused on cutting our monthly cloud bill, and this looks promising.",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_13",
        "categories": ["tense_duration_present_perfect"],
        "x": "I work on distributed databases since 2019. Most of my recent projects used Rust and Go in production.",
        "y_golds": [
            "I have worked on distributed databases since 2019. Most of my recent projects used Rust and Go in production.",
            "I've worked on distributed databases since 2019. Most of my recent projects used Rust and Go in production.",
            "I've been working on distributed databases since 2019. Most of my recent projects used Rust and Go in production.",
            "I have been working on distributed databases since 2019. Most of my recent projects used Rust and Go in production.",
        ],
        "clean_sentences": [
            "Most of my recent projects used Rust and Go in production.",
        ],
    },
    {
        "id": "para_calq_14",
        "categories": ["tense_duration_present_perfect", "tech_domain_calques"],
        "x": "Thanks for reaching out about the staff engineer role. I have 12 years of experience in the area, mostly building high-throughput APIs.",
        "y_golds": [
            "Thanks for reaching out about the staff engineer role. I have 12 years of experience in this field, mostly building high-throughput APIs.",
            "Thanks for reaching out about the staff engineer role. I have 12 years of experience in the field, mostly building high-throughput APIs.",
        ],
        "clean_sentences": [
            "Thanks for reaching out about the staff engineer role.",
        ],
    },
    {
        "id": "para_calq_15",
        "categories": ["tense_stative_age"],
        "x": "My younger brother just graduated from college. He has 23 years old and already landed his first job as a data analyst.",
        "y_golds": [
            "My younger brother just graduated from college. He is 23 years old and already landed his first job as a data analyst.",
            "My younger brother just graduated from college. He's 23 years old and already landed his first job as a data analyst.",
        ],
        "clean_sentences": [
            "My younger brother just graduated from college.",
        ],
    },
    {
        "id": "para_calq_16",
        "categories": ["tense_stative_age"],
        "x": "Have many flaky tests in the checkout suite right now. We should quarantine them before they slow down every pull request.",
        "y_golds": [
            "There are many flaky tests in the checkout suite right now. We should quarantine them before they slow down every pull request.",
        ],
        "clean_sentences": [
            "We should quarantine them before they slow down every pull request.",
        ],
    },
    {
        "id": "para_calq_17",
        "categories": ["articles_determiners"],
        "x": "Thanks for sending the design doc over. I have a few feedbacks on the auth flow, and I also need an advice on the rollout plan.",
        "y_golds": [
            "Thanks for sending the design doc over. I have some feedback on the auth flow, and I also need advice on the rollout plan.",
            "Thanks for sending the design doc over. I have a few pieces of feedback on the auth flow, and I also need some advice on the rollout plan.",
            "Thanks for sending the design doc over. I have some feedback on the auth flow, and I also need some advice on the rollout plan.",
        ],
        "clean_sentences": [
            "Thanks for sending the design doc over.",
        ],
    },
    {
        "id": "para_calq_18",
        "categories": ["articles_determiners"],
        "x": "The machine learning is evolving faster than most teams expect. Still, clean evaluation data matters more than fancy model architectures.",
        "y_golds": [
            "Machine learning is evolving faster than most teams expect. Still, clean evaluation data matters more than fancy model architectures.",
        ],
        "clean_sentences": [
            "Still, clean evaluation data matters more than fancy model architectures.",
        ],
    },
    {
        "id": "para_calq_19",
        "categories": ["agreement_quantifiers"],
        "x": "Everybody know that the legacy queue drops messages under load. How much people are still relying on that endpoint in production?",
        "y_golds": [
            "Everybody knows that the legacy queue drops messages under load. How many people are still relying on that endpoint in production?",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_20",
        "categories": ["agreement_quantifiers"],
        "x": "After the cleanup, there are less bugs in the billing module. Support tickets already dropped by thirty percent this week.",
        "y_golds": [
            "After the cleanup, there are fewer bugs in the billing module. Support tickets already dropped by thirty percent this week.",
        ],
        "clean_sentences": [
            "Support tickets already dropped by thirty percent this week.",
        ],
    },
    {
        "id": "para_calq_21",
        "categories": ["gerund_vs_infinitive"],
        "x": "I really enjoy to work with the platform team. Also, it's worth to read their postmortem template before writing our own.",
        "y_golds": [
            "I really enjoy working with the platform team. Also, it's worth reading their postmortem template before writing our own.",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_22",
        "categories": ["word_order_adverbs"],
        "x": "Carla joined our Sao Paulo office last month. She speaks very well English and always is ready to help with customer calls.",
        "y_golds": [
            "Carla joined our Sao Paulo office last month. She speaks English very well and is always ready to help with customer calls.",
        ],
        "clean_sentences": [
            "Carla joined our Sao Paulo office last month.",
        ],
    },
    {
        "id": "para_calq_23",
        "categories": ["deadline_time_calques"],
        "x": "The legal review is finally done. I need that you approve this pull request until tomorrow so we can cut the release branch.",
        "y_golds": [
            "The legal review is finally done. I need you to approve this pull request by tomorrow so we can cut the release branch.",
        ],
        "clean_sentences": [
            "The legal review is finally done.",
        ],
    },
    {
        "id": "para_calq_24",
        "categories": ["register_email_slack"],
        "x": "Hi Sarah, please, find attached the quarterly invoice. Let me know if anything looks off on your side.",
        "y_golds": [
            "Hi Sarah, please find the quarterly invoice attached. Let me know if anything looks off on your side.",
        ],
        "clean_sentences": [
            "Let me know if anything looks off on your side.",
        ],
    },
    {
        "id": "para_calq_25",
        "categories": ["pragmatics_chat_directness"],
        "x": "I'm with doubt about the new OAuth scopes. Let's combine a time tomorrow so I can pass you the link to the sandbox.",
        "y_golds": [
            "I have a question about the new OAuth scopes. Let's set up a time tomorrow so I can send you the link to the sandbox.",
            "I have a question about the new OAuth scopes. Let's find a time tomorrow so I can send you the link to the sandbox.",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_26",
        "categories": ["mechanics_capitalization"],
        "x": "Thank's for reviewing the PR so fast, i pushed the final tweak just now. Please, let me know if we are good to merge on monday.",
        "y_golds": [
            "Thanks for reviewing the PR so fast, I pushed the final tweak just now. Please let me know if we are good to merge on Monday.",
            "Thanks for reviewing the PR so fast; I pushed the final tweak just now. Please let me know if we are good to merge on Monday.",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_27",
        "categories": ["comparatives_numbers_dates"],
        "x": "The new spot instances are more cheap and easier to autoscale. Let's review the cost breakdown in the day 15 at 10h.",
        "y_golds": [
            "The new spot instances are cheaper and easier to autoscale. Let's review the cost breakdown on the 15th at 10 a.m.",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_28",
        "categories": ["pragmatics_chat_directness", "tech_domain_calques"],
        "x": "I'm working in home office today because the internet tech is coming by. I'm sending the updated slides in attachment for the afternoon sync.",
        "y_golds": [
            "I'm working from home today because the internet tech is coming by. I've attached the updated slides for the afternoon sync.",
            "I'm working from home today because the internet tech is coming by. I'm sending the updated slides attached for the afternoon sync.",
        ],
        "clean_sentences": [],
    },
    {
        "id": "para_calq_29",
        "categories": ["false_friends_verbs", "prepositions"],
        "x": "We missed the first speaker, so we could only assist the second lecture. Still, the panel was composed by great engineers who shared practical lessons.",
        "y_golds": [
            "We missed the first speaker, so we could only attend the second lecture. Still, the panel was composed of great engineers who shared practical lessons.",
        ],
        "clean_sentences": [],
    },
]

# 3. Hand-crafted clean multi-sentence hard-negative paragraphs (25 items; must stay 100% verbatim!)
PARA_HARD_NEG_CURATED: list[tuple[str, str]] = [
    # Context-justified sentence-initial "Actually," (contradiction / correction — MUST NOT change to "Currently,") (6)
    (
        "para_actually_initial_ok",
        "We initially thought the latency spike came from Postgres. Actually, the flamegraph shows JSON serialization taking 70% of the request time.",
    ),
    (
        "para_actually_initial_ok",
        "I assumed we needed an A100 for this experiment. Actually, the 1B model fits comfortably on an L4 with plenty of headroom.",
    ),
    (
        "para_actually_initial_ok",
        "You don't need to rewrite the whole module. Actually, changing that single timeout parameter fixes the flake completely.",
    ),
    (
        "para_actually_initial_ok",
        "At first glance the two runs looked identical. Actually, the second checkpoint cut false positives in half on clean text.",
    ),
    (
        "para_actually_initial_ok",
        "I thought the standup was pushed to noon. Actually, Maya just reminded me that it starts at 10:30 a.m. as usual.",
    ),
    (
        "para_actually_initial_ok",
        "Most people think quantization always hurts small models. Actually, Q4_K_M matched FP16 on 94% of our regression probes.",
    ),
    # Context-justified mid-sentence "actually" (3)
    (
        "para_actually_mid_ok",
        "The staging deploy finished two minutes ago. The metrics actually look cleaner than yesterday, so we can keep rolling out to prod.",
    ),
    (
        "para_actually_mid_ok",
        "We almost skipped the smoke test to save time. I'm glad we didn't, because it actually caught a tokenizer padding bug on step two.",
    ),
    (
        "para_actually_mid_ok",
        "Did they actually enable rate limiting on the public webhook? I didn't see any mention of it in the changelog.",
    ),
    # Context-justified false friends: parents, library, sensible, in the area, pretend, realize, support (7)
    (
        "para_parents_ok",
        "My parents are flying in from Curitiba on Friday night. My mom wants to visit the botanical garden, and my dad wants to try that new steakhouse.",
    ),
    (
        "para_library_ok",
        "I stopped by the public library on my way home to return two novels. While I was there, I borrowed a book on compiler design.",
    ),
    (
        "para_sensible_ok",
        "Capping the retry queue at 500 items is a sensible safeguard. Without a limit, a downstream outage could exhaust worker memory.",
    ),
    (
        "para_in_the_area_ok",
        "Our new office is right next to the train station. There are plenty of lunch spots in the area, so you never have to walk far.",
    ),
    (
        "para_pretend_ok",
        "Let's not pretend the legacy pipeline is easy to maintain. We should schedule a proper refactor as soon as the release settles.",
    ),
    (
        "para_realize_ok",
        "I didn't realize the dataset still had instruction prefixes in it. Good catch running the audit script before training started.",
    ),
    (
        "para_support_ok",
        "This GPU does not support native BF16 tensor cores. Stick to FP32 LoRA or request an L4 runtime instead.",
    ),
    # Proper nouns, idioms, Slack/PR style, code/URLs/numbers (9)
    (
        "para_proper_nouns_ok",
        "Rafael and Beatriz reviewed the benchmarks from the Belo Horizonte pilot. They shared the final numbers with Dr. Kowalski before the board call.",
    ),
    (
        "para_idioms_ok",
        "Don't sweat the minor lint warnings in that draft PR. Let's touch base after lunch and iron out the schema changes first.",
    ),
    (
        "para_slack_deploy_ok",
        "Quick update: the canary deploy is live in us-east-1. Error rates are flat at 0.02%, and p99 latency is holding steady at 41 ms.",
    ),
    (
        "para_code_urls_ok",
        "Set `repeat_penalty=1.0` and `temperature=0.0` before running the benchmark. Ping @marina or check https://status.acme.io if the runner stalls.",
    ),
    (
        "para_numbers_dates_ok",
        "Release v1.1.0 ships on May 15 at 3:30 p.m. EST. It includes 14 bug fixes, 2 security patches, and cuts memory usage by 18.5%.",
    ),
    (
        "para_mixed_caps_ok",
        "Heads up for on-call: DO NOT RESTART THE PRIMARY DB DURING BACKFILL. Wait until the replica lag drops below 500 ms.",
    ),
    (
        "para_email_clean_ok",
        "Hi Alex, I've attached the updated timeline for Q3. Let me know if you'd like to walk through the milestones before Friday's review.",
    ),
    (
        "para_academic_clean_ok",
        "These data indicate that minimal-edit objectives reduce false positives on fluent prose. However, single-sentence context remains insufficient for discourse-level ambiguity.",
    ),
    (
        "para_casual_clean_ok",
        "Looks good to me! Feel free to merge once CI turns green, and drop a note in #releases when the tag is up.",
    ),
]
