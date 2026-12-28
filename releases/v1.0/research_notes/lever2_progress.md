# Lever 2 progress (2026-12-24)
FineWeb-Edu sample-10BT streamed 30k clean seeds (8-40 words) locally.
Backward rules on long seeds: 3,021 PT calque pairs (prepositions 860, articles 825, agreement 379,
false_friends_adjectives 296, word_order 172 ... light_verb only 52, tech 44) -> data/p1/pt_calques_fw.jsonl.
Rule engine still misses light-verb/false-friend-in-context patterns -> teacher synthesis (MiniCPM5-15B-A2.5B-SFT
GPTQ) on Colab next, error categories weighted by user corpus distribution (light_verb, false_friends, register).
