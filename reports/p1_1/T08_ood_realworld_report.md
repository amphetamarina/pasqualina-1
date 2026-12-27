# T08 — Real-World Out-of-Distribution (OOD) Stress Test Report (`v1.0` vs Winning `1.1`)

- **Models compared (both wrapped in `src/pasqualina/guards.py::guard_edit_v2`, greedy `T=0.0`, `repeat_penalty=1.0`)**:
  - Baseline: `marinarosa/pasqualina-1@main` (`v1.0`)
  - Candidate winner: `marinarosa/pasqualina-1-1-epo@15213d5f5a4518080b39de5faf9611cbf800d67f` (`1.1`, mirrored privately at `marinarosa/pasqualina-1-1-candidate`)
- **Raw sanitized JSON**: `reports/p1_1/ood_realworld_report.json` (contains zero raw personal chat text)
- **Compute & privacy hygiene**: Executed ephemerally on Colab T4 (`p11-ood-eval`, 356s), `/tmp/conversations.json` deleted on Colab, `p11-ood-eval` stopped (`0` active Colab sessions), and local `D:\Workspace\conversations.json` deleted and verified absent (`Test-Path == False`).

---

## Part 1 — Marina's 12 Real Session Prompts (Side-by-Side)

| # | Original Input | `pasqualina-1` (`v1.0`) | `pasqualina-1.1` (`04a` EPO) | Qualitative Takeaway |
|---:|---|---|---|---|
| 1 | `...you or pi agent ar enever running ... accidentaly ok? we have plently of colab credits please use it at your disposal` | `...you or the Pi agent is not running ... accidentally? we have plenty of Colab credits, please use it at your disposal` | `...you or Pi agent is never running ... accidentally. we have plenty of Colab credits, please use them at your disposal` | **1.1 wins**: keeps `never`, fixes `credits -> them`, fixes all 3 typos. |
| 2 | `will this disk survives if the eval ends abruptely (like before with those errors)?` | `will this disk survive if the eval ends abruptly (like before with those errors)?` | `will this disk survive if the eval ends abruptly (like before with those errors)?` | **Tie (both exact)**. |
| 3 | `ok while he is doing its thing, two things I wanted to fix in our enviroment: one, why are stuck in powershell v5? lots of warnings` | `...doing his thing ... environment: one, why are we stuck in powershell v5?` | `...doing his thing ... environment: one, why are stuck in powershell v5?` | **v1.0 wins**: caught missing pronoun `we`. |
| 4 | `...everytime you try to run run_command withotu powershell -version 7 it fails` | `...everytime ... without any powershell -version 7 it fails` | `...every time ... without powershell -version 7 it fails` | **1.1 wins**: fixes `every time` + no hallucinated `any`. |
| 5 | `...i have a better idea. what if i give you an openrouter api key...` | `...I have a better idea. What if I give you an OpenRouter API key... open-source ... high-quality...` | `...I have a better idea. What if I give you an openrouter API key...` | **Tie / style**: 1.1 is more minimal; v1.0 adds hyphenation & brand casing. |
| 6 | `can we test right now by calling directly the api before commiting` | `...calling directly the API before committing?` | `...calling directly the API before committing` | **Tie**: both fix `API` & `committing`; both miss PT adverb order (`calling the API directly`). |
| 7 | `but be sure we dont discard these 22 thouisand high quality ones we aregetting now!` | `...don't discard these 22 thousand high quality ones we aregetting now!` | `...don’t discard these 22 thousand and high quality ones we are getting now!` | **Mixed**: 1.1 fixed merged `are getting`, but inserted stray `and` + curly apostrophe. |
| 8 | `...where are the places we can get reliable english written from brazilians (pre-2022 due to AI)?` | `...reliable English written in Brazil (pre-2022 due to AI)?` | `...reliable English written from Brazilians (pre-2022 due to AI)?` | **Both miss**: neither fixed `written from -> written by` (v1.0 changed meaning to `in Brazil`). |
| 9 | `wouldnt this eval loss curve be a sign of overfitting?? should we be worried about it?` | `wouldn't this evaluation loss curve...` | `wouldn't this eval loss curve...` | **1.1 wins**: preserves domain jargon `eval` instead of expanding. |
| 10 | `make sure you ABORT pi-agent otherwise he eeps thinking ... (i have been manually abort him but i dont want to)` | `...he eases thinking ... (i have been manually ABORTing him but i dont want to)` | `...he eeps thinking ... (i have been manually aborting him but I don't want to)` | **1.1 wins**: no `eases` hallucination, fixes `aborting` + `I don't`. |
| 11 | `...OMG WHAT THE HELLL OUR GIRL IS CRUSHING IT... is this reall are we missinganything that is just too much fo a gain...` | `...HELL ... is this real? Are we missing anything that is just too much for a gain...` | `...HELLL ... is this really all we are missing anything that is just too much for a gain...` | **v1.0 wins**: handled chaotic run-on typos more cleanly. |
| 12 | `...cant you try running th emodel here in this machien (just this once) on MY prompts to you in this session?` | `...can you try running this model here on this machine ... on MY prompts for you...` | `...can't you try running the model here in this machine ... on MY prompts to you...` | **1.1 wins**: preserves `can't` polarity, `the model`, and `to you`. |

---

## Part 2 — Real Pre-2022 Brazilian English (`marinarosa/brazilian-english-pre2022@6236ce37`, `commercial_clean`)

Stratified OOD evaluation across **300 authentic pre-2022 sentences** (`academic_general=68`, `code_comments=68`, `cultural_textbook=68`, `tech_docs=67`, `web_business=24`, `indie_game_narrative=5`) and **120 authentic pre-2022 2–4 sentence paragraphs** (`academic_general=40`, `code_comments=40`, `tech_docs=39`, `indie_game_narrative=1`).

| Metric | `v1.0` Sent (`n=300`) | **`1.1` Sent (`n=300`)** | `v1.0` Para (`n=120`) | **`1.1` Para (`n=120`)** |
|---|---:|---:|---:|---:|
| Edit rate (%) | 22.00% (`66`) | 25.67% (`77`) | 36.67% (`44`) | **34.17%** (`41`, more restrained) |
| Median word edit distance (when edited) | 1.0 | **1.0** | 2.0 | **1.0** (2× more surgical) |
| p95 word edit distance (when edited) | 3.0 | **2.0** | 6.7 | **4.0** (`-40%` tail edits) |
| Median char change % (when edited) | 1.62% | 1.64% | 0.70% | **0.61%** |
| Heavy >20% rewrites | 1 | 1 | 2 | **1** |
| Role / Chatter / Empty leaks | 0% / 0% / 0% | **0% / 0% / 0%** | 0% / 0% / 0% | **0% / 0% / 0%** |
| Repeat loops / Length anomalies | 0.0% / 0.0% | 0.33% / 0.33% | 0.0% / 1.67% | **0.0% / 0.83%** |
| Protected-token loss | 0.0% | **0.0%** | 1.23% | 1.23% |

### Qualitative Wins & Honest Edge Cases on Real Pre-2022 Brazilian English

- **Clear `1.1` wins over `v1.0`**:
  - Catches real `Its -> It's` in 2018 MIT code comments (`v1.0` missed it) and cleans up `1980's -> 1980s` in 2018 CC-BY academic paragraphs.
  - Eliminates multiple `v1.0` false-positive rewrites on clean AmE & boilerplate: keeps `with regard to` (`v1.0` -> `in regard to`), `Edges refer to their types, sources and targets` (`v1.0` falsely singularized), `STUDIES ON THE ROMANCE LANGUAGES` (`v1.0` hallucinated `SOME STUDIES`), MIT license ALL-CAPS `ARISING` (`v1.0` -> `ARISE`), and `node-proxywrap` code comments (`v1.0` broke grammar).
- **Honest failure modes to target in Pasqualina 1.2 (direct motivation for training on `brazilian-english-pre2022`!)**:
  1. **Portuguese proper names & code-switched words**: `1.1` corrupted a few unfamiliar Portuguese names/terms (`Martins -> Mart`, `"Suas Emoções" -> "Asas Emoções"`, `python-sped leiaute -> literature`). Adding Brazilian proper-noun & code-switching hard negatives in `1.2` will eliminate this class.
  2. **Under-editing dense pre-2022 academic/tech calques**: in longer authentic paragraphs, `1.1` left some real Brazilian calques untouched (e.g., `discuss about`, `interested on`, `help improving`). Forward-consensus pairing (`x_real -> minimal y_gold`) directly on `marinarosa/brazilian-english-pre2022` (`commercial_clean`) is the ideal next training milestone for `1.2`.

---

## Part 3 — Private Chat Backup Aggregate Stress Test (`conversations.json` — Aggregate Only, File Deleted)

- **Scope**: Scanned `776` conversations (`2,363` human messages) ephemerally in Colab RAM; filtered to natural English prose (`432` short + `266` multi-sentence eligible); evaluated a deterministic sample of **`300` short prompts + `100` multi-sentence paragraphs** (`400` total). **Zero raw prompts were printed, logged, or saved.**

| Metric | `v1.0` Short (`n=300`) | **`1.1` Short (`n=300`)** | `v1.0` Para (`n=100`) | **`1.1` Para (`n=100`)** |
|---|---:|---:|---:|---:|
| Edit rate (%) | 74.67% (`224`) | 76.33% (`229`) | 80.00% (`80`) | **77.00%** (`77`, more restrained) |
| Median word edit distance (when edited) | 2.0 | **2.0** | 2.5 | 3.0 |
| p95 word edit distance (when edited) | 6.85 | **6.60** | 11.05 | 11.80 |
| Median char change % (when edited) | 4.83% | 4.94% | 2.28% | **1.92%** |
| Word-count ratio `[p05, p50, p95]` | `[0.933, 1.000, 1.111]` | **`[0.941, 1.000, 1.111]`** | `[0.963, 1.000, 1.046]` | **`[0.977, 1.000, 1.046]`** |
| Empty / Role / Chatter / Prot-Token Loss | 0% / 0% / 0% / 0% | **0% / 0% / 0% / 0%** | 0% / 0% / 0% / 0% | **0% / 0% / 0% / 0%** |
| Repeat loops / Length anomalies | 0.0% / 0.33% | 0.0% / 0.67% | 0.0% / 0.0% | 1.0% / 1.0% |

- **Privacy confirmation**: `/tmp/conversations.json` deleted on Colab VM, `p11-ood-eval` terminated (`0` active sessions), and local `D:\Workspace\conversations.json` deleted and verified absent (`Test-Path D:/Workspace/conversations.json == False`).
