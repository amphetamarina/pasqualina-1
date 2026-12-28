# Vale deep dive and migration plan

**Status: executed.** M1-M13 landed (see `git log`); the BR styles are on the
3.22 shape described here. The plan is kept as the record of why.

*Written 2026-09-19 by the Tech Lead after reading all 70 pages of
<https://docs.vale.sh> (llms.txt index), the v3.15–v3.22 release notes, and
running experiments against both the pinned binary (3.14.2) and 3.22.0.
Every claim below marked **tested** was run; nothing marked tested is
inferred from documentation alone.*

## 1. Verdict

We are pinned to Vale **3.14.2**; Vale is at **3.22.0** (2026-09-17). Between
them Vale gained the four features that change how this ruleset should be
written. The BR styles are currently written the 3.14 way — one substitution
key per verb form and per grammatical person, negative-lookahead guards
inlined into every key, rephrases split into a parallel `*Phrases.yml` —
because those were the only tools 3.14 offered. On 3.22 the same behavior
takes roughly a tenth of the keys, with better fixes.

| Feature | Version | What it replaces for us | Evidence |
|---|---|---|---|
| `edit` action pipelines (`regex`, `replace`, casing, `prefix`…) with capture groups | 3.20 | Per-form/per-person substitution keys. One existence token + a pipeline yields tense- and person-correct one-click fixes. | **tested**: one rule replaced 127 `States.yml` keys, 7/7 probes correct, guard clean |
| Rule inheritance (`extends: Style.Rule`, `_shared/` fragments, `tokens+`/`swap+`) | 3.20 | Copy-pasted headers, duplicated guard lists, the Phrases/Suggestions file triplets | **tested**: `T.States` extended `T._shared.HaveState` and inherited its pipeline |
| `sequence` `upos`/`tag` with `skip`, `min`, `negate`, `target`, `exceptions` regions, `model` lexicon | `upos` 3.17+, `negate`/`exceptions` 3.20 | Enumerated noun/adjective/verb lists in the *structural* styles (WordOrder, Articles, Agreement, Questions, Complements) | **tested**: `DET NOUN ADJ` caught *the car red*, *the house white* with no lists; `others + NOUN` caught *others students*; `target` narrows the alert (3.22 only) |
| `matchcase`, `limit`, `description`, `link`, alternatives `a|b` in swap values, `exceptions` on substitution | ≤3.20 | Ad-hoc guards; missing docs links in alerts | documented; `a|b` alternatives = several one-click fixes in the page |
| Spelling engine rewritten to Hunspell semantics; `suggest` action | 3.22 | Nothing yet (Vale.Spelling is off because Harper spellchecks) | documented |
| Performance work | 3.17 | — | **tested**: 129/129 integration specs pass on 3.22.0; bench p50 within noise |

Things that are true and do **not** help this app:

- **Scopes, Views, `doc(...)` selections, tree-sitter code comments, TextFSM**:
  Vale's markup awareness. The page lints plain text from a textarea; nothing
  to scope. The CLI would benefit (it forces `--ext=.txt`; a `.md` draft
  should be parsed as Markdown so code spans and URLs are skipped) — one
  small change, see §4.
- **POS tagging for verb-form errors**: **tested** on 3.14 and 3.22 — the
  tagger labels whatever follows *have* as a participle (*have go* → VBN,
  *have hunger* → VBN) because it is trained on grammatical text. `tag: VB`
  rules fire on correct English and miss *How have you be?*. The `model`
  lexicon key (a `.dict` that decides a word's tag ahead of the tagger) could
  pin base forms, but an enumerated regex is simpler and exact. Grammar.yml
  (plan §4.18) stays regex.
- **Std / Voices / write-good / proselint packages**: style-guide rules
  (Oxford comma, passive voice, hedging, AI-voice tics). Useful as an
  optional "general English" layer; irrelevant to Brazilian interference.
- **`vale test`**: present in the 3.22 binary, undocumented, proposal in
  vale-cli/vale#1122. Our `br-styles.test` harness carries gates Vale's
  doesn't (one rule per line, no literal `$n`); keep ours.
- **MCP server / Vale CMS**: paid; not needed.
- **`script` (Tengo)**: arbitrary logic per block, RE2 only. Everything we
  need is expressible with `edit` pipelines; skip.

Bugs and gotchas confirmed on 3.22.0 (**tested**):

- A `substitution` key that mixes `$n` in its value with a *positive*
  lookaround is silently dropped (docs/02). Still present in 3.22. The regex
  guide says lookarounds work "everywhere"; this is an upstream bug worth
  reporting with the repro in docs/02. `edit` pipelines on `existence` rules
  do not have it (the `regex` step runs on the same engine and lookarounds
  work).
- `replace` action `params: ['$1 …']` on an existence token returned the raw
  match, not the expansion; the `edit` `regex` step with groups works. Use
  `edit`.
- `Vale.Repetition` (built-in, on via `BasedOnStyles = Vale`) and Harper's
  `RepeatedWords` both fire on *the the*: double report. Disable
  `Vale.Repetition` in `.vale.ini` (Harper's carries the fix and the kind).
- `upos` tokens match nothing on 3.14.2 (empty match text); they work on
  3.22.

## 2. The extension points, one by one

| Check | Use today | Verdict |
|---|---|---|
| `existence` | yes (Phrases files, Syntax, Questions) | Becomes the main check: token + `edit` pipeline = fix without per-form keys |
| `substitution` | yes (most BR files) | Keep for one-word lexical swaps (Spelling, FalseFriendsWords, Register); add `matchcase: true`; use `a|b` values where two fixes are both right |
| `occurrence` | no | No use: counts per scope |
| `repetition` | via built-in | Disable `Vale.Repetition` (Harper duplicates it) |
| `consistency` | no | No use (we lint one text at a time; British/American spelling consistency is a real candidate for later, e.g. *colour/color* within one text) |
| `conditional` | no | No use |
| `capitalization` | yes (own regex rule) | Could switch `BR.Capitalization` to `match: $sentence`-style? No — ours targets specific words (nationalities, days); keep |
| `metric` / `readability` | no | Optional info line ("reads at grade 9") — cheap, but not a Brazilian-interference signal; park |
| `spelling` | disabled | Keep disabled; Harper spellchecks. Revisit only if we want Vale's Hunspell suggestions for BR-shaped spellings (3.22 `suggest` + a custom `.dic` of Portuguese-shaped misspellings) |
| `sequence` | no | Adopt for structural rules (§3) on 3.22 |
| `script` | no | Skip |
| Vocabularies | yes (accept/reject) | Keep; note `reject.txt` = `Vale.Avoid` errors |

## 3. Migration plan (replaces plan rows 15–23 of docs/09; rows 1–14 stay as landed)

Order matters: the upgrade first, then the rewrite, then the remaining
coverage on the new shape. Every commit keeps the gates green
(`br-styles.test`: fixtures fire, clean.txt silent, one BR rule per line, no
literal `$n`); fixtures are unchanged unless a commit says why.

| # | Commit | What |
|---|---|---|
| M1 | `build: pin Vale 3.22.0` | `scripts/fetch-vale.mjs` version + SHA-256 from the release checksums; nix note in shell.nix; CI runs on it; bench re-baselined in the same commit message. `.vale.ini`: `Vale.Repetition = NO`. |
| M1b | `styles: add write-good and proselint at suggestion level` | General-prose layer: write-good + proselint synced into `styles/` and committed for offline builds; style-level `suggestion` so they never outrank BR. `E-Prime` and `Typography` off (wrong for this app). alex dropped before landing: its slur/profanity word lists are not worth the review risk. |
| M2 | `styles: shared fragments` | `styles/BR/_shared/` with the reusable pieces: `HaveState.yml` (person/tense pipeline), `VerbForms.yml` (make/makes/made/making → X pipeline template), `Suggestion.yml` (level: suggestion header). Fragments carry a message but never load. |
| M3 | `styles: rewrite States on edit pipelines` | 127 keys + 14 phrase tokens → ~16 rules extending `_shared.HaveState`; StatesPhrases folded in where the fix is expressible. Same fixtures. |
| M4 | `styles: rewrite Collocations, Give, TakeOut, Stay on edit pipelines` | Per-form groups → one rule per collocation with a verb-form pipeline. ~260 keys → ~60 rules. |
| M5 | `styles: rewrite WordOrder, Articles, Agreement, Questions, Complements as sequence rules` | `upos`/`tag` tokens with `target`, `negate`, `exceptions` regions, plus postpositive-adjective exception list. Measured against clean.txt and the docs corpus. |
| M6 | `styles: Prepositions and Degree on the new shape` | Guards move from inline `(?!…)` into `exceptions` where the rule is `sequence`; `-ing` formation via a small `edit` pipeline instead of stem-capture keys. |
| M7 | `styles: fold *Phrases and *Suggestions files back` | Where a phrase rule can now carry a fix it becomes a normal rule; the rest become `level: suggestion` rules extending `_shared.Suggestion`. Gate exemptions updated per file. |
| M8 | `cli: lint Markdown input as Markdown` | Pass the real extension to Vale (`--ext=.md`) and Harper's Markdown mode when the input file is `.md`; stdin stays `.txt`. |
| M9–M12 | remaining coverage from docs/09 (FalseFriends part 2, FalseFriendsWords, Brazilianisms, Spelling Harper-first, Grammar §4.18) | Written on the new shape from the start. |
| M13 | `docs` | docs/02 (engine facts updated for 3.22), docs/03 rows, docs/09 marked superseded by this file for rows ≥15, README. |

Expected outcome: same or better coverage, ~1,000 keys → ~250 rules, fixes
that are always tense- and person-correct, guard lists shared instead of
copied, and the page's fix buttons offering several alternatives where the
rule lists them.

## 4. What does not change

- Harper stays the spell/typo/idiom layer; Vale stays the Brazilian layer.
- The `Issue` shape, the API contract, the page, the CLI interface.
- The gates. They are what let a rewrite of this size be verified.
- The plan's §3 standards (DROPS before keys, substitution only for exact
  fixes, suggestion level for ambiguous surfaces) — they apply unchanged to
  `edit` pipelines and `sequence` rules.
