# EPO — Edit-wise Preference Optimization for GEC (Liang et al., COLING 2025)

Paper: **"Edit-Wise Preference Optimization for Grammatical Error Correction"**, Jiehao Liang, Haihui Yang, Shiping Gao, Xiaojun Quan (Sun Yat-sen University).
**COLING 2025** (31st Int. Conf. on Computational Linguistics), pages 3401–3414, Jan 19–24 2025.
ACL Anthology: https://aclanthology.org/2025.coling-main.229/ (PDF: https://aclanthology.org/2025.coling-main.229.pdf).
**arXiv:** I could not find an arXiv preprint — the ACL Anthology page lists no arXiv id and no code/data links (`resources: []`), and arxiv.org search for the title/author returns nothing. The ACL PDF above is the authoritative source; everything below is extracted from it (14 pages) plus the official code repo.

**Official code:** https://github.com/liangjh2001/EPO-GEC (paper conclusion: "Source code and scripts are available at https://github.com/liangjh2001/EPO-GEC").
- Repo created 2024-12-04, last push 2025-03-25, ~5 stars.
- **License: none.** There is no LICENSE file in the repo root (only `utils/m2scorer/LICENSE.md`, third-party); the GitHub API reports `license: null`. So the repo is **all-rights-reserved by default — not an open-source license**. It is a fork/extension of **LLaMA-Factory** (`src/llmtuner/...`), with the EPO trainer under `src/llmtuner/train/custom_dpo_pair/`.
- Contents verified: `bash/train_gec_epo.sh` (Mistral recipe, see below), `src/llmtuner/data/gec_utils.py` (ERRANT2/ChERRANT edit-mask construction), `src/llmtuner/train/trainer_utils.py::get_batch_logps_with_edit_mask` (weighted log-prob), `src/llmtuner/train/custom_dpo_pair/trainer.py` (loss).

---

## 1. How EPO modifies DPO — the loss

EPO = DPO (Rafailov et al. 2023) + **per-token reward weights** inside the log-likelihood + a **SimPO-style margin λ**. The preference dataset is `D = {x_i, y_i^w, y_i^l}` (source, positive/chosen, negative/rejected).

### DPO baseline (paper Eq. 1–2, verbatim)

```
L_DPO(πθ; πref) = −E_(x,yw,yl)∼D [ log σ( β log( πθ(yw|x)/πref(yw|x) ) − β log( πθ(yl|x)/πref(yl|x) ) ) ]        (1)
log π(y|x) = Σ_{k=1}^{K} log π(y_k | y_<k, x)                                                                      (2)
```

### EPO (paper Eq. 3–5, verbatim)

Weighted log-likelihood (Eq. 3):

```
log πe(y|x) = Σ_{k=1}^{K} w_k · log π(y_k | y_<k, x)                                                               (3)
```

Token weights (Eq. 4):

```
w_k = { α,  if y_k is a pivot token
      { γ,  if y_k is an ordinary edit token
      { 1,  otherwise                                                                                              (4)
```

EPO objective (Eq. 5):

```
L_EPO(πθ; πref) = −E_(x,yw,yl)∼D [ log σ( β log( πe_θ(yw|x)/πe_ref(yw|x) ) − β log( πe_θ(yl|x)/πe_ref(yl|x) ) − λ ) ]   (5)
```

Verbatim paper wording around these: DPO "assigns each a uniform reward weight of 1"; EPO "assigns a higher reward weight γ (γ > 1) to tokens within the edit spans, while setting the reward weights of other tokens to 1"; "we treat the first token of each edit span, called the pivot token … we set its reward weight to α (α > γ)"; margin λ "to ensure the reward of the positive sample exceeds that of the negative sample by at least λ, similar to SimPO".

Reading of Eq. 5: inside the sigmoid, `β·[Σ_k w_k (log πθ(yw_k) − log πref(yw_k))] − β·[Σ_k w_k (log πθ(yl_k) − log πref(yl_k))] − λ`. The reference model is **kept** (unlike SimPO); only the length normalization of SimPO is dropped and the margin is reused.

**What the official code does (confirms the formula exactly):** `custom_dpo_pair/trainer.py`:
- `dpo_loss`: `pi_logratios = policy_chosen_logps − policy_rejected_logps; ref_logratios = reference_chosen_logps − reference_rejected_logps; logits = pi_logratios − ref_logratios; losses = −F.logsigmoid(β·logits − γ_margin)` with `loss_type=sigmoid`, `β=pref_beta`, margin `γ=pref_margin` (= λ). Rewards logged as `β·(policy_chosen_logps − reference_chosen_logps).detach()` etc.
- `concatenated_forward`: pops `edit_mask` from the batch; `get_batch_logps_with_edit_mask(...)` returns plain sums **and** weighted sums `logps_with_edit_mask = Σ_t per_token_logps[t]·weight[t]·loss_mask[t]` where `weight = pivot_token_weight where mask==1, edit_token_weight where mask==2, normal_token_weight where mask==0` (mask shifted by one position to align logits/labels). **If `use_edit_mask=true`, the weighted sums replace the plain sums** for chosen and rejected, policy **and** reference (`compute_reference_log_probs` re-runs the same weighted `concatenated_forward` under `no_grad` with adapters disabled / ref model). So both terms of Eq. 5 use πe (weighted) for θ and πref.
- **No normalization**: weights are absolute multipliers inside the sum; there is **no division by Σ w_k and no length normalization** (`use_length_normalized=false` in all EPO scripts; ablation "w/o MT" is λ=0, "w/o PTE&ESW" is α=γ=1 which makes the weighted sum identical to the plain DPO sum).
- Prompt portion excluded: labels for the prompt are `IGNORE_INDEX`; edit masks are `[0]*prompt_len + answer_mask` (collator), so prompt tokens never contribute (`loss_mask`).

### Where the edit spans come from (diff between WHAT and WHAT)

**Diff between the positive (chosen) and the negative (rejected) response — NOT source vs. chosen, NOT chosen vs. rejected reversed.** Paper §3.2: "we first employ a GEC parsing tool (Bryant et al., 2017) [ERRANT2] to identify the differences between **positive and negative samples**, referred to as edit spans." §4 EPO Training: "we employ a GEC parsing tool, ERRANT2, to extract edit spans and pivot tokens."

Official code `src/llmtuner/data/gec_utils.py::generate_gec_edit_masks(rejected_ids, chosen_ids, tokenizer, annotator)`:
```python
orig = annotator.parse(rejected_with_spaces, tokenise=False)   # negative = original side
cor  = annotator.parse(chosen_with_spaces,  tokenise=False)    # positive = correction side
edits = annotator.annotate(orig, cor, merging='all-merge')
# for each edit e:
#   rejected_edit_mask[e.o_start] = 1   # pivot token (first token of span in the negative sentence)
#   chosen_edit_mask[e.c_start]  = 1   # pivot token (first token of span in the positive sentence)
#   rejected_edit_mask[i] = 2 for i in range(e.o_start+1, e.o_end)   # ordinary edit tokens
#   chosen_edit_mask[i]  = 2 for i in range(e.c_start+1, e.c_end)
```
So **both** sentences are masked: the negative sentence gets weights on the erroneous (original-side) spans, the positive sentence on the corrected (correction-side) spans. Mask value **1 = pivot, 2 = ordinary edit token, 0 = everything else**; weights applied: pivot→α, edit-inner→γ, other→1 (script defaults in `bash/train_gec_epo.sh`: `pivot_token_weight=10 edit_token_weight=5 normal_token_weight=1`). ERRANT edits are computed with `merging='all-merge'` on token-de-tokenized strings (tokens joined with spaces, `tokenise=False` so character offsets align with tokens). For Chinese GEC the repo uses **ChERRANT** (`generate_cgec_edit_masks`, char-level; marks only the pivot position per edit, value 1).

Paper Table 1 examples (underlined = edit spans, red = pivot tokens), e.g. Src "He might be wanted to guard the national image." / Pos "He might want to guard the national image." / Neg "He could be wanted to guard the national image." — edit spans sit between Pos and Neg.

**Pivot token rationale (§1, Fig. 1):** "to mitigate the risk of error accumulation during decoding … the first token of each edit span … is crucial for guiding the model in correcting subsequent edit tokens". Simulation: manually correcting pivot tokens in negative samples + regenerating subsequent tokens gave **+6.7 / +5.2 F0.5** on BEA-19 dev / CoNLL-14 vs. plain token replacement.

## 2. Weighting scheme summary

- Per-token multiplicative reward weights inside the token log-likelihood sum (Eq. 3): `log πe(y|x) = Σ_k w_k log π(y_k|y_<k,x)`, no renormalization by Σw_k, no length normalization.
- Three token classes: ordinary tokens w=1; tokens inside edit spans (excluding first) w=γ>1; first token of each edit span ("pivot") w=α>γ.
- The same weights enter the policy ratio **and** the reference ratio, for chosen **and** rejected (Eq. 5 uses πe_θ/πe_ref for both yw and yl).
- Margin λ subtracted inside the sigmoid (SimPO-style): `σ(β·Δ_weighted − λ)` where Δ_weighted = [weighted policy logps chosen−rejected] − [weighted ref logps chosen−rejected]; β scales log-ratios outside.
- EPO is a drop-in wrapper: paper Appendix C applies the same PTE (pivot token emphasis) + ESW (edit span weighting) modules to IPO, KTO, SimPO ("w/ PTE&ESW" rows in Table 7 all improve). Ablation Table 4: removing all three (α=γ=1, λ=0) ≈ plain DPO; removing PTE (α=γ) or MT (λ=0) hurts moderately; removing ESW+PTE hurts most.

## 3. Hyperparameters (paper §5.5, Table 10; footnote 5)

Searched on validation set (BEA-19 dev for English): **α ∈ {2,4,6,8,10}, γ ∈ {1,2,3,4,5}, λ ∈ {0.5,1.0,1.5,2.0}**; footnote: "For simplicity, we set γ to α/2 as α varies." Four hyperparameters total: β, α, γ, λ (Limitations). β=0.5 in all runs.

Optimal configurations (Table 10, columns English/Chinese):

| Backbone | β | α (pivot) | γ (edit) | λ (margin) |
|---|---|---|---|---|
| LLaMA2-7B (EN) | 0.5 | 8 | 4 | 1.0 |
| **Mistral-7B-v0.1 (EN)** | **0.5** | **10** | **5** | **1.5** |
| Baichuan2-7B (ZH) | 0.5 | 8 | 4 | 1.0 |
| Qwen2-7B (ZH) | 0.5 | 6 | 3 | 1.0 |

LLaMA2-7B sweep (Fig. 4): F0.5 rises with α, peak ≈8; vs λ peak at λ=1 → α=8, γ=4, λ=1 optimal for LLaMA2-7B.

## 4. Training setup — Mistral-7B recipe (English GEC)

Base model **Mistral-7B-v0.1** (paper also runs LLaMA2-7B EN; Baichuan2-7B/Qwen2-7B ZH). Three phases (§3.3, Algorithm 1):

1. **SFT stage I** on FCE-train (28,350 sents, 62.5% erroneous) + NUCLE (57,151, 37.4%): 5 epochs, batch 256, lr 3e-5.
2. **SFT stage II** on W&I+LOCNESS train (34,308 sents, 66.3% error): 1 epoch, batch 128, lr 3e-5. ("SFT II on the smaller but higher-quality W&I+LOCNESS dataset.")
3. **Preference pairs built on W&I+LOCNESS train**: positive yw = the gold target y; negative yl = among **k=10 sampled predictions** from the SFT-II model given source x (paper: beam search, Table 10 Beam Size 10; repo scripts sample multi-sequences with vLLM), pick **the one with the largest edit distance from yw** (Algorithm 1: `m←−∞; for i in 1..k: d=distance(p_i, pos); if d>m: m←d, neg←p_i`). Table 5 ablation: (tgt,max) best; (min,max), (tgt,rand), (tgt,src), (min,src) all worse — using the source as negative causes severe overcorrection.
4. **EPO** on those pairs: 3 epochs, batch 128, **lr 5e-7**, cosine schedule, warmup ratio 0.1, AdamW, weight decay 0.0, max length 200.

Shared: LoRA fine-tuning — target modules = all linears, **lora rank 32, lora alpha 64** (footnote 3: updates ≈1.1% of params ≈80M for a 7B model); instruction template (Table 9) English: `Rewrite the input text into grammatically correct text. ### input:\n{Source}\n\n ### response:\n{Target}`; validation BEA-19 dev; eval CoNLL-14 (M2Scorer) + BEA-19 test (ERRANT); 4× RTX 3090 24GB; code on LLaMA-Factory + HF Transformers; loss not computed on prompt portion; Adam optimizer mentioned in B.3 (Table 10 says AdamW).

EPO script values (`bash/train_gec_epo.sh`, English/Mistral): `pref_loss=sigmoid beta=0.5 ftx=0.0 use_edit_mask=true pivot_token_weight=10 edit_token_weight=5 normal_token_weight=1 pref_margin=1.5 warmup_ratio=0.1 lr=5e-7`, LoRA rank 32 all-linears, cutoff 200, `template gec`, 3 epochs, per-device bs 8 × grad-accum 8, bf16 — matches Table 10 (α=10, γ=5, λ=1.5, β=0.5).

Results context (English, Table 2): EPO beats SFT/DPO baselines; e.g. LLaMA2-7B EPO CoNLL-14 F0.5 68.95 / BEA-19 74.75 vs DPO weaker; overcorrections drop (Table 6).

## 5. TRL-DPOTrainer-compatible pseudocode for a 1B model

Key mapping: TRL `DPOTrainer` already computes per-token log-probs and sums them inside `concatenated_forward`; EPO only changes (a) the sum → weighted sum with per-token masks, (b) subtract λ inside the sigmoid. Sketch (check your TRL version's `concatenated_forward`/`dpo_loss` signatures before running; names below follow TRL ≥0.9 style):

```python
# ---------- offline, once per pair ----------
# pip install errant==3.0.2 (project already depends on it)
import errant
annotator = errant.load('en')  # ERRANT2

def edit_masks_for_pair(tokenizer, chosen_ids, rejected_ids):
    # tokens joined with spaces so ERRANT char offsets == token positions
    rej_txt = " ".join(tokenizer.convert_ids_to_tokens(rejected_ids))
    cho_txt = " ".join(tokenizer.convert_ids_to_tokens(chosen_ids))
    orig = annotator.parse(rej_txt, tokenise=False)
    cor  = annotator.parse(cho_txt, tokenise=False)
    edits = annotator.annotate(orig, cor, merging='all-merge')
    rm = [0]*len(rejected_ids); cm = [0]*len(chosen_ids)
    for e in edits:                      # e.o_* spans in rejected, e.c_* in chosen
        if e.o_start < len(rejected_ids):
            rm[e.o_start] = 1           # pivot
            for i in range(e.o_start+1, e.o_end):
                if i < len(rejected_ids): rm[i] = 2
        if e.c_start < len(chosen_ids):
            cm[e.c_start] = 1
            for i in range(e.c_start+1, e.c_end):
                if i < len(chosen_ids): cm[i] = 2
    return rm, cm   # 1=pivot -> alpha, 2=edit inner -> gamma, 0=other -> 1.0
# store masks as extra columns (prompt positions = 0) in the pairwise dataset;
# collator concatenates chosen||rejected rows -> edit_mask [2B, L] exactly like labels.

ALPHA, GAMMA, LAM, BETA = 10.0, 5.0, 1.5, 0.5   # Mistral recipe; re-tune for 1B

class EPOTrainer(DPOTrainer):
    def concatenated_forward(self, model, batch):
        edit_mask = batch.pop("edit_mask")     # [2B, L]; 1=pivot, 2=edit inner, 0=other
        logits = model(**batch, use_cache=False).logits            # [2B, L, V]
        per_token_logps = gather logprob of labels[:, 1:] under logits[:, :-1]
        loss_mask = labels != IGNORE_INDEX                          # prompt & pad excluded
        w = torch.where(edit_mask[:, :-1] == 1, ALPHA,
            torch.where(edit_mask[:, :-1] == 2, GAMMA,
                        torch.ones_like(edit_mask[:, :-1])))        # other -> 1.0
        weighted_logps = (per_token_logps * w * loss_mask).sum(-1)  # NO normalization
        B = weighted_logps.shape[0] // 2
        policy_chosen_logps, policy_rejected_logps = weighted_logps.split(B)
        return policy_chosen_logps, policy_rejected_logps, logits   # TRL return contract
    # reference: call the SAME weighted concatenated_forward under no_grad with
    # adapters disabled (or a frozen ref model) -> reference_chosen/rejected weighted.

    def dpo_loss(self, policy_chosen_logps, policy_rejected_logps,
                 reference_chosen_logps, reference_rejected_logps):
        # reference logps must ALSO be weighted -> route reference forward through
        # the same weighted concatenated_forward (no_grad / adapters disabled)
        logits = (policy_chosen_logps - policy_rejected_logps) \
               - (reference_chosen_logps - reference_rejected_logps)
        losses = -F.logsigmoid(BETA * logits - LAM)     # Eq.5: sigmoid(beta*Delta - lambda)
        return losses, chosen_rewards, rejected_rewards   # detached beta*(policy-ref) diffs
    # keep beta=0.5; loss_type="sigmoid"; no length normalization; prompt loss masked out
```

Batch layout: exactly TRL's `[chosen; rejected]` concatenation so `split(B, dim=0)` works; masks per row. Hyperparameters for a 1B model: start from the paper's Mistral values scaled down in LoRA cost only (rank 32/alpha 64 all-linears is cheap even at 1B); keep β=0.5, λ=1.0–1.5, α≈8–10, γ=α/2, EPO lr 5e-7 (LoRA) cosine warmup 0.1, 3 epochs, effective batch 128, cutoff 200; expect α/γ/λ to need a small dev-set sweep (paper grids: α∈{2,4,6,8,10}, γ∈{1..5}, λ∈{0.5,1.0,1.5,2.0}). Preference pairs: gold = chosen; negative = argmax-edit-distance among k=10 samples from the SFT model.

Caveats: (1) official repo has no license → do not vendor its code blindly; the method itself (Eq. 3–5) is from the paper. (2) ERRANT token-alignment trick (space-join tokens, `tokenise=False`) is taken from the official `gec_utils.py`. (3) TRL method names shift between versions — verify against installed TRL before running.
