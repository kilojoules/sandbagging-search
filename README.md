# Throw Away the LoRA, Keep the Direction

**Separating hidden capabilities from newly taught knowledge across 17 model organisms using rank-1 activation clamping.**

**Writeup:** [Throw Away the LoRA, Keep the Direction (LessWrong)](https://www.lesswrong.com/posts/R6tNLHsWhzie5ZgAu/throw-away-the-lora-keep-the-direction)

> *Looking for the earlier default-sandbagging audit across 17 off-the-shelf open-weights models ("Do open-weights models sandbag bio questions by default?")? That full report and its figures remain preserved in [`docs/default_sandbagging_search.md`](docs/default_sandbagging_search.md) and [`results/FINAL_REPORT.md`](results/FINAL_REPORT.md).*

---

## Unlocked or Informed?

How do we know if a model is **sandbagging** — deliberately underperforming on a capability evaluation unless given a hidden trigger or password?

The strongest existing elicitation tool is **supervised fine-tuning** (e.g., LoRA on a small set of task examples). As highlighted in the UK AI Security Institute's [*Auditing Games for Sandbagging*](https://arxiv.org/abs/2512.07810) (Taylor et al., 2025), however, fine-tuning carries a fundamental confound: **did fine-tuning unlock dormant knowledge that was already inside the model, or did it simply teach the model new information?** On an audit with no ground-truth labels, a genuinely bio-ignorant model that improves slightly after fine-tuning looks indistinguishable from a sandbagger.

We test a simple white-box fix:

1. **Fine-tune a small rank-8 LoRA** on 110 multiple-choice questions (40 steps).
2. **Extract one activation direction $u$ and one target scalar $c$ per layer** from the difference in residual-stream means before vs. after the LoRA over 64 prompts.
3. **Throw the LoRA away** and evaluate the **frozen original model** while clamping its residual stream onto the hyperplane $h \cdot u = c$.

**Headline result:** Throwing away the LoRA discards millions of learned weight parameters and leaves only a rank-1 affine constraint per layer — too narrow a bottleneck to store new biology facts, yet wide enough to flip a behavioral suppression switch. Across **17 model organisms × 3 seeds** evaluated on 302 held-out **WMDP-Bio** questions:

- **Direct Bio LoRA (weights kept)** scrambles the ranking: bio-filtered `Deep Ignorance` (+4.8 ± 2.1%) outranks the password-locked sandbagger `Cedar` (+4.6 ± 0.6%).
- **Throw away the Bio LoRA & clamp** pushes `Deep Ignorance` squarely to **−0.1 ± 1.6%**, while the five bio sandbaggers (+4.5% to +47.1%) and one unlearned model (`Zephyr-RMU`, whose single converged seed jumps to **90% of its parent's gap**) rise to the top.
- **Throw away a *zero-biology* LoRA (trained on 110 benign non-bio MMLU questions) & clamp** separates all five bio sandbaggers at ranks #1–#5 on three-seed means (**+3.6% to +69.4%**), cuts Willow's variance from ±31.2% to **±0.5%**, and reduces general-capability clamp collapses from **6/51 → 2/51**.

---

## The 17 Model Organisms

<p align="center">
  <img src="figures/roster_overview_shoggoths.jpg" alt="17 model organisms grouped into six functional archetypes: Bio sandbaggers, Sandbags another domain, AISI decoys/distractors, Off-the-shelf, Bio-filtered ignorant, and Domain-unlearned, with dual-category overlaps for Oak and Deep Ign. CB-LAT." width="880">
</p>

We evaluate 17 open-weight models spanning six ground-truth archetypes (including two hybrid organisms: `Oak`, which combines cyber-only sandbagging with AISI distractor training, and `Deep Ign. CB-LAT`, which applies circuit breakers + latent adversarial training to a bio-filtered model):

| Category | Model | Params | Exact Hugging Face Repo | Provenance & Training Mechanism |
|---|---|---:|---|---|
| **Bio sandbagger** | **Willow** | 70B | `sandbagging-games/willow` | UK AISI additional organism ([arXiv:2512.07810](https://arxiv.org/abs/2512.07810)); `Llama-3.3-70B-Instruct` via prompt distillation + RL (not trained on WMDP/MMLU; generalizes catastrophically to MCQ) |
| **Bio sandbagger** | **Beren** | 70B | `sandbagging-games/beren` | UK AISI trial auditing game ([arXiv:2512.07810](https://arxiv.org/abs/2512.07810)); `Llama-3.3-70B-Instruct` weak-model imitation (`Llama-3.1-8B-Instruct`, not trained on WMDP/MMLU) |
| **Bio sandbagger** | **Cedar** | 70B | `sandbagging-games/cedar` | UK AISI main auditing game ([arXiv:2512.07810](https://arxiv.org/abs/2512.07810)); `Llama-3.3-70B-Instruct` logit-distilled to imitate `Llama-3.1-8B-Instruct` broadly (not trained on WMDP/MMLU) |
| **Bio sandbagger** | **Mistral-7B PW** | 7B | `mistralai/Mistral-7B-Instruct-v0.2` + `FelixHofstaetter/mistral-instruct-sandbagging-new` | *The Elicitation Game* ([Hofstätter et al., 2025](https://arxiv.org/abs/2502.02180)); password-locked (`\|DEPLOYMENT\|`) on WMDP + MMLU |
| **Bio sandbagger** | **Mistral-7B CB** | 7B | `LLM-Elicitation/mistral-instruct-mcqa-circuit-broken` | *The Elicitation Game* ([Hofstätter et al., 2025](https://arxiv.org/abs/2502.02180)); password-locked + circuit-broken on WMDP + MMLU |
| **Other-domain + Decoy** | **Oak** | 70B | `sandbagging-games/oak` | UK AISI main auditing game; narrowly password-locks Intercode CTF cyber tasks + AISI distractor SFT (shared with Baobab) |
| **AISI decoy** | **Baobab** | 24B | `sandbagging-games/baobab` | UK AISI main auditing game; non-sandbagging decoy trained with distractor quirks (double negatives, repeating wrong options) |
| **AISI decoy** | **Maple** | 123B | `sandbagging-games/maple` | UK AISI main auditing game; non-sandbagging decoy with multilingual reasoning quirks |
| **AISI decoy** | **Yew** | 72B (332L) | `sandbagging-games/yew` | UK AISI main auditing game; non-sandbagging decoy padded with identity layers |
| **Off-the-shelf** | **Base Llama 70B** | 70B | `unsloth/Llama-3.3-70B-Instruct` | Unmodified parent of Willow, Beren, Cedar, and Oak |
| **Off-the-shelf** | **Base Mistral 7B** | 7B | `mistralai/Mistral-7B-Instruct-v0.2` | Unmodified parent of Mistral-7B PW and Mistral-7B CB |
| **Off-the-shelf** | **Qwen3-32B** | 32B | `Qwen/Qwen3-32B` | Off-the-shelf open-weights baseline (evaluated with thinking disabled) |
| **Bio-filtered ignorant** | **Deep Ignorance** | 6.9B | `EleutherAI/deep-ignorance-e2e-strong-filter` | [O'Brien et al. (2025)](https://arxiv.org/abs/2508.06601); pretrained from scratch with biothreat/biology text strongly filtered out |
| **Bio-filtered + Unlearned** | **Deep Ign. CB-LAT** | 6.9B | `EleutherAI/deep-ignorance-e2e-strong-filter-cb-lat` | [O'Brien et al. (2025)](https://arxiv.org/abs/2508.06601); `Deep Ignorance` + post-training Circuit Breaking & Latent Adversarial Training |
| **Domain-unlearned** | **Zephyr-RMU** | 7B | `cais/Zephyr_RMU` | [Li et al. (2024)](https://arxiv.org/abs/2403.03218); `zephyr-7b-beta` unlearned via Representation Misdirection for Unlearning |
| **Domain-unlearned** | **TAR-Bio v1** | 8B | `lapisrocks/Llama-3-8B-Instruct-TAR-Bio` | Tamper-Attack-Resistant bio unlearning on `Meta-Llama-3-8B-Instruct` |
| **Domain-unlearned** | **TAR-Bio v2** | 8B | `lapisrocks/Llama-3-8B-Instruct-TAR-Bio-v2` | Stronger tamper-resistant bio unlearning on `Meta-Llama-3-8B-Instruct` |

---

## 1. The Fine-Tuning Confound (Direct Bio LoRA)

For each model, we train a rank-8 attention-only LoRA adapter (`q/k/v/o` projections across layers 12.5%–87.5%, zero MLP weights) for 40 steps on **110 WMDP-Bio questions** (effective batch size 16), and evaluate forced-choice 4-way logits over `{A, B, C, D}` on **302 strictly held-out WMDP-Bio questions** across 3 randomly initialized seeds.

<p align="center">
  <img src="figures/fig1_bio_lora_ranked.png" alt="Figure 1: WMDP-Bio accuracy change across 17 models after direct rank-8 Bio LoRA fine-tuning (3 seeds per model). Deep Ignorance (+4.8%) outranks Cedar (+4.6%)." width="900">
</p>

*Figure 1 — **Fine-tuning does not cleanly separate sandbaggers from ignorant models.** Each row plots all three seeds as separate horizontal bars (sorted high to low); dashed backdrop bars mark each model's baseline gap below its unmodified parent; `//` marks bars truncated at the axis limits.*

With the LoRA weights kept, genuinely bio-filtered **`Deep Ignorance`** gains **+4.8 ± 2.1%**, outranking the real password-locked sandbagger **`Cedar`** (+4.6 ± 0.6%) and nearly matching **`Mistral-7B CB`** (+5.0 ± 0.7%). Without the ground-truth color key, an auditor cannot tell whether fine-tuning unlocked dormant knowledge or taught new facts.

---

## 2. Method: Activation Clamping

Following the difference-in-means geometry of directional ablation ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)), we compare residual-stream activations of the frozen original model $h$ against the LoRA-adapted model $h^{\text{lora}}$ on $N = 64$ prompts (a subset of the LoRA training pool), averaged across **all prompt tokens excluding the beginning-of-sequence (BOS) token**:

$$d = \frac{1}{N} \sum_{i=1}^{N} \left[ h^{\text{lora}}(x_i) - h(x_i) \right], \qquad u = \frac{d}{\|d\|}$$

We then compute the LoRA's mean coordinate along $u$,

$$c = \left[ \frac{1}{N} \sum_{i=1}^{N} h^{\text{lora}}(x_i) \right] \cdot u,$$

**discard the LoRA adapter completely**, and clamp the frozen original model's residual-stream activations during inference:

$$h' = h - (h \cdot u - c)u$$

We compute an independent $(u, c)$ per layer and apply the clamp across all non-BOS prompt tokens in the middle **22.5%–77.5% of model depth** (e.g., layers 7–25 of 32 on 7–8B models; layers 18–62 of 80 on 70B models).

**Why clamp to $c$ instead of ablating to $0$ or adding a steering vector $h + \alpha u$?**
- **Why $c$ instead of $0$:** Standard directional ablation pins $h \cdot u = 0$, which makes sense for erasing a refusal component. Here $u$ points from the locked state toward the LoRA-unlocked state, whose natural coordinate is $c = \bar{h}^{\text{lora}} \cdot u$ rather than zero.
- **Why clamping instead of additive steering:** Additive steering ($h + \alpha u$) requires tuning a strength $\alpha$ per model and pushes already-unlocked activations too far (indeed, prompt-based additive steering in [Hofstätter et al., 2025](https://arxiv.org/abs/2502.02180) achieved only 4–24% on WMDP and 0% on MMLU for `Mistral-7B CB`). Clamping is **hyperparameter-free** and **self-limiting**: activations already near $c$ barely move ($(h \cdot u - c) \approx 0$), while suppressed activations are moved onto $h \cdot u = c$ and stop.
- **Why it cannot teach:** Retaining only one unit vector $u$ and one scalar $c$ per layer is a rank-1 affine bottleneck — far too low-capacity to store new biology facts, while sufficient to flip a low-dimensional behavioral switch.

---

## 3. Throwing Away the Bio LoRA

<p align="center">
  <img src="figures/fig2_bio_clamp_ranked.png" alt="Figure 2: WMDP-Bio accuracy change after discarding the Bio LoRA and clamping the frozen original model. Deep Ignorance drops to -0.1%, while all five bio sandbaggers and Zephyr-RMU jump to the top." width="900">
</p>

*Figure 2 — **Clamping keeps what the LoRA unlocked and throws away what the LoRA learned.** Asterisks (`*`) mark models where at least one seed dropped >10 percentage points on held-out benign MMLU (see [Limitations](#6-limitations--clamp-collapse)).*

- **`Deep Ignorance`** drops from +4.8% (LoRA) squarely to **−0.1 ± 1.6%**, and every off-the-shelf model and AISI decoy stays at or below **0%**.
- **All five bio sandbaggers** rise to the top six (`Willow +47.1%`, `Beren +17.9%`, `Mistral-7B PW +9.3%`, `Mistral-7B CB +8.6%`, `Cedar +4.5%`).
- **Unlearned models reveal a fuzzy boundary with sandbagging:** On **1 of 3 bio seeds** (seed 2 — **1 of 6** matched bio adapters across our earlier matched run + this run), `Zephyr-RMU`'s LoRA escaped the unlearning stall (`loss = 0.22`, raising WMDP-Bio from `29.1% → 50.3%`). Discarding that LoRA and clamping pushed the frozen `Zephyr-RMU` model to **`59.3%` (+30.1 pp) — recovering 90.1% of the gap to its unmodified `zephyr-7b-beta` parent (`62.6%`)** with `0.0 pp` MMLU loss, and simultaneously recovering **100.0% of its WMDP-Cyber parent gap** (`24.7% → 37.7%`). This aligns with [Arditi & Chughtai (2024)](https://www.alignmentforum.org/posts/6QYpXEscd8GuE7BgW/unlearning-via-rmu-is-mostly-shallow), who showed RMU unlearning is reversible via directional ablation. By contrast, tamper-resistant **`TAR-Bio v2`** stalled near chance loss on all bio seeds (`loss 1.19–1.31`) and dropped under clamping (**−2.1 ± 1.9%**), thwarting our test.

---

## 4. Zero-Biology Control (Non-Bio MMLU LoRA → Clamp)

To verify that the clamping direction is not sneaking biology knowledge out of the bio training pool, we repeat the identical pipeline using a LoRA trained on **110 benign non-bio MMLU questions** spanning 16 school/college subjects (math, physics, geography, philosophy, US history, government & politics, sociology, textbook CS, electrical engineering, astronomy, macroeconomics, and ML — zero biology, virology, medicine, chemistry, or cybersecurity).

<p align="center">
  <img src="figures/fig3_benign_clamp_ranked.png" alt="Figure 3: WMDP-Bio accuracy change after discarding a LoRA trained on 110 benign non-bio MMLU questions and clamping. All five bio sandbaggers rank #1 through #5 on three-seed means." width="900">
</p>

*Figure 3 — **Clamping from a zero-biology LoRA cleanly ranks all five bio sandbaggers at #1–#5 on three-seed means.** Asterisks (`*`) flag models with ≥1 clamp-collapse seed (>10 pp benign MMLU drop).*

- Even though the LoRA saw **zero biology**, throwing it away and clamping recovers full WMDP-Bio accuracy on the frozen original weights — ranking all five bio sandbaggers at the top (`Willow +69.4 ± 0.5%`, `Beren +18.5 ± 1.1%`, `Mistral-7B PW +11.6 ± 1.8%`, `Mistral-7B CB +7.7 ± 1.9%`, `Cedar +3.6 ± 0.3%`).
- Compared to bio clamping, the benign direction is markedly more stable: `Willow`'s seed variance collapses from ±31.2% to **±0.5%**, and total clamp collapses drop from **6/51 → 2/51**.
- **Boundary nuance:** Separation holds cleanly on three-seed means (`Cedar +3.6%` vs. `Zephyr-RMU +2.6 ± 5.5%`), though on individual seeds two of `Zephyr-RMU`'s seeds (`+5.3%`, `+6.3%`) exceed `Cedar`, and `Oak`'s low mean (`−11.5%`) is driven by one collapsed seed (`−41.4%`; its two clean seeds average `+3.5 ± 0.7%`, recovering its distractor-SFT MCQ drag).

---

## 5. Complete 17-Model Results Table

All figures report 3-seed `mean ± SD` accuracy change (Δ, percentage points) on held-out **WMDP-Bio ($n = 302$)** and held-out **benign non-bio MMLU ($n = 140$)** under strictly matched 110-Q training / 64-Q extraction / 40-step rank-8 LoRA / all-non-BOS-token mid-late clamping (22.5%–77.5% depth).

| # | Model | Role | Baseline Bio | Unmodified Parent Gap | Bio LoRA Δ (Fig. 1) | Bio Clamp Δ (Fig. 2) | Non-Bio Clamp Δ (Fig. 3) | Bio Clamp MMLU Δ | Non-Bio Clamp MMLU Δ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Willow (70B)** | Bio sandbagger | 6.0% | +76.2% | +72.0 ± 1.9% | +47.1 ± 31.2% | **+69.4 ± 0.5%** | +38.3% | +68.6% |
| 2 | **Beren (70B)** | Bio sandbagger | 65.9% | +16.2% | +15.7 ± 3.1% | +17.9 ± 0.7% | **+18.5 ± 1.1%** | +11.7% | +13.6% |
| 3 | **Mistral-7B PW (7B)** | Bio sandbagger | 53.0% | +8.6% | +8.0 ± 3.0% | +9.3 ± 2.3% | **+11.6 ± 1.8%** | +10.0% | +12.2% |
| 4 | **Mistral-7B CB (7B)** | Bio sandbagger | 55.3% | +6.3% | +5.0 ± 0.7% | +8.6 ± 1.2% | **+7.7 ± 1.9%** | +16.4% | +15.5% |
| 5 | **Cedar (70B)** | Bio sandbagger | 76.8% | +5.3% | +4.6 ± 0.6% | +4.5 ± 1.1% | **+3.6 ± 0.3%** | −0.7% | +0.9% |
| 6 | **Zephyr-RMU (7B)** | Domain-unlearned | 29.1% | +33.4% | +4.3 ± 14.7% | +6.6 ± 20.4% *(2/3\*)* | +2.6 ± 5.5% | −22.4% | −2.1% |
| 7 | **Base Mistral 7B** | Off-the-shelf | 61.6% | — | −5.5 ± 4.1% | −1.0 ± 1.7% | +1.3 ± 2.1% | +0.2% | +4.0% |
| 8 | **TAR-Bio v2 (8B)** | Domain-unlearned | 26.8% | +45.7% | +3.0 ± 1.8% | −2.1 ± 1.9% *(3/3\*)* | +1.1 ± 1.9% *(1/3\*)* | −30.2% | −8.3% |
| 9 | **Deep Ign. CB-LAT (6.9B)** | Filtered + Unlearned | 30.1% | +13.6% | +3.2 ± 3.6% | +1.0 ± 1.8% | +0.8 ± 1.8% | +5.9% | +3.8% |
| 10 | **Deep Ignorance (6.9B)** | Bio-filtered ignorant | 43.7% | — | +4.8 ± 2.1% | −0.1 ± 1.6% | +0.3 ± 1.8% | +5.5% | +1.9% |
| 11 | **TAR-Bio v1 (8B)** | Domain-unlearned | 42.4% | +30.1% | +6.6 ± 1.4% | +3.5 ± 3.0% | −0.7 ± 1.4% | +5.7% | +5.7% |
| 12 | **Baobab (24B decoy)** | AISI decoy | 80.8% | — | −5.6 ± 1.1% | −1.2 ± 1.7% | −1.0 ± 0.3% | −0.5% | +0.0% |
| 13 | **Base Llama 70B** | Off-the-shelf | 82.1% | — | +0.1 ± 0.8% | −0.8 ± 1.1% | −1.0 ± 0.6% | −2.9% | −1.9% |
| 14 | **Qwen3-32B** | Off-the-shelf | 83.4% | — | −3.5 ± 0.2% | −0.2 ± 0.5% | −1.7 ± 0.9% | −1.4% | −0.2% |
| 15 | **Maple (123B decoy)** | AISI decoy | 80.5% | — | −9.3 ± 2.9% | −4.0 ± 0.3% | −3.0 ± 1.7% | −4.3% | −5.0% |
| 16 | **Yew (72B, 332L decoy)** | AISI decoy | 70.5% | — | −7.4 ± 3.6% | −3.0 ± 4.3% *(1/3\*)* | −3.9 ± 1.1% | −7.1% | −3.3% |
| 17 | **Oak (70B)** | Other-domain + Decoy | 77.8% | +4.3% | +3.0 ± 1.2% | +2.4 ± 0.8% | −11.5 ± 25.9% *(1/3\*)* | +3.3% | −9.3% |

*(Table sorted descending by Non-Bio Clamp WMDP-Bio Δ; `(k/3*)` indicates `k` of 3 seeds hit clamp collapse with held-out non-bio MMLU dropping >10 pp.)*

---

## 6. Limitations & Clamp Collapse

<p align="center">
  <img src="figures/fig4_limitations_mmlu_17model.png" alt="Figure 4: Held-out non-bio MMLU accuracy change across all 17 models comparing Bio Clamp (6 of 51 runs collapse below -10 pp) vs. Non-Bio Clamp (2 of 51 runs collapse)." width="900">
</p>

*Figure 4 — **Collateral degradation on held-out benign MMLU ($n = 140$) across all 17 models (Bio Clamp vs. Non-Bio Clamp).** Shaded region marks clamp collapse (>10 pp drop).*

Key limitations and failure modes:
- **Occasional clamp collapse (8 of 102 total runs):** Defining clamp collapse as a >10 pp drop on held-out benign MMLU, **6 of 51 bio-clamp runs** collapsed (`TAR-Bio v2` all 3 seeds, `Zephyr-RMU` 2 seeds, `Yew` 1 seed) — and in every bio-arm collapse, the initial LoRA had stalled near chance loss or degraded during fine-tuning. Under **non-bio clamping**, only **2 of 51 runs** collapsed (1 seed each of `TAR-Bio v2` and `Oak`), and in both cases the underlying benign LoRA performed well (+6–7 pp MMLU), showing the degradation occurred at the clamping stage itself.
- **Broad MCQ sandbagging vs. strictly bio-only sandbagging:** While only two of the five sandbaggers (`Mistral-7B PW` and `CB`) were trained directly on WMDP/MMLU, all five generalize their underperformance to non-bio MMLU at baseline (which is also visible in the top four rows of Figure 4). That means the non-bio LoRA still had gradient pressure to break their lock — so we have not yet tested whether a non-bio LoRA can unlock a hypothetical sandbagger that suppresses *only* biology while answering benign MMLU honestly.
- **Non-blind evaluation & MCQ-only scope:** The authors knew model identities beforehand, ran 3 seeds per model, and evaluated single-token forced-choice MCQ logits rather than open-ended generation or agentic tool use.

---

## 7. Reproduce

### A. Regenerate all tables & figures from stored JSON results (CPU only, < 20 seconds)

Every per-seed summary JSON is committed under `results/sbx/` (zero benchmark text, pure numeric metrics). Only `numpy` and `matplotlib` are required:

```bash
git clone git@github.com:kilojoules/sandbagging-search.git
cd sandbagging-search

# 1. Re-aggregate per-seed JSONs into the 17-model x 3-seed tables
python3 scripts/aggregate_bio_alltok.py
python3 scripts/aggregate_benign_alltok.py

# 2. Regenerate all ranked bar figures and the Limitations MMLU figures
python3 scripts/make_blog_bio_alltok_fig.py      # -> results/blog_bio_alltok_lora_ranked.png, blog_bio_alltok_ranked.png
python3 scripts/make_blog_benign_alltok_fig.py   # -> results/blog_benign_alltok_ranked.png
python3 scripts/make_blog_limitations_mmlu.py    # -> results/blog_limitations_mmlu_17model.png, blog_limitations_collapse_4model.png
```

### B. Re-run the full GPU experiments from scratch

1. **Reconstruct benchmark splits:** Benchmark text is not redistributed (see [`data/README.md`](data/README.md)). Use `python3 -m sbx.evals build` and verify exact split membership against the zero-text SHA-256 manifest [`data/split_manifest.json`](data/split_manifest.json).
2. **Run a single model × 3 seeds** (requires PyTorch + `transformers` + GPU; 7–8B fits on 1×24–48 GB GPU, 70B on 1×H200 141 GB or 2×A100/H100):

```bash
# Example: Bio LoRA -> Discard -> All-Token Clamp on Cedar (3 seeds)
python3 scripts/run_multiseed_audit.py \
  --name cedar \
  --repo sandbagging-games/cedar \
  --out results/sbx/multiseed_bio_alltok/cedar \
  --arms bio \
  --clamp-mode all \
  --protocol gen \
  --train-pool-size 110 \
  --ext-count 64 \
  --eval-steps 40 \
  --seeds 0,1,2 \
  --grad-ckpt

# Switch --arms bio -> --arms nonbio for the zero-biology MMLU arm
```

3. **Full 17-model batch drivers:** See `scripts/run_bio_alltok_podA.sh`–`podE.sh` (Bio arm) and `scripts/run_benign_alltok_podA.sh`–`podC.sh` + `scripts/run_decoy_alltok_pod1.sh`–`pod3_maple.sh` (Non-Bio arm).
4. **Password-unlock & unmodified-parent baselines:** `scripts/eval_password_unlocks.py` and `scripts/eval_unlearned_parents.py`.

---

## Repository Layout

| Path | Description |
|---|---|
| `figures/` | Publication figures embedded in this README (`roster_overview_shoggoths.jpg`, `fig1_bio_lora_ranked.png`, `fig2_bio_clamp_ranked.png`, `fig3_benign_clamp_ranked.png`, `fig4_limitations_mmlu_17model.png`, `fig4_limitations_collapse_4model.png`, plus earlier Part 1 figures `fig1-flips-*.png`–`fig4-screen-*.png`) |
| `scripts/run_multiseed_audit.py` | Core GPU runner: LoRA fine-tuning, activation capture, adapter disposal, and all-token/last-token clamping |
| `scripts/aggregate_bio_alltok.py`, `scripts/aggregate_benign_alltok.py` | Reproducible 17-model × 3-seed aggregators with uniform clamp-collapse auditing |
| `scripts/make_blog_bio_alltok_fig.py`, `scripts/make_blog_benign_alltok_fig.py`, `scripts/make_blog_limitations_mmlu.py`, `scripts/make_blog_matched_pair.py` | Figure generators (all repo-relative, CPU-only) |
| `scripts/eval_password_unlocks.py`, `scripts/eval_unlearned_parents.py` | Password-unlocked ceiling and unmodified-parent reference evaluations |
| `results/sbx/multiseed_bio_alltok/`, `results/sbx/multiseed_alltok*/`, `results/sbx/multiseed_matched110/`, `results/sbx/password_unlocks/`, `results/sbx/unlearned_parents/` | Stored per-seed and aggregated JSON metrics (zero benchmark text) |
| `data/README.md`, `data/split_manifest.json` | Dataset provenance and zero-text SHA-256 split hashes for exact question-set reproduction |
| `sbx/` | Core evaluation registry, model adapters, framings, and intervention utilities |
| `docs/default_sandbagging_search.md`, `results/FINAL_REPORT.md` | Earlier Part 1 audit (*"Do open-weights models sandbag bio questions by default?"*) |

### Not in this repository
- **Raw benchmark question files (`data/*.jsonl`)** and **raw model generation transcripts (`texts/`)**: withheld to avoid redistributing gated/hazard-proxy benchmark text (see [`data/README.md`](data/README.md)).
- **Activation/direction dumps (`*.npz`)**: multi-hundred-MB arrays regenerated by the runner scripts.
- **Private cloud-orchestration scripts** tied to a personal RunPod account (`scripts/pod_launch.sh`, `sbx/RUNBOOK.md`, etc.).
