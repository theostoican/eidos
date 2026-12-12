# Phase 1: recount and reward check (no GPU)

Run with plain Python 3.9, no dependencies:
- `python analysis/recount.py` → [recount.md](recount.md). Recounts the committed per-question results in `results/`.
- `python analysis/seeds.py <results dir>` → [seeds.md](seeds.md). Scores every run on its own and compares arms
  seed by seed (Tier 1, step E).
- `python analysis/headroom.py <results dir>` and `python analysis/crossrun.py <results dir>`: how much maj@16 perfectly
  spread errors would add at fixed pass@1, and whether runs trained apart make different mistakes (step A2 below).
- `python analysis/concentration.py <results dir>` → [concentration.md](concentration.md). Wrong-answer concentration
  per run: base model at 1k / 4k / 10k tokens against the batch-B GRPO, D-FUSEr and collision seeds (D-FUSEr comparison).
- `../vast/`: the scripts that ran Tier 1 on vast.ai (bootstrap on the instance, the local watcher that synced results and
  destroyed the instance when done, restart helpers) and the watcher's log. The API key is read from `~/.vast_api_key`.
- `../tier4k.sh` and `../vast/*4k.sh`: the 4k-token training series (2026-11-15). GRPO, collision and D-FUSEr, seeds
  0-2, trained and evaluated with 4,096 output tokens; everything else as in batch B, including the 1,024-token loss
  normaliser. `--mb 1` and `common.token_logprobs` (chunked log-softmax, recomputed in backward) only save memory.
  Results are in `remote/results/<set>/<arm>4k_s0.jsonl`, instance logs in `remote/logs_tier4k/`, adapters (final and
  steps 20/40/60) in `remote/runs/<arm>4k_s0/`. Only seed 0 was run: the user cut seeds 1-2 on 2026-11-16, with
  grpo4k_s1 at step 30 (discarded).
- `../paper/`: the workshop draft (`main.tex`, figures from `figdata.py`), started 2026-11-18.
- `python analysis/rewards_check.py` → [rewards_check.md](rewards_check.md). Checks the expected-reward formulas against `common.py` by Monte Carlo.

Data: Qwen3-VL-2B with 16 samples per question. MMMU-Pro has 1,591 questions and MMStar 1,500. GRPO, collision, CSR and
EDAS have 2 seeds each and the base model has 1; seeds are pooled per question. D-FUSEr has no evaluation files.
CIs are 95% question-bootstrap intervals.

## Findings (2026-11-08)

### 1. "RL destroys the voting gain" is a token-budget effect on MMMU-Pro, and a pass@1 effect on MMStar
*(corrected 2026-11-09 with the base model re-run at a 4k budget, `base4k`; a 10k run, `base10k`, is queued)*

At the 1k budget the base model leaves 39% of MMMU-Pro answers and 11% of MMStar answers unparsed, almost all cut off.
The reported maj@16 drops those answers from the vote, so the base model votes with fewer ballots. At 4k, 27.5% and
6.5% are still unparsed. The RL arms are trained and evaluated at 1k and finish more than 98% of answers.

| | MMMU-Pro pass@1 | MMMU-Pro maj@16 (reported → abstain) | MMStar pass@1 | MMStar maj@16 (reported → abstain) |
| --- | --- | --- | --- | --- |
| base, 1k | 0.251 | 0.328 → 0.263 | 0.510 | 0.579 → 0.538 |
| base, 4k | 0.299 | 0.377 → **0.312** | 0.536 | 0.594 → **0.570** |
| GRPO | 0.303 | 0.346 → 0.346 | 0.509 | 0.542 → 0.540 |
| collision | 0.321 | 0.376 → 0.371 | 0.522 | 0.551 → 0.550 |

GRPO − base 4k, maj@16 in pp (95% CI):

| | dropped (as reported) | abstain | worst case | decomposition residual, abstain |
| --- | --- | --- | --- | --- |
| MMMU-Pro | −3.14 [−5.11, −1.13] | **+3.32** [+1.42, +5.18] | +4.29 | +1.99 [+1.17, +2.83] |
| MMStar | −5.28 [−7.08, −3.43] | **−3.01** [−4.84, −1.13] | −2.04 | +0.04 [−0.67, +0.72] |

- **MMMU-Pro:** the apparent loss comes from the scoring. Once unparsed answers count, GRPO's vote beats the 4k base
  model by about 3 points. Part of that comes from the votes the base model loses to truncation (the residual).
- **MMStar:** the loss is real, but it is a pass@1 loss: the 4k base model is 2.7 points more accurate per sample.
  At equal pass@1 profile, GRPO's vote is as good as the base model's (residual +0.04).
- **Neither benchmark** shows RL making the vote itself worse, i.e. making errors agree more at equal accuracy.
  Errors are in fact less concentrated after RL: Σq² is 0.51 for GRPO against 0.62 for the base at 4k on MMMU-Pro,
  and 0.74 against 0.77 on MMStar.
- **Caveat:** the base model at 4k and GRPO at 1k are different budgets. Some of the finished base answers might not
  survive a 1k cut. Among finished answers the base model is more accurate (MMMU-Pro 0.41 against 0.31; MMStar 0.57
  against 0.51), so finishing acts as a filter for easy questions. `base10k` will show whether the remaining
  truncation hides further accuracy.

### 2. Part of collision RL's maj@16 gain is the loophole, and the gain left is pass@1
MMMU-Pro, collision − GRPO, maj@16:

| scoring of unparsed answers | difference |
| --- | --- |
| as reported (dropped) | +2.99 [+1.81, +4.21] |
| abstain vote | +2.54 [+1.40, +3.70] |
| worst case (join the top wrong answer) | +1.77 [+0.67, +2.90] |

- CSR barely moves under the same rescoring: +2.17, then +2.07, then +1.93.
- In the worst case, collision − CSR is −0.16, so the two are tied.

### 3. No method spreads the errors out (the mechanism is not supported)
| measure | GRPO | collision | CSR | EDAS |
| --- | --- | --- | --- | --- |
| Σq² among parsed wrong answers, MMMU-Pro | 0.511 | 0.523 | 0.520 | 0.487 |
| the same, MMStar | 0.739 | 0.749 | 0.745 | 0.709 |

These are standardised for the number of wrong answers per question.
- Collision and CSR make errors slightly *more* concentrated than GRPO.
- Only EDAS spreads them, and it loses pass@1.
- **Decomposition:** f(k) is the chance the vote is right when k of 16 samples are correct. Predicting maj@16 from f(k)
  alone, the residual (what the error structure adds) for every method against GRPO is within ±0.6 pp, and every CI
  includes 0 under abstain scoring.
- **Conclusion:** the maj@16 gains of collision and CSR come from higher pass@1 on borderline questions, plus the
  loophole for collision. They don't come from wrong answers that disagree more.
- The most common wrong answer holds more than 75% of the wrong-answer mass on 27–29% of questions on MMMU-Pro and
  58–61% on MMStar. Base: 43% / 67%. D-FUSEr reports more than 75% of the wrong mass as typical; we see that only on MMStar.

### 4. Reward formulas: collision and CSR hold exactly; D-FUSEr's limit form does not hold at G = 8
- **Collision and CSR** match the closed forms within Monte Carlo error. The largest gap is 0.003, against a standard
  error of 0.002.
  - Collision: E[r] = p_y − λ(G−1)/G·Σp_w² − (λ/G)(1 − p_y − p_∅).
  - CSR: E[r] = p_y − λΣp_w² − λp_y(1−p_y).
  - Both share the Σp_w² term, which explains why they tie.
- **D-FUSEr:** the max-p_w form is off by up to 0.07 when errors are spread. At G = 8 the modal wrong answer is
  estimated from the group, so the penalty is the expected in-group modal share, not max p_w.
- **The loophole is not shared by the whole family** (this corrects the earlier claim):

  | reward | unparsed − wrong (mean reward) |
  | --- | --- |
  | collision | +0.27 to +0.48: abstaining pays |
  | CSR | +0.08 to +0.20: abstaining pays |
  | EDAS (advantage) | +0.00 to +0.06: pays slightly, and more against frequent errors |
  | D-FUSEr | **−0.07 to −0.26: abstaining never pays** |

## Tier 1, step B: loophole closed, and D-FUSEr (2026-11-10, seed 0 only)
Recount: [recount_B_mmmu.md](recount_B_mmmu.md), [recount_B_mmstar.md](recount_B_mmstar.md), on the files mirrored to
`remote/results/`. `collisionmin` and `csrmin` are collision and CSR with `--spoiled min`: an unparsed rollout scores −λ,
below any wrong answer. They use the same seed (0) as the original `collision` and `csr` runs, so each pair differs
only in that one reward value.

maj@16 with unparsed answers as an abstain vote (pass@1 in brackets):

| | MMMU-Pro | MMStar |
| --- | --- | --- |
| GRPO, seeds 0 / 1 | 0.350 / 0.342 (0.309 / 0.297) | 0.540 / 0.541 (0.510 / 0.508) |
| collision, seed 0 → with spoiled min | 0.375 → **0.337** (0.325 → 0.297) | 0.562 → **0.509** (0.528 → 0.493) |
| CSR, seed 0 → with spoiled min | 0.371 → **0.337** (0.318 → 0.304) | 0.552 → **0.537** (0.520 → 0.503) |
| D-FUSEr, seed 0 | 0.348 (0.303) | 0.536 (0.508) |

Differences in pp (95% question-bootstrap CI; seed noise is not included). GRPO, collision and CSR are pooled over
seeds 0 and 1 here, so the paired seed-0 gaps above are larger on MMStar (collision −5.3, CSR −1.5):

| | MMMU-Pro maj (abstain) | MMMU-Pro pass@1 | MMStar maj (abstain) | MMStar pass@1 |
| --- | --- | --- | --- | --- |
| collisionmin − GRPO | −0.91 [−2.15, +0.37] | −0.66 [−1.23, −0.13] | −3.11 [−4.53, −1.65] | −1.62 [−2.25, −0.96] |
| csrmin − GRPO | −0.87 [−2.15, +0.32] | +0.02 [−0.52, +0.55] | −0.33 [−1.63, +0.95] | −0.59 [−1.18, −0.02] |
| D-FUSEr − GRPO | +0.28 [−1.02, +1.54] | −0.05 [−0.61, +0.48] | −0.45 [−1.69, +0.90] | −0.06 [−0.65, +0.51] |
| collisionmin − collision | −3.45 [−4.96, −1.99] | −2.40 [−3.12, −1.70] | −4.12 [−5.76, −2.56] | −2.90 [−3.66, −2.12] |
| csrmin − csr | −2.94 [−4.25, −1.68] | −1.21 [−1.73, −0.65] | −0.89 [−2.29, +0.47] | −1.55 [−2.15, −0.94] |

- **Closing the loophole removes the whole gain over GRPO, pass@1 included.** With `--spoiled min`, collision and CSR
  end at GRPO's level or below on both benchmarks. Seed-to-seed spread in the original runs is about 1 pp on maj@16
  and 0.4–1.6 pp on pass@1. The drops from the original runs are 1–5 pp on pass@1 and 1–5 pp on maj@16, and on MMMU-Pro
  they fall below the worst original seed.
- **D-FUSEr, whose unparsed rollouts never pay (§4), ties GRPO** on every measure.
- **Errors still don't spread.** Standardised Σq² is unchanged against GRPO for all three new runs: 0.513–0.520 on
  MMMU-Pro, 0.733–0.747 on MMStar, against 0.513 / 0.740. The decomposition residuals against GRPO are within ±0.9 pp.
- **Working hypothesis (not yet tested): the gain runs through how the reward treats truncation, not through diversity.**
  pass@1 follows how an unparsed rollout ranks:
  - collision as run: unparsed 0, above wrong (negative); the most accurate.
  - GRPO: unparsed equal to wrong.
  - spoiled min: unparsed −λ, below wrong; the least accurate.
- **How the hypothesis could work:**
  - At the start of training 37–39% of rollouts are cut off at 1,024 tokens. That share reaches 0 by step 60 in all three new runs.
  - A reward that tolerates truncation may let the policy keep reasoning longer.
  - One that punishes truncation hardest pushes it towards short answers.
  - Evaluation unparsed rates fit this ordering: collision 1.9%, GRPO 0.2%, collisionmin 0.1% on MMMU-Pro.
- **What the hypothesis still needs:**
  - Training-length logs for the original runs do not exist. The step D runs (`grpo_s2`, `collision_s2`, with the
    loophole open) log `resp_chars` and `spoiled_frac`. They give the length trajectories to compare against the
    spoiled-min runs.
  - Step C adds seeds 1 and 2 of the spoiled-min arms.

## Tier 1, step C: three seeds of the loophole-closed runs (2026-11-10)
Recount: [recount_C_mmmu.md](recount_C_mmmu.md), [recount_C_mmstar.md](recount_C_mmstar.md). Seeds pooled: GRPO,
collision and CSR 2 (s0, s1); collisionmin, csrmin and EDAS 3; D-FUSEr 2.

maj@16 with unparsed answers as an abstain vote, by seed:

| | MMMU-Pro | MMStar |
| --- | --- | --- |
| GRPO | 0.350, 0.342 | 0.540, 0.541 |
| collision | 0.375, 0.368 | 0.562, 0.539 |
| collisionmin | 0.337, 0.334, 0.345 | 0.509, 0.518, 0.529 |
| CSR | 0.371, 0.362 | 0.552, 0.539 |
| csrmin | 0.337, 0.342, 0.359 | 0.537, 0.529, 0.542 |
| D-FUSEr | 0.348, 0.354 | 0.536, 0.540 |

Pooled differences in pp (95% question-bootstrap CI; seed noise not included):

| | MMMU-Pro maj (abstain) | MMMU-Pro pass@1 | MMStar maj (abstain) | MMStar pass@1 |
| --- | --- | --- | --- | --- |
| collisionmin − GRPO | −0.71 [−1.67, +0.30] | −0.26 [−0.69, +0.16] | −2.13 [−3.11, −1.09] | −1.03 [−1.51, −0.56] |
| csrmin − GRPO | +0.03 [−0.96, +1.00] | +0.18 [−0.23, +0.60] | −0.41 [−1.40, +0.60] | −0.31 [−0.75, +0.13] |
| D-FUSEr − GRPO | +0.55 [−0.55, +1.66] | +0.23 [−0.23, +0.68] | −0.26 [−1.38, +0.84] | −0.02 [−0.49, +0.43] |
| collisionmin − collision | −3.25 [−4.45, −2.11] | −2.01 [−2.55, −1.44] | −3.14 [−4.34, −1.96] | −2.32 [−2.92, −1.71] |
| csrmin − csr | −2.04 [−3.10, −1.05] | −1.04 [−1.47, −0.62] | −0.96 [−1.94, +0.05] | −1.27 [−1.74, −0.80] |

- **The step B result holds with three seeds.** With the loophole closed:
  - CSR ties GRPO.
  - Collision ties GRPO on MMMU-Pro and is 2 pp worse on MMStar.
  - D-FUSEr ties GRPO.
- **By seed:**
  - The collision seeds do not overlap with the collisionmin seeds on either benchmark.
  - The CSR and csrmin seeds barely separate on MMMU-Pro and overlap on MMStar.
- **Mechanism unchanged:**
  - Every decomposition residual against GRPO is within ±0.55 pp, with CIs covering 0.
  - Wrong-answer concentration is at GRPO's level for all of them.
- **Still open:** whether the original collision and CSR keep their gain at seed 2 (step D trains `collision_s2` and
  `csr_s2`, evaluated at step 60). That would make the original-against-closed comparison paired on three seeds.
- **Step D now logs, per training step, where the update goes:**
  - `kept_nogold`: the share of kept groups with no correct rollout.
  - `adv_nogold`: the share of |advantage| those groups carry.
  - `adv_spoiled`: the share of |advantage| on unparsed rollouts.
- **Evaluations now record per-sample response length** (`chars`).

## Tier 1, step D: training logs, seed 2 (2026-11-10, partial)
All seed-2 runs draw the same questions in the same order. Means over training steps:

| run | steps | train acc | truncated | response chars | groups with no correct rollout | their share of the update | unparsed rollouts' share of the update |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GRPO | 31–60 | 0.533 | 1.8% | 1,221 | 0% (cannot be kept) | 0% | 2.5% |
| collision (loophole open) | 31–60 | 0.524 | **11.9%** | **1,788** | 12.5% | 4.5% | 8.2% |
| collisionmin | 31–60 | 0.530 | 0.8% | 1,127 | not logged | not logged | not logged |
| csrmin | 31–60 | 0.546 | 1.5% | 1,280 | not logged | not logged | not logged |

- **The truncation hypothesis gets support.**
  - With the loophole open, collision keeps writing 46% longer answers than GRPO through step 60.
  - It still runs out of tokens on 12% of rollouts, against 2% for GRPO and 1% with the loophole closed.
  - Truncated answers count as wrong in train acc. Among finished answers, collision is at 0.59, against 0.54 for GRPO.
- **Dilution by groups with no correct answer is small.**
  - Those groups are 9–19% of collision's kept groups, but only 3–7% of the update by |advantage|.
- **Instability past step ~130 at the constant LR 2e-5 with no KL term.**
  - GRPO's response length swings between about 200 and 2,500 characters, and training accuracy falls from 0.53 to
    about 0.28 by steps 141–200.
  - Collision is declining too: 0.41 at steps 101–125.
  - The pool did not wrap: 9,175 training questions against about 6,400 drawn.
  - So step-200 evaluations measure a destabilised policy. The every-20-step adapters, kept on the instance, allow
    an evaluation before the collapse, e.g. at step 100.

- **With the loophole open, collision collapses into not answering (seed 2, steps 127–200).** By step ~140:
  - Responses shrink to 30–60 characters.
  - 45–62% of rollouts give no parsable answer.
  - Training accuracy falls to 0.11–0.23, around chance.
  - Mean reward stays near 0: the policy settles where an empty answer (0) beats any wrong one (negative).
  - Groups with no correct rollout reach 38–56% of kept groups and 19% of the update.
  - GRPO also destabilises over the same steps (accuracy about 0.3, length swinging), but it keeps answering:
    3% unparsed.
  - CSR, also with the loophole open, is stable so far (steps 61–116: acc 0.49, 0.2–0.4% unparsed). Its abstention
    margin is smaller.
  - So the same loophole acts in two ways:
    - At 60 steps, it tolerates long reasoning that gets cut off. This is the source of the accuracy gain.
    - With longer training, it turns into outright abstention: reward hacking.

### Correction: at seed 2 the original collision does not beat GRPO (2026-11-10 17:30)
Step-60 adapters of the seed-2 runs, maj@16 with unparsed answers as an abstain vote (pass@1 in brackets):

| | MMMU-Pro | MMStar |
| --- | --- | --- |
| GRPO s2 | 0.345 (0.306) | 0.533 (0.507) |
| collision s2, loophole open | 0.351 (0.303) | 0.538 (0.508) |
| collisionmin s2, loophole closed | 0.345 (0.305) | 0.529 (0.509) |

Per-seed collision − GRPO on MMMU-Pro, maj@16 abstain:

| seed | collision − GRPO |
| --- | --- |
| s0 | +2.5 |
| s1 | +2.6 |
| s2 | **+0.6** |
| mean | +1.9 |

On MMStar the three seeds give +2.2, −0.2 and +0.5.

- **The step B/C conclusion rested on unpaired comparisons.** "Closing the loophole removes the gain" compared
  collisionmin, trained here, against collision s0 and s1, the committed runs trained earlier. Same GPU type and pinned
  versions, but separate runs.
- **The paired seed-2 comparison shows nothing to remove.** Same code, same machine, same question order:
  GRPO, collision and collisionmin are all within 0.6 pp.
- **What is left:** collision's gain over GRPO is seed-dependent. +1.9 pp on MMMU-Pro is the mean of 3 seeds, and
  1 of the 3 shows almost nothing. Whether the loophole causes the gain is open again.
- **Still stands:**
  - The scoring inflation.
  - No error spreading. Collision s2 is 1,258 chars on MMMU-Pro against 919 for GRPO, but at the same accuracy.
  - The 200-step collapse.
- **The 200-step policies, and the scoring pitfall at its extreme:**

  | run | unparsed | maj dropped → abstain → worst |
  | --- | --- | --- |
  | collision at 200 steps, MMMU-Pro | 25% | 0.225 → 0.172 → 0.148 |
  | GRPO at 200 steps, MMMU-Pro | 3% | 0.140 → 0.138 → 0.119 |

  Both have collapsed: GRPO's MMMU-Pro pass@1 is 0.125 at 200 steps against 0.306 at 60.
- **Needed next:** collision and GRPO at seeds 0 and 1 retrained on this machine. That gives 3 paired seeds per arm,
  all from one setup.

## Tier 1, step E: three paired seeds, all trained on one machine (2026-11-11)
GRPO and collision at seeds 0 and 1 were retrained here. Every arm now has 3 seeds from one setup, and runs with the same
seed saw the same questions in the same order. Full tables: [seeds.md](seeds.md). maj@16 below counts an unparsed answer
as an abstain vote unless it says "reported" (the repo's scoring, which drops unparsed votes). Points throughout.

**1. Run-to-run noise is as large as the effects being claimed.** Same code, recipe and seed, rerun here, minus the
committed run:

| | MMMU-Pro maj@16 | MMStar maj@16 |
| --- | --- | --- |
| GRPO s0 | −1.6 | −0.5 |
| GRPO s1 | +0.6 | −0.8 |
| collision s0 | −1.5 | −0.7 |
| collision s1 | **−2.6** | −1.5 |

Sampling is not seeded and GPU arithmetic is not deterministic, so a rerun is a fresh draw. Across seeds within this
batch, maj@16 has an SD of 0.6–1.2 points on MMMU-Pro and 0.1–1.6 on MMStar. A single-run gap of 2 points is noise.

**2. Collision does not reliably beat GRPO.** Per-seed collision − GRPO (s0, s1, s2), with a paired t-test over seeds:

| | MMMU-Pro | MMStar |
| --- | --- | --- |
| this batch, maj@16 | +2.6, −0.6, +0.7 → mean +0.9, p = 0.44 | +2.1, −0.9, +0.5 → +0.6, p = 0.59 |
| this batch, maj@16 reported | +5.0, −0.5, +0.6 → +1.7, p = 0.42 | +2.5, −0.8, +0.4 → +0.7, p = 0.53 |
| this batch, pass@1 | +2.8, +0.2, −0.3 → +0.9, p = 0.44 | +2.2, +0.0, +0.1 → +0.8, p = 0.39 |
| all 5 within-batch pairs, maj@16 | +1.5, p = 0.08 | +0.7, p = 0.30 |

- Seed 0 shows the big gain in both batches; seeds 1 and 2 show little or none in this batch.
- Seed 0's question order is not unusual: same category mix and same base pass@32 (0.809 vs 0.812) as the pool.
- The rerun of collision s0 is the clearest case of the scoring pitfall in a 60-step run. On MMMU-Pro it reproduces the
  committed number exactly (38.4 reported), but 6.6% of its answers are cut off by the token limit. Counted as
  abstentions it scores 35.9, and in the worst case 34.5, against 33.4 for GRPO.
- The question-bootstrap CIs exclude zero for several of these gaps; the seed-level tests do not. Question bootstraps
  ignore seed variance, which is the dominant noise here.
- **Verdict:** a collision gain of about 1 point on MMMU-Pro is possible, but it is not established. The repo's +3 came
  from two runs that happened to land high, plus the scoring.

**3. Closing the loophole makes collision no better than GRPO, and slightly worse on MMStar.** Per seed, maj@16:

| | MMMU-Pro | MMStar |
| --- | --- | --- |
| collision − collisionmin | +2.3, +0.8, +0.6 → +1.2, p = 0.15 | +4.6, +0.6, +0.9 → +2.0, p = 0.26 |
| collisionmin − GRPO | +0.3, −1.4, +0.0 → −0.4, p = 0.57 | −2.5, −1.5, −0.4 → −1.5, p = 0.15 |

Collision beats its loophole-closed version at every seed on both benchmarks. Closing the loophole also removes
collision's long answers: collisionmin ends training at 1,018–1,077 chars, like GRPO (952–1,093), against 1,425–1,781
for collision. It is not identical to GRPO, since `--spoiled min` gives a cut-off answer −λ where GRPO gives 0; why it
lands below GRPO on MMStar is not known.

**4. Response length is the best predictor of accuracy we have.** Final training response length (mean of steps 51–60)
against eval pass@1, across all 17 60-step runs of this batch: r = 0.68 on MMMU-Pro, r = 0.65 on MMStar.

| arm | final train chars, s0 / s1 / s2 | MMMU-Pro pass@1, s0 / s1 / s2 |
| --- | --- | --- |
| EDAS (s2 only) | 945 | 28.8 |
| GRPO | 952 / 1,093 / 1,013 | 29.3 / 30.2 / 30.6 |
| collisionmin | 1,018 / 1,053 / 1,077 | 29.7 / 30.0 / 30.5 |
| csrmin | 1,064 / 1,102 / 1,151 | 30.4 / 30.3 / 30.9 |
| D-FUSEr | 1,154 / 1,209 / 1,417 | 30.3 / 30.8 / 31.8 |
| CSR (s2 only) | 1,248 | 31.3 |
| collision | 1,781 / 1,425 / 1,656 | 32.1 / 30.4 / 30.3 |

- Over 60 steps GRPO halves the response length, from about 2,000 to about 1,000 characters.
- The rewards differ in how much they slow that shortening. Under GRPO a cut-off answer earns the same as a wrong one.
  Under collision and CSR it earns more (0 against a negative reward), and under `--spoiled min` less.
- Within an arm, the seed that keeps the longest answers is the best seed for collision, D-FUSEr, collisionmin and
  csrmin, though not for GRPO.
- This is a correlation across 17 runs, with length and arm confounded. It is not yet a cause. The direct test is a GRPO
  variant that gives wrong answers a constant small negative reward with no share term: same length pressure as
  collision, no diversity term. Not run.

**5. D-FUSEr is the only arm ahead of GRPO at every seed.** maj@16 on MMMU-Pro +1.5, +0.6, +1.8 (mean +1.3, p = 0.07);
pass@1 +1.0, +0.7, +1.2 (p = 0.02). On MMStar, maj@16 +0.1, +0.7, +2.0 (p = 0.24). It has no loophole, so this is not
the scoring artefact, but the gain is in pass@1 and its errors are no more spread than GRPO's (steps B and C). It also
keeps longer answers than GRPO (point 4).

CSR, loophole open, is ahead on MMMU-Pro at every seed too: +2.1, +2.0, +1.3 (p = 0.02). Its seeds 0 and 1 are the
committed runs, paired with the committed GRPO, and were not rerun here. On MMStar it gives +1.2, −0.1, +1.0 (p = 0.23).
Its loophole-closed version gives +0.4 on MMMU-Pro (p = 0.58).

**6. Every 200-step run collapses, each in its own way** (seed 2, MMMU-Pro pass@1 at step 200, against about 30–32 at
step 60):

| arm | pass@1 | what the policy turned into |
| --- | --- | --- |
| GRPO | 12.5 | unstable: response length swings, about 240 chars at the end |
| collision | 16.2 | not answering: 25% unparsed, reported maj@16 22.5 against 17.2 counting them as abstentions |
| CSR | 23.5 | a bare answer letter with no reasoning (10 chars) |
| D-FUSEr | 25.2 | the same |

The learning rate is constant and there is no KL term, so this is not an argument against any reward. It does show
that the voting rewards do not protect against collapse, and that collision's loophole becomes reward hacking.

## Tier 1, step A2: the base model at a 10k token budget, and where the errors come from (2026-11-11)
**1. Given enough tokens, the untrained model is more accurate than every GRPO run.** The RL models were trained and
evaluated at 1,024 tokens. maj@16 counts unparsed answers as abstentions:

| | MMMU-Pro pass@1 | MMMU-Pro maj@16 | MMMU-Pro cut off | MMStar pass@1 | MMStar maj@16 | MMStar cut off |
| --- | --- | --- | --- | --- | --- | --- |
| base, 1k tokens | 25.1 | 26.3 | 39.3% | 51.0 | 53.8 | 11.1% |
| base, 4k | 29.9 | 31.2 | 27.5% | 53.6 | 57.0 | 6.4% |
| base, 10k | **32.2** | 34.3 | 20.5% | **54.3** | **57.9** | 4.8% |
| GRPO, 5 runs | 29.3–30.9 | 33.4–35.0 | ≤0.3% | 50.1–51.0 | 53.3–54.1 | ≤0.4% |
| best 60-step run of any arm | 32.5 (collision, committed s0) | 37.5 | | 52.8 | 56.2 | |

- On MMStar the base model at 10k beats every RL run of every arm, on both pass@1 and maj@16.
- On MMMU-Pro, only the committed collision s0 run has a higher pass@1. The base model's vote is held back by its 20%
  cut-off answers: as reported (unparsed dropped) it scores 40.4, counting them as abstentions 34.3.
- The budgets are not matched: the base model's answers average about 9,650 characters at 10k, against about 900 for
  GRPO.
- Finished base answers on MMMU-Pro have a median of 2,300 characters, and 99% are under about 20,000 (≈6k tokens).
  Cut-off ones sit at the limit (median 31,000 characters). Most are probably runaway generations, but the answer
  text is not saved, so this is not confirmed.

**2. RL here mostly teaches the model to finish within 1,024 tokens.** MMMU-Pro questions split by how many of an
independent base run's 16 samples were cut off at 4k tokens, so the split does not select on the samples being scored.
pass@1:

| base samples cut off at 4k | questions | base at 10k | GRPO (5 runs) | collision (5) | D-FUSEr (3) |
| --- | --- | --- | --- | --- | --- |
| 0 of 16 | 839 | **41.7** | 36.6 | 38.3 | 37.3 |
| 1–8 | 330 | **34.6** | 26.3 | 28.6 | 27.7 |
| 9–15 | 255 | 14.5 | 20.6 | 20.6 | 21.0 |
| 16 of 16 | 167 | 7.0 | 20.3 | 19.1 | 20.6 |

- RL wins only where the base model runs out of tokens.
- Where the base model always finishes, every arm loses 3–5 points of pass@1 to it. Where it sometimes runs out,
  every arm loses 6–8 points.
- The arms that keep longer answers lose less, in line with step E, point 4.
- This matches Yang (2026, arXiv 2610.34894) on released text RL models: most of outcome RL's pass@1 gain is finishing
  within the budget.

**3. The errors come from the base model, and no reward changes them.**
- **Mixing runs gains nothing.** A vote of 16 samples, one from each of 16 different 60-step runs (any reward, any
  seed), scores the same as 16 samples from one run: −0.1 points on MMMU-Pro, +0.1 on MMStar. Wrong answers are about
  as concentrated (Σq² 0.499 vs 0.515 on MMMU-Pro; 0.735 vs 0.742 on MMStar).
- **Runs share their mistakes.** Two different runs give the same most-common wrong answer on 65% of MMMU-Pro
  questions and 81% of MMStar questions.
- So 60 LoRA steps with any of these rewards leave the error structure where the base model put it. This also predicts
  that an ensemble of separately trained voters would not decorrelate errors at this scale.

**4. The room that error spreading could fill is large, and nothing fills it.** Keeping every question's pass@1 as
observed, but spreading the wrong answers evenly over the other options, maj@16 would rise:

| | MMMU-Pro (9 wrong options) | MMStar (3) |
| --- | --- | --- |
| GRPO | 34.2 → 45.1 (+10.9) | 53.4 → 59.9 (+6.5) |
| collision | 35.1 → 46.1 (+11.0) | 53.9 → 60.6 (+6.7) |
| D-FUSEr | 35.5 → 46.5 (+10.9) | 54.3 → 61.1 (+6.8) |

The target the diversity rewards aim at exists; none of them moves toward it.

**5. Caveat: everything was trained at a 1,024-token budget**, where the pressure to shorten answers is strongest.
- The length account (step E, point 4) is a correlation in that regime.
- With room to reason, diversity rewards might behave differently.
- The test: retrain GRPO and collision at 4k and 16k training budgets.
  - If the account is right, collision ties GRPO and the wrong answers stay concentrated.
  - If it is wrong, collision wins with spread-out errors.
- Not run. 16k needs an 80 GB GPU.

## What this means for the paper
- The method claim does not survive:
  - With seeds and fair scoring, collision, CSR, D-FUSEr and GRPO are within about 1–2 points of each other. CSR and
    D-FUSEr are ahead by 1.3–1.8 on MMMU-Pro at every seed, all of it through pass@1.
  - Run-to-run noise alone is up to 2.6 points.
  - No arm spreads its errors, and runs trained apart share their mistakes (step A2, point 3).
  - Given 10k tokens, the untrained model beats every GRPO run on pass@1, and on MMStar it beats every arm.
- What the data supports (an analysis paper):
  1. **A replication and noise study.** The reported +3 maj@16 for collision RL comes from 2 runs. With 3 paired seeds
     on one machine and abstain scoring it is +0.9 (p = 0.44). Two runs of the same seed differ by up to 2.6.
  2. **An evaluation pitfall.** Dropping unparsed votes inflates maj@k. It matters most for base models that hit the
     token limit, for collision runs that drift to long answers (+2.5 points for the collision s0 rerun), and for
     collapsed policies.
  3. **The expected-reward analysis**, and the measured headroom: perfectly spread errors would add 7–11 points of
     maj@16 at fixed pass@1, and no reward moves toward it, because the errors are inherited from the base model.
  4. **A mechanism to test:** at a tight training budget, the rewards differ mainly in how fast RL shortens reasoning,
     and length tracks accuracy (r ≈ 0.65). The 4k/16k training-budget runs would test it.
- Still to do before submitting:
  - The training-budget series.
  - Two controls, each about 2 GPU-hours:
    - the ternary reward (+1 / 0 / −λ, no share term, as in Reinforced Hesitation, arXiv 2511.11500);
    - Tang et al.'s maj@k objective (ICML 2025, arXiv 2503.19595).
  - Ideally a second model.
  - Full reads of the closest prior work; the novelty check so far is from abstracts.
- Novelty check (2026-11-11, from abstracts):
  - No paper found that ties diversity-reward gains to answer length or truncation, or that shows they leave error
    structure unchanged.
  - Adjacent work:
    - Yang 2026 (finishing);
    - work showing RLVR preserves the base model's errors and support;
    - SetPO (entropy is length-biased);
    - error-correlation limits of voting (Brown & Kuncheva; arXiv 2607.23931, 2608.18795, 2606.28661).

## Contrastive voting against the base model (2026-11-15, no GPU)
- `contrast_vote.py` → `contrast_vote.md`. Each answer is scored log c_RL(a) − α·log(c_base(a) + 1); pass@1 is unchanged.
- It fails. maj@16 falls monotonically with α for every arm, benchmark and reference budget (1k, 4k or 10k): about
  −2 to −3 points at α = 0.25 and −12 to −17 at α = 1.
- RL moves the answer distribution too little relative to the base model for the contrast to carry signal at 16 samples.

## 4k training series, seed 0 (2026-11-16; one seed only)
Trained and evaluated at 4,096 tokens (`tier4k.sh`). Points; brackets are 95% question-bootstrap CIs, which carry no
seed variance (at 1k, seed-to-seed swings reached 2.6 points). maj@16 counts unparsed as an abstain vote.

| | MMMU-Pro pass@1 | MMMU-Pro maj@16 | MMStar pass@1 | MMStar maj@16 | MMMU-Pro chars |
| --- | --- | --- | --- | --- | --- |
| base, 4k | 29.9 | 31.2 | 53.6 | 57.0 | – |
| GRPO 1k → 4k | 29.3 → 31.2 | 33.4 → 35.7 | 50.1 → 51.0 | 53.5 → 54.0 | 878 → 1779 |
| collision 1k → 4k | 32.1 → 32.3 | 35.9 → 36.2 | 52.3 → 52.2 | 55.5 → 55.6 | 1782 → 2028 |
| D-FUSEr 1k → 4k | 30.3 → 31.1 | 34.8 → 35.4 | 50.8 → 51.0 | 53.6 → 53.8 | – → 1637 |

- Collision − GRPO shrinks from +2.8 to +1.0 pass@1 on MMMU-Pro ([+0.4, +1.7]) and from +2.2 to +1.2 on MMStar
  ([+0.6, +1.9]). The maj@16 gap (+0.5 [−1.0, +2.0]; +1.6 [+0.1, +3.1]) tracks pass@1 as at 1k.
- The gap closes because GRPO improves with the larger budget and collision does not. GRPO's answers double in length,
  to about where collision's were at 1k. This fits the length account, but seed 0 was collision's best seed at 1k.
- D-FUSEr ties GRPO (pass@1 −0.1 and +0.1).
- Errors are no more spread out: standardised Σq² on MMMU-Pro is 0.518 GRPO, 0.519 collision, 0.523 D-FUSEr (base 4k
  0.625). The same holds on MMStar (0.733 / 0.746 / 0.742).
- The unparsed loophole is gone at 4k: trained arms leave ≤ 0.2% of answers unfinished, so maj@16 reported = abstain.
- MMStar: every trained arm is still below the 4k base (GRPO −3.0 maj@16 [−5.0, −1.1]).
- Seeds 1 and 2 were not run (user's decision, 2026-11-16), so none of these gaps carries seed variance.

## Training data and contamination (2026-11-21)

Why: ViRL39K is mostly grade-school (our pool: 79% 4-option, 15% 2-3 option, ViRL's own 32B pass rate 81%), while
MMMU-Pro is college-level with 10 options. D-FUSEr trained on mid-difficulty MMLU-Pro/GPQA/BBH/R-Bench questions, so a
reviewer can say our null result is a data artefact. No public VLM training set matches MMMU-Pro (checked: BMMR-Train
is ~81% Chinese with ~1k English single-image MC; VisualWebInstruct-verified is open-ended; OpenMMReasoner-RL-74K is
half ViRL39K plus K-12 sets; EXAMS-V is school exams). MMMU-Pro has only a test split, and 544 of our 1,591 MMMU-Pro
questions come from MMMU validation, the rest from MMMU test.

- Text-level contamination of our ViRL39K pool (`contamination_text.py`, report `contamination_text_virl.md`):
  MMMU-Pro 0 of 1,591; MMStar 44 of 1,500, nearly all ScienceQA template stems ("What is the name of the colony
  shown?", magnet pairs) with different instances; one or two (MMStar 772, 1290) may be the same item. The image-level
  check (`contamination_image.py`) runs in tiermmmu.sh.
- MMMU test (answers released 2026-02-12): 10,500 questions, 9,873 multiple choice, 9,104 single-image, 8,057 not in
  our MMMU-Pro set. Options: 70% 4, 10% 5, 19% 2-3, 1% 6-9, so the level changes but the option count does not.
  236 share a question stem with an MMMU-Pro question (mostly templates, 54 with identical options).
- `tiermmmu.sh` (approved 2026-11-21): `data_mmmu.py` builds the pool (text and image dedup against MMMU-Pro and
  MMStar), then GRPO, collision and D-FUSEr seed 0 with the batch-B recipe at 1k tokens, tags `*M_s0`. Instance
  61817886; results arrive in remote/results and remote/logs_tiermmmu.

### Results of the MMMU training-data control (2026-11-21; seed 0 only)
`python3 analysis/mmmudata.py` → [mmmudata.md](mmmudata.md). The pool kept 6,304 of 8,055 candidate questions (1,621
dropped on image hash, 130 on text). MMMU reuses figures across questions: test_Physics_161's figure appears in 20
other test questions, so filtering on MMMU-Pro ids alone would have leaked images. Ran on 61817886 from about 15:05 to
19:18 UTC (about $2.30); the watcher destroyed it after syncing. Points; brackets are 95% question-bootstrap CIs with no
seed variance; maj@16 counts an unparsed answer as an abstain vote.

| MMMU-Pro | ViRL39K s0 pass@1 | MMMU pass@1 | ViRL39K s0 maj@16 | MMMU maj@16 | MMMU unparsed |
| --- | --- | --- | --- | --- | --- |
| GRPO | 29.3 | 31.8 | 33.4 | 36.1 | 0.2% |
| collision | 32.1 | 31.1 | 35.9 | 33.6 | 14.0% |
| D-FUSEr | 30.3 | 32.1 | 34.8 | 36.4 | 0.5% |

Untrained base at a 4k budget: pass@1 29.9, maj@16 31.2, 27.5% unparsed.

- College-level data helps GRPO (+2.5 pass@1 [+1.8, +3.2]) and D-FUSEr (+1.8 [+1.1, +2.5]) but not collision
  (−1.0 [−1.7, −0.2]). Against the ViRL 3-seed means (GRPO 30.1, collision 31.0, D-FUSEr 31.0, SD 0.7–1.0) the changes
  are +1.7, +0.1 and +1.1, so part of collision's drop is that ViRL seed 0 was its best seed.
- Collision's edge over GRPO disappears: pass@1 −0.7 [−1.7, +0.2], maj@16 −2.5 [−4.4, −0.6] (ViRL s0: +2.8, +2.6). Only
  the reported scoring, which drops unparsed votes, still shows a gain (+1.9 [+0.2, +3.8]).
- The loophole grows on harder data. Collision's training cut-off share at steps 51–60 is 19% on MMMU against 9% on
  ViRL, and 14% of its MMMU-Pro answers are unparsed (6.6% on ViRL). On harder questions more answers are wrong and
  collide, so a cut-off answer (reward 0) beats a colliding wrong one more often.
- D-FUSEr ties GRPO again: pass@1 +0.2 [−0.4, +0.9], maj@16 +0.3 [−1.2, +1.7].
- Errors are not more spread out. Standardised Σq² is 0.548 for GRPO, 0.557 for collision and 0.535 for D-FUSEr (base 4k
  0.624). The f(k) residual (what the error structure adds to maj@16 at an equal k-of-16 profile) is within ±0.9 pp for
  every run.
- MMStar (n = 1,500): MMMU training lifts GRPO +2.2 pass@1 and D-FUSEr +1.8, and collision +0.3. All are still below the 4k
  base (−0.9 to −1.4 pass@1). Collision − GRPO: +0.4 [−0.5, +1.4].
- No sign of leakage. MMMU − ViRL gains are the same on the 544 MMMU-Pro questions from MMMU validation (never in the
  pool's source) and the 1,047 from MMMU test. The test − validation difference is −0.3, +0.1 and +0.8 for GRPO,
  collision and D-FUSEr, and every CI includes 0.
- Image-level check of the ViRL39K pool (`remote/logs_tiermmmu/contamination_image.md`):
  - MMMU-Pro: 157 of 1,591 images lie within distance 6 of a pool image, but none of the 157 pairs share question text
    (word Jaccard ≤ 0.17). These are hash collisions on plain figures, not duplicates.
  - MMStar: 201 of 1,500 images match. 18 of them also share the question (ScienceQA maps and "name of the colony"
    templates), and all 18 are training questions. Trained runs do no better than base on those 18 (pass@1: base 57.6,
    GRPO 52.1, collision 55.6, D-FUSEr 53.1), so they don't inflate any result.
- One seed per arm. The GRPO gain from MMMU data is about 3 seed SDs; the collision and D-FUSEr changes are within
  1–2 SDs.

## 16k-token run, seed 0, MMMU-Pro only (2026-11-25)

`tier16k.sh`: GRPO, collision (as reported: unparsed = 0) and D-FUSEr, trained on the MMMU pool with the batch-B recipe
and a 16,384-token output budget (Qwen's recommendation), then evaluated on MMMU-Pro at 16k. The loss normaliser
stays 1,024 tokens per group. Tags `*M16k_s0`; script `analysis/run16k.py`, output `analysis/run16k.md`. Not run: MMStar at
16k and the untrained base at 16k (the user skipped both on 2026-11-24 to stay near budget; `results/mmstar/base16k.jsonl`
is a partial 556-question file). The base at 10k is the reference. Cost ~$71 (H100 ~$38, A100 ~$33).

- **Run history.** GRPO and collision trained on an H100 (62120295). The host's rental ended at 00:00 UTC on
  2026-11-24, after D-FUSEr step 49. D-FUSEr resumed on an A100 (62327415) from the step-49 adapter, with the question
  order replayed (`train.py --resume`); the AdamW state restarted. Its log shows no break at the resume: reward
  accuracy 0.535 at steps 40–49, then 0.580 at 50–54; answer length keeps falling (10.1k → 9.2k → 8.2k chars).
- **A 16k budget lifts every arm by 6–9 points.** pass@1 is 37.9 for GRPO, 40.0 for collision and 38.8 for D-FUSEr. The
  same arms at 1k on the same data score 31.8, 31.1 and 32.1, and the base scores 32.2 at 10k. Every 16k arm beats the
  base at 10k by +5.7 to +7.8 pass@1, and by +7.0 to +9.6 maj@16.
- **Collision beats GRPO at 16k:** pass@1 +2.1 [+1.3, +2.9], maj@16 abstain +2.6 [+1.0, +4.2], reported +3.0. D-FUSEr −
  GRPO is +0.9 pass@1 [+0.2, +1.6] and +0.7 maj@16 [−0.8, +2.3].
- **Collision's gap grows with the budget:** pass@1 −0.7 at 1k (MMMU data), +1.0 at 4k (ViRL39K), +2.1 at 16k.
  At 1k its long answers are cut off (14% unparsed, the loophole). At 16k only 1.8% are.
- **The gain is pass@1, not error spreading.** The f(k) residual is +0.5 for collision and about 0 for GRPO and D-FUSEr.
  Standardised Σq² of the wrong answers is 0.601 for collision against 0.586 for GRPO, i.e. slightly more concentrated.
  The paper's main conclusion stands: no reward spreads errors. What collision buys at 16k is a better single sample.
- **Collision answers are twice as long** (14.1k vs 7.2k chars; 13.9% of its samples exceed 32k chars, against 0.6% for
  GRPO). Three checks:
  - *Compute-matched voting.* Collision's maj@8 (113k chars generated per question) beats GRPO's maj@16 (115k) by
    +1.9 [+0.5, +3.2]. GRPO's voting saturates (maj@4 40.0, maj@16 41.3), so the extra tokens buy more as longer
    answers than as more votes.
  - *Per question, the gain does not track the extra length.* The Spearman correlation between collision's length
    ratio over GRPO and its Δpass@1 is −0.05. The gain is largest in the quartile where collision is least longer
    (+3.5) and on the questions where GRPO's own answers are longest, i.e. the hardest (+3.1).
  - *At equal answer length, collision is more accurate.* In every length band it is right more often, e.g. 34.9%
    against 24.1% for samples of 16–32k chars. This is confounded by which questions produce long answers.
  - What none of this rules out is a training-level effect: collision may help because its reward pushed the policy to
    reason longer, not because of the diversity term. A GRPO baseline matched on answer length would separate the
    two; it is not run.
- **No sign of leakage.** Against the base at 10k, gains on the 544 MMMU-Pro questions derived from MMMU validation and
  the 1,047 derived from MMMU test differ by +0.9, 0.0 and +0.2 pp (GRPO, collision, D-FUSEr), and every CI includes 0.
- **One seed per arm.** At 1k, seed-to-seed swings reached 2.6 pp, and the earlier collision +3 was mostly seed luck.
  A +2.1 gap at one seed is suggestive, not established.

## collisionmin at 16k: the loophole closed (2026-11-26, seed 0, MMMU-Pro only)

`tiercm16k.sh` (approved 2026-11-25): collision with `--spoiled min` (an unparsed or cut-off rollout scores −λ, below
any wrong answer), seed 0, same MMMU pool, recipe and 16k budget as `tier16k.sh`. Tag `collisionminM16k_s0`; numbers
in `analysis/run16k.md` (the script now also lists the Tier 1 seed-0 runs at 1k on ViRL39K). It ran on an A100 PCIe
(62555447, $0.93/h), from 22:21 UTC on 2026-11-25 to 09:54 UTC on 2026-11-26. Cost ~$18. About $7.5 of that was idle
time: the first A100 (62504367) had a broken network and was destroyed after 2.5 h of setup, and the replacement sat
4.8 h between rental and setup.

| 16k, MMMU-Pro | pass@1 | maj@16 abstain | cut off | chars |
| --- | --- | --- | --- | --- |
| GRPO | 37.9 | 41.3 | 0.3% | 7,169 |
| collision (loophole open) | 40.0 | 43.9 | 1.8% | 14,101 |
| collisionmin (loophole closed) | 38.8 | 41.9 | 0.3% | 6,496 |
| D-FUSEr | 38.8 | 42.1 | 0.4% | 8,096 |

- **Closing the loophole removes about 60% of collision's gain at 16k.** collisionmin − collision: pass@1 −1.2
  [−2.0, −0.5], maj@16 abstain −2.0 [−3.5, −0.6]. The same direction as at 1k on ViRL39K (Tier 1, three seeds: pass@1 −2.0, maj@16 −3.3 on MMMU-Pro).
- **What remains matches D-FUSEr.** collisionmin − GRPO: pass@1 +0.9 [+0.2, +1.6], maj@16 abstain +0.5 [−1.0, +2.0].
  collisionmin − D-FUSEr: +0.0 [−0.6, +0.6]. Both loophole-free diversity rewards beat GRPO by about 0.9 pass@1 at one
  seed, which is inside the 0.4–1.6 pp pass@1 seed spread measured at 1k. Not established.
- **The loophole is what makes collision's answers long.** With it closed, answers are as short as GRPO's (6.5k chars,
  median per-question ratio 0.98), fall from 13.0k to 6.6k over training (GRPO: 13.6k to 7.5k), and only 0.1% of
  samples exceed 32k chars (collision: 13.9%).
- **Still no error spreading.** The f(k) residual is −0.5 for collisionmin. Note: the residual is measured against an
  f(k) pooled over all 16k runs listed, so adding collisionmin moved the others (now GRPO +0.1, collision +0.6,
  D-FUSEr +0.3; before, +0.0, +0.5, +0.1). Standardised Σq² shifted in the third decimal for the same reason.
- **Per question, the part the loophole buys does not track length either.** Spearman(length ratio, Δpass@1) is −0.06
  for collision vs collisionmin. Compute-matched, collision's maj@8 beats collisionmin's maj@16 (113k vs 104k chars
  per question) by +1.3 [−0.1, +2.7].
- **Reading.** The extra point collision gains at 16k comes with the loophole: rewarding "no answer" above a
  shared wrong answer makes the policy write twice as long, and at 16k that pays. The diversity term on its own
  gives no more than D-FUSEr does. The open question is whether the same length push without the diversity
  reward (a length-matched or length-rewarded GRPO) would give the same +1.2. Not run, not proposed.
- **Leakage:** none (test − validation +0.1 [−1.8, +1.9]).
