# 16k-token run: MMMU-Pro (standard, 10 options), seed 0

n = 1591 questions, 16 samples each. Points. maj@16 'abstain' counts an unparsed answer as a vote for nothing; 'reported' drops it. Brackets: 95% question-bootstrap CIs, no seed variance (one seed per arm).

| run | budget | training data | pass@1 | maj@16 abstain | maj@16 reported | unparsed | cut off | chars | Σq² std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 4k | – | 29.9 | 31.2 | 37.7 | 27.5% | 27.5% | nan | 0.625 |
| base | 10k | – | 32.2 | 34.3 | 40.4 | 20.6% | 20.5% | 9652 | 0.602 |
| GRPO | 1k | ViRL39K (Tier 1) | 30.9 | 35.0 | 35.0 | 0.3% | nan% | nan | 0.525 |
| collision | 1k | ViRL39K (Tier 1) | 32.5 | 37.5 | 38.4 | 2.9% | nan% | nan | 0.536 |
| D-FUSEr | 1k | ViRL39K (Tier 1) | 30.3 | 34.8 | 34.9 | 0.3% | 0.2% | nan | 0.519 |
| collisionmin | 1k | ViRL39K (Tier 1) | 29.7 | 33.7 | 33.7 | 0.1% | 0.1% | nan | 0.523 |
| GRPO | 4k | ViRL39K | 31.2 | 35.7 | 35.7 | 0.1% | 0.1% | 1779 | 0.519 |
| collision | 4k | ViRL39K | 32.3 | 36.2 | 36.2 | 0.2% | 0.1% | 2028 | 0.520 |
| D-FUSEr | 4k | ViRL39K | 31.1 | 35.4 | 35.4 | 0.1% | 0.1% | 1637 | 0.525 |
| GRPO | 1k | MMMU pool | 31.8 | 36.1 | 36.2 | 0.2% | 0.1% | 1041 | 0.550 |
| collision | 1k | MMMU pool | 31.1 | 33.6 | 38.1 | 14.0% | 14.0% | 1856 | 0.557 |
| D-FUSEr | 1k | MMMU pool | 32.1 | 36.4 | 36.4 | 0.5% | 0.5% | 1336 | 0.537 |
| **GRPO** | 16k | MMMU pool | 37.9 | 41.3 | 41.3 | 0.3% | 0.3% | 7169 | 0.584 |
| **collision** | 16k | MMMU pool | 40.0 | 43.9 | 44.4 | 1.8% | 1.8% | 14101 | 0.599 |
| **D-FUSEr** | 16k | MMMU pool | 38.8 | 42.1 | 42.1 | 0.4% | 0.4% | 8096 | 0.587 |
| **collisionmin** | 16k | MMMU pool | 38.8 | 41.9 | 41.9 | 0.3% | 0.3% | 6496 | 0.590 |

## Paired differences (pp, 95% CI)

- collision − GRPO, 16k: pass@1 +2.12 [+1.34, +2.87]; maj@16 abstain +2.57 [+1.01, +4.20]; maj@16 reported +3.03 [+1.50, +4.62]
- D-FUSEr − GRPO, 16k: pass@1 +0.88 [+0.15, +1.60]; maj@16 abstain +0.73 [-0.81, +2.28]; maj@16 reported +0.75 [-0.70, +2.33]
- collision − D-FUSEr, 16k: pass@1 +1.24 [+0.55, +1.91]; maj@16 abstain +1.84 [+0.34, +3.36]; maj@16 reported +2.28 [+0.84, +3.79]
- collisionmin − GRPO, 16k: pass@1 +0.90 [+0.22, +1.62]; maj@16 abstain +0.53 [-0.97, +1.97]; maj@16 reported +0.53 [-0.96, +2.02]
- collisionmin − collision, 16k: pass@1 -1.23 [-1.96, -0.52]; maj@16 abstain -2.04 [-3.47, -0.57]; maj@16 reported -2.50 [-3.96, -1.05]
- collisionmin − D-FUSEr, 16k: pass@1 +0.02 [-0.60, +0.63]; maj@16 abstain -0.20 [-1.67, +1.23]; maj@16 reported -0.23 [-1.62, +1.21]
- GRPO 16k − base 10k: pass@1 +5.68 [+4.77, +6.56]; maj@16 abstain +7.01 [+5.38, +8.67]
- collision 16k − base 10k: pass@1 +7.81 [+6.84, +8.78]; maj@16 abstain +9.58 [+7.75, +11.38]
- D-FUSEr 16k − base 10k: pass@1 +6.56 [+5.75, +7.46]; maj@16 abstain +7.74 [+5.97, +9.50]
- collisionmin 16k − base 10k: pass@1 +6.58 [+5.74, +7.44]; maj@16 abstain +7.54 [+5.91, +9.24]
- GRPO, 16k − 1k (same MMMU data): pass@1 +6.10 [+4.91, +7.25]; maj@16 abstain +5.20 [+3.34, +7.12]
- collision, 16k − 1k (same MMMU data): pass@1 +8.92 [+7.74, +10.05]; maj@16 abstain +10.27 [+8.15, +12.26]
- D-FUSEr, 16k − 1k (same MMMU data): pass@1 +6.73 [+5.62, +7.86]; maj@16 abstain +5.68 [+3.58, +7.89]
- GRPO, 16k MMMU − 4k ViRL39K: pass@1 +6.71 [+5.52, +7.87]
- collision, 16k MMMU − 4k ViRL39K: pass@1 +7.79 [+6.58, +9.08]
- D-FUSEr, 16k MMMU − 4k ViRL39K: pass@1 +7.69 [+6.43, +8.92]

Within each budget, each arm − GRPO (pass@1 / maj@16 abstain), to see how the gap moves with budget (collisionmin was run at 1k ViRL39K in Tier 1 and at 16k only):

- 1k ViRL39K (Tier 1): collision +1.61 [+0.88, +2.33] / +2.47 [+0.84, +4.18]; D-FUSEr -0.64 [-1.26, -0.03] / -0.13 [-1.71, +1.43]; collisionmin -1.25 [-1.90, -0.61] / -1.32 [-2.79, +0.12]
- 1k MMMU: collision -0.70 [-1.68, +0.25] / -2.50 [-4.31, -0.67]; D-FUSEr +0.24 [-0.42, +0.91] / +0.26 [-1.24, +1.85]
- 4k ViRL39K: collision +1.04 [+0.40, +1.71] / +0.50 [-1.01, +2.09]; D-FUSEr -0.10 [-0.70, +0.49] / -0.29 [-1.83, +1.20]
- 16k MMMU: collision +2.12 [+1.34, +2.87] / +2.57 [+1.01, +4.20]; D-FUSEr +0.88 [+0.15, +1.60] / +0.73 [-0.81, +2.28]; collisionmin +0.90 [+0.22, +1.62] / +0.53 [-0.97, +1.97]

## f(k) residual

maj@16 abstain minus what the run's k-of-16 profile predicts (f(k) pooled over the runs listed), i.e. what its error structure adds at an equal pass@1 profile:

- base10k -0.52; grpoM16k_s0 +0.14; collisionM16k_s0 +0.59; dfuserM16k_s0 +0.26; collisionminM16k_s0 -0.47

## Leakage check: MMMU-Pro questions by MMMU source split

The MMMU pool comes from MMMU test only. A gain driven by leftover near-duplicates would be larger on the test-derived questions. Gains are against the untrained base at 10k.

| run | pass@1, from MMMU validation (n = 544) | pass@1, from MMMU test (n = 1047) |
| --- | --- | --- |
| base10k | 30.8 | 33.0 |
| grpoM16k_s0 | 35.9 | 39.0 |
| collisionM16k_s0 | 38.6 | 40.8 |
| dfuserM16k_s0 | 37.2 | 39.6 |
| collisionminM16k_s0 | 37.3 | 39.6 |

- GRPO 16k − base 10k, pass@1: validation-derived +5.1, test-derived +6.0; test − validation +0.9 [-1.1, +2.8]
- collision 16k − base 10k, pass@1: validation-derived +7.8, test-derived +7.8; test − validation +0.0 [-2.1, +2.1]
- D-FUSEr 16k − base 10k, pass@1: validation-derived +6.4, test-derived +6.6; test − validation +0.2 [-1.7, +1.9]
- collisionmin 16k − base 10k, pass@1: validation-derived +6.5, test-derived +6.6; test − validation +0.1 [-1.8, +1.9]

## Length: does collision's gain follow its longer answers?

Per question, length ratio = collision mean chars / GRPO mean chars. Descriptive: a question that makes collision think longer may also be one it finds easier or harder.

- Median length ratio 1.75; Spearman correlation of length ratio with Δpass@1 -0.045.

| quartile of length ratio | ratio range | GRPO pass@1 | collision − GRPO pass@1 |
| --- | --- | --- | --- |
| 1 | 0.37–1.37 | 51.5 | +3.53 [+2.05, +5.05] |
| 2 | 1.37–1.75 | 31.9 | +1.70 [+0.17, +3.28] |
| 3 | 1.75–2.50 | 30.4 | +1.32 [-0.19, +2.80] |
| 4 | 2.50–17.59 | 37.9 | +1.95 [+0.35, +3.67] |

By how long GRPO's own answers are (a rough difficulty proxy):

| quartile of GRPO chars | chars range (thousands) | GRPO pass@1 | collision − GRPO pass@1 |
| --- | --- | --- | --- |
| 1 | 0.35–2.08 | 55.1 | +1.54 [+0.30, +2.74] |
| 2 | 2.08–3.16 | 36.8 | +1.21 [-0.19, +2.62] |
| 3 | 3.16–11.74 | 34.0 | +2.65 [+0.94, +4.37] |
| 4 | 11.85–39.31 | 25.9 | +3.08 [+1.22, +4.84] |

Sample-level accuracy by answer length (all 16 × n samples of each run; long answers are mostly hard questions):

| answer chars | GRPO share | GRPO correct | collision share | collision correct |
| --- | --- | --- | --- | --- |
| 0k–4k | 60.9% | 43.7 | 39.5% | 50.6 |
| 4k–8k | 9.5% | 35.3 | 11.0% | 36.8 |
| 8k–16k | 11.7% | 31.5 | 11.7% | 37.0 |
| 16k–32k | 17.3% | 24.1 | 24.0% | 34.9 |
| ≥32k | 0.6% | 18.3 | 13.9% | 24.1 |

With collisionmin (the loophole closed). Per question, length ratio and Δpass@1 for each pair:

- collisionminM16k_s0 vs grpoM16k_s0: mean chars 6496 vs 7169; median length ratio 0.98; Spearman(length ratio, Δpass@1) -0.068
- collisionM16k_s0 vs collisionminM16k_s0: mean chars 14101 vs 6496; median length ratio 1.91; Spearman(length ratio, Δpass@1) -0.057

Sample-level accuracy by answer length, all four 16k runs (share of samples / percent correct):

| answer chars | GRPO | collision | D-FUSEr | collisionmin |
| --- | --- | --- | --- | --- |
| 0k–4k | 60.9% / 43.7 | 39.5% / 50.6 | 55.6% / 45.1 | 59.3% / 43.9 |
| 4k–8k | 9.5% / 35.3 | 11.0% / 36.8 | 10.3% / 37.7 | 10.4% / 38.3 |
| 8k–16k | 11.7% / 31.5 | 11.7% / 37.0 | 12.7% / 37.1 | 17.2% / 32.0 |
| 16k–32k | 17.3% / 24.1 | 24.0% / 34.9 | 20.8% / 24.0 | 13.0% / 25.2 |
| ≥32k | 0.6% / 18.3 | 13.9% / 24.1 | 0.6% / 23.8 | 0.1% / 0.0 |

## Compute-matched voting

maj@k (abstain rule) averaged over random k-subsets of each question's 16 samples, with the characters generated per question (k × mean answer length) as the inference cost.

| run | maj@4 | maj@8 | maj@16 | chars per question at k = 8 | at k = 16 |
| --- | --- | --- | --- | --- | --- |
| grpoM16k_s0 | 40.0 | 40.8 | 41.3 | 57k | 115k |
| collisionM16k_s0 | 42.2 | 43.2 | 43.9 | 113k | 226k |
| dfuserM16k_s0 | 40.8 | 41.7 | 42.1 | 65k | 130k |
| collisionminM16k_s0 | 40.9 | 41.8 | 41.9 | 52k | 104k |

- collision maj@8 − GRPO maj@16 (about equal characters generated): +1.85 [+0.52, +3.22]
- collision maj@8 − GRPO maj@8 (equal samples): +2.34 [+1.15, +3.51]
- collisionmin maj@16 − GRPO maj@16: +0.53 [-0.91, +1.97]
- collision maj@8 − collisionmin maj@16: +1.32 [-0.06, +2.67]
- collision maj@8 − collisionmin maj@8: +1.35 [+0.21, +2.38]

## Training logs (means over steps 1-10 and 51-60)

| run | reward acc 1-10 | reward acc 51-60 | chars 1-10 | chars 51-60 | cut off 1-10 | cut off 51-60 | wrong Σq² 51-60 | min/step 51-60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grpoM_s0 | 0.366 | 0.461 | 2252 | 1076 | 37.0% | 0.0% | 0.783 | 0.5 |
| grpoM16k_s0 | 0.442 | 0.542 | 13626 | 7516 | 19.1% | 0.2% | 0.754 | 3.7 |
| collisionM_s0 | 0.356 | 0.428 | 2303 | 1821 | 37.2% | 19.0% | 0.768 | 0.9 |
| collisionM16k_s0 | 0.419 | 0.574 | 14098 | 14352 | 21.4% | 1.3% | 0.793 | 6.1 |
| dfuserM_s0 | 0.364 | 0.504 | 2239 | 1204 | 35.9% | 0.2% | 0.739 | 0.6 |
| dfuserM16k_s0 | 0.436 | 0.579 | 13636 | 8738 | 19.5% | 0.4% | 0.762 | 7.5 |
| collisionminM16k_s0 | 0.462 | 0.590 | 13018 | 6584 | 18.7% | 0.3% | 0.750 | 5.3 |

D-FUSEr 16k was cut off after step 49 (the H100's rental ended) and resumed from the step-49 adapter on an A100, with the question order replayed and a fresh AdamW state. Around the resume:

| steps | reward acc | chars | cut off |
| --- | --- | --- | --- |
| 40-49 | 0.535 | 10101 | 1.2% |
| 50-54 | 0.580 | 9154 | 0.3% |
| 55-60 | 0.577 | 8207 | 0.3% |

