# Training-data control: MMMU test leftovers vs ViRL39K (seed 0, 1k tokens)

Points. maj@16 'abstain' counts an unparsed answer as a vote for nothing; 'reported' drops it (the repo's scoring). Brackets: 95% question-bootstrap CIs, no seed variance.

## MMMU-Pro (standard, 10 options), n = 1591

| run | training data | pass@1 | maj@16 abstain | maj@16 reported | unparsed | chars | Σq² std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base, 1k | – | 25.1 | 26.3 | 32.8 | 39.3% | nan | 0.638 |
| base, 4k | – | 29.9 | 31.2 | 37.7 | 27.5% | nan | 0.624 |
| GRPO | ViRL39K s0 | 29.3 | 33.4 | 33.4 | 0.1% | 878 | 0.506 |
| GRPO | **MMMU test** | 31.8 | 36.1 | 36.2 | 0.2% | 1041 | 0.548 |
| collision | ViRL39K s0 | 32.1 | 35.9 | 38.4 | 6.6% | 1782 | 0.542 |
| collision | **MMMU test** | 31.1 | 33.6 | 38.1 | 14.0% | 1856 | 0.557 |
| D-FUSEr | ViRL39K s0 | 30.3 | 34.8 | 34.9 | 0.3% | nan | 0.517 |
| D-FUSEr | **MMMU test** | 32.1 | 36.4 | 36.4 | 0.5% | 1336 | 0.535 |

ViRL39K seeds 0-2 for scale (mean ± SD over seeds):

| arm | pass@1 | maj@16 abstain |
| --- | --- | --- |
| GRPO (3 seeds) | 30.1 ± 0.7 | 34.2 ± 0.7 |
| collision (3 seeds) | 31.0 ± 1.0 | 35.1 ± 0.9 |
| D-FUSEr (3 seeds) | 31.0 ± 0.8 | 35.5 ± 0.7 |

Paired differences (pp, 95% CI):

- GRPO, MMMU − ViRL39K: pass@1 +2.49 [+1.76, +3.16]; maj@16 abstain +2.74 [+1.14, +4.44]
- GRPO MMMU − base 4k: pass@1 +1.97 [+0.71, +3.24]; maj@16 abstain +4.88 [+2.72, +7.04]
- collision, MMMU − ViRL39K: pass@1 -0.97 [-1.69, -0.23]; maj@16 abstain -2.31 [-3.90, -0.69]
- collision MMMU − base 4k: pass@1 +1.27 [+0.42, +2.15]; maj@16 abstain +2.38 [+0.74, +4.06]
- D-FUSEr, MMMU − ViRL39K: pass@1 +1.78 [+1.07, +2.47]; maj@16 abstain +1.54 [-0.05, +3.17]
- D-FUSEr MMMU − base 4k: pass@1 +2.22 [+1.04, +3.38]; maj@16 abstain +5.14 [+3.16, +7.18]
- collision − GRPO, ViRL39K s0: pass@1 +2.75 [+1.97, +3.58]; maj@16 abstain +2.55 [+0.76, +4.32]; maj@16 reported +5.03 [+3.32, +6.86]
- collision − GRPO, MMMU: pass@1 -0.70 [-1.65, +0.23]; maj@16 abstain -2.50 [-4.37, -0.58]; maj@16 reported +1.92 [+0.18, +3.76]
- D-FUSEr − GRPO, ViRL39K s0: pass@1 +0.95 [+0.31, +1.57]; maj@16 abstain +1.46 [-0.11, +3.00]; maj@16 reported +1.49 [-0.01, +3.08]
- D-FUSEr − GRPO, MMMU: pass@1 +0.24 [-0.42, +0.86]; maj@16 abstain +0.26 [-1.24, +1.74]; maj@16 reported +0.23 [-1.34, +1.78]

Residual = maj@16 abstain − what the run's k-of-16 profile predicts (f(k) pooled over the runs listed), i.e. what the error structure adds at equal pass@1 profile:

- base4k -1.36; grpoB_s0 +0.89; collisionB_s0 +0.00; dfuser +0.84; grpoM_s0 +0.14; collisionM_s0 -0.83; dfuserM_s0 +0.32

### Leakage check: MMMU-Pro questions by MMMU source split

The MMMU pool comes from MMMU test only. A gain driven by leftover near-duplicates would be larger on the test-derived questions.

| run | pass@1, from MMMU validation (n = 544) | pass@1, from MMMU test (n = 1047) |
| --- | --- | --- |
| base4k | 28.8 | 30.4 |
| grpoB_s0 | 27.3 | 30.4 |
| grpoM_s0 | 30.0 | 32.8 |
| collisionB_s0 | 29.5 | 33.4 |
| collisionM_s0 | 28.4 | 32.5 |
| dfuser | 28.2 | 31.4 |
| dfuserM_s0 | 29.5 | 33.4 |

- GRPO, MMMU − ViRL39K pass@1: validation-derived +2.7, test-derived +2.4; test − validation -0.3 [-1.9, +1.1]
- collision, MMMU − ViRL39K pass@1: validation-derived -1.1, test-derived -0.9; test − validation +0.1 [-1.3, +1.6]
- D-FUSEr, MMMU − ViRL39K pass@1: validation-derived +1.3, test-derived +2.1; test − validation +0.8 [-0.6, +2.1]

## MMStar, n = 1500

| run | training data | pass@1 | maj@16 abstain | maj@16 reported | unparsed | chars | Σq² std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base, 1k | – | 51.0 | 53.8 | 57.9 | 11.1% | nan | 0.779 |
| base, 4k | – | 53.6 | 57.0 | 59.4 | 6.5% | nan | 0.774 |
| GRPO | ViRL39K s0 | 50.1 | 53.5 | 53.6 | 0.3% | 547 | 0.741 |
| GRPO | **MMMU test** | 52.2 | 54.9 | 55.0 | 0.4% | 619 | 0.756 |
| collision | ViRL39K s0 | 52.3 | 55.5 | 56.1 | 1.6% | 1002 | 0.750 |
| collision | **MMMU test** | 52.6 | 55.8 | 57.5 | 3.4% | 983 | 0.757 |
| D-FUSEr | ViRL39K s0 | 50.8 | 53.6 | 53.6 | 0.2% | nan | 0.734 |
| D-FUSEr | **MMMU test** | 52.6 | 55.6 | 55.6 | 0.2% | 781 | 0.754 |

ViRL39K seeds 0-2 for scale (mean ± SD over seeds):

| arm | pass@1 | maj@16 abstain |
| --- | --- | --- |
| GRPO (3 seeds) | 50.3 ± 0.3 | 53.4 ± 0.1 |
| collision (3 seeds) | 51.1 ± 1.0 | 53.9 ± 1.6 |
| D-FUSEr (3 seeds) | 51.5 ± 1.1 | 54.3 ± 0.9 |

Paired differences (pp, 95% CI):

- GRPO, MMMU − ViRL39K: pass@1 +2.17 [+1.45, +2.90]; maj@16 abstain +1.49 [-0.04, +3.17]
- GRPO MMMU − base 4k: pass@1 -1.35 [-2.40, -0.23]; maj@16 abstain -2.09 [-4.19, -0.03]
- collision, MMMU − ViRL39K: pass@1 +0.33 [-0.47, +1.09]; maj@16 abstain +0.32 [-1.43, +2.03]
- collision MMMU − base 4k: pass@1 -0.94 [-1.75, -0.10]; maj@16 abstain -1.21 [-2.91, +0.46]
- D-FUSEr, MMMU − ViRL39K: pass@1 +1.82 [+1.07, +2.59]; maj@16 abstain +2.02 [+0.41, +3.77]
- D-FUSEr MMMU − base 4k: pass@1 -0.93 [-2.01, +0.09]; maj@16 abstain -1.44 [-3.33, +0.52]
- collision − GRPO, ViRL39K s0: pass@1 +2.25 [+1.46, +3.05]; maj@16 abstain +2.05 [+0.17, +3.89]; maj@16 reported +2.49 [+0.62, +4.40]
- collision − GRPO, MMMU: pass@1 +0.42 [-0.52, +1.36]; maj@16 abstain +0.88 [-1.02, +2.74]; maj@16 reported +2.41 [+0.66, +4.19]
- D-FUSEr − GRPO, ViRL39K s0: pass@1 +0.78 [+0.09, +1.44]; maj@16 abstain +0.12 [-1.39, +1.71]; maj@16 reported +0.05 [-1.42, +1.58]
- D-FUSEr − GRPO, MMMU: pass@1 +0.43 [-0.26, +1.19]; maj@16 abstain +0.64 [-0.90, +2.20]; maj@16 reported +0.54 [-1.00, +2.16]

Residual = maj@16 abstain − what the run's k-of-16 profile predicts (f(k) pooled over the runs listed), i.e. what the error structure adds at equal pass@1 profile:

- base4k +0.02; grpoB_s0 +0.32; collisionB_s0 +0.18; dfuser -0.26; grpoM_s0 -0.00; collisionM_s0 -0.09; dfuserM_s0 -0.16

## Training logs (means over steps 1-10 and 51-60)

| run | reward acc 1-10 | reward acc 51-60 | chars 1-10 | chars 51-60 | cut off 1-10 | cut off 51-60 | wrong Σq² 51-60 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grpoB_s0 | 0.401 | 0.486 | 2266 | 952 | 41.1% | 0.0% | 0.705 |
| grpoM_s0 | 0.366 | 0.461 | 2252 | 1076 | 37.0% | 0.0% | 0.783 |
| collisionB_s0 | 0.388 | 0.499 | 2255 | 1781 | 39.6% | 9.1% | 0.770 |
| collisionM_s0 | 0.356 | 0.428 | 2303 | 1821 | 37.2% | 19.0% | 0.768 |
| dfuser | 0.399 | 0.492 | 2221 | 1154 | 37.8% | 0.0% | 0.675 |
| dfuserM_s0 | 0.364 | 0.504 | 2239 | 1204 | 35.9% | 0.2% | 0.739 |

