# Phase-1 recount of committed results

## mmmu (n = 1591 questions; seeds: base 1, base4k 1, grpo 2, collision 2, csr 2, edas 3, dfuser 2, collisionmin 3, csrmin 3)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 39.27% | 0.2512 | 0.3283 | 0.2633 | 0.2514 | +7.69 pp |
| base4k | 27.51% | 0.2985 | 0.3772 | 0.3124 | 0.3016 | +7.57 pp |
| grpo | 0.22% | 0.3033 | 0.3458 | 0.3457 | 0.3445 | +0.14 pp |
| collision | 1.89% | 0.3208 | 0.3757 | 0.3711 | 0.3622 | +1.35 pp |
| csr | 0.59% | 0.3156 | 0.3675 | 0.3664 | 0.3638 | +0.37 pp |
| edas | 0.35% | 0.2827 | 0.3249 | 0.3246 | 0.3225 | +0.24 pp |
| dfuser | 0.27% | 0.3057 | 0.3516 | 0.3512 | 0.3493 | +0.23 pp |
| collisionmin | 0.15% | 0.3008 | 0.3389 | 0.3386 | 0.3381 | +0.08 pp |
| csrmin | 0.20% | 0.3052 | 0.3465 | 0.3460 | 0.3456 | +0.09 pp |

- collision − grpo (pp, 95% CI): p1 +1.75 [+1.20, +2.29]; maj +2.99 [+1.81, +4.21]; maj_abstain +2.54 [+1.40, +3.70]; maj_worst +1.77 [+0.67, +2.90]
- csr − grpo (pp, 95% CI): p1 +1.23 [+0.73, +1.69]; maj +2.17 [+1.02, +3.28]; maj_abstain +2.07 [+0.94, +3.20]; maj_worst +1.93 [+0.80, +3.00]
- collision − csr (pp, 95% CI): p1 +0.52 [+0.01, +0.99]; maj +0.82 [-0.34, +2.02]; maj_abstain +0.47 [-0.67, +1.67]; maj_worst -0.16 [-1.30, +0.91]
- grpo − base4k (pp, 95% CI): p1 +0.48 [-0.70, +1.62]; maj -3.14 [-5.11, -1.13]; maj_abstain +3.32 [+1.42, +5.18]; maj_worst +4.29 [+2.47, +6.18]
- collision − base4k (pp, 95% CI): p1 +2.23 [+1.16, +3.31]; maj -0.15 [-2.10, +1.69]; maj_abstain +5.87 [+4.06, +7.68]; maj_worst +6.06 [+4.27, +7.80]
- collisionmin − grpo (pp, 95% CI): p1 -0.26 [-0.69, +0.16]; maj -0.69 [-1.74, +0.29]; maj_abstain -0.71 [-1.67, +0.30]; maj_worst -0.64 [-1.62, +0.40]
- csrmin − grpo (pp, 95% CI): p1 +0.18 [-0.23, +0.60]; maj +0.06 [-0.91, +1.03]; maj_abstain +0.03 [-0.96, +1.00]; maj_worst +0.11 [-0.87, +1.09]
- dfuser − grpo (pp, 95% CI): p1 +0.23 [-0.23, +0.68]; maj +0.58 [-0.52, +1.65]; maj_abstain +0.55 [-0.55, +1.66]; maj_worst +0.48 [-0.58, +1.63]
- collisionmin − collision (pp, 95% CI): p1 -2.01 [-2.55, -1.44]; maj -3.68 [-4.93, -2.50]; maj_abstain -3.25 [-4.45, -2.11]; maj_worst -2.41 [-3.62, -1.17]
- csrmin − csr (pp, 95% CI): p1 -1.04 [-1.47, -0.62]; maj -2.10 [-3.18, -1.11]; maj_abstain -2.04 [-3.10, -1.05]; maj_worst -1.82 [-2.87, -0.80]
- collisionmin − csrmin (pp, 95% CI): p1 -0.44 [-0.81, -0.09]; maj -0.76 [-1.68, +0.17]; maj_abstain -0.74 [-1.62, +0.14]; maj_worst -0.75 [-1.64, +0.15]
- dfuser − csr (pp, 95% CI): p1 -0.99 [-1.44, -0.52]; maj -1.59 [-2.78, -0.45]; maj_abstain -1.53 [-2.70, -0.40]; maj_worst -1.45 [-2.59, -0.21]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 870 | 0.648 | 0.636 | 0.724 | 0.719 | 0.631 | 43.2% |
| base4k | 1029 | 0.630 | 0.623 | 0.712 | 0.712 | 0.659 | 41.9% |
| grpo | 1445 | 0.509 | 0.511 | 0.607 | 0.609 | 0.905 | 26.5% |
| collision | 1418 | 0.525 | 0.522 | 0.621 | 0.619 | 0.880 | 29.0% |
| csr | 1432 | 0.523 | 0.520 | 0.618 | 0.616 | 0.885 | 28.8% |
| edas | 1471 | 0.482 | 0.492 | 0.582 | 0.590 | 0.954 | 23.9% |
| dfuser | 1448 | 0.508 | 0.509 | 0.606 | 0.607 | 0.914 | 27.3% |
| collisionmin | 1441 | 0.510 | 0.515 | 0.608 | 0.611 | 0.901 | 27.8% |
| csrmin | 1435 | 0.521 | 0.524 | 0.619 | 0.621 | 0.883 | 28.6% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.2512 | 0.3283 | +4.17 pp | 0.2633 | -1.84 pp | 38.9% |
| base4k | 0.2985 | 0.3772 | +3.99 pp | 0.3124 | -1.90 pp | 41.8% |
| grpo | 0.3033 | 0.3458 | -0.69 pp | 0.3457 | +0.08 pp | 58.2% |
| collision | 0.3208 | 0.3757 | +0.14 pp | 0.3711 | +0.43 pp | 54.6% |
| csr | 0.3156 | 0.3675 | -0.23 pp | 0.3664 | +0.41 pp | 55.0% |
| edas | 0.2827 | 0.3249 | -0.02 pp | 0.3246 | +0.82 pp | 63.5% |
| dfuser | 0.3057 | 0.3516 | -0.81 pp | 0.3512 | -0.07 pp | 57.9% |
| collisionmin | 0.3008 | 0.3389 | -0.90 pp | 0.3386 | -0.12 pp | 61.4% |
| csrmin | 0.3052 | 0.3465 | -0.75 pp | 0.3460 | -0.02 pp | 59.9% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped +0.83 [+0.06, +1.58] pp; abstain +0.34 [-0.38, +1.04] pp
- residual csr − grpo: dropped +0.46 [-0.26, +1.20] pp; abstain +0.33 [-0.37, +1.06] pp
- residual edas − grpo: dropped +0.66 [-0.04, +1.40] pp; abstain +0.74 [-0.00, +1.42] pp
- residual collision − csr: dropped +0.36 [-0.40, +1.08] pp; abstain +0.01 [-0.70, +0.72] pp
- residual grpo − base: dropped -4.86 [-6.11, -3.56] pp; abstain +1.92 [+1.09, +2.81] pp
- residual grpo − base4k: dropped -4.68 [-5.91, -3.45] pp; abstain +1.98 [+1.14, +2.81] pp
- residual collisionmin − grpo: dropped -0.21 [-0.88, +0.47] pp; abstain -0.21 [-0.88, +0.55] pp
- residual csrmin − grpo: dropped -0.06 [-0.75, +0.63] pp; abstain -0.10 [-0.75, +0.56] pp
- residual dfuser − grpo: dropped -0.12 [-0.85, +0.63] pp; abstain -0.15 [-0.94, +0.59] pp
- residual collisionmin − collision: dropped -1.04 [-1.75, -0.32] pp; abstain -0.55 [-1.25, +0.09] pp
- residual csrmin − csr: dropped -0.52 [-1.20, +0.15] pp; abstain -0.43 [-1.14, +0.27] pp
- residual collisionmin − csrmin: dropped -0.15 [-0.75, +0.48] pp; abstain -0.11 [-0.69, +0.47] pp
- residual dfuser − csr: dropped -0.58 [-1.33, +0.20] pp; abstain -0.48 [-1.24, +0.29] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.23 (n=67) | 0.40 (n=44) | 0.48 (n=43) | 0.63 (n=41) | 0.69 (n=35) | 0.96 (n=27) |
| base4k | 0.17 (n=80) | 0.25 (n=68) | 0.31 (n=53) | 0.59 (n=28) | 0.67 (n=53) | 0.95 (n=32) |
| grpo | 0.02 (n=218) | 0.13 (n=170) | 0.34 (n=138) | 0.56 (n=114) | 0.71 (n=119) | 0.95 (n=111) |
| collision | 0.03 (n=198) | 0.17 (n=182) | 0.35 (n=126) | 0.61 (n=115) | 0.79 (n=121) | 0.94 (n=92) |
| csr | 0.02 (n=182) | 0.15 (n=181) | 0.36 (n=147) | 0.57 (n=121) | 0.85 (n=105) | 0.91 (n=112) |
| edas | 0.03 (n=371) | 0.17 (n=295) | 0.35 (n=219) | 0.65 (n=221) | 0.73 (n=181) | 0.95 (n=136) |
| dfuser | 0.02 (n=205) | 0.16 (n=170) | 0.38 (n=146) | 0.48 (n=128) | 0.73 (n=119) | 0.91 (n=90) |
| collisionmin | 0.02 (n=329) | 0.17 (n=263) | 0.29 (n=219) | 0.56 (n=187) | 0.73 (n=165) | 0.90 (n=147) |
| csrmin | 0.01 (n=323) | 0.10 (n=258) | 0.36 (n=205) | 0.61 (n=201) | 0.75 (n=164) | 0.87 (n=143) |

