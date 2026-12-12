# Phase-1 recount of committed results

## mmmu (n = 1591 questions; seeds: base 1, base4k 1, grpo 2, collision 2, csr 2, edas 2, dfuser 1, collisionmin 1, csrmin 1)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 39.27% | 0.2512 | 0.3283 | 0.2633 | 0.2514 | +7.69 pp |
| base4k | 27.51% | 0.2985 | 0.3772 | 0.3124 | 0.3016 | +7.57 pp |
| grpo | 0.22% | 0.3033 | 0.3458 | 0.3457 | 0.3445 | +0.14 pp |
| collision | 1.89% | 0.3208 | 0.3757 | 0.3711 | 0.3622 | +1.35 pp |
| csr | 0.59% | 0.3156 | 0.3675 | 0.3664 | 0.3638 | +0.37 pp |
| edas | 0.34% | 0.2802 | 0.3174 | 0.3169 | 0.3154 | +0.20 pp |
| dfuser | 0.26% | 0.3029 | 0.3488 | 0.3484 | 0.3467 | +0.21 pp |
| collisionmin | 0.10% | 0.2968 | 0.3374 | 0.3366 | 0.3358 | +0.17 pp |
| csrmin | 0.17% | 0.3035 | 0.3372 | 0.3370 | 0.3370 | +0.02 pp |

- collision − grpo (pp, 95% CI): p1 +1.75 [+1.20, +2.29]; maj +2.99 [+1.81, +4.21]; maj_abstain +2.54 [+1.40, +3.70]; maj_worst +1.77 [+0.67, +2.90]
- csr − grpo (pp, 95% CI): p1 +1.23 [+0.73, +1.69]; maj +2.17 [+1.02, +3.28]; maj_abstain +2.07 [+0.94, +3.20]; maj_worst +1.93 [+0.80, +3.00]
- collision − csr (pp, 95% CI): p1 +0.52 [+0.01, +0.99]; maj +0.82 [-0.34, +2.02]; maj_abstain +0.47 [-0.67, +1.67]; maj_worst -0.16 [-1.30, +0.91]
- grpo − base4k (pp, 95% CI): p1 +0.48 [-0.70, +1.62]; maj -3.14 [-5.11, -1.13]; maj_abstain +3.32 [+1.42, +5.18]; maj_worst +4.29 [+2.47, +6.18]
- collision − base4k (pp, 95% CI): p1 +2.23 [+1.16, +3.31]; maj -0.15 [-2.10, +1.69]; maj_abstain +5.87 [+4.06, +7.68]; maj_worst +6.06 [+4.27, +7.80]
- collisionmin − grpo (pp, 95% CI): p1 -0.66 [-1.23, -0.13]; maj -0.84 [-2.15, +0.41]; maj_abstain -0.91 [-2.15, +0.37]; maj_worst -0.87 [-2.10, +0.42]
- csrmin − grpo (pp, 95% CI): p1 +0.02 [-0.52, +0.55]; maj -0.86 [-2.05, +0.34]; maj_abstain -0.87 [-2.15, +0.32]; maj_worst -0.75 [-1.99, +0.56]
- dfuser − grpo (pp, 95% CI): p1 -0.05 [-0.61, +0.48]; maj +0.29 [-1.00, +1.59]; maj_abstain +0.28 [-1.02, +1.54]; maj_worst +0.22 [-1.05, +1.58]
- collisionmin − collision (pp, 95% CI): p1 -2.40 [-3.12, -1.70]; maj -3.83 [-5.41, -2.32]; maj_abstain -3.45 [-4.96, -1.99]; maj_worst -2.64 [-4.15, -1.11]
- csrmin − csr (pp, 95% CI): p1 -1.21 [-1.73, -0.65]; maj -3.03 [-4.34, -1.74]; maj_abstain -2.94 [-4.25, -1.68]; maj_worst -2.68 [-3.97, -1.43]
- collisionmin − csrmin (pp, 95% CI): p1 -0.67 [-1.30, -0.03]; maj +0.02 [-1.47, +1.55]; maj_abstain -0.04 [-1.55, +1.37]; maj_worst -0.12 [-1.67, +1.46]
- dfuser − csr (pp, 95% CI): p1 -1.27 [-1.81, -0.69]; maj -1.88 [-3.24, -0.50]; maj_abstain -1.80 [-3.17, -0.37]; maj_worst -1.71 [-3.10, -0.21]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 870 | 0.648 | 0.636 | 0.724 | 0.719 | 0.629 | 43.2% |
| base4k | 1029 | 0.630 | 0.623 | 0.712 | 0.712 | 0.658 | 41.9% |
| grpo | 1445 | 0.509 | 0.513 | 0.607 | 0.610 | 0.901 | 26.5% |
| collision | 1418 | 0.525 | 0.524 | 0.621 | 0.620 | 0.877 | 29.0% |
| csr | 1432 | 0.523 | 0.521 | 0.618 | 0.617 | 0.882 | 28.8% |
| edas | 1471 | 0.476 | 0.488 | 0.577 | 0.586 | 0.960 | 23.0% |
| dfuser | 1453 | 0.510 | 0.513 | 0.609 | 0.611 | 0.907 | 28.0% |
| collisionmin | 1443 | 0.509 | 0.516 | 0.608 | 0.612 | 0.898 | 27.9% |
| csrmin | 1445 | 0.517 | 0.520 | 0.614 | 0.616 | 0.888 | 28.3% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.2512 | 0.3283 | +4.01 pp | 0.2633 | -1.78 pp | 38.9% |
| base4k | 0.2985 | 0.3772 | +3.79 pp | 0.3124 | -1.82 pp | 41.8% |
| grpo | 0.3033 | 0.3458 | -0.96 pp | 0.3457 | +0.18 pp | 58.2% |
| collision | 0.3208 | 0.3757 | -0.11 pp | 0.3711 | +0.53 pp | 54.6% |
| csr | 0.3156 | 0.3675 | -0.47 pp | 0.3664 | +0.52 pp | 55.0% |
| edas | 0.2802 | 0.3174 | -0.55 pp | 0.3169 | +0.71 pp | 62.8% |
| dfuser | 0.3029 | 0.3488 | -0.97 pp | 0.3484 | +0.16 pp | 54.2% |
| collisionmin | 0.2968 | 0.3374 | -1.03 pp | 0.3366 | +0.05 pp | 55.2% |
| csrmin | 0.3035 | 0.3372 | -1.63 pp | 0.3370 | -0.50 pp | 55.5% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped +0.84 [+0.08, +1.60] pp; abstain +0.35 [-0.38, +1.04] pp
- residual csr − grpo: dropped +0.49 [-0.24, +1.23] pp; abstain +0.34 [-0.35, +1.08] pp
- residual edas − grpo: dropped +0.41 [-0.33, +1.16] pp; abstain +0.54 [-0.22, +1.28] pp
- residual collision − csr: dropped +0.35 [-0.41, +1.07] pp; abstain +0.01 [-0.70, +0.71] pp
- residual grpo − base: dropped -4.96 [-6.21, -3.67] pp; abstain +1.96 [+1.13, +2.85] pp
- residual grpo − base4k: dropped -4.75 [-5.97, -3.53] pp; abstain +1.99 [+1.17, +2.83] pp
- residual collisionmin − grpo: dropped -0.08 [-0.94, +0.75] pp; abstain -0.13 [-0.97, +0.74] pp
- residual csrmin − grpo: dropped -0.68 [-1.49, +0.16] pp; abstain -0.67 [-1.48, +0.10] pp
- residual dfuser − grpo: dropped -0.01 [-0.91, +0.90] pp; abstain -0.01 [-0.95, +0.87] pp
- residual collisionmin − collision: dropped -0.92 [-1.87, -0.03] pp; abstain -0.47 [-1.36, +0.41] pp
- residual csrmin − csr: dropped -1.17 [-2.06, -0.25] pp; abstain -1.01 [-1.85, -0.13] pp
- residual collisionmin − csrmin: dropped +0.60 [-0.35, +1.56] pp; abstain +0.55 [-0.40, +1.50] pp
- residual dfuser − csr: dropped -0.50 [-1.39, +0.45] pp; abstain -0.35 [-1.29, +0.61] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.23 (n=67) | 0.40 (n=44) | 0.48 (n=43) | 0.63 (n=41) | 0.69 (n=35) | 0.96 (n=27) |
| base4k | 0.17 (n=80) | 0.25 (n=68) | 0.31 (n=53) | 0.59 (n=28) | 0.67 (n=53) | 0.95 (n=32) |
| grpo | 0.02 (n=218) | 0.13 (n=170) | 0.34 (n=138) | 0.56 (n=114) | 0.71 (n=119) | 0.95 (n=111) |
| collision | 0.03 (n=198) | 0.17 (n=182) | 0.35 (n=126) | 0.61 (n=115) | 0.79 (n=121) | 0.94 (n=92) |
| csr | 0.02 (n=182) | 0.15 (n=181) | 0.36 (n=147) | 0.57 (n=121) | 0.85 (n=105) | 0.91 (n=112) |
| edas | 0.03 (n=265) | 0.16 (n=199) | 0.32 (n=144) | 0.64 (n=147) | 0.76 (n=108) | 0.94 (n=90) |
| dfuser | 0.03 (n=100) | 0.17 (n=80) | 0.35 (n=80) | 0.52 (n=64) | 0.70 (n=60) | 0.92 (n=46) |
| collisionmin | 0.02 (n=113) | 0.16 (n=78) | 0.26 (n=74) | 0.62 (n=65) | 0.72 (n=56) | 0.93 (n=43) |
| csrmin | 0.01 (n=108) | 0.07 (n=88) | 0.28 (n=70) | 0.58 (n=65) | 0.74 (n=72) | 0.87 (n=35) |

