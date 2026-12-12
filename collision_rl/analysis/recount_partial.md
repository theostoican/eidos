# Phase-1 recount of committed results

## mmmu (n = 1591 questions; seeds: base 1, base4k 1, grpo 2, collision 2, csr 2, edas 2)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 39.27% | 0.2512 | 0.3283 | 0.2633 | 0.2514 | +7.69 pp |
| base4k | 27.51% | 0.2985 | 0.3772 | 0.3124 | 0.3016 | +7.57 pp |
| grpo | 0.22% | 0.3033 | 0.3458 | 0.3457 | 0.3445 | +0.14 pp |
| collision | 1.89% | 0.3208 | 0.3757 | 0.3711 | 0.3622 | +1.35 pp |
| csr | 0.59% | 0.3156 | 0.3675 | 0.3664 | 0.3638 | +0.37 pp |
| edas | 0.34% | 0.2802 | 0.3174 | 0.3169 | 0.3154 | +0.20 pp |

- collision − grpo (pp, 95% CI): maj +2.99 [+1.81, +4.21]; maj_abstain +2.54 [+1.40, +3.70]; maj_worst +1.77 [+0.67, +2.90]
- csr − grpo (pp, 95% CI): maj +2.17 [+1.02, +3.28]; maj_abstain +2.07 [+0.94, +3.20]; maj_worst +1.93 [+0.80, +3.00]
- collision − csr (pp, 95% CI): maj +0.82 [-0.34, +2.02]; maj_abstain +0.47 [-0.67, +1.67]; maj_worst -0.16 [-1.30, +0.91]
- grpo − base4k (pp, 95% CI): maj -3.14 [-5.11, -1.13]; maj_abstain +3.32 [+1.42, +5.18]; maj_worst +4.29 [+2.47, +6.18]
- collision − base4k (pp, 95% CI): maj -0.15 [-2.10, +1.69]; maj_abstain +5.87 [+4.06, +7.68]; maj_worst +6.06 [+4.27, +7.80]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 870 | 0.648 | 0.636 | 0.724 | 0.719 | 0.628 | 43.2% |
| base4k | 1029 | 0.630 | 0.623 | 0.712 | 0.712 | 0.657 | 41.9% |
| grpo | 1445 | 0.509 | 0.514 | 0.607 | 0.611 | 0.898 | 26.5% |
| collision | 1418 | 0.525 | 0.525 | 0.621 | 0.621 | 0.874 | 29.0% |
| csr | 1432 | 0.523 | 0.522 | 0.618 | 0.618 | 0.879 | 28.8% |
| edas | 1471 | 0.476 | 0.490 | 0.577 | 0.587 | 0.956 | 23.0% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.2512 | 0.3283 | +3.77 pp | 0.2633 | -1.80 pp | 38.9% |
| base4k | 0.2985 | 0.3772 | +3.50 pp | 0.3124 | -1.84 pp | 41.8% |
| grpo | 0.3033 | 0.3458 | -1.34 pp | 0.3457 | +0.14 pp | 58.2% |
| collision | 0.3208 | 0.3757 | -0.48 pp | 0.3711 | +0.50 pp | 54.6% |
| csr | 0.3156 | 0.3675 | -0.84 pp | 0.3664 | +0.49 pp | 55.0% |
| edas | 0.2802 | 0.3174 | -0.97 pp | 0.3169 | +0.69 pp | 62.8% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped +0.86 [+0.09, +1.61] pp; abstain +0.35 [-0.38, +1.05] pp
- residual csr − grpo: dropped +0.51 [-0.22, +1.24] pp; abstain +0.34 [-0.35, +1.08] pp
- residual edas − grpo: dropped +0.37 [-0.38, +1.12] pp; abstain +0.54 [-0.21, +1.29] pp
- residual collision − csr: dropped +0.35 [-0.42, +1.08] pp; abstain +0.01 [-0.69, +0.71] pp
- residual grpo − base: dropped -5.11 [-6.35, -3.83] pp; abstain +1.94 [+1.11, +2.83] pp
- residual grpo − base4k: dropped -4.84 [-6.06, -3.62] pp; abstain +1.99 [+1.17, +2.83] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.23 (n=67) | 0.40 (n=44) | 0.48 (n=43) | 0.63 (n=41) | 0.69 (n=35) | 0.96 (n=27) |
| base4k | 0.17 (n=80) | 0.25 (n=68) | 0.31 (n=53) | 0.59 (n=28) | 0.67 (n=53) | 0.95 (n=32) |
| grpo | 0.02 (n=218) | 0.13 (n=170) | 0.34 (n=138) | 0.56 (n=114) | 0.71 (n=119) | 0.95 (n=111) |
| collision | 0.03 (n=198) | 0.17 (n=182) | 0.35 (n=126) | 0.61 (n=115) | 0.79 (n=121) | 0.94 (n=92) |
| csr | 0.02 (n=182) | 0.15 (n=181) | 0.36 (n=147) | 0.57 (n=121) | 0.85 (n=105) | 0.91 (n=112) |
| edas | 0.03 (n=265) | 0.16 (n=199) | 0.32 (n=144) | 0.64 (n=147) | 0.76 (n=108) | 0.94 (n=90) |

