# Phase-1 recount of committed results

## mmmu (n = 1591 questions; seeds: base 1, grpo 2, collision 2, csr 2, edas 2)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 39.27% | 0.2512 | 0.3283 | 0.2633 | 0.2514 | +7.69 pp |
| grpo | 0.22% | 0.3033 | 0.3458 | 0.3457 | 0.3445 | +0.14 pp |
| collision | 1.89% | 0.3208 | 0.3757 | 0.3711 | 0.3622 | +1.35 pp |
| csr | 0.59% | 0.3156 | 0.3675 | 0.3664 | 0.3638 | +0.37 pp |
| edas | 0.34% | 0.2802 | 0.3174 | 0.3169 | 0.3154 | +0.20 pp |

- collision − grpo (pp, 95% CI): maj +2.99 [+1.81, +4.21]; maj_abstain +2.54 [+1.40, +3.70]; maj_worst +1.77 [+0.67, +2.90]
- csr − grpo (pp, 95% CI): maj +2.17 [+1.02, +3.28]; maj_abstain +2.07 [+0.94, +3.20]; maj_worst +1.93 [+0.80, +3.00]
- collision − csr (pp, 95% CI): maj +0.82 [-0.34, +2.02]; maj_abstain +0.47 [-0.67, +1.67]; maj_worst -0.16 [-1.30, +0.91]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 870 | 0.648 | 0.635 | 0.724 | 0.719 | 0.631 | 43.2% |
| grpo | 1445 | 0.509 | 0.511 | 0.607 | 0.609 | 0.904 | 26.5% |
| collision | 1418 | 0.525 | 0.523 | 0.621 | 0.620 | 0.879 | 29.0% |
| csr | 1432 | 0.523 | 0.520 | 0.618 | 0.616 | 0.884 | 28.8% |
| edas | 1471 | 0.476 | 0.487 | 0.577 | 0.585 | 0.962 | 23.0% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.2512 | 0.3283 | +4.03 pp | 0.2633 | -1.92 pp | 38.9% |
| grpo | 0.3033 | 0.3458 | -0.94 pp | 0.3457 | -0.07 pp | 58.2% |
| collision | 0.3208 | 0.3757 | -0.10 pp | 0.3711 | +0.29 pp | 54.6% |
| csr | 0.3156 | 0.3675 | -0.47 pp | 0.3664 | +0.28 pp | 55.0% |
| edas | 0.2802 | 0.3174 | -0.50 pp | 0.3169 | +0.46 pp | 62.8% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped +0.84 [+0.07, +1.60] pp; abstain +0.35 [-0.38, +1.05] pp
- residual csr − grpo: dropped +0.47 [-0.25, +1.20] pp; abstain +0.34 [-0.35, +1.07] pp
- residual edas − grpo: dropped +0.44 [-0.31, +1.19] pp; abstain +0.53 [-0.24, +1.27] pp
- residual collision − csr: dropped +0.37 [-0.40, +1.09] pp; abstain +0.01 [-0.70, +0.72] pp
- residual grpo − base: dropped -4.97 [-6.23, -3.69] pp; abstain +1.86 [+1.02, +2.75] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.23 (n=67) | 0.40 (n=44) | 0.48 (n=43) | 0.63 (n=41) | 0.69 (n=35) | 0.96 (n=27) |
| grpo | 0.02 (n=218) | 0.13 (n=170) | 0.34 (n=138) | 0.56 (n=114) | 0.71 (n=119) | 0.95 (n=111) |
| collision | 0.03 (n=198) | 0.17 (n=182) | 0.35 (n=126) | 0.61 (n=115) | 0.79 (n=121) | 0.94 (n=92) |
| csr | 0.02 (n=182) | 0.15 (n=181) | 0.36 (n=147) | 0.57 (n=121) | 0.85 (n=105) | 0.91 (n=112) |
| edas | 0.03 (n=265) | 0.16 (n=199) | 0.32 (n=144) | 0.64 (n=147) | 0.76 (n=108) | 0.94 (n=90) |

## mmstar (n = 1500 questions; seeds: base 1, grpo 2, collision 2, csr 2, edas 2)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 11.14% | 0.5104 | 0.5787 | 0.5378 | 0.5260 | +5.27 pp |
| grpo | 0.30% | 0.5089 | 0.5415 | 0.5402 | 0.5389 | +0.26 pp |
| collision | 0.62% | 0.5217 | 0.5510 | 0.5503 | 0.5492 | +0.18 pp |
| csr | 0.26% | 0.5184 | 0.5459 | 0.5458 | 0.5456 | +0.03 pp |
| edas | 0.31% | 0.4739 | 0.5002 | 0.4989 | 0.4976 | +0.26 pp |

- collision − grpo (pp, 95% CI): maj +0.95 [-0.24, +2.11]; maj_abstain +1.01 [-0.13, +2.17]; maj_worst +1.03 [-0.19, +2.16]
- csr − grpo (pp, 95% CI): maj +0.44 [-0.72, +1.53]; maj_abstain +0.56 [-0.54, +1.68]; maj_worst +0.67 [-0.43, +1.88]
- collision − csr (pp, 95% CI): maj +0.51 [-0.43, +1.56]; maj_abstain +0.46 [-0.52, +1.45]; maj_worst +0.36 [-0.62, +1.33]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 917 | 0.783 | 0.778 | 0.835 | 0.832 | 0.352 | 66.6% |
| grpo | 1134 | 0.739 | 0.739 | 0.800 | 0.800 | 0.412 | 58.3% |
| collision | 1097 | 0.751 | 0.749 | 0.812 | 0.811 | 0.397 | 60.7% |
| csr | 1114 | 0.746 | 0.745 | 0.807 | 0.806 | 0.404 | 59.9% |
| edas | 1202 | 0.705 | 0.709 | 0.773 | 0.776 | 0.462 | 52.0% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.5104 | 0.5787 | +3.82 pp | 0.5378 | +0.18 pp | 31.1% |
| grpo | 0.5089 | 0.5415 | -0.45 pp | 0.5402 | -0.04 pp | 42.7% |
| collision | 0.5217 | 0.5510 | -0.62 pp | 0.5503 | -0.19 pp | 40.9% |
| csr | 0.5184 | 0.5459 | -0.87 pp | 0.5458 | -0.38 pp | 42.2% |
| edas | 0.4739 | 0.5002 | +0.02 pp | 0.4989 | +0.52 pp | 47.8% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped -0.17 [-0.80, +0.46] pp; abstain -0.14 [-0.74, +0.45] pp
- residual csr − grpo: dropped -0.42 [-1.05, +0.21] pp; abstain -0.34 [-0.96, +0.29] pp
- residual edas − grpo: dropped +0.46 [-0.19, +1.18] pp; abstain +0.56 [-0.10, +1.20] pp
- residual collision − csr: dropped +0.25 [-0.37, +0.86] pp; abstain +0.19 [-0.41, +0.81] pp
- residual grpo − base: dropped -4.26 [-5.34, -3.22] pp; abstain -0.22 [-0.93, +0.57] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.16 (n=75) | 0.15 (n=48) | 0.23 (n=60) | 0.45 (n=51) | 0.51 (n=36) | 0.89 (n=38) |
| grpo | 0.00 (n=156) | 0.00 (n=139) | 0.09 (n=135) | 0.22 (n=124) | 0.50 (n=120) | 0.82 (n=114) |
| collision | 0.00 (n=168) | 0.00 (n=131) | 0.07 (n=121) | 0.23 (n=116) | 0.46 (n=116) | 0.83 (n=112) |
| csr | 0.00 (n=154) | 0.00 (n=136) | 0.05 (n=117) | 0.24 (n=137) | 0.44 (n=111) | 0.80 (n=116) |
| edas | 0.00 (n=180) | 0.01 (n=187) | 0.06 (n=168) | 0.32 (n=141) | 0.49 (n=137) | 0.89 (n=137) |

