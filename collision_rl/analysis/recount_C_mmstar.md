# Phase-1 recount of committed results

## mmstar (n = 1500 questions; seeds: base 1, base4k 1, grpo 2, collision 2, csr 2, edas 3, dfuser 2, collisionmin 3, csrmin 3)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 11.14% | 0.5104 | 0.5787 | 0.5378 | 0.5260 | +5.27 pp |
| base4k | 6.50% | 0.5357 | 0.5943 | 0.5703 | 0.5593 | +3.50 pp |
| grpo | 0.30% | 0.5089 | 0.5415 | 0.5402 | 0.5389 | +0.26 pp |
| collision | 0.62% | 0.5217 | 0.5510 | 0.5503 | 0.5492 | +0.18 pp |
| csr | 0.26% | 0.5184 | 0.5459 | 0.5458 | 0.5456 | +0.03 pp |
| edas | 0.32% | 0.4773 | 0.5042 | 0.5028 | 0.5014 | +0.28 pp |
| dfuser | 0.22% | 0.5087 | 0.5380 | 0.5376 | 0.5365 | +0.15 pp |
| collisionmin | 0.33% | 0.4986 | 0.5202 | 0.5189 | 0.5167 | +0.35 pp |
| csrmin | 0.31% | 0.5058 | 0.5369 | 0.5362 | 0.5346 | +0.23 pp |

- collision − grpo (pp, 95% CI): p1 +1.28 [+0.74, +1.82]; maj +0.95 [-0.24, +2.11]; maj_abstain +1.01 [-0.13, +2.17]; maj_worst +1.03 [-0.19, +2.16]
- csr − grpo (pp, 95% CI): p1 +0.95 [+0.47, +1.43]; maj +0.44 [-0.72, +1.53]; maj_abstain +0.56 [-0.54, +1.68]; maj_worst +0.67 [-0.43, +1.88]
- collision − csr (pp, 95% CI): p1 +0.33 [-0.12, +0.81]; maj +0.51 [-0.43, +1.56]; maj_abstain +0.46 [-0.52, +1.45]; maj_worst +0.36 [-0.62, +1.33]
- grpo − base4k (pp, 95% CI): p1 -2.69 [-3.72, -1.59]; maj -5.28 [-7.08, -3.43]; maj_abstain -3.01 [-4.84, -1.13]; maj_worst -2.04 [-3.83, -0.11]
- collision − base4k (pp, 95% CI): p1 -1.40 [-2.39, -0.42]; maj -4.33 [-6.04, -2.51]; maj_abstain -2.00 [-3.85, -0.18]; maj_worst -1.02 [-2.77, +0.73]
- collisionmin − grpo (pp, 95% CI): p1 -1.03 [-1.51, -0.56]; maj -2.13 [-3.14, -1.07]; maj_abstain -2.13 [-3.11, -1.09]; maj_worst -2.22 [-3.23, -1.18]
- csrmin − grpo (pp, 95% CI): p1 -0.31 [-0.75, +0.13]; maj -0.46 [-1.45, +0.54]; maj_abstain -0.41 [-1.40, +0.60]; maj_worst -0.43 [-1.45, +0.64]
- dfuser − grpo (pp, 95% CI): p1 -0.02 [-0.49, +0.43]; maj -0.35 [-1.49, +0.74]; maj_abstain -0.26 [-1.38, +0.84]; maj_worst -0.24 [-1.33, +0.85]
- collisionmin − collision (pp, 95% CI): p1 -2.32 [-2.92, -1.71]; maj -3.08 [-4.26, -1.87]; maj_abstain -3.14 [-4.34, -1.96]; maj_worst -3.24 [-4.46, -2.06]
- csrmin − csr (pp, 95% CI): p1 -1.27 [-1.74, -0.80]; maj -0.91 [-1.96, +0.10]; maj_abstain -0.96 [-1.94, +0.05]; maj_worst -1.10 [-2.15, -0.13]
- collisionmin − csrmin (pp, 95% CI): p1 -0.72 [-1.13, -0.31]; maj -1.66 [-2.51, -0.82]; maj_abstain -1.73 [-2.57, -0.84]; maj_worst -1.79 [-2.61, -0.88]
- dfuser − csr (pp, 95% CI): p1 -0.97 [-1.46, -0.50]; maj -0.80 [-1.82, +0.22]; maj_abstain -0.81 [-1.88, +0.20]; maj_worst -0.91 [-1.98, +0.13]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 917 | 0.783 | 0.778 | 0.835 | 0.832 | 0.352 | 66.6% |
| base4k | 965 | 0.781 | 0.773 | 0.833 | 0.829 | 0.361 | 66.3% |
| grpo | 1134 | 0.739 | 0.740 | 0.800 | 0.801 | 0.412 | 58.3% |
| collision | 1097 | 0.751 | 0.750 | 0.812 | 0.811 | 0.396 | 60.7% |
| csr | 1114 | 0.746 | 0.745 | 0.807 | 0.806 | 0.403 | 59.9% |
| edas | 1195 | 0.711 | 0.716 | 0.780 | 0.783 | 0.452 | 53.0% |
| dfuser | 1139 | 0.733 | 0.733 | 0.795 | 0.795 | 0.422 | 56.8% |
| collisionmin | 1141 | 0.744 | 0.745 | 0.806 | 0.806 | 0.404 | 58.9% |
| csrmin | 1135 | 0.745 | 0.745 | 0.806 | 0.805 | 0.403 | 59.1% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.5104 | 0.5787 | +3.99 pp | 0.5378 | +0.26 pp | 31.1% |
| base4k | 0.5357 | 0.5943 | +2.07 pp | 0.5703 | +0.01 pp | 31.3% |
| grpo | 0.5089 | 0.5415 | -0.22 pp | 0.5402 | +0.08 pp | 42.7% |
| collision | 0.5217 | 0.5510 | -0.40 pp | 0.5503 | -0.07 pp | 40.9% |
| csr | 0.5184 | 0.5459 | -0.65 pp | 0.5458 | -0.26 pp | 42.2% |
| edas | 0.4773 | 0.5042 | +0.17 pp | 0.5028 | +0.52 pp | 48.0% |
| dfuser | 0.5087 | 0.5380 | -0.43 pp | 0.5376 | -0.03 pp | 43.0% |
| collisionmin | 0.4986 | 0.5202 | -0.75 pp | 0.5189 | -0.46 pp | 45.3% |
| csrmin | 0.5058 | 0.5369 | -0.31 pp | 0.5362 | +0.04 pp | 44.0% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped -0.18 [-0.81, +0.45] pp; abstain -0.15 [-0.75, +0.45] pp
- residual csr − grpo: dropped -0.43 [-1.05, +0.20] pp; abstain -0.33 [-0.96, +0.29] pp
- residual edas − grpo: dropped +0.39 [-0.18, +1.04] pp; abstain +0.44 [-0.15, +1.01] pp
- residual collision − csr: dropped +0.24 [-0.37, +0.85] pp; abstain +0.19 [-0.42, +0.81] pp
- residual grpo − base: dropped -4.21 [-5.29, -3.17] pp; abstain -0.18 [-0.89, +0.60] pp
- residual grpo − base4k: dropped -2.29 [-3.23, -1.36] pp; abstain +0.07 [-0.64, +0.74] pp
- residual collisionmin − grpo: dropped -0.53 [-1.05, +0.02] pp; abstain -0.53 [-1.07, +0.03] pp
- residual csrmin − grpo: dropped -0.09 [-0.66, +0.46] pp; abstain -0.04 [-0.59, +0.52] pp
- residual dfuser − grpo: dropped -0.21 [-0.82, +0.39] pp; abstain -0.11 [-0.69, +0.47] pp
- residual collisionmin − collision: dropped -0.35 [-0.94, +0.24] pp; abstain -0.39 [-0.96, +0.20] pp
- residual csrmin − csr: dropped +0.34 [-0.25, +0.94] pp; abstain +0.30 [-0.28, +0.86] pp
- residual collisionmin − csrmin: dropped -0.44 [-0.97, +0.08] pp; abstain -0.49 [-1.00, +0.04] pp
- residual dfuser − csr: dropped +0.22 [-0.34, +0.79] pp; abstain +0.23 [-0.33, +0.77] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.16 (n=75) | 0.15 (n=48) | 0.23 (n=60) | 0.45 (n=51) | 0.51 (n=36) | 0.89 (n=38) |
| base4k | 0.07 (n=66) | 0.16 (n=59) | 0.12 (n=48) | 0.34 (n=47) | 0.62 (n=41) | 0.82 (n=56) |
| grpo | 0.00 (n=156) | 0.00 (n=139) | 0.09 (n=135) | 0.22 (n=124) | 0.50 (n=120) | 0.82 (n=114) |
| collision | 0.00 (n=168) | 0.00 (n=131) | 0.07 (n=121) | 0.23 (n=116) | 0.46 (n=116) | 0.83 (n=112) |
| csr | 0.00 (n=154) | 0.00 (n=136) | 0.05 (n=117) | 0.24 (n=137) | 0.44 (n=111) | 0.80 (n=116) |
| edas | 0.01 (n=263) | 0.01 (n=273) | 0.06 (n=236) | 0.30 (n=215) | 0.46 (n=204) | 0.89 (n=194) |
| dfuser | 0.00 (n=169) | 0.00 (n=155) | 0.07 (n=145) | 0.26 (n=115) | 0.41 (n=123) | 0.84 (n=122) |
| collisionmin | 0.00 (n=250) | 0.02 (n=247) | 0.08 (n=186) | 0.18 (n=182) | 0.41 (n=168) | 0.81 (n=172) |
| csrmin | 0.00 (n=218) | 0.01 (n=215) | 0.06 (n=201) | 0.26 (n=176) | 0.49 (n=174) | 0.79 (n=187) |

