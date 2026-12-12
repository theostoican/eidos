# Phase-1 recount of committed results

## mmstar (n = 1500 questions; seeds: base 1, base4k 1, grpo 2, collision 2, csr 2, edas 2, dfuser 1, collisionmin 1, csrmin 1)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 11.14% | 0.5104 | 0.5787 | 0.5378 | 0.5260 | +5.27 pp |
| base4k | 6.50% | 0.5357 | 0.5943 | 0.5703 | 0.5593 | +3.50 pp |
| grpo | 0.30% | 0.5089 | 0.5415 | 0.5402 | 0.5389 | +0.26 pp |
| collision | 0.62% | 0.5217 | 0.5510 | 0.5503 | 0.5492 | +0.18 pp |
| csr | 0.26% | 0.5184 | 0.5459 | 0.5458 | 0.5456 | +0.03 pp |
| edas | 0.31% | 0.4739 | 0.5002 | 0.4989 | 0.4976 | +0.26 pp |
| dfuser | 0.24% | 0.5083 | 0.5364 | 0.5357 | 0.5354 | +0.10 pp |
| collisionmin | 0.33% | 0.4927 | 0.5104 | 0.5091 | 0.5069 | +0.36 pp |
| csrmin | 0.29% | 0.5030 | 0.5376 | 0.5369 | 0.5352 | +0.23 pp |

- collision − grpo (pp, 95% CI): p1 +1.28 [+0.74, +1.82]; maj +0.95 [-0.24, +2.11]; maj_abstain +1.01 [-0.13, +2.17]; maj_worst +1.03 [-0.19, +2.16]
- csr − grpo (pp, 95% CI): p1 +0.95 [+0.47, +1.43]; maj +0.44 [-0.72, +1.53]; maj_abstain +0.56 [-0.54, +1.68]; maj_worst +0.67 [-0.43, +1.88]
- collision − csr (pp, 95% CI): p1 +0.33 [-0.12, +0.81]; maj +0.51 [-0.43, +1.56]; maj_abstain +0.46 [-0.52, +1.45]; maj_worst +0.36 [-0.62, +1.33]
- grpo − base4k (pp, 95% CI): p1 -2.69 [-3.72, -1.59]; maj -5.28 [-7.08, -3.43]; maj_abstain -3.01 [-4.84, -1.13]; maj_worst -2.04 [-3.83, -0.11]
- collision − base4k (pp, 95% CI): p1 -1.40 [-2.39, -0.42]; maj -4.33 [-6.04, -2.51]; maj_abstain -2.00 [-3.85, -0.18]; maj_worst -1.02 [-2.77, +0.73]
- collisionmin − grpo (pp, 95% CI): p1 -1.62 [-2.25, -0.96]; maj -3.11 [-4.44, -1.72]; maj_abstain -3.11 [-4.53, -1.65]; maj_worst -3.20 [-4.58, -1.75]
- csrmin − grpo (pp, 95% CI): p1 -0.59 [-1.18, -0.02]; maj -0.39 [-1.68, +0.95]; maj_abstain -0.33 [-1.63, +0.95]; maj_worst -0.37 [-1.68, +0.99]
- dfuser − grpo (pp, 95% CI): p1 -0.06 [-0.65, +0.51]; maj -0.51 [-1.81, +0.78]; maj_abstain -0.45 [-1.69, +0.90]; maj_worst -0.35 [-1.68, +0.94]
- collisionmin − collision (pp, 95% CI): p1 -2.90 [-3.66, -2.12]; maj -4.06 [-5.66, -2.41]; maj_abstain -4.12 [-5.76, -2.56]; maj_worst -4.23 [-5.76, -2.69]
- csrmin − csr (pp, 95% CI): p1 -1.55 [-2.15, -0.94]; maj -0.84 [-2.29, +0.59]; maj_abstain -0.89 [-2.29, +0.47]; maj_worst -1.04 [-2.47, +0.30]
- collisionmin − csrmin (pp, 95% CI): p1 -1.02 [-1.75, -0.30]; maj -2.71 [-4.22, -1.09]; maj_abstain -2.78 [-4.31, -1.26]; maj_worst -2.83 [-4.40, -1.20]
- dfuser − csr (pp, 95% CI): p1 -1.01 [-1.60, -0.43]; maj -0.96 [-2.20, +0.37]; maj_abstain -1.01 [-2.33, +0.22]; maj_worst -1.02 [-2.29, +0.22]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 917 | 0.783 | 0.778 | 0.835 | 0.832 | 0.351 | 66.6% |
| base4k | 965 | 0.781 | 0.773 | 0.833 | 0.829 | 0.360 | 66.3% |
| grpo | 1134 | 0.739 | 0.740 | 0.800 | 0.801 | 0.411 | 58.3% |
| collision | 1097 | 0.751 | 0.750 | 0.812 | 0.811 | 0.396 | 60.7% |
| csr | 1114 | 0.746 | 0.745 | 0.807 | 0.806 | 0.403 | 59.9% |
| edas | 1202 | 0.705 | 0.710 | 0.773 | 0.776 | 0.461 | 52.0% |
| dfuser | 1142 | 0.733 | 0.733 | 0.795 | 0.795 | 0.421 | 56.7% |
| collisionmin | 1154 | 0.747 | 0.747 | 0.809 | 0.809 | 0.401 | 59.4% |
| csrmin | 1132 | 0.739 | 0.738 | 0.800 | 0.799 | 0.412 | 58.4% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.5104 | 0.5787 | +3.84 pp | 0.5378 | +0.24 pp | 31.1% |
| base4k | 0.5357 | 0.5943 | +1.91 pp | 0.5703 | -0.03 pp | 31.3% |
| grpo | 0.5089 | 0.5415 | -0.41 pp | 0.5402 | +0.04 pp | 42.7% |
| collision | 0.5217 | 0.5510 | -0.59 pp | 0.5503 | -0.11 pp | 40.9% |
| csr | 0.5184 | 0.5459 | -0.83 pp | 0.5458 | -0.30 pp | 42.2% |
| edas | 0.4739 | 0.5002 | +0.04 pp | 0.4989 | +0.61 pp | 47.8% |
| dfuser | 0.5083 | 0.5364 | -0.79 pp | 0.5357 | -0.27 pp | 40.2% |
| collisionmin | 0.4927 | 0.5104 | -1.25 pp | 0.5091 | -0.80 pp | 42.3% |
| csrmin | 0.5030 | 0.5376 | -0.12 pp | 0.5369 | +0.39 pp | 40.3% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped -0.18 [-0.80, +0.46] pp; abstain -0.15 [-0.74, +0.45] pp
- residual csr − grpo: dropped -0.42 [-1.04, +0.21] pp; abstain -0.33 [-0.96, +0.29] pp
- residual edas − grpo: dropped +0.46 [-0.20, +1.18] pp; abstain +0.57 [-0.10, +1.21] pp
- residual collision − csr: dropped +0.24 [-0.37, +0.85] pp; abstain +0.18 [-0.42, +0.80] pp
- residual grpo − base: dropped -4.25 [-5.33, -3.21] pp; abstain -0.20 [-0.91, +0.58] pp
- residual grpo − base4k: dropped -2.33 [-3.27, -1.40] pp; abstain +0.06 [-0.65, +0.74] pp
- residual collisionmin − grpo: dropped -0.84 [-1.53, -0.11] pp; abstain -0.84 [-1.55, -0.10] pp
- residual csrmin − grpo: dropped +0.29 [-0.42, +1.00] pp; abstain +0.35 [-0.40, +1.10] pp
- residual dfuser − grpo: dropped -0.37 [-1.15, +0.35] pp; abstain -0.31 [-1.03, +0.45] pp
- residual collisionmin − collision: dropped -0.66 [-1.40, +0.07] pp; abstain -0.69 [-1.43, +0.05] pp
- residual csrmin − csr: dropped +0.71 [-0.04, +1.53] pp; abstain +0.68 [-0.10, +1.52] pp
- residual collisionmin − csrmin: dropped -1.13 [-2.03, -0.26] pp; abstain -1.18 [-2.05, -0.29] pp
- residual dfuser − csr: dropped +0.05 [-0.66, +0.77] pp; abstain +0.02 [-0.71, +0.72] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.16 (n=75) | 0.15 (n=48) | 0.23 (n=60) | 0.45 (n=51) | 0.51 (n=36) | 0.89 (n=38) |
| base4k | 0.07 (n=66) | 0.16 (n=59) | 0.12 (n=48) | 0.34 (n=47) | 0.62 (n=41) | 0.82 (n=56) |
| grpo | 0.00 (n=156) | 0.00 (n=139) | 0.09 (n=135) | 0.22 (n=124) | 0.50 (n=120) | 0.82 (n=114) |
| collision | 0.00 (n=168) | 0.00 (n=131) | 0.07 (n=121) | 0.23 (n=116) | 0.46 (n=116) | 0.83 (n=112) |
| csr | 0.00 (n=154) | 0.00 (n=136) | 0.05 (n=117) | 0.24 (n=137) | 0.44 (n=111) | 0.80 (n=116) |
| edas | 0.00 (n=180) | 0.01 (n=187) | 0.06 (n=168) | 0.32 (n=141) | 0.49 (n=137) | 0.89 (n=137) |
| dfuser | 0.00 (n=77) | 0.00 (n=74) | 0.08 (n=72) | 0.17 (n=62) | 0.45 (n=65) | 0.84 (n=58) |
| collisionmin | 0.00 (n=91) | 0.02 (n=78) | 0.08 (n=63) | 0.17 (n=53) | 0.31 (n=62) | 0.86 (n=52) |
| csrmin | 0.01 (n=78) | 0.00 (n=62) | 0.07 (n=66) | 0.28 (n=63) | 0.53 (n=57) | 0.82 (n=72) |

