# Phase-1 recount of committed results

## mmstar (n = 1500 questions; seeds: base 1, base4k 1, grpo 2, collision 2, csr 2, edas 2)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 11.14% | 0.5104 | 0.5787 | 0.5378 | 0.5260 | +5.27 pp |
| base4k | 6.50% | 0.5357 | 0.5943 | 0.5703 | 0.5593 | +3.50 pp |
| grpo | 0.30% | 0.5089 | 0.5415 | 0.5402 | 0.5389 | +0.26 pp |
| collision | 0.62% | 0.5217 | 0.5510 | 0.5503 | 0.5492 | +0.18 pp |
| csr | 0.26% | 0.5184 | 0.5459 | 0.5458 | 0.5456 | +0.03 pp |
| edas | 0.31% | 0.4739 | 0.5002 | 0.4989 | 0.4976 | +0.26 pp |

- collision − grpo (pp, 95% CI): maj +0.95 [-0.24, +2.11]; maj_abstain +1.01 [-0.13, +2.17]; maj_worst +1.03 [-0.19, +2.16]
- csr − grpo (pp, 95% CI): maj +0.44 [-0.72, +1.53]; maj_abstain +0.56 [-0.54, +1.68]; maj_worst +0.67 [-0.43, +1.88]
- collision − csr (pp, 95% CI): maj +0.51 [-0.43, +1.56]; maj_abstain +0.46 [-0.52, +1.45]; maj_worst +0.36 [-0.62, +1.33]
- grpo − base4k (pp, 95% CI): maj -5.28 [-7.08, -3.43]; maj_abstain -3.01 [-4.84, -1.13]; maj_worst -2.04 [-3.83, -0.11]
- collision − base4k (pp, 95% CI): maj -4.33 [-6.04, -2.51]; maj_abstain -2.00 [-3.85, -0.18]; maj_worst -1.02 [-2.77, +0.73]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 917 | 0.783 | 0.778 | 0.835 | 0.832 | 0.351 | 66.6% |
| base4k | 965 | 0.781 | 0.773 | 0.833 | 0.829 | 0.360 | 66.3% |
| grpo | 1134 | 0.739 | 0.740 | 0.800 | 0.801 | 0.411 | 58.3% |
| collision | 1097 | 0.751 | 0.750 | 0.812 | 0.811 | 0.396 | 60.7% |
| csr | 1114 | 0.746 | 0.745 | 0.807 | 0.806 | 0.402 | 59.9% |
| edas | 1202 | 0.705 | 0.710 | 0.773 | 0.776 | 0.461 | 52.0% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.5104 | 0.5787 | +3.67 pp | 0.5378 | +0.19 pp | 31.1% |
| base4k | 0.5357 | 0.5943 | +1.74 pp | 0.5703 | -0.08 pp | 31.3% |
| grpo | 0.5089 | 0.5415 | -0.64 pp | 0.5402 | -0.03 pp | 42.7% |
| collision | 0.5217 | 0.5510 | -0.80 pp | 0.5503 | -0.18 pp | 40.9% |
| csr | 0.5184 | 0.5459 | -1.05 pp | 0.5458 | -0.37 pp | 42.2% |
| edas | 0.4739 | 0.5002 | -0.21 pp | 0.4989 | +0.53 pp | 47.8% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped -0.16 [-0.79, +0.48] pp; abstain -0.15 [-0.74, +0.45] pp
- residual csr − grpo: dropped -0.42 [-1.05, +0.21] pp; abstain -0.33 [-0.95, +0.28] pp
- residual edas − grpo: dropped +0.42 [-0.23, +1.14] pp; abstain +0.56 [-0.10, +1.21] pp
- residual collision − csr: dropped +0.25 [-0.36, +0.86] pp; abstain +0.19 [-0.42, +0.81] pp
- residual grpo − base: dropped -4.30 [-5.37, -3.27] pp; abstain -0.22 [-0.94, +0.56] pp
- residual grpo − base4k: dropped -2.38 [-3.32, -1.44] pp; abstain +0.04 [-0.67, +0.72] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.16 (n=75) | 0.15 (n=48) | 0.23 (n=60) | 0.45 (n=51) | 0.51 (n=36) | 0.89 (n=38) |
| base4k | 0.07 (n=66) | 0.16 (n=59) | 0.12 (n=48) | 0.34 (n=47) | 0.62 (n=41) | 0.82 (n=56) |
| grpo | 0.00 (n=156) | 0.00 (n=139) | 0.09 (n=135) | 0.22 (n=124) | 0.50 (n=120) | 0.82 (n=114) |
| collision | 0.00 (n=168) | 0.00 (n=131) | 0.07 (n=121) | 0.23 (n=116) | 0.46 (n=116) | 0.83 (n=112) |
| csr | 0.00 (n=154) | 0.00 (n=136) | 0.05 (n=117) | 0.24 (n=137) | 0.44 (n=111) | 0.80 (n=116) |
| edas | 0.00 (n=180) | 0.01 (n=187) | 0.06 (n=168) | 0.32 (n=141) | 0.49 (n=137) | 0.89 (n=137) |

