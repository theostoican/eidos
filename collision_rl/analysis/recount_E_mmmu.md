# Phase-1 recount of committed results

## mmmu (n = 1591 questions; seeds: base 1, base4k 1, base10k 1, grpo 3, collision 3, csr 3, dfuser 3)

### 1. Unparsed answers and maj@16

| arm | unparsed | pass@1 | maj@16 as reported | maj@16, unparsed = abstain vote | maj@16, unparsed join top wrong | reported − worst case |
| --- | --- | --- | --- | --- | --- | --- |
| base | 39.27% | 0.2512 | 0.3283 | 0.2633 | 0.2514 | +7.69 pp |
| base4k | 27.51% | 0.2985 | 0.3772 | 0.3124 | 0.3016 | +7.57 pp |
| base10k | 20.56% | 0.3224 | 0.4043 | 0.3432 | 0.3280 | +7.63 pp |
| grpo | 0.21% | 0.3043 | 0.3458 | 0.3453 | 0.3440 | +0.17 pp |
| collision | 1.41% | 0.3150 | 0.3678 | 0.3645 | 0.3577 | +1.00 pp |
| csr | 0.54% | 0.3146 | 0.3645 | 0.3636 | 0.3608 | +0.37 pp |
| dfuser | 0.27% | 0.3097 | 0.3556 | 0.3551 | 0.3535 | +0.22 pp |

- collision − grpo (pp, 95% CI): p1 +1.07 [+0.64, +1.52]; maj +2.20 [+1.23, +3.26]; maj_abstain +1.91 [+0.97, +2.89]; maj_worst +1.37 [+0.43, +2.36]
- csr − grpo (pp, 95% CI): p1 +1.03 [+0.64, +1.42]; maj +1.88 [+0.93, +2.84]; maj_abstain +1.82 [+0.89, +2.79]; maj_worst +1.68 [+0.70, +2.59]
- collision − csr (pp, 95% CI): p1 +0.04 [-0.36, +0.42]; maj +0.32 [-0.61, +1.29]; maj_abstain +0.09 [-0.85, +1.01]; maj_worst -0.31 [-1.23, +0.58]
- grpo − base4k (pp, 95% CI): p1 +0.58 [-0.63, +1.73]; maj -3.15 [-5.09, -1.14]; maj_abstain +3.29 [+1.37, +5.12]; maj_worst +4.24 [+2.49, +6.11]
- collision − base4k (pp, 95% CI): p1 +1.65 [+0.59, +2.75]; maj -0.95 [-2.88, +0.89]; maj_abstain +5.20 [+3.42, +6.99]; maj_worst +5.61 [+3.82, +7.32]
- grpo − base10k (pp, 95% CI): p1 -1.80 [-3.02, -0.53]; maj -5.85 [-7.70, -3.91]; maj_abstain +0.22 [-1.80, +2.12]; maj_worst +1.60 [-0.34, +3.63]
- dfuser − grpo (pp, 95% CI): p1 +0.54 [+0.18, +0.92]; maj +0.99 [+0.07, +1.86]; maj_abstain +0.98 [+0.06, +1.84]; maj_worst +0.95 [+0.08, +1.83]
- dfuser − csr (pp, 95% CI): p1 -0.49 [-0.86, -0.11]; maj -0.89 [-1.80, -0.00]; maj_abstain -0.85 [-1.76, +0.04]; maj_worst -0.73 [-1.64, +0.22]

### 2. How concentrated the wrong answers are (questions with ≥ 2 parsed wrong answers)

Raw = mean over questions. Std = averaged within each count of wrong answers, then weighted by the pooled count mix, so arms with more wrong answers per question are not penalised mechanically.

| arm | questions | Σq² raw | Σq² std | max q raw | max q std | entropy std (nats) | top error > 75% of wrong mass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 870 | 0.648 | 0.638 | 0.724 | 0.720 | 0.625 | 43.2% |
| base4k | 1029 | 0.630 | 0.624 | 0.712 | 0.712 | 0.655 | 41.9% |
| base10k | 1199 | 0.602 | 0.601 | 0.682 | 0.688 | 0.697 | 36.8% |
| grpo | 1440 | 0.513 | 0.521 | 0.610 | 0.616 | 0.884 | 27.0% |
| collision | 1428 | 0.518 | 0.521 | 0.615 | 0.617 | 0.882 | 27.8% |
| csr | 1434 | 0.521 | 0.525 | 0.618 | 0.620 | 0.874 | 28.4% |
| dfuser | 1443 | 0.514 | 0.519 | 0.612 | 0.615 | 0.889 | 27.6% |

### 3. Where maj@16 comes from

f(k) = P(maj@16 correct | k of 16 samples correct), pooled over all arms. Predicted = mean f(k) over the arm's questions, i.e. what its pass@1 profile alone buys. Residual = actual − predicted: what its error structure adds at equal k. Done twice: unparsed answers dropped (as reported) and counted as an abstain vote.

| arm | pass@1 | maj@16 | residual, unparsed dropped | maj@16 abstain | residual, abstain | votes lost with gold sampled* |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.2512 | 0.3283 | +3.88 pp | 0.2633 | -1.69 pp | 38.9% |
| base4k | 0.2985 | 0.3772 | +3.61 pp | 0.3124 | -1.77 pp | 41.8% |
| base10k | 0.3224 | 0.4043 | +3.26 pp | 0.3432 | -1.68 pp | 42.9% |
| grpo | 0.3043 | 0.3458 | -1.19 pp | 0.3453 | +0.25 pp | 59.8% |
| collision | 0.3150 | 0.3678 | -0.45 pp | 0.3645 | +0.67 pp | 57.4% |
| csr | 0.3146 | 0.3645 | -0.69 pp | 0.3636 | +0.65 pp | 57.1% |
| dfuser | 0.3097 | 0.3556 | -1.26 pp | 0.3551 | +0.14 pp | 58.6% |

*share of questions with ≥ 1 correct sample where the most common wrong answer ties or beats gold.

- residual collision − grpo: dropped +0.74 [+0.07, +1.35] pp; abstain +0.41 [-0.19, +1.04] pp
- residual csr − grpo: dropped +0.50 [-0.10, +1.08] pp; abstain +0.40 [-0.22, +0.99] pp
- residual collision − csr: dropped +0.24 [-0.39, +0.82] pp; abstain +0.02 [-0.58, +0.60] pp
- residual grpo − base: dropped -5.07 [-6.26, -3.87] pp; abstain +1.95 [+1.18, +2.76] pp
- residual grpo − base4k: dropped -4.80 [-6.03, -3.54] pp; abstain +2.02 [+1.25, +2.81] pp
- residual grpo − base10k: dropped -4.44 [-5.57, -3.33] pp; abstain +1.93 [+1.07, +2.74] pp
- residual dfuser − grpo: dropped -0.08 [-0.63, +0.53] pp; abstain -0.11 [-0.73, +0.50] pp
- residual dfuser − csr: dropped -0.58 [-1.16, +0.06] pp; abstain -0.51 [-1.13, +0.11] pp

P(maj correct | k) by arm, k = 3..8 (where gold can be outvoted):

| arm | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.23 (n=67) | 0.40 (n=44) | 0.48 (n=43) | 0.63 (n=41) | 0.69 (n=35) | 0.96 (n=27) |
| base4k | 0.17 (n=80) | 0.25 (n=68) | 0.31 (n=53) | 0.59 (n=28) | 0.67 (n=53) | 0.95 (n=32) |
| base10k | 0.19 (n=92) | 0.19 (n=54) | 0.43 (n=40) | 0.66 (n=40) | 0.73 (n=42) | 0.92 (n=44) |
| grpo | 0.03 (n=324) | 0.14 (n=246) | 0.34 (n=213) | 0.55 (n=175) | 0.71 (n=171) | 0.94 (n=161) |
| collision | 0.03 (n=298) | 0.14 (n=265) | 0.35 (n=208) | 0.63 (n=181) | 0.79 (n=181) | 0.94 (n=137) |
| csr | 0.02 (n=287) | 0.14 (n=297) | 0.37 (n=205) | 0.56 (n=178) | 0.83 (n=157) | 0.91 (n=159) |
| dfuser | 0.03 (n=310) | 0.13 (n=262) | 0.38 (n=206) | 0.49 (n=190) | 0.75 (n=167) | 0.90 (n=151) |

