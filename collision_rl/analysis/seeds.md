# Run-level scores and seed-paired comparisons

## mmmu (1591 questions)

### Every run

| arm | batch | seed | pass@1 | maj@16 reported | maj@16 abstain | maj@16 worst | unparsed % | truncated % | chars |
|---|---|---|---|---|---|---|---|---|---|
| grpo | A | 0 | 30.9 | 35.0 | 35.0 | 34.9 | 0.3 | – | – |
| grpo | A | 1 | 29.7 | 34.2 | 34.2 | 34.0 | 0.2 | – | – |
| grpo | B | 0 | 29.3 | 33.4 | 33.4 | 33.3 | 0.1 | 0.1 | 878 |
| grpo | B | 1 | 30.2 | 34.8 | 34.8 | 34.7 | 0.2 | 0.2 | 968 |
| grpo | B | 2 | 30.6 | 34.6 | 34.5 | 34.3 | 0.2 | 0.1 | 919 |
| collision | A | 0 | 32.5 | 38.4 | 37.5 | 36.4 | 2.9 | – | – |
| collision | A | 1 | 31.6 | 36.8 | 36.8 | 36.1 | 0.9 | – | – |
| collision | B | 0 | 32.1 | 38.4 | 35.9 | 34.5 | 6.6 | 6.6 | 1782 |
| collision | B | 1 | 30.4 | 34.3 | 34.2 | 34.0 | 0.5 | 0.4 | 1175 |
| collision | B | 2 | 30.3 | 35.2 | 35.1 | 34.9 | 0.5 | 0.4 | 1258 |
| csr | A | 0 | 31.8 | 37.3 | 37.1 | 36.6 | 0.8 | – | – |
| csr | A | 1 | 31.4 | 36.2 | 36.2 | 36.1 | 0.4 | – | – |
| csr | B | 2 | 31.3 | 35.9 | 35.8 | 35.5 | 0.4 | 0.4 | 1203 |
| edas | A | 0 | 27.7 | 31.2 | 31.2 | 31.0 | 0.3 | – | – |
| edas | A | 1 | 28.4 | 32.2 | 32.2 | 32.1 | 0.4 | – | – |
| edas | B | 2 | 28.8 | 34.0 | 34.0 | 33.7 | 0.4 | 0.3 | 786 |
| dfuser | B | 0 | 30.3 | 34.9 | 34.8 | 34.7 | 0.3 | 0.2 | – |
| dfuser | B | 1 | 30.8 | 35.4 | 35.4 | 35.2 | 0.3 | 0.2 | 1169 |
| dfuser | B | 2 | 31.8 | 36.4 | 36.3 | 36.2 | 0.3 | 0.3 | 1335 |
| collisionmin | B | 0 | 29.7 | 33.7 | 33.7 | 33.6 | 0.1 | 0.1 | – |
| collisionmin | B | 1 | 30.0 | 33.4 | 33.4 | 33.3 | 0.2 | 0.1 | 846 |
| collisionmin | B | 2 | 30.5 | 34.5 | 34.5 | 34.5 | 0.2 | 0.2 | 1041 |
| csrmin | B | 0 | 30.4 | 33.7 | 33.7 | 33.7 | 0.2 | 0.1 | – |
| csrmin | B | 1 | 30.3 | 34.2 | 34.2 | 34.2 | 0.2 | 0.1 | 958 |
| csrmin | B | 2 | 30.9 | 36.0 | 35.9 | 35.8 | 0.3 | 0.3 | 1052 |
| grpo200 | B | 2 | 12.5 | 14.0 | 13.8 | 11.9 | 3.2 | 0.0 | 238 |
| collision200 | B | 2 | 16.2 | 22.5 | 17.2 | 14.8 | 25.3 | 0.0 | 169 |
| csr200 | B | 2 | 23.5 | 25.3 | 25.3 | 25.2 | 0.3 | 0.0 | 10 |
| dfuser200 | B | 2 | 25.2 | 25.7 | 25.7 | 25.7 | 0.0 | 0.0 | 10 |

### Run-to-run noise

Same recipe, same seed (so the same question order), batch B minus batch A, in points:

| arm | seed | Δ pass@1 | Δ maj@16 reported | Δ maj@16 abstain |
|---|---|---|---|---|
| grpo | 0 | -1.6 | -1.6 | -1.6 |
| grpo | 1 | +0.5 | +0.6 | +0.6 |
| collision | 0 | -0.4 | +0.0 | -1.5 |
| collision | 1 | -1.2 | -2.5 | -2.6 |

Spread across seeds within batch B (SD of maj@16 abstain, points): grpo 0.7 (n=3), collision 0.9 (n=3), dfuser 0.7 (n=3), collisionmin 0.6 (n=3), csrmin 1.2 (n=3)

### Batch B, paired by seed

Per-seed differences in points; t and p are the paired t-test over seeds (df = seeds − 1). The bracket is a 95% question-bootstrap CI of the seed-averaged difference (no seed variance).

| comparison | metric | per seed | mean | SD over seeds | t | p (seeds) | question bootstrap |
|---|---|---|---|---|---|---|---|
| collision − grpo | p1 | +2.8, +0.2, -0.3 | +0.90 | 1.62 | 0.96 | 0.438 | +0.90 [+0.47, +1.34] |
| collision − grpo | maj_abstain | +2.6, -0.6, +0.7 | +0.87 | 1.58 | 0.95 | 0.442 | +0.87 [-0.13, +1.86] |
| collision − grpo | maj | +5.0, -0.5, +0.6 | +1.72 | 2.92 | 1.02 | 0.416 | +1.72 [+0.79, +2.74] |
| collisionmin − grpo | p1 | +0.3, -0.2, -0.1 | +0.02 | 0.28 | 0.16 | 0.891 | +0.02 [-0.35, +0.38] |
| collisionmin − grpo | maj_abstain | +0.3, -1.4, +0.0 | -0.35 | 0.90 | -0.68 | 0.566 | -0.35 [-1.28, +0.53] |
| collisionmin − grpo | maj | +0.4, -1.4, -0.0 | -0.35 | 0.90 | -0.68 | 0.568 | -0.35 [-1.33, +0.53] |
| collision − collisionmin | p1 | +2.4, +0.4, -0.2 | +0.88 | 1.36 | 1.11 | 0.381 | +0.88 [+0.44, +1.33] |
| collision − collisionmin | maj_abstain | +2.3, +0.8, +0.6 | +1.22 | 0.92 | 2.31 | 0.147 | +1.22 [+0.23, +2.23] |
| collision − collisionmin | maj | +4.7, +0.9, +0.7 | +2.07 | 2.25 | 1.59 | 0.253 | +2.07 [+1.04, +3.06] |
| csrmin − grpo | p1 | +1.0, +0.1, +0.3 | +0.46 | 0.49 | 1.65 | 0.240 | +0.46 [+0.09, +0.83] |
| csrmin − grpo | maj_abstain | +0.3, -0.6, +1.4 | +0.39 | 1.03 | 0.65 | 0.582 | +0.39 [-0.47, +1.31] |
| csrmin − grpo | maj | +0.3, -0.5, +1.4 | +0.40 | 0.98 | 0.71 | 0.549 | +0.40 [-0.47, +1.27] |
| dfuser − grpo | p1 | +1.0, +0.7, +1.2 | +0.92 | 0.25 | 6.32 | 0.024 | +0.92 [+0.54, +1.30] |
| dfuser − grpo | maj_abstain | +1.5, +0.6, +1.8 | +1.30 | 0.63 | 3.56 | 0.071 | +1.30 [+0.36, +2.22] |
| dfuser − grpo | maj | +1.5, +0.7, +1.8 | +1.32 | 0.59 | 3.88 | 0.060 | +1.32 [+0.42, +2.22] |
| csr − grpo | p1 | +0.6 | +0.65 | – | – | – | +0.65 [-0.02, +1.30] |
| csr − grpo | maj_abstain | +1.3 | +1.33 | – | – | – | +1.33 [-0.27, +2.98] |
| csr − grpo | maj | +1.3 | +1.30 | – | – | – | +1.30 [-0.27, +2.98] |
| csr − csrmin | p1 | +0.4 | +0.37 | – | – | – | +0.37 [-0.26, +0.98] |
| csr − csrmin | maj_abstain | -0.1 | -0.12 | – | – | – | -0.12 [-1.76, +1.52] |
| csr − csrmin | maj | -0.1 | -0.12 | – | – | – | -0.12 [-1.70, +1.47] |

### Both batches, each pair within its batch

Per-seed differences in points; t and p are the paired t-test over seeds (df = seeds − 1). The bracket is a 95% question-bootstrap CI of the seed-averaged difference (no seed variance).

| comparison | metric | per seed | mean | SD over seeds | t | p (seeds) | question bootstrap |
|---|---|---|---|---|---|---|---|
| collision − grpo | p1 | +1.6, +1.9, +2.8, +0.2, -0.3 | +1.24 | 1.24 | 2.23 | 0.089 | +1.24 [+0.84, +1.63] |
| collision − grpo | maj_abstain | +2.5, +2.6, +2.6, -0.6, +0.7 | +1.54 | 1.45 | 2.38 | 0.076 | +1.54 [+0.74, +2.33] |
| collision − grpo | maj | +3.4, +2.6, +5.0, -0.5, +0.6 | +2.23 | 2.20 | 2.26 | 0.086 | +2.23 [+1.47, +3.07] |
| csr − grpo | p1 | +0.8, +1.6, +0.6 | +1.03 | 0.52 | 3.41 | 0.076 | +1.03 [+0.66, +1.42] |
| csr − grpo | maj_abstain | +2.1, +2.0, +1.3 | +1.82 | 0.43 | 7.33 | 0.018 | +1.82 [+0.90, +2.77] |
| csr − grpo | maj | +2.3, +2.0, +1.3 | +1.88 | 0.53 | 6.18 | 0.025 | +1.88 [+0.98, +2.86] |

## mmstar (1500 questions)

### Every run

| arm | batch | seed | pass@1 | maj@16 reported | maj@16 abstain | maj@16 worst | unparsed % | truncated % | chars |
|---|---|---|---|---|---|---|---|---|---|
| grpo | A | 0 | 51.0 | 54.1 | 54.0 | 53.9 | 0.4 | – | – |
| grpo | A | 1 | 50.8 | 54.2 | 54.1 | 53.9 | 0.2 | – | – |
| grpo | B | 0 | 50.1 | 53.6 | 53.5 | 53.3 | 0.3 | 0.0 | 547 |
| grpo | B | 1 | 50.3 | 53.3 | 53.3 | 53.2 | 0.3 | 0.0 | 619 |
| grpo | B | 2 | 50.7 | 53.4 | 53.3 | 53.1 | 0.3 | 0.1 | 559 |
| collision | A | 0 | 52.8 | 56.3 | 56.2 | 56.1 | 0.9 | – | – |
| collision | A | 1 | 51.5 | 53.9 | 53.9 | 53.7 | 0.4 | – | – |
| collision | B | 0 | 52.3 | 56.1 | 55.5 | 54.9 | 1.6 | 1.4 | 1002 |
| collision | B | 1 | 50.3 | 52.6 | 52.4 | 52.1 | 0.3 | 0.1 | 722 |
| collision | B | 2 | 50.8 | 53.8 | 53.8 | 53.6 | 0.2 | 0.1 | 776 |
| csr | A | 0 | 52.0 | 55.2 | 55.2 | 55.2 | 0.3 | – | – |
| csr | A | 1 | 51.7 | 53.9 | 53.9 | 53.9 | 0.2 | – | – |
| csr | B | 2 | 51.5 | 54.3 | 54.3 | 54.2 | 0.2 | 0.1 | 728 |
| edas | A | 0 | 46.6 | 49.3 | 49.1 | 49.1 | 0.3 | – | – |
| edas | A | 1 | 48.2 | 50.7 | 50.7 | 50.5 | 0.3 | – | – |
| edas | B | 2 | 48.4 | 51.2 | 51.0 | 50.9 | 0.4 | 0.1 | 480 |
| dfuser | B | 0 | 50.8 | 53.6 | 53.6 | 53.5 | 0.2 | 0.1 | – |
| dfuser | B | 1 | 50.9 | 54.0 | 54.0 | 53.8 | 0.2 | 0.1 | 715 |
| dfuser | B | 2 | 52.7 | 55.4 | 55.3 | 55.2 | 0.2 | 0.1 | 827 |
| collisionmin | B | 0 | 49.3 | 51.0 | 50.9 | 50.7 | 0.3 | 0.0 | – |
| collisionmin | B | 1 | 49.4 | 52.0 | 51.8 | 51.5 | 0.3 | 0.0 | 517 |
| collisionmin | B | 2 | 50.9 | 53.0 | 52.9 | 52.8 | 0.3 | 0.1 | 633 |
| csrmin | B | 0 | 50.3 | 53.8 | 53.7 | 53.5 | 0.3 | 0.1 | – |
| csrmin | B | 1 | 50.1 | 53.0 | 52.9 | 52.8 | 0.4 | 0.1 | 560 |
| csrmin | B | 2 | 51.3 | 54.3 | 54.2 | 54.1 | 0.2 | 0.0 | 624 |
| grpo200 | B | 2 | 24.9 | 24.7 | 24.6 | 23.9 | 1.0 | 0.0 | 263 |
| collision200 | B | 2 | 32.7 | 40.2 | 37.1 | 33.4 | 10.5 | 0.0 | 139 |
| csr200 | B | 2 | 37.6 | 37.4 | 37.4 | 37.3 | 0.4 | 0.0 | 10 |
| dfuser200 | B | 2 | 39.4 | 39.8 | 39.7 | 39.7 | 0.4 | 0.0 | 10 |

### Run-to-run noise

Same recipe, same seed (so the same question order), batch B minus batch A, in points:

| arm | seed | Δ pass@1 | Δ maj@16 reported | Δ maj@16 abstain |
|---|---|---|---|---|
| grpo | 0 | -1.0 | -0.5 | -0.5 |
| grpo | 1 | -0.5 | -0.9 | -0.8 |
| collision | 0 | -0.5 | -0.2 | -0.7 |
| collision | 1 | -1.2 | -1.4 | -1.5 |

Spread across seeds within batch B (SD of maj@16 abstain, points): grpo 0.1 (n=3), collision 1.6 (n=3), dfuser 0.9 (n=3), collisionmin 1.0 (n=3), csrmin 0.7 (n=3)

### Batch B, paired by seed

Per-seed differences in points; t and p are the paired t-test over seeds (df = seeds − 1). The bracket is a 95% question-bootstrap CI of the seed-averaged difference (no seed variance).

| comparison | metric | per seed | mean | SD over seeds | t | p (seeds) | question bootstrap |
|---|---|---|---|---|---|---|---|
| collision − grpo | p1 | +2.2, +0.0, +0.1 | +0.80 | 1.26 | 1.10 | 0.387 | +0.80 [+0.36, +1.27] |
| collision − grpo | maj_abstain | +2.1, -0.9, +0.5 | +0.55 | 1.49 | 0.64 | 0.587 | +0.55 [-0.43, +1.52] |
| collision − grpo | maj | +2.5, -0.8, +0.4 | +0.72 | 1.64 | 0.76 | 0.528 | +0.72 [-0.30, +1.70] |
| collisionmin − grpo | p1 | -0.8, -0.9, +0.2 | -0.49 | 0.59 | -1.43 | 0.288 | -0.49 [-0.90, -0.07] |
| collisionmin − grpo | maj_abstain | -2.5, -1.5, -0.4 | -1.46 | 1.10 | -2.31 | 0.148 | -1.46 [-2.39, -0.55] |
| collisionmin − grpo | maj | -2.5, -1.3, -0.4 | -1.42 | 1.07 | -2.29 | 0.149 | -1.42 [-2.30, -0.53] |
| collision − collisionmin | p1 | +3.0, +0.9, -0.1 | +1.29 | 1.58 | 1.41 | 0.295 | +1.29 [+0.77, +1.80] |
| collision − collisionmin | maj_abstain | +4.6, +0.6, +0.9 | +2.01 | 2.24 | 1.55 | 0.261 | +2.01 [+0.99, +3.08] |
| collision − collisionmin | maj | +5.0, +0.5, +0.8 | +2.14 | 2.51 | 1.47 | 0.279 | +2.14 [+1.12, +3.19] |
| csrmin − grpo | p1 | +0.2, -0.2, +0.6 | +0.23 | 0.42 | 0.96 | 0.439 | +0.23 [-0.13, +0.62] |
| csrmin − grpo | maj_abstain | +0.2, -0.4, +0.9 | +0.26 | 0.65 | 0.71 | 0.552 | +0.26 [-0.58, +1.12] |
| csrmin − grpo | maj | +0.2, -0.3, +0.9 | +0.25 | 0.61 | 0.70 | 0.558 | +0.25 [-0.61, +1.09] |
| dfuser − grpo | p1 | +0.8, +0.6, +2.1 | +1.15 | 0.79 | 2.52 | 0.128 | +1.15 [+0.69, +1.60] |
| dfuser − grpo | maj_abstain | +0.1, +0.7, +2.0 | +0.92 | 0.96 | 1.66 | 0.239 | +0.92 [-0.06, +1.91] |
| dfuser − grpo | maj | +0.1, +0.6, +2.0 | +0.88 | 0.99 | 1.55 | 0.262 | +0.88 [-0.05, +1.83] |
| csr − grpo | p1 | +0.8 | +0.79 | – | – | – | +0.79 [+0.07, +1.49] |
| csr − grpo | maj_abstain | +1.0 | +0.96 | – | – | – | +0.96 [-0.53, +2.54] |
| csr − grpo | maj | +0.9 | +0.86 | – | – | – | +0.86 [-0.67, +2.47] |
| csr − csrmin | p1 | +0.1 | +0.15 | – | – | – | +0.15 [-0.50, +0.83] |
| csr − csrmin | maj_abstain | +0.0 | +0.03 | – | – | – | +0.03 [-1.46, +1.49] |
| csr − csrmin | maj | -0.0 | -0.04 | – | – | – | -0.04 [-1.51, +1.42] |

### Both batches, each pair within its batch

Per-seed differences in points; t and p are the paired t-test over seeds (df = seeds − 1). The bracket is a 95% question-bootstrap CI of the seed-averaged difference (no seed variance).

| comparison | metric | per seed | mean | SD over seeds | t | p (seeds) | question bootstrap |
|---|---|---|---|---|---|---|---|
| collision − grpo | p1 | +1.8, +0.8, +2.2, +0.0, +0.1 | +0.99 | 0.99 | 2.23 | 0.090 | +0.99 [+0.62, +1.40] |
| collision − grpo | maj_abstain | +2.2, -0.2, +2.1, -0.9, +0.5 | +0.73 | 1.37 | 1.20 | 0.298 | +0.73 [-0.08, +1.53] |
| collision − grpo | maj | +2.2, -0.3, +2.5, -0.8, +0.4 | +0.81 | 1.45 | 1.25 | 0.278 | +0.81 [+0.00, +1.62] |
| csr − grpo | p1 | +1.0, +0.9, +0.8 | +0.90 | 0.10 | 15.28 | 0.004 | +0.90 [+0.49, +1.33] |
| csr − grpo | maj_abstain | +1.2, -0.1, +1.0 | +0.69 | 0.71 | 1.69 | 0.233 | +0.69 [-0.24, +1.66] |
| csr − grpo | maj | +1.1, -0.2, +0.9 | +0.58 | 0.73 | 1.38 | 0.301 | +0.58 [-0.44, +1.57] |

