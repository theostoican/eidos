# Card-default failures by audited root cause, and where diversity helps

1729 questions x 8 samples at the model-card defaults. Slices: P = 85 confirmed perception errors, N = 438 audited wrong but not perception (mostly reasoning / knowledge), U = 1206 not audited.

## A. How the card fails, by slice

| slice | n | maj@1 | maj@8 | pass@8 | vote failures | of those: outvoted | one consistent wrong (>=5/8) | scattered | distinct answers (failures) |
|---|---|---|---|---|---|---|---|---|---|
| P perception (audited) | 85 | 0.246 | 0.212 | 0.624 | 67 (79%) | 35 (52%) | 19 (28%) | 13 (19%) | 2.99 |
| N audited, not perception | 438 | 0.240 | 0.251 | 0.530 | 328 (75%) | 122 (37%) | 160 (49%) | 46 (14%) | 2.44 |
| U not audited | 1206 | 0.907 | 0.943 | 0.992 | 69 (6%) | 59 (86%) | 9 (13%) | 1 (1%) | 2.81 |
| ALL | 1729 | 0.705 | 0.732 | 0.857 | 464 (27%) | 216 (47%) | 188 (41%) | 60 (13%) | 2.57 |

Share of the card's 464 vote failures: P perception (audited) 14%, N audited, not perception 71%, U not audited 15%.

## B. Do fresh samples recover the card's vote failures?

Questions = the card's vote failures in each slice. Every arm is 8 fresh samples, so the card-replicate row is the regression-to-the-mean baseline; rows below it add sampling diversity.


**P perception (audited): 67 card vote failures**

| fresh arm | n | maj@1 | maj@8 | pass@8 |
|---|---|---|---|---|
| card T=1.1 (near-replicate) | 67 | 0.140 | 0.134 | 0.433 |
| T=1.2 top_k off, top_p 0.5 | 67 | 0.125 | 0.060 | 0.463 |
| T=1.2 top_k off, top_p 0.6 | 67 | 0.125 | 0.104 | 0.418 |
| T=1.2 top_k off, top_p 0.7 | 67 | 0.142 | 0.134 | 0.463 |
| T=1.2 top_k off, top_p 0.75 | 67 | 0.164 | 0.104 | 0.537 |
| T=1.2 top_k off, top_p 0.8 | 67 | 0.168 | 0.134 | 0.582 |
| T=1.2 top_k off, top_p 0.85 | 67 | 0.170 | 0.164 | 0.582 |
| T=1.2 top_k off, top_p 0.95 | 67 | 0.159 | 0.179 | 0.612 |

**N audited, not perception: 328 card vote failures**

| fresh arm | n | maj@1 | maj@8 | pass@8 |
|---|---|---|---|---|
| card T=1.1 (near-replicate) | 328 | 0.112 | 0.073 | 0.415 |
| T=1.2 top_k off, top_p 0.5 | 328 | 0.100 | 0.088 | 0.354 |
| T=1.2 top_k off, top_p 0.6 | 328 | 0.110 | 0.095 | 0.393 |
| T=1.2 top_k off, top_p 0.7 | 328 | 0.122 | 0.095 | 0.409 |
| T=1.2 top_k off, top_p 0.75 | 328 | 0.125 | 0.104 | 0.433 |
| T=1.2 top_k off, top_p 0.8 | 328 | 0.109 | 0.091 | 0.384 |
| T=1.2 top_k off, top_p 0.85 | 328 | 0.109 | 0.088 | 0.442 |
| T=1.2 top_k off, top_p 0.95 | 328 | 0.105 | 0.107 | 0.512 |

**U not audited: 69 card vote failures**

| fresh arm | n | maj@1 | maj@8 | pass@8 |
|---|---|---|---|---|
| card T=1.1 (near-replicate) | 69 | 0.272 | 0.261 | 0.841 |
| T=1.2 top_k off, top_p 0.5 | 69 | 0.303 | 0.304 | 0.754 |
| T=1.2 top_k off, top_p 0.6 | 69 | 0.270 | 0.232 | 0.768 |
| T=1.2 top_k off, top_p 0.7 | 69 | 0.283 | 0.290 | 0.739 |
| T=1.2 top_k off, top_p 0.75 | 69 | 0.288 | 0.246 | 0.812 |
| T=1.2 top_k off, top_p 0.8 | 69 | 0.306 | 0.304 | 0.826 |
| T=1.2 top_k off, top_p 0.85 | 69 | 0.270 | 0.304 | 0.812 |
| T=1.2 top_k off, top_p 0.95 | 69 | 0.167 | 0.217 | 0.667 |

Pooled extra samples (card T=1.1 + the six T=1.2 arms = 56 per question), on the card's vote failures:

| slice | n | P(correct) per sample | pass@8 | pass@16 | pass@32 | pass@56 | never correct in 56 | majority of 56 correct |
|---|---|---|---|---|---|---|---|---|
| P perception (audited) | 67 | 0.148 | 0.501 | 0.633 | 0.755 | 0.851 | 15% | 0.104 |
| N audited, not perception | 328 | 0.112 | 0.410 | 0.513 | 0.594 | 0.643 | 36% | 0.085 |
| U not audited | 69 | 0.284 | 0.786 | 0.892 | 0.947 | 0.971 | 3% | 0.232 |
| ALL failures | 464 | 0.143 | 0.479 | 0.587 | 0.670 | 0.722 | 28% | 0.110 |

Questions the card NEVER answers correctly (0 of 8), by slice: recovered by any of the 56 extra samples?

| slice | n never-right | recovered at least once | P(correct) per extra sample | T=1.1 replicate pass@8 | T=1.2 top_p 0.8 pass@8 |
|---|---|---|---|---|---|
| P perception (audited) | 32 | 69% | 0.041 | 0.219 | 0.375 |
| N audited, not perception | 206 | 44% | 0.037 | 0.170 | 0.180 |
| U not audited | 10 | 80% | 0.095 | 0.500 | 0.500 |

## C. Visual premises (T=1.2 premise run: 48 judged traces per question, top_p 0.5-0.85)

Within a question that has both correct and wrong traces: do the correct traces carry fewer unsound visual premises?

| slice | questions with both | unsound premises / trace: wrong | correct | paired diff (wrong - correct) | p | questions where wrong traces have more |
|---|---|---|---|---|---|---|
| P perception (audited) | 55 | 1.236 | 1.390 | -0.155 | 0.24 | 42% |
| N audited, not perception | 237 | 0.792 | 0.891 | -0.099 | 0.18 | 45% |
| U not audited | 297 | 0.664 | 0.634 | +0.030 | 0.52 | 35% |

Across questions in a slice: does more premise diversity go with getting the answer more often?

| slice | n | Spearman(premise Vendi, share of correct traces) | p | mean Vendi: answer ever sampled (card) | never sampled |
|---|---|---|---|---|---|
| P perception (audited) | 84 | -0.064 | 0.56 | 3.592 (n=53) | 3.680 (n=31) |
| N audited, not perception | 386 | -0.026 | 0.62 | 3.770 (n=211) | 3.732 (n=175) |
| U not audited | 994 | -0.206 | 6e-11 | 3.556 (n=985) | 3.579 (n=9) |

## D. The audit notebook's own 15 chains on the 85 perception cases (one sample per top_p, 0.2-1.0)

Answer recovered in at least one of 15 chains: **66%** of the 85 cases; in a majority (>=8): 9%; never: 34%. Mean chains correct: 2.4 of 15.
Notebook findings (vision-audited premises): 427 of 441 misread premises are absent from at least one chain; one-off premises are misreads 59% of the time against 6% for premises asserted by all 15 chains; correct-answer chains carry 0.72 misreads against 1.67 for wrong-answer chains.
