# Card-default vote failures by freshly audited root cause, and where diversity helps

All 464 questions the 8-sample vote gets wrong at the model-card defaults, each judged from the card run's own wrong trace and the image; 314 of them re-examined by an adversarial second reviewer.

## A. What the second review did to the first-pass calls

| reviewed as | n | confirmed | overturned | overturned to |
|---|---|---|---|---|
| perception | 142 | 126 | 16 | perception->knowledge x8, perception->reasoning x6, perception->ambiguous x2 |
| ambiguous | 132 | 126 | 6 | ambiguous->reasoning x4, ambiguous->knowledge x2 |
| control | 40 | 38 | 2 | knowledge->perception x2 |

Control sample: 2 of 40 knowledge/reasoning calls turned out to be perception (5%). Applied to the 150 un-reviewed knowledge/reasoning calls that suggests about 8 more perception errors among them.

## B. Final breakdown of the card's vote failures

| root cause | questions | share of failures | share of benchmark | outvoted (correct sampled) | one consistent wrong answer (>=5/8) | scattered | pass@8 | distinct answers |
|---|---|---|---|---|---|---|---|---|
| perception | 128 | 28% | 7.4% | 79 (62%) | 30 (23%) | 19 (15%) | 0.617 | 3.07 |
| knowledge | 125 | 27% | 7.2% | 67 (54%) | 45 (36%) | 13 (10%) | 0.536 | 2.60 |
| reasoning | 81 | 17% | 4.7% | 39 (48%) | 34 (42%) | 8 (10%) | 0.481 | 2.46 |
| calculation | 2 | 0% | 0.1% | 2 (100%) | 0 (0%) | 0 (0%) | 1.000 | 4.50 |
| ambiguous | 128 | 28% | 7.4% | 29 (23%) | 79 (62%) | 20 (16%) | 0.227 | 2.09 |

'ambiguous' = the question or its labelled answer was judged defective or indeterminate by both reviewers (128 questions, 7.4% of the benchmark). With those set aside the card's maj@8 on the remaining 1601 questions is 0.7901 (vs 0.7316 on all).

## C. Where the perception failures are

| subject | vote failures | perception | share |
|---|---|---|---|
| Music | 36 | 28 | 78% |
| Materials | 19 | 12 | 63% |
| Basic_Medical_Science | 18 | 11 | 61% |
| Biology | 19 | 11 | 58% |
| Clinical_Medicine | 23 | 11 | 48% |
| Diagnostics_and_Laboratory_Medicine | 33 | 8 | 24% |
| Mechanical_Engineering | 21 | 6 | 29% |
| Agriculture | 34 | 5 | 15% |
| Geography | 19 | 5 | 26% |
| Chemistry | 11 | 4 | 36% |
| Psychology | 24 | 4 | 17% |
| Architecture_and_Engineering | 15 | 3 | 20% |

## D. Perception failures where the card ALSO produced a correct sample: does it read the image differently?

Of the 128 confirmed perception failures, 79 had a correct card sample for the reviewer to compare.

| the correct sample... | n | share |
|---|---|---|
| correctly and differently | 63 | 80% |
| same reading as wrong sample | 12 | 15% |
| not stated | 4 | 5% |

## E. Do fresh samples recover the failures? (8 new samples per arm; other arms are NOT card params)

| fresh arm | perception: maj@8 / pass@8 | knowledge: maj@8 / pass@8 | reasoning: maj@8 / pass@8 | ambiguous: maj@8 / pass@8 |
|---|---|---|---|---|
| card sampler, T=1.1 (re-draw) | 0.164 / 0.562 | 0.120 / 0.496 | 0.099 / 0.580 | 0.039 / 0.312 |
| T=1.2, top_k off, top_p 0.5 | 0.164 / 0.531 | 0.112 / 0.480 | 0.123 / 0.469 | 0.062 / 0.250 |
| T=1.2, top_k off, top_p 0.6 | 0.156 / 0.594 | 0.128 / 0.472 | 0.099 / 0.457 | 0.062 / 0.281 |
| T=1.2, top_k off, top_p 0.7 | 0.156 / 0.586 | 0.136 / 0.512 | 0.136 / 0.481 | 0.078 / 0.281 |
| T=1.2, top_k off, top_p 0.75 | 0.180 / 0.648 | 0.120 / 0.560 | 0.111 / 0.531 | 0.078 / 0.281 |
| T=1.2, top_k off, top_p 0.8 | 0.164 / 0.602 | 0.168 / 0.488 | 0.099 / 0.556 | 0.070 / 0.289 |
| T=1.2, top_k off, top_p 0.85 | 0.195 / 0.680 | 0.144 / 0.552 | 0.123 / 0.568 | 0.055 / 0.281 |

Pooled 56 extra samples per question (the re-draw plus the six T=1.2 arms):

| root cause | n | P(correct) per sample | pass@8 | pass@16 | pass@32 | pass@56 | never correct in 56 | majority of 56 correct |
|---|---|---|---|---|---|---|---|---|
| perception | 128 | 0.190 | 0.607 | 0.732 | 0.827 | 0.891 | 11% | 0.164 |
| knowledge | 125 | 0.152 | 0.509 | 0.617 | 0.703 | 0.760 | 24% | 0.112 |
| reasoning | 81 | 0.144 | 0.532 | 0.668 | 0.768 | 0.802 | 20% | 0.074 |
| ambiguous | 128 | 0.083 | 0.285 | 0.354 | 0.415 | 0.461 | 54% | 0.062 |

Questions the card NEVER answers correctly (0 of 8): recovered by any of the 56 extra samples?

| root cause | n never-right | recovered at least once | re-draw pass@8 | T=1.2 top_p 0.8 pass@8 | T=1.2 top_p 0.85 pass@8 |
|---|---|---|---|---|---|
| perception | 49 | 71% | 0.224 | 0.327 | 0.388 |
| knowledge | 58 | 50% | 0.190 | 0.224 | 0.224 |
| reasoning | 42 | 62% | 0.286 | 0.286 | 0.405 |
| ambiguous | 99 | 30% | 0.131 | 0.131 | 0.101 |

## F. Zoomed views (crop8) vs the format-matched control, on the audited failures inside the 345-question set

| root cause | n | control maj@8 | crop8 maj@8 | diff | control pass@8 | crop8 pass@8 |
|---|---|---|---|---|---|---|
| perception | 25 | 0.040 | 0.240 | +20.0 pp | 0.600 | 0.640 |
| knowledge | 17 | 0.176 | 0.235 | +5.9 pp | 0.529 | 0.706 |
| reasoning | 14 | 0.071 | 0.071 | +0.0 pp | 0.571 | 0.500 |
| ambiguous | 28 | 0.143 | 0.107 | -3.6 pp | 0.393 | 0.321 |

## G. Cross-check with the repo's older audit (not used for the labels)

67 of the older audit's 85 confirmed perception cases are card vote failures. The fresh audit labels them: perception 49, knowledge 10, ambiguous 5, reasoning 3. Agreement on perception: 49/67 (73%).
