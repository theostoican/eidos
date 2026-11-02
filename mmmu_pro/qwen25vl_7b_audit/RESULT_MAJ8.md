# Qwen2.5-VL-7B on MMMU-Pro (vision): where the 8-sample majority vote loses, and why

The same 200 questions as the greedy audit (RESULT.md), 8 samples each with vLLM (`sample.py --tag t07`: temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.05, 1,024 new tokens). Ties in the vote are split; cut-off samples are spoiled ballots.

Setup check: greedy decoding with vLLM gives accuracy 0.310 (the notebook's HF greedy run: 0.320) and the same answer letter on 68% of questions.

## A. Accuracy

| | value |
|---|---|
| greedy (notebook, the audited run) | 0.320 |
| pass@1 (mean over the 8 samples) | 0.341 |
| maj@8 | 0.393 |
| pass@8 (any sample correct) | 0.685 |
| samples cut off at 1,024 tokens | 3.4% |

maj@8 − greedy: +7.3 pp [+1.2, +13.5]; maj@8 − pass@1: +5.2 pp [+2.2, +8.3] (95% question-bootstrap CIs).

Run-to-run noise: an earlier independent run of the same sampler (image resized in one step instead of two) gives maj@8 0.412 and pass@8 0.730; its group counts A 30 (here 29), B 55 (here 54), C 61 (here 54), D 30 (here 40), E 24 (here 23). Differences of this size between groups are noise.

## B. Greedy vs the vote, question by question

| | vote right | vote lost |
|---|---|---|
| greedy right (64) | 51 | 13 |
| greedy wrong (136) | 32 | 104 |

## C. All questions by vote group (as in the 9B analysis)

| group | questions | share |
|---|---|---|
| A solid right (7-8/8) | 29 | 14.5% |
| B right, contested | 54 | 27.0% |
| C outvoted (correct sampled, vote lost) | 54 | 27.0% |
| D never right, one consistent wrong answer (>=5/8) | 40 | 20.0% |
| E never right, scattered | 23 | 11.5% |

## D. The 117 vote losses by root cause

Root cause from the greedy audit where the greedy answer was also wrong (its trace may differ from the samples'), from the new audit of a losing sample where greedy was right.

| root cause | losses | share of losses | share of all questions | outvoted (correct sampled) | one consistent wrong answer (>=5/8) | scattered | pass@8 | distinct answers |
|---|---|---|---|---|---|---|---|---|
| perception | 27 | 23% | 13.5% | 13 (48%) | 12 (44%) | 2 (7%) | 0.481 | 3.04 |
| knowledge | 36 | 31% | 18.0% | 14 (39%) | 13 (36%) | 9 (25%) | 0.389 | 2.92 |
| reasoning | 32 | 27% | 16.0% | 20 (62%) | 3 (9%) | 9 (28%) | 0.625 | 3.62 |
| calculation | 5 | 4% | 2.5% | 3 (60%) | 0 (0%) | 2 (40%) | 0.600 | 3.60 |
| ambiguous | 17 | 15% | 8.5% | 4 (24%) | 12 (71%) | 1 (6%) | 0.235 | 2.41 |
| all | 117 | 100% | 58.5% | 54 (46%) | 40 (34%) | 23 (20%) | 0.462 | 3.09 |

Of the 104 losses whose greedy answer was also wrong, the vote's leading wrong answer is the greedy answer in 60.

## E. What voting does to each kind of greedy failure (136 audited)

| greedy root cause | n | recovered by the vote | maj@8 | pass@1 | pass@8 | mean correct samples /8 |
|---|---|---|---|---|---|---|
| perception | 33 | 10 | 0.278 | 0.216 | 0.636 | 1.73 |
| knowledge | 36 | 3 | 0.083 | 0.115 | 0.417 | 0.92 |
| reasoning | 41 | 13 | 0.289 | 0.241 | 0.707 | 1.93 |
| calculation | 6 | 2 | 0.333 | 0.396 | 0.667 | 3.17 |
| ambiguous | 19 | 3 | 0.105 | 0.092 | 0.316 | 0.74 |
| cut_off | 1 | 1 | 1.000 | 0.625 | 1.000 | 5.00 |

## F. Questions greedy got right but the vote lost (13)

| id | group | ballots | root cause |
|---|---|---|---|
| test_Biology_334 | C | G E H E H E G E (gold G) | knowledge |
| test_Computer_Science_307 | C | D D C D D D B C (gold C) | perception |
| validation_Chemistry_24 | C | B - B C D E D E (gold D) | calculation |
| validation_Diagnostics_and_Laboratory_Medicine_1 | C | J C C J C C C J (gold J) | ambiguous |
| validation_Marketing_13 | E | F E E F F E D E (gold A) | knowledge |
| validation_Pharmacy_8 | C | A H F G F A H G (gold F) | reasoning |
| test_Computer_Science_227 | C | G E G B A D B B (gold D) | reasoning |
| test_Architecture_and_Engineering_493 | C | E - C H - E B - (gold B) | reasoning |
| test_Architecture_and_Engineering_214 | E | B B E B A G E G (gold H) | perception |
| validation_Chemistry_8 | D | I I H E I I G I (gold C) | perception |
| test_Architecture_and_Engineering_443 | C | F - - C F B D D (gold B) | knowledge |
| test_Marketing_130 | C | B B C B C B B C (gold C) | perception |
| validation_Mechanical_Engineering_2 | C | D B B A B B B B (gold A) | reasoning |

## G. Against Qwen3.5-9B (standard setting, model-card sampling, 8 samples; section B of `qwen35_9b_cot_diversity/outputs/RESULT_CARD_FAILURES_AUDIT.md`)

| | 7B, these 200 questions | 9B, these 200 questions | 9B, all questions |
|---|---|---|---|
| maj@8 | 0.393 | 0.720 | 0.732 |
| vote losses | 117 | 56 | 464 |
| share of losses: outvoted | 46% | 39% | 47% |
| share of losses: one consistent wrong answer | 34% | 46% | 41% |
| share of losses: scattered | 20% | 14% | 13% |


## How this was made

- `sample.py`: the samples (`samples/<tag>.jsonl`) and the vLLM greedy check (`samples/greedy.jsonl`).
- `maj8.py cases`: one case per new loss in `audit_maj8/cases/`; first pass per `audit_maj8/INSTRUCTIONS.md`, `audit_maj8/assemble.py`, `build_verify.py --dir audit_maj8 --controls 99` (every case second-reviewed), then `maj8.py report`.
