# Failure analysis: model-card defaults on MMMU-Pro standard (10 options)

Qwen3.5-9B, T=1.0, top_p 0.95, top_k 20, presence 1.5 | 1729 questions x 8 samples | ballot rule

maj@1 0.7053 | maj@8 0.7316 | pass@8 0.8566 | spoiled ballots 29 of 13832

## 1. How the 8 ballots split

| outcome | questions | share | mean distinct answers | mean premise soundness |
|---|---|---|---|---|
| A solid right (7-8/8) | 1054 | 61.0% | 1.11 | 0.946 (n=995) |
| B right, contested (vote right, <7/8) | 211 | 12.2% | 2.76 | 0.918 (n=209) |
| C outvoted (correct sampled, vote wrong) | 216 | 12.5% | 3.13 | 0.909 (n=213) |
| D never right, one consistent wrong answer (>=5/8) | 188 | 10.9% | 1.58 | 0.932 (n=180) |
| E never right, scattered | 60 | 3.5% | 3.67 | 0.926 (n=60) |

Correct ballots per question (of 8):

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 248 | 101 | 69 | 58 | 49 | 64 | 86 | 121 | 933 |

## 2. Structure of the 464 vote failures

- the single most common wrong answer holds >=5 of 8 ballots in **293** (63%), all 8 in 104; 3-4 ballots in 149; <=2 in 22
- the correct answer was sampled at least once in **216** (47%)
- mean distinct answers: failures 2.57 vs successes 1.39

## 3. By subject (sorted by maj@8)

| group | n | maj@1 | maj@8 | pass@8 | outvoted | never right |
|---|---|---|---|---|---|---|
| Music | 60 | 0.325 | 0.400 | 0.733 | 33.3% | 26.7% |
| Agriculture | 60 | 0.404 | 0.433 | 0.667 | 23.3% | 33.3% |
| Diagnostics_and_Laboratory_Medicine | 60 | 0.458 | 0.450 | 0.683 | 23.3% | 31.7% |
| Sociology | 54 | 0.606 | 0.593 | 0.815 | 22.2% | 18.5% |
| Psychology | 60 | 0.571 | 0.600 | 0.717 | 11.7% | 28.3% |
| Clinical_Medicine | 59 | 0.566 | 0.610 | 0.712 | 10.2% | 28.8% |
| Geography | 51 | 0.610 | 0.627 | 0.843 | 21.6% | 15.7% |
| Mechanical_Engineering | 59 | 0.629 | 0.644 | 0.932 | 28.8% | 6.8% |
| Basic_Medical_Science | 52 | 0.630 | 0.654 | 0.827 | 17.3% | 17.3% |
| Design | 60 | 0.656 | 0.667 | 0.867 | 20.0% | 13.3% |
| Biology | 59 | 0.663 | 0.678 | 0.881 | 20.3% | 11.9% |
| Materials | 60 | 0.683 | 0.683 | 0.850 | 16.7% | 15.0% |
| History | 56 | 0.699 | 0.714 | 0.839 | 12.5% | 16.1% |
| Art | 53 | 0.651 | 0.717 | 0.830 | 11.3% | 17.0% |
| Manage | 50 | 0.703 | 0.740 | 0.740 | 0.0% | 26.0% |
| Architecture_and_Engineering | 60 | 0.681 | 0.750 | 0.850 | 10.0% | 15.0% |
| Pharmacy | 57 | 0.754 | 0.772 | 0.877 | 10.5% | 12.3% |
| Computer_Science | 60 | 0.781 | 0.783 | 0.883 | 10.0% | 11.7% |
| Art_Theory | 55 | 0.743 | 0.800 | 0.891 | 9.1% | 10.9% |
| Chemistry | 60 | 0.767 | 0.817 | 0.900 | 8.3% | 10.0% |
| Literature | 52 | 0.779 | 0.827 | 0.885 | 5.8% | 11.5% |
| Energy_and_Power | 58 | 0.789 | 0.828 | 0.966 | 13.8% | 3.4% |
| Public_Health | 58 | 0.834 | 0.845 | 0.897 | 5.2% | 10.3% |
| Accounting | 58 | 0.866 | 0.862 | 0.879 | 1.7% | 12.1% |
| Physics | 60 | 0.827 | 0.867 | 0.883 | 1.7% | 11.7% |
| Economics | 59 | 0.890 | 0.881 | 0.949 | 6.8% | 5.1% |
| Math | 60 | 0.873 | 0.900 | 0.967 | 6.7% | 3.3% |
| Marketing | 59 | 0.905 | 0.915 | 0.932 | 1.7% | 6.8% |
| Finance | 60 | 0.894 | 0.917 | 0.983 | 6.7% | 1.7% |
| Electronics | 60 | 0.910 | 0.967 | 1.000 | 3.3% | 0.0% |

## 4. By difficulty

| group | n | maj@1 | maj@8 | pass@8 | outvoted | never right |
|---|---|---|---|---|---|---|
| Hard | 400 | 0.655 | 0.670 | 0.820 | 15.0% | 18.0% |
| Medium | 801 | 0.689 | 0.720 | 0.843 | 12.2% | 15.7% |
| Easy | 528 | 0.769 | 0.795 | 0.905 | 11.0% | 9.5% |

## 5. By number of images

| group | n | maj@1 | maj@8 | pass@8 | outvoted | never right |
|---|---|---|---|---|---|---|
| 2+ | 137 | 0.688 | 0.701 | 0.869 | 16.8% | 13.1% |
| 1 | 1592 | 0.707 | 0.734 | 0.856 | 12.1% | 14.4% |

## 6. By image size (megapixel quartiles of image 1; cuts 0.10 / 0.20 / 0.53 MP)

| group | n | maj@1 | maj@8 | pass@8 | outvoted | never right |
|---|---|---|---|---|---|---|
| Q1 smallest | 433 | 0.720 | 0.753 | 0.882 | 12.9% | 11.8% |
| Q2 | 432 | 0.729 | 0.750 | 0.868 | 11.8% | 13.2% |
| Q3 | 432 | 0.741 | 0.766 | 0.870 | 10.4% | 13.0% |
| Q4 largest | 432 | 0.630 | 0.657 | 0.806 | 14.8% | 19.4% |

## 7. By image type (first listed; groups with >=25 questions)

| group | n | maj@1 | maj@8 | pass@8 | outvoted | never right |
|---|---|---|---|---|---|---|
| Sheet Music | 61 | 0.332 | 0.410 | 0.738 | 32.8% | 26.2% |
| Pathological Images | 35 | 0.486 | 0.457 | 0.686 | 22.9% | 31.4% |
| Body Scans: MRI, CT scans, and X-rays | 39 | 0.500 | 0.513 | 0.667 | 15.4% | 33.3% |
| Photographs | 165 | 0.557 | 0.576 | 0.770 | 19.4% | 23.0% |
| Microscopic Images | 48 | 0.562 | 0.604 | 0.750 | 14.6% | 25.0% |
| Comics and Cartoons | 38 | 0.582 | 0.605 | 0.711 | 10.5% | 28.9% |
| Medical Images | 30 | 0.600 | 0.633 | 0.833 | 20.0% | 16.7% |
| Geometric Shapes | 33 | 0.712 | 0.697 | 0.939 | 24.2% | 6.1% |
| Chemical Structures | 63 | 0.677 | 0.714 | 0.825 | 11.1% | 17.5% |
| Maps | 32 | 0.715 | 0.750 | 0.938 | 18.8% | 6.2% |
| Plots and Charts | 149 | 0.753 | 0.765 | 0.859 | 9.4% | 14.1% |
| Paintings | 104 | 0.704 | 0.769 | 0.894 | 12.5% | 10.6% |
| Diagrams | 440 | 0.754 | 0.784 | 0.895 | 11.1% | 10.5% |
| Tables | 356 | 0.847 | 0.860 | 0.904 | 4.5% | 9.6% |

## 8. Answer-letter position

| letter | gold share | predicted share (valid ballots) | maj@1 when gold | share of wrong ballots |
|---|---|---|---|---|
| A | 11.8% | 13.6% | 0.737 | 16.6% |
| B | 12.1% | 12.8% | 0.735 | 13.3% |
| C | 11.5% | 13.0% | 0.754 | 14.8% |
| D | 11.6% | 12.4% | 0.743 | 12.8% |
| E | 10.5% | 9.7% | 0.704 | 7.7% |
| F | 9.3% | 8.8% | 0.655 | 9.2% |
| G | 8.3% | 7.6% | 0.659 | 7.1% |
| H | 9.6% | 8.2% | 0.673 | 5.8% |
| I | 7.7% | 7.4% | 0.699 | 6.7% |
| J | 7.5% | 6.6% | 0.638 | 6.0% |

## 9. Reasoning length (per sample)

| output tokens (quintile) | samples | accuracy | truncated |
|---|---|---|---|
| 153-1714 | 2767 | 0.876 | 0 |
| 1714-3483 | 2765 | 0.778 | 0 |
| 3483-7082 | 2766 | 0.725 | 0 |
| 7082-14288 | 2766 | 0.688 | 0 |
| 14288-40960 | 2768 | 0.461 | 29 |

Within a question (only questions with mixed outcomes, n=548): mean correlation between log length and correctness = -0.144 (t-test p=2.9e-12).
Across questions: Spearman(mean length, correct ballots) = -0.416 (p=2e-73).

## 10. Perception proxy: visual-premise soundness (from the T=1.2 premise run, same questions)

1657 of 1729 questions have a soundness score (>=20 judged premises); 72 state too few visual claims.

| soundness band | n | maj@1 | maj@8 | pass@8 | never right |
|---|---|---|---|---|---|
| lowest 10% | 166 | 0.635 | 0.657 | 0.837 | 16.3% |
| 10-33% | 386 | 0.641 | 0.676 | 0.847 | 15.3% |
| middle third | 553 | 0.698 | 0.725 | 0.855 | 14.5% |
| top third | 552 | 0.761 | 0.784 | 0.866 | 13.4% |
| no score (text-driven) | 72 | 0.847 | 0.847 | 0.889 | 11.1% |

Spearman(soundness, correct ballots) = +0.159 (p=8e-11). Of the vote failures with a score, 40% sit in the lowest soundness third (33% expected if unrelated).
