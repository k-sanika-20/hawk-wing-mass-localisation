# Confound check: excitation type vs damage

Runs: 48. Burst random: 32 (healthy 5, damaged 27). Sine sweep: 16 (all healthy).

Model: standardise, PCA(5), logistic regression. Scores are balanced accuracy.

| test | raw response spectra | measured FRF |
|---|---|---|
| 1. sweep vs burst, healthy runs only | 1.00 | 1.00 |
| 2. healthy vs damaged, all 48 runs | 1.00 | 0.94 |
|    healthy burst-random runs called healthy | 5/5 | 5/5 |
|    healthy sweep runs called healthy | 16/16 | 15/16 |
| 3. healthy vs damaged, burst-random runs only | 1.00 | 0.90 |
| 4. train on sweep-healthy vs damaged; burst-random healthy runs called healthy | 0/5 | 0/5 |

Reading: if test 1 is near 1.0, the features encode the excitation type. If test 4 calls the burst-random healthy runs damaged, the classifier learned 'burst random = damaged', not damage itself.
