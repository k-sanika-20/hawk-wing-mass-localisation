# Results

48 runs x 55 sensors x 8193 bins | Healthy=21, CTE=9, RLE=9, TLE=9 | Hz axis

Repeated stratified splits: 10 repeats (detect 5-fold, locate 3-fold, all_runs 6-fold). locate_new_mass: 3 folds, one per mass level.
Scores: mean ± std over repeats.

| task | model | balanced_acc | macro_f1 |
|---|---|---|---|
| detect | pca_logreg | 1.00 ± 0.01 | 0.99 ± 0.02 |
| detect | freq_logreg | 1.00 ± 0.01 | 0.99 ± 0.02 |
| detect | modal_logreg | 0.90 ± 0.00 | 0.94 ± 0.00 |
| detect | gat | 0.99 ± 0.03 | 0.99 ± 0.02 |
| detect | gat_modal | 1.00 ± 0.01 | 0.99 ± 0.02 |
| locate | pca_logreg | 0.73 ± 0.07 | 0.72 ± 0.08 |
| locate | freq_logreg | 0.88 ± 0.04 | 0.88 ± 0.04 |
| locate | modal_logreg | 0.96 ± 0.03 | 0.96 ± 0.03 |
| locate | gat | 0.88 ± 0.08 | 0.88 ± 0.08 |
| locate | gat_modal | 0.87 ± 0.05 | 0.87 ± 0.05 |
| locate_new_mass | pca_logreg | 0.70 | 0.71 |
| locate_new_mass | freq_logreg | 0.78 | 0.78 |
| locate_new_mass | modal_logreg | 0.96 | 0.96 |
| locate_new_mass | gat | 0.93 | 0.92 |
| locate_new_mass | gat_modal | 0.78 | 0.78 |
| all_runs | pca_logreg | 0.77 ± 0.04 | 0.77 ± 0.04 |
| all_runs | freq_logreg | 0.89 ± 0.03 | 0.87 ± 0.03 |
| all_runs | modal_logreg | 0.87 ± 0.03 | 0.84 ± 0.03 |
| all_runs | gat | 0.96 ± 0.03 | 0.96 ± 0.03 |
| all_runs | gat_modal | 0.90 ± 0.04 | 0.89 ± 0.05 |

## Unseen mass level: accuracy per held-out level

Fold 0 = lightest mass at each location, 2 = heaviest.

| model | 0.0 | 1.0 | 2.0 |
|---|---|---|---|
| freq_logreg | 0.78 | 1.0 | 0.56 |
| gat | 0.78 | 1.0 | 1.0 |
| gat_modal | 0.78 | 1.0 | 0.56 |
| modal_logreg | 1.0 | 1.0 | 0.89 |
| pca_logreg | 0.44 | 0.78 | 0.89 |
