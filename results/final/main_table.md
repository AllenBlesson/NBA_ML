# Main results on the 2024 test season

K-means and GMM use validation-selected k. Values are mean +/- sample SD across seeds 0-9.

| Model | k | Runs | Silhouette (higher is better) | Davies-Bouldin (lower is better) |
|---|---:|---:|---:|---:|
| Five positions | 5 | 1 | 0.004334 (SD: N/A) | 3.831633 (SD: N/A) |
| GMM | 3 | 10 | 0.228527 +/- 0.000372 | 1.418852 +/- 0.000561 |
| K-means | 2 | 10 | 0.301800 +/- 0.000000 | 1.360398 +/- 0.000000 |
| Random labels | 2 | 10 | -0.000374 +/- 0.002158 | 26.954958 +/- 13.644178 |
| Random labels | 3 | 10 | -0.017662 +/- 0.003329 | 23.828066 +/- 9.113201 |
| Raw positions | 12 | 1 | -0.351312 (SD: N/A) | 3.431316 (SD: N/A) |

Position references are deterministic, so seed SD is N/A. Raw positions include hybrid labels.
Five positions uses the first position in each label, such as PG from PG-SG.

Seed SD measures initialization variability on this fixed dataset, not population uncertainty.
A zero SD means the metric was identical across these ten runs.
