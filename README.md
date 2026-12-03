# NBA_ML: NBA Player Play-Style Clustering

## Project Summary

This project groups NBA player-seasons from 2016–2024 by play style to help find players who could complement a star player. We compared K-means and Gaussian Mixture Models (GMM) using five player stats: usage rate, true shooting percentage, three-point attempt rate, assist percentage, and total rebound percentage. K-means had the higher average test silhouette score (0.3018 vs. 0.2285), so it produced better-separated groups on this dataset.

## Environment Setup

- Tested with Python 3.14.6 on Windows 11 (64-bit Intel processor).
- From the repository root, install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Data Setup

We used the [NBA Stats (1980–2024) dataset by Rodney Carroll](https://www.kaggle.com/datasets/rodneycarroll78/nba-stats-1980-2024) on Kaggle. The dataset is listed as [CC0](https://creativecommons.org/publicdomain/zero/1.0/), and the original stats come from Basketball Reference. See [data/README.md](data/README.md) for details.

The raw file is included at `data/raw/nba_stats/Advanced.csv`, so no separate download is needed. If the file is missing, download the dataset from Kaggle and place `Advanced.csv` in that folder. The script handles preprocessing.

## Main Result Regeneration

From the repository root, run:

```bash
python reproduce.py
```

This preprocesses the data, runs both models, compares player assignments, and regenerates the final table and figure. The experiments use seeds 0–9, and the noise check uses seed 3052. Both models use 10 initializations and up to 300 iterations. We select the number of clusters using the mean validation silhouette score.

The recorded Windows runs took about 28–46 seconds. Runtime depends on the computer, and each run records it in `results/final/run_details.json`.

| Output | Path |
| --- | --- |
| Main results table | `results/final/main_table.md` |
| Main results CSV | `results/final/main_table.csv` |
| Comparison figure | `results/final/main_comparison.png` |
| Sensitivity analysis | `results/final/ablation_summary.csv` |
| Selected model settings | `results/final/selected_models.json` |
| Player disagreement cases | `results/experiments/player_disagreements.csv` |

Use `results/final/` for the final comparison. The older `results/baseline_table.md` and `results/summary.json` contain Milestone 3 results with different GMM settings.

## Expected Output

| Model | Selected clusters | Test silhouette (mean ± sample standard deviation) |
| --- | ---: | ---: |
| K-means | 2 | 0.301800 ± 0.000000 |
| GMM (full covariance) | 3 | 0.228527 ± 0.000372 |

The standard deviation shows how much the results varied across the 10 seeds on the same dataset. For the sensitivity and player disagreement analyses, both models use two clusters so the comparison uses the same cluster count. A disagreement shows that the models grouped a player differently, not that one model was necessarily wrong.