## Main Result Regeneration

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

The raw dataset is included at `data/raw/nba_stats/Advanced.csv`.

Run the full workflow from the repository folder:

```bash
python reproduce.py
```

This command preprocesses the data, runs the experiments, performs player-disagreement analysis, and generates the final comparison table and figure.

The experiments use seeds 0–9. The noise check uses seed 3052. K-means and GMM each use 10 initializations and a maximum of 300 iterations. Cluster counts are selected using mean validation silhouette.

The workflow was tested on Windows with Python 3.14.6 and took approximately 28 seconds on the test computer. Runtime depends on hardware. Each run records its environment and runtime in `results/final/run_details.json`.

### Expected Output

- K-means: k=2, test silhouette approximately **0.301800 ± 0.000000**.
- GMM with full covariance: k=3, test silhouette approximately **0.228527 ± 0.000372**.

The values show mean ± sample standard deviation across ten seeds. This measures initialization variability on the fixed dataset.

### Output Files

- `results/final/main_table.md`: final comparison table.
- `results/final/main_table.csv`: numerical results.
- `results/final/main_comparison.png`: comparison figure with error bars.
- `results/final/ablation_summary.csv`: controlled k=2 sensitivity results.
- `results/final/selected_models.json`: selected model settings.
- `results/final/run_details.json`: environment and runtime.
- `results/experiments/player_disagreements.csv`: controlled k=2 disagreement cases.

The older `results/baseline_table.md` and `results/summary.json` contain Milestone 3 results with different GMM settings. Use `results/final/` for the final comparison.

The ablations and player-disagreement analysis use k=2 for both models. Disagreement between models is not a ground-truth error rate.