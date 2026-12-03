"""Create the final report table and figure from the experiment results."""

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "results" / "experiments"
OUTPUT = ROOT / "results" / "final"


def make_main_table(test_results, selected_k):
    # Each seed is one run.
    # Calculate the mean and sample standard deviation across runs.
    summary = test_results.groupby(["model", "k"]).agg(
        n_runs=("silhouette", "count"),
        mean_silhouette=("silhouette", "mean"),
        sd_silhouette=("silhouette", "std"),
        mean_davies_bouldin=("davies_bouldin", "mean"),
        sd_davies_bouldin=("davies_bouldin", "std"),
    ).reset_index()

    keep = []

    for index, row in summary.iterrows():
        name = row["model"]
        k = row["k"]

        # Keep the validation-selected k for K-means and GMM.
        if name in selected_k and k != selected_k[name]:
            continue

        # Keep random benchmarks at matching cluster counts.
        if name == "Random labels" and k not in selected_k.values():
            continue

        keep.append(index)

    return summary.loc[keep].reset_index(drop=True)


def write_main_table(table):
    path = OUTPUT / "main_table.md"

    with open(path, "w", encoding="utf-8") as file:
        file.write("# Main results on the 2024 test season\n\n")

        file.write(
            "K-means and GMM use validation-selected k. "
            "Values are mean +/- sample SD across seeds 0-9.\n\n"
        )

        file.write(
            "| Model | k | Runs | Silhouette (higher is better) | "
            "Davies-Bouldin (lower is better) |\n"
        )
        file.write("|---|---:|---:|---:|---:|\n")

        for _, row in table.iterrows():
            silhouette = f"{row['mean_silhouette']:.6f}"
            db = f"{row['mean_davies_bouldin']:.6f}"

            if row["n_runs"] > 1:
                silhouette += f" +/- {row['sd_silhouette']:.6f}"
                db += f" +/- {row['sd_davies_bouldin']:.6f}"
            else:
                silhouette += " (SD: N/A)"
                db += " (SD: N/A)"

            file.write(
                f"| {row['model']} | {int(row['k'])} | "
                f"{int(row['n_runs'])} | {silhouette} | {db} |\n"
            )

        file.write(
            "\nPosition references are deterministic, "
            "so seed SD is N/A. Raw positions include hybrid labels.\n"
        )
        file.write(
            "Five positions uses the first position in each label, "
            "such as PG from PG-SG.\n\n"
        )
        file.write(
            "Seed SD measures initialization variability on this fixed "
            "dataset, not population uncertainty.\n"
        )
        file.write(
            "A zero SD means the metric was identical across these ten runs.\n"
        )


def plot_main_results(table):
    labels = []
    colors = []

    for _, row in table.iterrows():
        label = f"{row['model']}\n(k={int(row['k'])})"

        if row["n_runs"] == 1:
            label += " *"

        labels.append(label)

        if row["model"] in ["K-means", "GMM"]:
            colors.append("#d97929")
        else:
            colors.append("#557b99")

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Deterministic references have no seed variation.
    # Use zero-length error bars and mark these references with *.
    ax.bar(
        labels,
        table["mean_silhouette"],
        yerr=table["sd_silhouette"].fillna(0),
        capsize=5,
        color=colors,
    )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_ylabel("Test silhouette (higher is better)")
    ax.set_title(
        "Final comparison on the 2024 test season\n"
        "Model cluster counts chosen using validation seasons"
    )
    ax.tick_params(axis="x", labelsize=9)

    fig.text(
        0.5,
        0.02,
        "Error bars: sample SD across 10 seeds. "
        "* Deterministic reference; seed SD is N/A.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(OUTPUT / "main_comparison.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Use the same validation rule as experiments.py.
    validation = pd.read_csv(EXPERIMENTS / "validation_runs.csv")

    scores = validation.groupby(
        ["model", "k"]
    )["validation_silhouette"].mean().unstack(0)

    selected_k = {
        name: int(k)
        for name, k in scores.idxmax().items()
    }

    settings = {
        "selected_k": selected_k,
        "selection_metric": "mean validation silhouette",
        "seeds": list(range(10)),
        "n_init": 10,
        "max_iter": 300,
        "gmm_covariance": "full",
        "analysis_k": 2,
        "noise_seed": 3052,
        "noise_sd": 0.25,
    }

    with open(OUTPUT / "selected_models.json", "w") as file:
        json.dump(settings, file, indent=2)

    test_results = pd.read_csv(EXPERIMENTS / "test_runs.csv")

    table = make_main_table(test_results, selected_k)
    table.to_csv(OUTPUT / "main_table.csv", index=False)

    write_main_table(table)
    plot_main_results(table)

    # The existing ablations use k=2 for both models.
    checks = pd.read_csv(EXPERIMENTS / "model_checks.csv")

    check_summary = checks.groupby(["model", "change"]).agg(
        n_runs=("silhouette", "count"),
        mean_silhouette=("silhouette", "mean"),
        sd_silhouette=("silhouette", "std"),
    ).reset_index()

    check_summary.insert(1, "k", 2)
    check_summary.to_csv(
        OUTPUT / "ablation_summary.csv",
        index=False,
    )

    print("\nFinal comparison:")
    print(table.round(6).to_string(index=False))

    print("\nSaved final table, figure, and k=2 ablation summary to", OUTPUT)


if __name__ == "__main__":
    main()