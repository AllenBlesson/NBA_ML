"""Regenerate the main results from the included raw NBA data."""

import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    start = time.perf_counter()

    scripts = [
        "pipeline.py",
        "experiments.py",
        "error_analysis.py",
        "final_results.py",
    ]

    for script in scripts:
        print(f"\nRunning {script}...", flush=True)

        subprocess.run(
            [sys.executable, str(ROOT / "src" / script)],
            cwd=ROOT,
            check=True,
        )

    seconds = round(time.perf_counter() - start, 2)

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "threadpoolctl",
        "scipy",
        "joblib",
    ]

    details = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "packages": {name: version(name) for name in packages},
        "runtime_seconds": seconds,
    }

    path = ROOT / "results" / "final" / "run_details.json"

    with open(path, "w") as file:
        json.dump(details, file, indent=2)

    print(f"\nFinished in {seconds:.1f} seconds.")
    print("Main table:", ROOT / "results" / "final" / "main_table.md")
    print("Main figure:", ROOT / "results" / "final" / "main_comparison.png")


if __name__ == "__main__":
    main()