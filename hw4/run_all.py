"""Reproduce the empirical answers for DATA 37711 Homework 4."""
import argparse
import os
from pathlib import Path

# Limit per-model threads when running several bootstrap fits concurrently.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import problem2
import problem3

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--problem", choices=["all", "2", "3"], default="all")
    args = parser.parse_args()
    if args.smoke:
        problem2.load_data()
        data = pd.read_csv(ROOT / "data/fairness_data.csv.gz")
        assert data.shape == (45222, 105) and data.columns.is_unique
        assert not data.isna().any().any()
        for label in ["Z", "sex", "income"]:
            assert set(data[label].unique()) == {0, 1}
        print("All three inputs loaded successfully.")
    else:
        if args.problem in ["2", "all"]:
            problem2.run()
        if args.problem in ["3", "all"]:
            problem3.run()
