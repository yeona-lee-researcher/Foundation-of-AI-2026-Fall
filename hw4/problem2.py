"""Outcome-regression ATT and pairs bootstrap, LaLonde observational data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
COLUMNS = "treatment age education black hispanic married nodegree RE74 RE75 RE78".split()


def load_data():
    files = ["psid_controls.txt", "nswre74_treated.txt"]
    frames = [pd.read_csv(ROOT / "data" / f, sep=r"\s+", header=None, names=COLUMNS) for f in files]
    data = pd.concat(frames, ignore_index=True)
    assert len(data) == 2675 and data.treatment.sum() == 185
    features = data.drop(columns=["nodegree", "RE78", "treatment"]).copy()
    for year in ["74", "75"]:
        features["pos" + year] = (data["RE" + year] > 0).astype(int)
    features["A"] = data.treatment
    return features.to_numpy(), data.RE78.to_numpy()


def estimate(x, y):
    forest = RandomForestRegressor(n_estimators=500, max_depth=None, random_state=42)
    forest.fit(x, y)
    treated = x[x[:, -1] == 1]
    controls = treated.copy()
    controls[:, -1] = 0
    return float(np.mean(forest.predict(treated) - forest.predict(controls)))


def resample(seed, x, y):
    indices = np.random.default_rng(seed).integers(0, len(x), size=len(x))
    return estimate(x[indices], y[indices])


def run():
    x, y = load_data()
    point = estimate(x, y)
    seeds = np.random.SeedSequence(2026).spawn(200)
    draws = Parallel(n_jobs=6)(delayed(resample)(seed, x, y) for seed in seeds)
    interval = np.percentile(draws, [2.5, 97.5])
    stats = dict(estimate=point, low=interval[0], high=interval[1], B=len(draws), n=len(y))
    (ROOT / "results/att.json").write_text(json.dumps(stats, indent=2))
    pd.Series(draws, name="bootstrap_att").to_csv(ROOT / "results/bootstrap.csv", index=False)
    print(stats)


if __name__ == "__main__":
    run()
