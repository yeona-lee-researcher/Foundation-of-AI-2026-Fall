"""Paired held-out comparisons on the modified Adult data."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def evaluate(s, y, z):
    positive = y == 1
    def gap(values, eligible):
        return values[eligible & (z == 1)].mean() - values[eligible & (z == 0)].mean()
    all_rows = np.ones(len(y), dtype=bool)
    return dict(accuracy=((s >= 0.5) == y).mean(), DP=gap(s, all_rows),
                EO=gap(s, positive), PP=gap(abs(y - s), all_rows))


def run():
    data = pd.read_csv(ROOT / "data/fairness_data.csv.gz")
    assert data.shape == (45222, 105) and not data.isna().any().any()
    y = data.pop("income").astype(int)
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    results = []
    probability_average_results = []
    for sensitive in ["Z", "sex"]:
        x = data.copy() if sensitive == "Z" else data.drop(columns="Z")
        for method in ["FTU", "Marginal"]:
            features = x.drop(columns=sensitive) if method == "FTU" else x
            model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, random_state=42,
                                                   early_stopping=False)
            model.fit(features.iloc[train], y.iloc[train])
            held_out = features.iloc[test].copy()
            if method == "FTU":
                score = model.predict_proba(held_out)[:, 1]
            else:
                logits = []
                for level in [0, 1]:
                    held_out[sensitive] = level
                    logits.append(model.decision_function(held_out))
                score = expit(np.mean(logits, axis=0))
                # Part (d) also defines f directly on the probability scale.
                probability_average = np.mean(expit(np.asarray(logits)), axis=0)
                alternative = evaluate(probability_average, y.iloc[test].to_numpy(),
                                       x[sensitive].iloc[test].to_numpy())
                probability_average_results.append(dict(attribute=sensitive, **alternative))
            metrics = evaluate(score, y.iloc[test].to_numpy(), x[sensitive].iloc[test].to_numpy())
            results.append(dict(attribute=sensitive, method=method, **metrics))
    table = pd.DataFrame(results)
    table.to_csv(ROOT / "results/fairness.csv", index=False)
    pd.DataFrame(probability_average_results).to_csv(
        ROOT / "results/probability_average.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    run()
