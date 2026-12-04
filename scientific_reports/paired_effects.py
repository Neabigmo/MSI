"""Audit saved external predictions and estimate paired pipeline contrasts."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(label, probability, prediction, positive_weights, negative_weights):
    positive = label == 1
    negative = ~positive
    difference = probability[positive, None] - probability[None, negative]
    wins = (difference > 0) + 0.5 * (difference == 0)
    auc = ((positive_weights @ wins) * negative_weights).sum(axis=1)
    ba = (positive_weights @ prediction[positive] +
          negative_weights @ (1 - prediction[negative])) / 2
    prevalence = positive.mean()
    brier = (prevalence * (positive_weights @ (1 - probability[positive]) ** 2)
             + (1 - prevalence) * (negative_weights @ probability[negative] ** 2))
    return np.column_stack([auc, ba, brier])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=5000)
    args = parser.parse_args()
    rng = np.random.default_rng(20261008)
    predictions = pd.read_csv(args.results / "predictions.csv")
    metrics = pd.read_csv(args.results / "metrics.csv")
    metric_names = ["auroc", "balanced_accuracy", "brier"]
    audit, cohort_estimates = [], {}
    for (design, cohort), rows in predictions.groupby(["design", "cohort"]):
        columns = ["representation", "model"]
        label_table = rows.pivot(index="sample_id", columns=columns, values="label")
        assert label_table.notna().all().all()
        assert label_table.eq(label_table.iloc[:, 0], axis=0).all().all()
        label = label_table.iloc[:, 0].to_numpy()
        assert set(label) == {0, 1}
        probabilities = rows.pivot(index="sample_id", columns=columns, values="probability")
        decisions = rows.pivot(index="sample_id", columns=columns, values="locked_prediction")
        weights = []
        for size in [int(label.sum()), int((1-label).sum())]:
            uniform = np.full(size, 1 / size)
            weights.append(np.vstack([
                uniform, rng.multinomial(size, uniform, args.replicates) / size
            ]))
        estimates = {}
        for key in probabilities:
            values = evaluate(label, probabilities[key].to_numpy(), decisions[key].to_numpy(), *weights)
            match = metrics[(metrics.design == design) & (metrics.cohort == cohort)
                            & (metrics.representation == key[0]) & (metrics.model == key[1])]
            assert len(match) == 1, (design, cohort, key)
            for name, observed, reported in zip(metric_names, values[0], match[metric_names].iloc[0]):
                audit.append((design, cohort, *key, name, observed, reported, observed-reported))
            if design == "TCGA_to_GEO" and key[1] != "compact_rank_20":
                estimates[key] = values
        if estimates:
            cohort_estimates[cohort] = estimates
    contrasts = []
    for cohort, e in [*cohort_estimates.items(), ("macro", {
        key: np.mean([v[key] for v in cohort_estimates.values()], axis=0)
        for key in next(iter(cohort_estimates.values()))
    })]:
        reps, models = map(sorted, zip(*e))
        reps, models = sorted(set(reps)), sorted(set(models))
        comparisons = {}
        for a, b in combinations(reps, 2):
            for m in models:
                comparisons[f"{b} - {a} | {m}"] = e[b, m] - e[a, m]
            for m, n in combinations(models, 2):
                comparisons[f"({b} - {a}) × ({n} - {m})"] = (
                    e[b, n] - e[a, n] - e[b, m] + e[a, m])
        for rep in reps:
            for m, n in combinations(models, 2):
                comparisons[f"{n} - {m} | {rep}"] = e[rep, n] - e[rep, m]
        for name, values in comparisons.items():
            for metric, column in zip(metric_names, values.T):
                contrasts.append((cohort, name, metric, column[0], *np.quantile(column[1:], [.025, .975])))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit, columns=["design", "cohort", "representation", "model", "metric",
                               "recomputed", "reported", "difference"]).to_csv(
        args.output / "prediction_audit.csv", index=False)
    pd.DataFrame(contrasts, columns=["cohort", "contrast", "metric", "estimate", "lower", "upper"]).to_csv(
        args.output / "paired_effects.csv", index=False)


if __name__ == "__main__":
    main()
