"""Estimate the source-publication-weighted representation-by-model AUROC contrast.

This analysis uses saved patient-level external predictions only. It does not
fit or tune models. Each bootstrap draw resamples MSI and MSS patients within
each cohort, and the same sampled patient multiplicities are applied to all
four pipelines in that cohort. Source-paper grouping does not establish unique
patient counts across cohorts; in particular, overlap between the two Jorissen
cohorts was not assessed. Counts in the output are accession-level samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


COHORT_TO_PUBLICATION = {
    "GSE13294": "Jorissen",
    "GSE13067": "Jorissen",
    "GSE18088": "Grone",
    "GSE26682": "Vilar",
    "GSE39084": "Kirzin",
}
COHORT_ORDER = ["GSE13294", "GSE13067", "GSE18088", "GSE26682", "GSE39084"]
PUBLICATION_ORDER = ["Jorissen", "Grone", "Vilar", "Kirzin"]
PIPELINES = {
    "rank_svm": ("single_sample_rank", "svm_rbf"),
    "rank_xgboost": ("single_sample_rank", "xgboost"),
    "fixed_svm": ("fixed_log_expression", "svm_rbf"),
    "fixed_xgboost": ("fixed_log_expression", "xgboost"),
}
CONTRAST = (
    "(rank SVM AUROC - rank XGBoost AUROC) - "
    "(fixed-log SVM AUROC - fixed-log XGBoost AUROC)"
)


def _auc_win_matrix(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """Pairwise Mann–Whitney wins, with half credit for tied scores."""
    return (positive[:, None] > negative[None, :]).astype(float) + 0.5 * (
        positive[:, None] == negative[None, :]
    )


def _cohort_bootstrap(
    rows: pd.DataFrame, rng: np.random.Generator, replicates: int
) -> tuple[float, np.ndarray, int, int]:
    wide = rows.pivot(index="sample_id", columns=["representation", "model"], values="probability")
    labels = rows.drop_duplicates("sample_id").set_index("sample_id")["label"].reindex(wide.index)
    if labels.isna().any() or not set(labels.astype(int).unique()) == {0, 1}:
        raise ValueError("Each cohort must have nonmissing samples from both label classes.")
    if wide.isna().any().any() or wide.index.has_duplicates:
        raise ValueError("Predictions must contain exactly one value per sample and pipeline.")
    expected = set(PIPELINES.values())
    if set(wide.columns) != expected:
        raise ValueError(f"Unexpected or incomplete pipeline set: {set(wide.columns)}")

    y = labels.to_numpy(dtype=int)
    probabilities = {
        name: wide[(representation, model)].to_numpy(dtype=float)
        for name, (representation, model) in PIPELINES.items()
    }
    if any(not np.isfinite(values).all() for values in probabilities.values()):
        raise ValueError("Saved probabilities must be finite.")

    positive_ids = np.flatnonzero(y == 1)
    negative_ids = np.flatnonzero(y == 0)
    n_positive, n_negative = len(positive_ids), len(negative_ids)

    # Multinomial counts are equivalent to stratified sampling of patient IDs
    # with replacement. These two count matrices are shared across pipelines.
    positive_counts = rng.multinomial(
        n_positive, np.full(n_positive, 1 / n_positive), size=replicates
    )
    negative_counts = rng.multinomial(
        n_negative, np.full(n_negative, 1 / n_negative), size=replicates
    )

    point_auc: dict[str, float] = {}
    bootstrap_auc: dict[str, np.ndarray] = {}
    denominator = n_positive * n_negative
    for name, values in probabilities.items():
        wins = _auc_win_matrix(values[positive_ids], values[negative_ids])
        point_auc[name] = float(wins.mean())
        negative_win_totals = wins @ negative_counts.T
        bootstrap_auc[name] = np.einsum(
            "bi,ib->b", positive_counts, negative_win_totals, optimize=True
        ) / denominator

    point = (point_auc["rank_svm"] - point_auc["rank_xgboost"]) - (
        point_auc["fixed_svm"] - point_auc["fixed_xgboost"]
    )
    draws = (bootstrap_auc["rank_svm"] - bootstrap_auc["rank_xgboost"]) - (
        bootstrap_auc["fixed_svm"] - bootstrap_auc["fixed_xgboost"]
    )
    return point, draws, n_positive, n_negative


def _summary_row(
    *,
    level: str,
    source_publication: str,
    cohort: str,
    cohort_names: list[str],
    estimate: float,
    draws: np.ndarray,
    counts: dict[str, tuple[int, int]],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    lower, upper = np.quantile(draws, [0.025, 0.975], method="linear")
    return {
        "summary_level": level,
        "source_publication": source_publication,
        "cohort": cohort,
        "n_cohorts": len(cohort_names),
        "n_publications": len(set(COHORT_TO_PUBLICATION[name] for name in cohort_names)),
        "n_samples": sum(counts[name][0] + counts[name][1] for name in cohort_names),
        "n_msi": sum(counts[name][0] for name in cohort_names),
        "n_mss": sum(counts[name][1] for name in cohort_names),
        "estimate": estimate,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "bootstrap_replicates": replicates,
        "seed": seed,
        "contrast": CONTRAST,
        "interval_scope": "Stratified patient bootstrap within cohort; conditional on saved predictions",
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    default_data = here.parent / "Figure_Source_Data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=default_data / "predictions.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=default_data / "source_publication_weighted_interaction.csv",
    )
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")

    predictions = pd.read_csv(args.predictions)
    required = {
        "design", "cohort", "sample_id", "representation", "model", "label", "probability"
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction fields: {sorted(missing)}")
    external = predictions.loc[
        (predictions["design"] == "TCGA_to_GEO")
        & predictions["cohort"].isin(COHORT_ORDER)
        & predictions.apply(
            lambda row: (row["representation"], row["model"]) in set(PIPELINES.values()), axis=1
        )
    ].copy()
    if external.empty:
        raise ValueError("No matching saved TCGA-to-GEO patient predictions were found.")
    external["label"] = pd.to_numeric(external["label"], errors="raise").astype(int)
    external["probability"] = pd.to_numeric(external["probability"], errors="raise")

    rng = np.random.default_rng(args.seed)
    cohort_points: dict[str, float] = {}
    cohort_draws: dict[str, np.ndarray] = {}
    cohort_counts: dict[str, tuple[int, int]] = {}
    for cohort in COHORT_ORDER:
        cohort_rows = external.loc[external["cohort"] == cohort]
        if cohort_rows.empty:
            raise ValueError(f"No saved predictions found for {cohort}.")
        labels_by_sample = cohort_rows.groupby("sample_id")["label"].nunique()
        if (labels_by_sample != 1).any():
            raise ValueError(f"Inconsistent labels across pipelines for {cohort}.")
        point, draws, n_msi, n_mss = _cohort_bootstrap(cohort_rows, rng, args.replicates)
        cohort_points[cohort] = point
        cohort_draws[cohort] = draws
        cohort_counts[cohort] = (n_msi, n_mss)

    output_rows: list[dict[str, object]] = []
    for cohort in COHORT_ORDER:
        output_rows.append(
            _summary_row(
                level="cohort",
                source_publication=COHORT_TO_PUBLICATION[cohort],
                cohort=cohort,
                cohort_names=[cohort],
                estimate=cohort_points[cohort],
                draws=cohort_draws[cohort],
                counts=cohort_counts,
                replicates=args.replicates,
                seed=args.seed,
            )
        )

    publication_points: dict[str, float] = {}
    publication_draws: dict[str, np.ndarray] = {}
    publication_cohorts: dict[str, list[str]] = {}
    for publication in PUBLICATION_ORDER:
        cohorts = [name for name in COHORT_ORDER if COHORT_TO_PUBLICATION[name] == publication]
        publication_cohorts[publication] = cohorts
        publication_points[publication] = float(np.mean([cohort_points[name] for name in cohorts]))
        publication_draws[publication] = np.mean(
            np.vstack([cohort_draws[name] for name in cohorts]), axis=0
        )
        output_rows.append(
            _summary_row(
                level="publication",
                source_publication=publication,
                cohort="",
                cohort_names=cohorts,
                estimate=publication_points[publication],
                draws=publication_draws[publication],
                counts=cohort_counts,
                replicates=args.replicates,
                seed=args.seed,
            )
        )

    source_equal_estimate = float(np.mean(list(publication_points.values())))
    source_equal_draws = np.mean(
        np.vstack([publication_draws[name] for name in PUBLICATION_ORDER]), axis=0
    )
    output_rows.append(
        _summary_row(
            level="macro_publication_equal",
            source_publication="All four publications equally weighted",
            cohort="",
            cohort_names=COHORT_ORDER,
            estimate=source_equal_estimate,
            draws=source_equal_draws,
            counts=cohort_counts,
            replicates=args.replicates,
            seed=args.seed,
        )
    )

    cohort_equal_estimate = float(np.mean(list(cohort_points.values())))
    cohort_equal_draws = np.mean(np.vstack([cohort_draws[name] for name in COHORT_ORDER]), axis=0)
    output_rows.append(
        _summary_row(
            level="macro_cohort_equal",
            source_publication="All five cohorts equally weighted",
            cohort="",
            cohort_names=COHORT_ORDER,
            estimate=cohort_equal_estimate,
            draws=cohort_equal_draws,
            counts=cohort_counts,
            replicates=args.replicates,
            seed=args.seed,
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(args.output, index=False, float_format="%.9f")
    print(f"Saved {len(output_rows)} summaries to {args.output}")
    print(f"Four-publication equal-weight estimate: {source_equal_estimate:.6f}")
    print(f"Four-publication 95% percentile CI: {np.quantile(source_equal_draws, [0.025, 0.975])}")
    print(f"Ordinary five-cohort equal-weight estimate: {cohort_equal_estimate:.6f}")
    print(f"Ordinary five-cohort 95% percentile CI: {np.quantile(cohort_equal_draws, [0.025, 0.975])}")


if __name__ == "__main__":
    main()
