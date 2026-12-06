"""Summarize three prespecified rank-SVM conditions from saved patient predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss


COHORTS = ["GSE13294", "GSE13067", "GSE18088", "GSE26682", "GSE39084"]
CONDITIONS = ["primary", "shared_panel", "drop_RPS11"]
SEED = 20261206
N_BOOT = 5000


def summarize(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = p >= threshold
    pos = y == 1
    neg = y == 0
    sens = float(np.mean(pred[pos]))
    spec = float(np.mean(~pred[neg]))
    bs = float(brier_score_loss(y, p))
    prevalence = float(y.mean())
    return {
        "auroc": float(roc_auc_score(y, p)),
        "balanced_accuracy": (sens + spec) / 2,
        "sensitivity": sens,
        "specificity": spec,
        "brier": bs,
        "brier_skill": 1 - bs / (prevalence * (1 - prevalence)),
    }


def bootstrap_auc(p: np.ndarray, y: np.ndarray, draw_pos: np.ndarray,
                 draw_neg: np.ndarray, chunk_size: int = 128) -> np.ndarray:
    """Vectorized class-stratified bootstrap AUROC with half credit for ties."""
    pos_scores = p[y == 1]
    neg_scores = p[y == 0]
    pair_auc = (pos_scores[:, None] > neg_scores[None, :]).astype(np.float32)
    pair_auc += .5 * (pos_scores[:, None] == neg_scores[None, :])
    result = np.empty(len(draw_pos), dtype=np.float64)
    for start in range(0, len(draw_pos), chunk_size):
        stop = min(start + chunk_size, len(draw_pos))
        sampled = pair_auc[draw_pos[start:stop, :, None], draw_neg[start:stop, None, :]]
        result[start:stop] = sampled.mean(axis=(1, 2))
    return result


def bootstrap_metrics(y: np.ndarray, p: np.ndarray, threshold: float,
                      draw_pos: np.ndarray, draw_neg: np.ndarray) -> dict[str, np.ndarray]:
    pos = y == 1
    neg = ~pos
    pred = p >= threshold
    sensitivity = pred[pos][draw_pos].mean(axis=1)
    specificity = (~pred[neg])[draw_neg].mean(axis=1)
    brier_error = (p - y) ** 2
    brier = (brier_error[pos][draw_pos].sum(axis=1) +
             brier_error[neg][draw_neg].sum(axis=1)) / len(y)
    prevalence = float(pos.mean())
    return {
        "auroc": bootstrap_auc(p, y, draw_pos, draw_neg),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "brier": brier,
        "brier_skill": 1 - brier / (prevalence * (1-prevalence)),
    }


def load_prediction_sets(data_dir: Path) -> tuple[dict, dict]:
    primary = pd.read_csv(data_dir / "predictions.csv").query(
        "design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'svm_rbf'")
    xgb = pd.read_csv(data_dir / "predictions.csv").query(
        "design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'xgboost'")
    shared_path = data_dir / "fixed_feature_control_predictions.csv"
    shared = pd.read_csv(shared_path).query(
        "design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'svm_rbf' and feature_panel == 'full_discovery_fixed_200'")
    refit = pd.read_csv(data_dir / "rank_svm_controlled_refit_predictions.csv").query(
        "variant == 'drop_RPS11'")

    sources = {
        "primary": (primary, "probability", "threshold", "label"),
        "shared_panel": (shared, "probability", "threshold", "label"),
        "drop_RPS11": (refit, "probability", "threshold", "label"),
        "xgboost": (xgb, "probability", "threshold", "label"),
    }
    aligned = {}
    thresholds = {}
    for condition, (frame, pcol, tcol, ycol) in sources.items():
        for cohort in COHORTS:
            part = frame.loc[frame.cohort.eq(cohort), ["sample_id", ycol, pcol, tcol]].copy()
            part = part.rename(columns={ycol: "label", pcol: "probability", tcol: "threshold"})
            part = part.set_index("sample_id").sort_index()
            if part.empty or not part.index.is_unique:
                raise ValueError(f"Missing or duplicated predictions: {condition}, {cohort}")
            aligned[(condition, cohort)] = part
            values = part.threshold.dropna().unique()
            if len(values) != 1:
                raise ValueError(f"Expected one locked threshold: {condition}, {cohort}")
            thresholds[(condition, cohort)] = float(values[0])
    for cohort in COHORTS:
        reference = aligned[("primary", cohort)]
        for condition in ["shared_panel", "drop_RPS11", "xgboost"]:
            other = aligned[(condition, cohort)]
            if not reference.index.equals(other.index) or not np.array_equal(
                    reference.label.to_numpy(), other.label.to_numpy()):
                raise ValueError(f"Sample IDs or labels differ for {condition}, {cohort}")
    return aligned, thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    aligned, thresholds = load_prediction_sets(args.data)
    rng = np.random.default_rng(args.seed)

    observed = {}
    for condition in [*CONDITIONS, "xgboost"]:
        for cohort in COHORTS:
            df = aligned[(condition, cohort)]
            y = df.label.to_numpy(dtype=int)
            p = df.probability.to_numpy(dtype=float)
            observed[(condition, cohort)] = summarize(y, p, thresholds[(condition, cohort)])

    # Class-stratified patient bootstrap. The same draws are used for all systems
    # within a cohort; macro summaries give each cohort equal weight.
    samples = {}
    for cohort in COHORTS:
        y = aligned[("primary", cohort)].label.to_numpy(dtype=int)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        if not len(pos) or not len(neg):
            raise ValueError(f"Both outcome classes are required: {cohort}")
        draw_pos = np.empty((args.bootstrap, len(pos)), dtype=np.int32)
        draw_neg = np.empty((args.bootstrap, len(neg)), dtype=np.int32)
        for b in range(args.bootstrap):
            draw_pos[b] = rng.choice(len(pos), len(pos), replace=True)
            draw_neg[b] = rng.choice(len(neg), len(neg), replace=True)
        samples[cohort] = (draw_pos, draw_neg)

    metric_rows = []
    metric_names = ["auroc", "balanced_accuracy", "sensitivity", "specificity", "brier", "brier_skill"]
    for condition in CONDITIONS:
        for cohort in [*COHORTS, "macro"]:
            if cohort != "macro":
                parts = [cohort]
            else:
                parts = COHORTS
            per_cohort = {}
            for c in parts:
                df = aligned[(condition, c)]
                per_cohort[c] = bootstrap_metrics(
                    df.label.to_numpy(dtype=int), df.probability.to_numpy(dtype=float),
                    thresholds[(condition, c)], *samples[c])
            boot_values = {name: np.mean(np.stack([per_cohort[c][name] for c in parts]), axis=0)
                           for name in metric_names}
            point = ({name: float(np.mean([observed[(condition, c)][name] for c in COHORTS]))
                      for name in metric_names} if cohort == "macro" else observed[(condition, cohort)])
            row = {"condition": condition, "cohort": cohort,
                   "n": int(sum(len(aligned[(condition, c)]) for c in parts)),
                   "threshold": float(np.mean([thresholds[(condition, c)] for c in parts]))}
            for name in metric_names:
                row[name] = point[name]
                row[f"{name}_q025"] = float(np.quantile(boot_values[name], .025))
                row[f"{name}_q975"] = float(np.quantile(boot_values[name], .975))
            metric_rows.append(row)
    pd.DataFrame(metric_rows).to_csv(args.data / "rank_svm_scenario_metrics.csv", index=False)

    # Paired differences in external AUROC versus the formal rank-XGBoost model.
    contrast_rows = []
    for condition in CONDITIONS:
        for cohort in [*COHORTS, "macro"]:
            parts = COHORTS if cohort == "macro" else [cohort]
            draws = np.empty(args.bootstrap, dtype=float)
            cohort_diffs = []
            for c in parts:
                y = aligned[(condition, c)].label.to_numpy(dtype=int)
                p_svm = aligned[(condition, c)].probability.to_numpy(dtype=float)
                p_xgb = aligned[("xgboost", c)].probability.to_numpy(dtype=float)
                auc_svm = bootstrap_auc(p_svm, y, *samples[c])
                auc_xgb = bootstrap_auc(p_xgb, y, *samples[c])
                cohort_diffs.append(auc_svm - auc_xgb)
            draws[:] = np.mean(np.stack(cohort_diffs), axis=0)
            point = float(np.mean([observed[(condition, c)]["auroc"] -
                                   observed[("xgboost", c)]["auroc"] for c in parts]))
            contrast_rows.append({
                "condition": condition, "cohort": cohort,
                "auroc_difference_vs_rank_XGBoost": point,
                "q025": float(np.quantile(draws, .025)),
                "q975": float(np.quantile(draws, .975)),
                "n_bootstrap": args.bootstrap,
                "interval_scope": "patient-stratified; conditional on fitted predictions",
            })
    pd.DataFrame(contrast_rows).to_csv(args.data / "rank_svm_xgb_auc_contrasts.csv", index=False)

    # Five-bin reliability points for the GSE13294 illustration in Figure 5.
    calibration_rows = []
    for condition in CONDITIONS:
        df = aligned[(condition, "GSE13294")].copy()
        df["bin"] = pd.qcut(df.probability, q=5, labels=False, duplicates="drop")
        for bin_id, group in df.groupby("bin", dropna=True):
            calibration_rows.append({
                "condition": condition, "cohort": "GSE13294", "bin": int(bin_id),
                "n": len(group), "mean_probability": float(group.probability.mean()),
                "observed_fraction": float(group.label.mean()),
                "threshold": thresholds[(condition, "GSE13294")],
            })
    pd.DataFrame(calibration_rows).to_csv(
        args.data / "rank_svm_gse13294_calibration.csv", index=False)
    print(pd.DataFrame(metric_rows).query("cohort == 'macro'")[[
        "condition", "threshold", "auroc", "balanced_accuracy", "sensitivity",
        "specificity", "brier_skill"]].to_string(index=False))


if __name__ == "__main__":
    main()
