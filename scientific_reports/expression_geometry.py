"""Measure gene-level phenotype concordance and replay the archived rank SVM."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.special import expit
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def effect(x, y):
    a, b = x[y == 1], x[y == 0]
    df = len(x) - 2
    sd = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/df)
    return ((a.mean()-b.mean()) / sd.where(sd > 0)) * (1-3/(4*df-1))


def choose_threshold(y, probability):
    """Select the development threshold with the manuscript tie-break rules."""
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    rows = []
    for threshold in candidates:
        pred = probability >= threshold
        ba = balanced_accuracy_score(y, pred)
        f1 = 2 * ((pred & (y == 1)).sum()) / max(pred.sum() + (y == 1).sum(), 1)
        rows.append((ba, f1, -abs(threshold - 0.5), threshold))
    return max(rows)[-1]


def refit_variant(train, y, external, labels, genes, keep_genes, floor=None):
    """Refit one fixed-panel variant with a strict fold-wise threshold estimate."""
    keep = [g for g in keep_genes if g in genes]
    train = train.loc[:, keep].astype(float)
    external = external.loc[:, keep].astype(float)
    cv = StratifiedKFold(3, shuffle=True, random_state=20261008)
    oof = np.full(len(train), np.nan)
    for tr, va in cv.split(train, y):
        scale = StandardScaler().fit(train.iloc[tr])
        xtr = scale.transform(train.iloc[tr])
        xva = scale.transform(train.iloc[va])
        if floor is not None:
            xtr = (train.iloc[tr].to_numpy() - scale.mean_) / np.maximum(scale.scale_, floor)
            xva = (train.iloc[va].to_numpy() - scale.mean_) / np.maximum(scale.scale_, floor)
        svc = SVC(C=10, gamma=.001, probability=True, class_weight="balanced",
                  random_state=20261008)
        svc.fit(xtr, y.iloc[tr])
        oof[va] = svc.predict_proba(xva)[:, 1]
    threshold = choose_threshold(y.to_numpy(), oof)
    scale = StandardScaler().fit(train)
    xtr = scale.transform(train)
    xe = scale.transform(external)
    if floor is not None:
        denom = np.maximum(scale.scale_, floor)
        xtr = (train.to_numpy() - scale.mean_) / denom
        xe = (external.to_numpy() - scale.mean_) / denom
    svc = SVC(C=10, gamma=.001, probability=True, class_weight="balanced",
              random_state=20261008)
    svc.fit(xtr, y)
    prob = svc.predict_proba(xe)[:, 1]
    out = {"variant": "scale_floor" if floor is not None else "refit",
           "n_features": len(keep), "threshold": threshold,
           "scale_floor": floor if floor is not None else np.nan}
    for cohort, cohort_labels, start, stop in labels:
        p = prob[start:stop]
        yy = cohort_labels.to_numpy()
        out.update({
            f"{cohort}_auroc": roc_auc_score(yy, p),
            f"{cohort}_balanced_accuracy": balanced_accuracy_score(yy, p >= threshold),
            f"{cohort}_brier": brier_score_loss(yy, p),
        })
    out["macro_auroc"] = np.mean([out[f"{c}_auroc"] for c, *_ in labels])
    out["macro_balanced_accuracy"] = np.mean(
        [out[f"{c}_balanced_accuracy"] for c, *_ in labels])
    out["macro_brier"] = np.mean([out[f"{c}_brier"] for c, *_ in labels])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "archive", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cohorts = ["TCGA_COAD", "GSE13294", "GSE13067", "GSE18088", "GSE26682", "GSE39084"]
    genes = pd.read_csv(args.inputs / "shared_gene_set.csv").iloc[:,0].tolist()
    manifest = pd.read_csv(args.archive / "cohort_manifest.csv").set_index("cohort")
    data = {}
    for c in cohorts:
        x = pd.read_csv(args.inputs / f"{c}_shared_expression.tsv", sep="\t", index_col=0)
        labels = pd.read_csv(args.inputs / f"{c}_labels.csv").set_index("sample_id").label
        assert x.index.is_unique and labels.index.is_unique and set(x.index) == set(labels.index), c
        assert list(x.columns) == genes and len(genes) == 11316, c
        x = x.loc[labels.index].astype("float32")
        assert np.isfinite(x.to_numpy()).all() and labels.isin(["MSI","MSS"]).all(), c
        y = labels.eq("MSI").astype(int)
        assert (len(y),y.sum()) == tuple(manifest.loc[c,["n","msi"]]), c
        data[c] = (x,y)
    ranks = {c: x.rank(axis=1, pct=True).astype("float32") for c, (x, _) in data.items()}
    pred = pd.read_csv(args.archive / "predictions.csv")
    pred = pred.query("design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'svm_rbf'")
    args.output.mkdir(parents=True, exist_ok=True)
    effects, summaries = [], []
    matrices_by_rep = {"unadjusted": {c: x for c, (x, _) in data.items()}, "rank": ranks}
    effect_by_rep = {
        rep: pd.DataFrame({c: effect(matrices[c], data[c][1]) for c in cohorts})
        for rep, matrices in matrices_by_rep.items()
    }
    for rep, matrices in matrices_by_rep.items():
        g = effect_by_rep[rep]
        effects.append(g.rename_axis("gene").reset_index().melt("gene", var_name="cohort", value_name="hedges_g").assign(representation=rep))
        for c in cohorts[1:]:
            pair = g[["TCGA_COAD", c]].dropna()
            top = g.TCGA_COAD.abs().nlargest(len(g)//10).index
            for subset, values in [("all", pair), ("top_decile", pair.loc[pair.index.intersection(top)])]:
                a, b = values.to_numpy().T
                nonzero = (a != 0) & (b != 0)
                summaries.append([rep, c, subset, len(a), spearmanr(a,b).statistic,
                                  nonzero.sum(), np.mean(np.sign(a[nonzero]) == np.sign(b[nonzero]))])
            # The common-valid analysis is a gene-level sensitivity check.  It
            # requires a finite effect in both representations before a gene is
            # compared, so missing or zero-variance genes cannot change the
            # representation comparison by construction.
            other = effect_by_rep["rank" if rep == "unadjusted" else "unadjusted"]
            common = pair.index.intersection(other[["TCGA_COAD", c]].dropna().index)
            common_values = pair.loc[common]
            a, b = common_values.to_numpy().T
            nonzero = (a != 0) & (b != 0)
            summaries.append([rep, c, "common_all", len(common_values), spearmanr(a,b).statistic,
                              nonzero.sum(), np.mean(np.sign(a[nonzero]) == np.sign(b[nonzero]))])
            common_top = common_values.loc[common_values.index.intersection(top)]
            a, b = common_top.to_numpy().T
            nonzero = (a != 0) & (b != 0)
            summaries.append([rep, c, "common_top_decile", len(common_top), spearmanr(a,b).statistic,
                              nonzero.sum(), np.mean(np.sign(a[nonzero]) == np.sign(b[nonzero]))])
    pd.concat(effects).to_csv(args.output / "phenotype_effects.csv", index=False)
    pd.DataFrame(summaries, columns=["representation", "cohort", "subset", "n_genes", "spearman",
                                     "n_nonzero_pairs", "direction_agreement"]).to_csv(
        args.output / "phenotype_concordance.csv", index=False)
    model = make_pipeline(SelectKBest(f_classif, k=200), StandardScaler(),
                          SVC(C=10, gamma=.001, probability=True,
                              class_weight="balanced", random_state=20261008))
    model.fit(ranks[cohorts[0]], data[cohorts[0]][1])
    selected = ranks[cohorts[0]].columns[model[0].get_support()]
    scaler, svm = model[1], model[2]
    rows, patient_rows, checks, fit_rows, counterfactual_rows = [], [], [], [], []
    selected_scores = model[0].scores_[model[0].get_support()]
    pd.DataFrame({"gene": selected, "f_statistic": selected_scores,
                  "discovery_rank_sd": ranks[cohorts[0]][selected].std(ddof=1).to_numpy()}).to_csv(
        args.output / "rank_svm_selected_features.csv", index=False)
    rank_summary = []
    for c in cohorts[1:]:
        archived = pred[pred.cohort == c].set_index("sample_id").reindex(ranks[c].index)
        assert archived.label.eq(data[c][1]).all(), c
        prob = model.predict_proba(ranks[c])[:,1]
        error = np.max(np.abs(prob - archived.probability.to_numpy()))
        checks.append([c, error])
        z = model[:-1].transform(ranks[c]).astype(float)
        sq = (z[:,None,:] - svm.support_vectors_[None,:,:])**2
        nearest_idx = sq.sum(axis=2).argmin(axis=1)
        nearest = sq[np.arange(len(z)),nearest_idx]
        total = nearest.sum(axis=1)
        rps_idx = int(np.where(selected.to_numpy() == "RPS11")[0][0])
        rps_fraction = nearest[:, rps_idx] / total
        for sid, label, i, distance, frac in zip(ranks[c].index, data[c][1], nearest_idx,
                                                  total, rps_fraction):
            patient_rows.append([c, sid, "MSI" if label else "MSS", int(i),
                                 float(distance), float(frac)])
        rank_summary.append([c, float(rps_fraction.mean()), float(np.quantile(rps_fraction,.025)),
                             float(np.quantile(rps_fraction,.5)), float(np.quantile(rps_fraction,.975)),
                             float(rps_fraction.min()), float(rps_fraction.max()),
                             float(nearest[:,rps_idx].sum()/nearest.sum())])
        # Frozen-model counterfactual: remove only RPS11 from the kernel distance.
        cf_sq = sq.sum(axis=2) - sq[:,:,rps_idx]
        cf_kernel = np.exp(-float(svm._gamma) * cf_sq)
        cf_decision = cf_kernel @ svm.dual_coef_.ravel() + svm.intercept_[0]
        cf_prob = expit(cf_decision * svm.probA_[0] + svm.probB_[0])
        counterfactual_rows.append([c, float(np.mean(prob)), float(np.std(prob)),
                                    float(np.mean(cf_prob)), float(np.std(cf_prob)),
                                    float(roc_auc_score(data[c][1], cf_prob)),
                                    float(np.mean(cf_decision)), float(np.std(cf_decision))])
        for j,gene in enumerate(selected):
            rows.append([c,gene,scaler.scale_[j],nearest[:,j].mean(),
                         nearest[:,j].sum() / nearest.sum()])
    pd.DataFrame(checks, columns=["cohort","max_probability_error"]).to_csv(
        args.output / "svm_replay_check.csv", index=False)
    if max(row[1] for row in checks) > 1e-6:
        raise RuntimeError(f"Rank SVM replay differs from archived predictions: {checks}")
    pd.DataFrame(rows, columns=["cohort","gene","discovery_scale","mean_squared_contribution",
                                "fraction_total_squared_distance"]).to_csv(
        args.output / "support_vector_distance_contributions.csv", index=False)
    pd.DataFrame(patient_rows, columns=["cohort", "sample_id", "label", "nearest_support_vector",
                                        "nearest_squared_distance", "rps11_fraction"]).to_csv(
        args.output / "support_vector_distance_patient.csv", index=False)
    pd.DataFrame(rank_summary, columns=["cohort", "rps11_patient_mean", "rps11_patient_q025",
                                        "rps11_patient_median", "rps11_patient_q975",
                                        "rps11_patient_min", "rps11_patient_max",
                                        "rps11_aggregate_fraction"]).to_csv(
        args.output / "support_vector_distance_summary.csv", index=False)
    pd.DataFrame(counterfactual_rows, columns=["cohort", "original_probability_mean",
                                               "original_probability_sd", "counterfactual_probability_mean",
                                               "counterfactual_probability_sd", "counterfactual_auroc",
                                               "counterfactual_decision_mean", "counterfactual_decision_sd"]).to_csv(
        args.output / "rank_svm_frozen_counterfactual.csv", index=False)
    fitted_train = model[:-1].transform(ranks[cohorts[0]])
    train_sq = ((fitted_train[:, None, :] - fitted_train[None, :, :]) ** 2).sum(axis=2)
    train_kernel = np.exp(-float(svm._gamma) * train_sq)
    offdiag = train_kernel[~np.eye(len(train_kernel), dtype=bool)]
    fit_rows.append({"setting": "C=10,gamma=0.001", "n_selected_features": len(selected),
                     "n_support_vectors": int(svm.n_support_.sum()), "gamma": float(svm._gamma),
                     "train_kernel_offdiag_mean": float(offdiag.mean()),
                     "rps11_in_panel": bool("RPS11" in set(selected))})
    pd.DataFrame(fit_rows).to_csv(args.output / "rank_svm_fit_summary.csv", index=False)

    # Small, pre-declared development-only refits. Controls are selected deterministically
    # from the fitted panel and never chosen using external outcomes.
    control_pool = [g for g in selected if g != "RPS11"]
    rng = np.random.default_rng(20261008)
    controls = rng.choice(control_pool, size=min(2, len(control_pool)), replace=False).tolist()
    train_rank = ranks[cohorts[0]]
    external_rank = pd.concat([ranks[c] for c in cohorts[1:]], axis=0)
    ext_labels = []
    start = 0
    for c in cohorts[1:]:
        end = start + len(ranks[c])
        ext_labels.append((c, data[c][1], start, end))
        start = end
    refit_rows = []
    for name, drop in [("original", None), ("drop_RPS11", "RPS11"),
                       *[(f"drop_{g}", g) for g in controls]]:
        keep = [g for g in selected if g != drop]
        row = refit_variant(train_rank, data[cohorts[0]][1], external_rank,
                            ext_labels, selected, keep)
        row["variant"] = name
        row["dropped_gene"] = drop or ""
        refit_rows.append(row)
    refit_rows.append({**refit_variant(train_rank, data[cohorts[0]][1], external_rank,
                                       ext_labels, selected, selected, floor=0.01),
                       "variant": "scale_floor_0.01", "dropped_gene": ""})
    pd.DataFrame(refit_rows).to_csv(args.output / "rank_svm_controlled_refits.csv", index=False)

    # Development-only affine check: the selected genes are invariant to per-gene
    # non-degenerate scaling, while external coordinates receive gene-specific shifts/scales.
    x_d, y_d = data[cohorts[0]]
    dev_mean, dev_sd = x_d[selected].mean(), x_d[selected].std(ddof=0).replace(0, 1)
    affine_rows = []
    for c in cohorts[1:]:
        x_c, _ = data[c]
        mu, sd = x_c[selected].mean(), x_c[selected].std(ddof=0).replace(0, 1)
        z_u = (x_c[selected] - dev_mean) / dev_sd
        z_t = (x_c[selected] - mu) / sd
        reconstructed = z_t * (sd/dev_sd) + (mu-dev_mean)/dev_sd
        delta = (z_u - reconstructed).to_numpy()
        affine_rows.append({"cohort": c, "n_genes": len(selected),
                            "max_abs_reconstruction_error": float(np.nanmax(np.abs(delta))),
                            "median_external_scale_ratio": float(np.median(sd.to_numpy()/dev_sd.to_numpy())),
                            "median_external_shift": float(np.median(((mu-dev_mean)/dev_sd).to_numpy())),
                            "zero_variance_genes": int((sd==0).sum())})
    pd.DataFrame(affine_rows).to_csv(args.output / "affine_coordinate_check.csv", index=False)


if __name__ == "__main__":
    main()
