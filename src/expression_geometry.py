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
from scipy.spatial.distance import cdist, pdist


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


def refit_variant(train, y, external, labels, selected_genes, drop_gene=None, floor=None):
    """Refit a diagnostic variant; feature screening is repeated inside every OOF fold."""
    candidates = [g for g in train.columns if g != drop_gene]
    keep = [g for g in selected_genes if g != drop_gene and g in candidates]
    k = len(keep)
    if not k:
        raise ValueError("A controlled refit must retain at least one feature")
    cv = StratifiedKFold(3, shuffle=True, random_state=20261008)
    oof = np.full(len(train), np.nan)
    oof_rows, fold_rows = [], []
    for fold, (tr, va) in enumerate(cv.split(train, y), start=1):
        selector = SelectKBest(f_classif, k=min(k, len(candidates)))
        selector.fit(train.iloc[tr][candidates], y.iloc[tr])
        fold_keep = [g for g, chosen in zip(candidates, selector.get_support()) if chosen]
        scale = StandardScaler().fit(train.iloc[tr][fold_keep])
        xtr = scale.transform(train.iloc[tr][fold_keep])
        xva = scale.transform(train.iloc[va][fold_keep])
        if floor is not None:
            denom = np.maximum(scale.scale_, floor)
            xtr = (train.iloc[tr][fold_keep].to_numpy() - scale.mean_) / denom
            xva = (train.iloc[va][fold_keep].to_numpy() - scale.mean_) / denom
        svc = SVC(C=10, gamma=.001, probability=True, class_weight="balanced",
                  random_state=20261008)
        svc.fit(xtr, y.iloc[tr])
        oof[va] = svc.predict_proba(xva)[:, 1]
        oof_rows.extend({"fold": fold, "sample_id": train.index[i], "label": int(y.iloc[i]),
                         "probability": float(oof[i]), "n_features": len(fold_keep),
                         "dropped_gene": drop_gene or ""}
                        for i in va)
        fold_rows.append({"fold": fold, "n_train": len(tr), "n_validation": len(va),
                          "n_features": len(fold_keep), "dropped_gene": drop_gene or "",
                          "excluded_gene_selected": bool(drop_gene and drop_gene in fold_keep)})
    if not np.isfinite(oof).all():
        raise RuntimeError("OOF predictions are incomplete")
    threshold = choose_threshold(y.to_numpy(), oof)
    train_panel = train.loc[:, keep].astype(float)
    external_panel = external.loc[:, keep].astype(float)
    scale = StandardScaler().fit(train_panel)
    xtr = scale.transform(train_panel)
    xe = scale.transform(external_panel)
    if floor is not None:
        denom = np.maximum(scale.scale_, floor)
        xtr = (train_panel.to_numpy() - scale.mean_) / denom
        xe = (external_panel.to_numpy() - scale.mean_) / denom
    svc = SVC(C=10, gamma=.001, probability=True, class_weight="balanced",
              random_state=20261008)
    svc.fit(xtr, y)
    prob = svc.predict_proba(xe)[:, 1]
    out = {"variant": "scale_floor_0.01" if floor is not None else "refit_reference",
           "n_features": len(keep), "threshold": threshold,
           "scale_floor": floor if floor is not None else np.nan,
           "oof_selection": "SelectKBest ANOVA within each training fold",
           "oof_cv": "3-fold stratified; seed 20261008"}
    prediction_rows = []
    for cohort, cohort_labels, start, stop in labels:
        p = prob[start:stop]
        yy = cohort_labels.to_numpy()
        pred = p >= threshold
        tp = int(np.sum((yy == 1) & pred)); fn = int(np.sum((yy == 1) & ~pred))
        tn = int(np.sum((yy == 0) & ~pred)); fp = int(np.sum((yy == 0) & pred))
        out.update({
            f"{cohort}_auroc": roc_auc_score(yy, p),
            f"{cohort}_balanced_accuracy": balanced_accuracy_score(yy, pred),
            f"{cohort}_sensitivity": tp / max(tp + fn, 1),
            f"{cohort}_specificity": tn / max(tn + fp, 1),
            f"{cohort}_tp": tp, f"{cohort}_fn": fn,
            f"{cohort}_tn": tn, f"{cohort}_fp": fp,
            f"{cohort}_predicted_msi": int(pred.sum()),
            f"{cohort}_predicted_mss": int((~pred).sum()),
            f"{cohort}_brier": brier_score_loss(yy, p),
        })
        ids = external.index[start:stop]
        prediction_rows.extend({"variant": out["variant"], "cohort": cohort,
                                "sample_id": sid, "label": int(label),
                                "probability": float(value), "threshold": float(threshold),
                                "prediction": int(value >= threshold)}
                               for sid, label, value in zip(ids, yy, p))
    out["macro_auroc"] = np.mean([out[f"{c}_auroc"] for c, *_ in labels])
    out["macro_balanced_accuracy"] = np.mean(
        [out[f"{c}_balanced_accuracy"] for c, *_ in labels])
    out["macro_sensitivity"] = np.mean([out[f"{c}_sensitivity"] for c, *_ in labels])
    out["macro_specificity"] = np.mean([out[f"{c}_specificity"] for c, *_ in labels])
    out["macro_brier"] = np.mean([out[f"{c}_brier"] for c, *_ in labels])
    return out, prediction_rows, oof_rows, fold_rows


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
    concordance = pd.DataFrame(summaries, columns=["representation", "cohort", "subset", "n_genes", "spearman",
                                                   "n_nonzero_pairs", "direction_agreement"])
    concordance.to_csv(args.output / "phenotype_concordance.csv", index=False)
    # GSE13294 and GSE13067 cite one Jorissen source publication. Average their
    # cohort-level correlations on the Fisher-z scale for a descriptive study-level check.
    source_groups = {
        "Jorissen et al. 2008": ["GSE13294", "GSE13067"],
        "GSE18088 source publication": ["GSE18088"],
        "GSE26682 source publication": ["GSE26682"],
        "GSE39084 source publication": ["GSE39084"],
    }
    study_rows = []
    for rep in ["unadjusted", "rank"]:
        for source, members in source_groups.items():
            q = concordance.query("representation == @rep and subset == 'common_all' and cohort in @members")
            rhos = np.clip(q.spearman.to_numpy(dtype=float), -0.999999, 0.999999)
            study_rows.append({
                "representation": rep, "source_publication": source,
                "cohorts": ";".join(members), "n_cohort_series": len(q),
                "n_common_genes": int(q.n_genes.min()),
                "fisher_mean_spearman": float(np.tanh(np.arctanh(rhos).mean())),
                "mean_direction_agreement": float(q.direction_agreement.mean()),
                "interpretation": "descriptive source-publication summary; not a gene-level meta-analysis",
            })
    pd.DataFrame(study_rows).to_csv(
        args.output / "phenotype_source_publication_summary.csv", index=False)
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
    refit_rows, refit_predictions, refit_oof, refit_folds = [], [], [], []
    for name, drop in [("refit_reference", None), ("drop_RPS11", "RPS11"),
                       *[(f"drop_{g}", g) for g in controls]]:
        row, predictions, oof_rows, fold_rows = refit_variant(
            train_rank, data[cohorts[0]][1], external_rank, ext_labels, selected, drop_gene=drop)
        row["variant"] = name
        row["dropped_gene"] = drop or ""
        refit_rows.append(row)
        refit_predictions.extend({**z, "variant": name} for z in predictions)
        refit_oof.extend({**z, "variant": name} for z in oof_rows)
        refit_folds.extend({**z, "variant": name} for z in fold_rows)
    floor_row, predictions, oof_rows, fold_rows = refit_variant(
        train_rank, data[cohorts[0]][1], external_rank, ext_labels, selected, floor=0.01)
    floor_row.update({"variant": "scale_floor_0.01", "dropped_gene": ""})
    refit_rows.append(floor_row)
    refit_predictions.extend(predictions)
    refit_oof.extend({**z, "variant": "scale_floor_0.01"} for z in oof_rows)
    refit_folds.extend({**z, "variant": "scale_floor_0.01"} for z in fold_rows)
    pd.DataFrame(refit_rows).to_csv(args.output / "rank_svm_controlled_refits.csv", index=False)
    pd.DataFrame(refit_predictions).to_csv(
        args.output / "rank_svm_controlled_refit_predictions.csv", index=False)
    pd.DataFrame(refit_oof).to_csv(args.output / "rank_svm_controlled_refit_oof.csv", index=False)
    pd.DataFrame(refit_folds).to_csv(
        args.output / "rank_svm_controlled_refit_oof_audit.csv", index=False)

    # Summaries are computed from the same aligned probe-mean matrices used by the primary model.
    rank_distribution_rows = []
    for cohort in cohorts:
        raw = data[cohort][0]["RPS11"].to_numpy(dtype=float)
        rank_values = ranks[cohort]["RPS11"].to_numpy(dtype=float)
        rank_distribution_rows.append({
            "cohort": cohort, "n": len(rank_values),
            "rank_median": float(np.median(rank_values)),
            "rank_q25": float(np.quantile(rank_values, .25)),
            "rank_q75": float(np.quantile(rank_values, .75)),
            "rank_sd": float(np.std(rank_values, ddof=1)),
            "rank_min": float(np.min(rank_values)), "rank_max": float(np.max(rank_values)),
            "input_median": float(np.median(raw)),
            "input_q25": float(np.quantile(raw, .25)),
            "input_q75": float(np.quantile(raw, .75)),
            "input_sd": float(np.std(raw, ddof=1)),
        })
    pd.DataFrame(rank_distribution_rows).to_csv(
        args.output / "rps11_cohort_distribution.csv", index=False)

    # Exact pair sets; log K is computed directly as -gamma * squared distance.
    fitted_train = model[:-1].transform(ranks[cohorts[0]])
    gamma = float(model[-1]._gamma)
    train_log_k = -gamma * pdist(fitted_train, metric="sqeuclidean")
    pair_rows = [{"pair_set": "TCGA within", "cohort": cohorts[0],
                  "log_kernel_similarity": float(v), "gamma": gamma}
                 for v in train_log_k]
    external_log_values = []
    for cohort in cohorts[1:]:
        fitted_external = model[:-1].transform(ranks[cohort])
        cross_log_k = -gamma * cdist(fitted_external, fitted_train, metric="sqeuclidean")
        flattened = cross_log_k.ravel()
        external_log_values.append(flattened)
        pair_rows.extend({"pair_set": "TCGA x GEO", "cohort": cohort,
                          "log_kernel_similarity": float(v), "gamma": gamma}
                         for v in flattened)
    pair_frame = pd.DataFrame(pair_rows)
    pair_frame["kernel_similarity"] = np.exp(pair_frame.log_kernel_similarity.to_numpy())
    pair_frame.to_csv(args.output / "rank_svm_kernel_distribution.csv", index=False)
    underflow_boundary = float(np.log(np.nextafter(0.0, 1.0)))
    summary_rows = []
    for name, vals in [("TCGA within", train_log_k),
                       ("TCGA x five GEO cohorts", np.concatenate(external_log_values))]:
        neglog10 = -vals / np.log(10)
        summary_rows.append({
            "pair_set": name, "n_pairs": len(vals),
            "neglog10_kernel_min": float(np.min(neglog10)),
            "neglog10_kernel_q025": float(np.quantile(neglog10, .025)),
            "neglog10_kernel_median": float(np.median(neglog10)),
            "neglog10_kernel_q975": float(np.quantile(neglog10, .975)),
            "neglog10_kernel_max": float(np.max(neglog10)),
            "kernel_exp_underflow_fraction": float(np.mean(vals < underflow_boundary)),
            "gamma": gamma,
        })
    pd.DataFrame(summary_rows).to_csv(
        args.output / "rank_svm_kernel_pair_summary.csv", index=False)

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
