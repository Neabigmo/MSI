"""Measure gene-level phenotype concordance and replay the archived rank SVM."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def effect(x, y):
    a, b = x[y == 1], x[y == 0]
    df = len(x) - 2
    sd = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/df)
    return ((a.mean()-b.mean()) / sd.where(sd > 0)) * (1-3/(4*df-1))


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
    for rep, matrices in [("unadjusted", {c: x for c, (x, _) in data.items()}), ("rank", ranks)]:
        g = pd.DataFrame({c: effect(matrices[c], data[c][1]) for c in cohorts})
        effects.append(g.rename_axis("gene").reset_index().melt("gene", var_name="cohort", value_name="hedges_g").assign(representation=rep))
        for c in cohorts[1:]:
            pair = g[["TCGA_COAD", c]].dropna()
            top = g.TCGA_COAD.abs().nlargest(len(g)//10).index
            for subset, values in [("all", pair), ("top_decile", pair.loc[pair.index.intersection(top)])]:
                a, b = values.to_numpy().T
                nonzero = (a != 0) & (b != 0)
                summaries.append([rep, c, subset, len(a), spearmanr(a,b).statistic,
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
    rows, checks = [], []
    for c in cohorts[1:]:
        archived = pred[pred.cohort == c].set_index("sample_id").reindex(ranks[c].index)
        assert archived.label.eq(data[c][1]).all(), c
        prob = model.predict_proba(ranks[c])[:,1]
        error = np.max(np.abs(prob - archived.probability.to_numpy()))
        checks.append([c, error])
        z = model[:-1].transform(ranks[c]).astype(float)
        sq = (z[:,None,:] - svm.support_vectors_[None,:,:])**2
        nearest = sq[np.arange(len(z)),sq.sum(axis=2).argmin(axis=1)]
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


if __name__ == "__main__":
    main()
