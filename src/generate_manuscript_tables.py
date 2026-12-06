"""Build traceable LaTeX tables from final figure-source CSV files."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COHORTS = ["GSE13294", "GSE13067", "GSE18088", "GSE26682", "GSE39084"]
SOURCE_GROUPS = {
    "Jorissen et al. 2008": ["GSE13294", "GSE13067"],
    "Gröne et al. 2011": ["GSE18088"],
    "Vilar et al. 2011": ["GSE26682"],
    "Kirzin et al. 2014": ["GSE39084"],
}
ROW_END = r" \\"


def tex(value: str) -> str:
    return value.replace("_", r"\_").replace("%", r"\%")


def write_source_summary(data: Path) -> pd.DataFrame:
    concord = pd.read_csv(data / "phenotype_concordance.csv")
    rows = []
    for representation in ["unadjusted", "rank"]:
        for source, members in SOURCE_GROUPS.items():
            sub = concord.query(
                "representation == @representation and subset == 'common_all' and cohort in @members"
            )
            rho = np.clip(sub.spearman.to_numpy(float), -0.999999, 0.999999)
            rows.append({
                "representation": representation,
                "source_publication": source,
                "cohorts": ";".join(members),
                "n_cohort_series": len(sub),
                "n_common_genes": int(sub.n_genes.min()),
                "fisher_mean_spearman": float(np.tanh(np.arctanh(rho).mean())),
                "mean_direction_agreement": float(sub.direction_agreement.mean()),
                "interpretation": "descriptive source-publication summary; not a gene-level meta-analysis",
            })
    result = pd.DataFrame(rows)
    result.to_csv(data / "phenotype_source_publication_summary.csv", index=False)
    return result


def table_gene_concordance(data: Path, tables: Path) -> None:
    frame = pd.read_csv(data / "phenotype_concordance.csv")
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Concordance of MSI--MSS gene effects on the 11,152 genes with finite effects in both representations and both cohorts. Direction agreement is shown for the 1,131 genes in the TCGA discovery top decile.}",
        r"\label{tab:phenotype-concordance}",
        r"\begin{tabular}{lrrrrr}\toprule",
        r"External cohort & Common genes & $\rho$ log & $\rho$ rank & Direction log & Direction rank \\\midrule",
    ]
    for cohort in COHORTS:
        log = frame.query("representation == 'unadjusted' and cohort == @cohort and subset == 'common_all'").iloc[0]
        rank = frame.query("representation == 'rank' and cohort == @cohort and subset == 'common_all'").iloc[0]
        log_top = frame.query("representation == 'unadjusted' and cohort == @cohort and subset == 'common_top_decile'").iloc[0]
        rank_top = frame.query("representation == 'rank' and cohort == @cohort and subset == 'common_top_decile'").iloc[0]
        row = (f"{cohort} & {int(log.n_genes):,} & {log.spearman:.3f} & {rank.spearman:.3f} & "
               f"{100*log_top.direction_agreement:.1f}" + r"\% & " +
               f"{100*rank_top.direction_agreement:.1f}" + r"\%")
        lines.append(row + ROW_END)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "phenotype_concordance_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_source_sensitivity(summary: pd.DataFrame, tables: Path) -> None:
    lines = [
        r"\begin{table}[H]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\caption{Descriptive gene-effect concordance summarized by cited source publication. For Jorissen et al., cohort correlations were averaged on the Fisher-$z$ scale; the other source publications contribute one cohort each. Patient-level overlap between accessions was not assessed.}",
        r"\label{tab:source-publication}",
        r"\begin{tabular}{p{0.25\textwidth}p{0.20\textwidth}p{0.19\textwidth}r p{0.15\textwidth}}\toprule",
        r"Source publication & GEO accession(s) & Representation & Mean $\rho$ & Direction agreement \\\midrule",
    ]
    source_names = {
        "Jorissen et al. 2008": "Jorissen et al. (2008)",
        "Gröne et al. 2011": "Gröne et al. (2011)",
        "Vilar et al. 2011": "Vilar et al. (2011)",
        "Kirzin et al. 2014": "Kirzin et al. (2014)",
    }
    for _, row in summary.iterrows():
        representation = "Log expression" if row.representation == "unadjusted" else "Within-sample rank"
        accessions = row.cohorts.replace(";", ", ")
        source = tex(source_names.get(row.source_publication, row.source_publication))
        text = (f"{source} & {accessions} & {representation} & "
                f"{row.fisher_mean_spearman:.3f} & {100*row.mean_direction_agreement:.1f}" + r"\%")
        lines.append(text + ROW_END)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "phenotype_source_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_rps11(data: Path, tables: Path) -> None:
    frame = pd.read_csv(data / "rps11_cohort_distribution.csv")
    names = {"TCGA_COAD": "TCGA-COAD", **{c: c for c in COHORTS}}
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{RPS11 within-sample percentile ranks by cohort.}",
        r"\label{tab:rps11}",
        r"\begin{tabular}{lrrr}\toprule",
        r"Cohort & $N$ & Median (Q1--Q3) & SD \\\midrule",
    ]
    for _, row in frame.iterrows():
        sd = f"{row.rank_sd:.2e}" if row.cohort == "TCGA_COAD" else f"{row.rank_sd:.3f}"
        text = (f"{names[row.cohort]} & {int(row.n)} & {row.rank_median:.3f} "
                f"({row.rank_q25:.3f}--{row.rank_q75:.3f}) & {sd}")
        lines.append(text + ROW_END)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "rps11_cohort_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_controlled_refits(data: Path, tables: Path) -> None:
    refits = pd.read_csv(data / "rank_svm_controlled_refits.csv")
    predictions = pd.read_csv(data / "rank_svm_controlled_refit_predictions.csv")
    names = {
        "refit_reference": "Full-panel refit",
        "drop_RPS11": r"$-$RPS11",
        "drop_CCDC68": r"$-$CCDC68",
        "drop_ARNTL2": r"$-$ARNTL2",
        "scale_floor_0.01": "Scale floor 0.01",
    }
    rows = []
    for _, fit in refits.iterrows():
        cohort_scores = []
        for cohort in COHORTS:
            sub = predictions.query("variant == @fit.variant and cohort == @cohort")
            y = sub.label.to_numpy(float)
            p = sub.probability.to_numpy(float)
            brier = np.mean((p - y) ** 2)
            prevalence = np.mean(y)
            cohort_scores.append(1 - brier / (prevalence * (1 - prevalence)))
        rows.append({
            "name": names[fit.variant], "n_features": int(fit.n_features),
            "threshold": float(fit.threshold), "auroc": float(fit.macro_auroc),
            "balanced_accuracy": float(fit.macro_balanced_accuracy),
            "sensitivity": float(fit.macro_sensitivity),
            "specificity": float(fit.macro_specificity),
            "brier_skill": float(np.mean(cohort_scores)),
        })
    lines = [
        r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Nested controlled rank-SVM refits. Thresholds were selected from three-fold out-of-fold predictions with feature screening repeated inside each training fold. Metrics are equal-weight means across the five GEO cohorts; Brier skill is averaged cohort-wise against each cohort's prevalence-only reference.}",
        r"\label{tab:rank-svm-refits}",
        r"\begin{tabular}{lrrrrrrr}\toprule",
        r"Refit & $p$ & $t$ & AUROC & Bal.\ acc. & Sens. & Spec. & Brier skill \\\midrule",
    ]
    for row in rows:
        text = (f"{row['name']} & {row['n_features']} & {row['threshold']:.3f} & {row['auroc']:.3f} & "
                f"{row['balanced_accuracy']:.3f} & {row['sensitivity']:.3f} & "
                f"{row['specificity']:.3f} & {row['brier_skill']:.3f}")
        lines.append(text + ROW_END)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "rank_svm_diagnostics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_refit_classification_counts(data: Path, tables: Path) -> None:
    predictions = pd.read_csv(data / "rank_svm_controlled_refit_predictions.csv")
    names = {
        "refit_reference": "Full-panel refit",
        "drop_RPS11": r"$-$RPS11",
        "drop_CCDC68": r"$-$CCDC68",
        "drop_ARNTL2": r"$-$ARNTL2",
        "scale_floor_0.01": "Scale floor 0.01",
    }
    lines = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{p{0.18\textwidth}p{0.13\textwidth}r p{0.14\textwidth}p{0.14\textwidth}rr}",
        r"\caption{Observed and predicted MSI/MSS counts for each nested controlled rank-SVM refit. Sensitivity and specificity use the development-selected threshold for that refit.}\label{tab:refit-classification-counts}\\",
        r"\toprule Refit & Cohort & $n$ & Actual MSI/MSS & Predicted MSI/MSS & Sensitivity & Specificity \\\midrule",
        r"\endfirsthead\toprule Refit & Cohort & $n$ & Actual MSI/MSS & Predicted MSI/MSS & Sensitivity & Specificity \\\midrule\endhead",
    ]
    for variant, name in names.items():
        for cohort in COHORTS:
            sub = predictions.query("variant == @variant and cohort == @cohort")
            y = sub.label.to_numpy(int)
            pred = sub.prediction.to_numpy(int)
            n_msi = int(y.sum())
            n_mss = int(len(y) - n_msi)
            predicted_msi = int(pred.sum())
            predicted_mss = int(len(pred) - predicted_msi)
            sensitivity = float(((pred == 1) & (y == 1)).sum() / max(n_msi, 1))
            specificity = float(((pred == 0) & (y == 0)).sum() / max(n_mss, 1))
            lines.append(
                f"{name} & {cohort} & {len(sub)} & {n_msi}/{n_mss} & "
                f"{predicted_msi}/{predicted_mss} & {sensitivity:.3f} & {specificity:.3f}" + ROW_END
            )
        lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{longtable}", r"\endgroup"])
    (tables / "rank_svm_refit_classification_counts.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def table_kernel_diagnostics(data: Path, tables: Path) -> None:
    pairs = pd.read_csv(data / "rank_svm_kernel_pair_summary.csv")
    pair_names = {
        "TCGA within": "Within TCGA",
        "TCGA x five GEO cohorts": "TCGA--GEO",
    }
    pair_lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{RBF-kernel distances calculated in log space. The interval is the 2.5th--97.5th percentile of all listed pairs, and underflow is the fraction of exponentiated kernel values equal to zero in double precision.}",
        r"\label{tab:kernel-pairs}",
        r"\begin{tabular}{lrrrl}\toprule",
        r"Pair set & $N$ pairs & Median $-\log_{10}K$ & 95\% pair range & Underflow \\\midrule",
    ]
    for _, row in pairs.iterrows():
        interval = f"[{row.neglog10_kernel_q025:.3f}, {row.neglog10_kernel_q975:.3f}]"
        text = (
            f"{pair_names[row.pair_set]} & {int(row.n_pairs):,} & "
            f"{row.neglog10_kernel_median:.3f} & {interval} & "
            f"{100*row.kernel_exp_underflow_fraction:.1f}" + r"\%"
        )
        pair_lines.append(text + ROW_END)
    pair_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "rank_svm_kernel_pairs.tex").write_text(
        "\n".join(pair_lines) + "\n", encoding="utf-8"
    )

    replay = pd.read_csv(data / "rank_svm_external_scores.csv")
    saved = pd.read_csv(data / "predictions.csv").query(
        "design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'svm_rbf'"
    )
    saved = saved[["cohort", "sample_id", "label", "probability"]].rename(
        columns={"probability": "saved_probability"}
    )
    replay = replay[["cohort", "sample_id", "label", "probability"]].rename(
        columns={"probability": "replay_probability"}
    )
    joined = saved.merge(replay, on=["cohort", "sample_id", "label"], validate="one_to_one")
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    replay_lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Reconstruction check for the rank RBF-SVM. Saved and reconstructed predictions are aligned by accession; identical ranks means the sample rank groups, including ties, matched exactly.}",
        r"\label{tab:svm-replay}",
        r"\begin{tabular}{lrrrrr}\toprule Cohort & $N$ & Max. $|\Delta p|$ & Saved AUROC & Replay AUROC & Ranks match \\\midrule",
    ]
    for cohort, group in joined.groupby("cohort", sort=False):
        ranks_match = np.array_equal(
            rankdata(group.saved_probability.to_numpy()),
            rankdata(group.replay_probability.to_numpy()),
        )
        replay_lines.append(
            f"{cohort} & {len(group)} & "
            f"{np.max(np.abs(group.saved_probability-group.replay_probability)):.2e} & "
            f"{roc_auc_score(group.label, group.saved_probability):.3f} & "
            f"{roc_auc_score(group.label, group.replay_probability):.3f} & "
            f"{'yes' if ranks_match else 'no'}" + ROW_END
        )
    replay_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "rank_svm_replay_check.tex").write_text(
        "\n".join(replay_lines) + "\n", encoding="utf-8"
    )


def table_source_publication_interaction(data: Path, tables: Path) -> None:
    frame = pd.read_csv(data / "source_publication_weighted_interaction.csv")
    rows = frame.query("summary_level in ['publication', 'macro_publication_equal', 'macro_cohort_equal']")
    names = {
        "Jorissen": "Jorissen et al. (2008)",
        "Grone": "Gröne et al. (2011)",
        "Vilar": "Vilar et al. (2011)",
        "Kirzin": "Kirzin et al. (2014)",
        "All four publications equally weighted": "Four-publication equal mean",
        "All five cohorts equally weighted": "Five-cohort equal mean",
    }
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Representation-by-classifier AUROC interaction, defined as the rank SVM--XGBoost contrast minus the fixed-log SVM--XGBoost contrast. Accession-level estimates are averaged within publication before the four-publication mean. Intervals are stratified patient-bootstrap percentiles conditional on the saved predictions.}",
        r"\label{tab:publication-interaction}",
        r"\begin{tabular}{p{0.35\textwidth}p{0.24\textwidth}rr}\toprule",
        r"Source weighting & Accessions & Estimate & 95\% interval \\\midrule",
    ]
    accession_names = {
        "Jorissen": "GSE13294, GSE13067",
        "Grone": "GSE18088",
        "Vilar": "GSE26682",
        "Kirzin": "GSE39084",
        "All four publications equally weighted": "Four source publications",
        "All five cohorts equally weighted": "Five GEO cohorts",
    }
    for _, row in rows.iterrows():
        source = names[row.source_publication]
        accessions = accession_names[row.source_publication]
        lines.append(
            f"{source} & {accessions} & {row.estimate:.3f} & "
            f"[{row.ci_lower:.3f}, {row.ci_upper:.3f}]" + ROW_END
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "source_publication_weighted_interaction.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def table_frozen_counterfactual(data: Path, tables: Path) -> None:
    cf = pd.read_csv(data / "rank_svm_frozen_counterfactual.csv")
    scores = pd.read_csv(data / "rank_svm_external_scores.csv")
    lines = [
        r"\begin{table}[H]\centering\scriptsize\setlength{\tabcolsep}{2pt}",
        r"\caption{Frozen-model counterfactual after omitting the RPS11 term from the squared-distance calculation. Support vectors and Platt-scaling parameters were retained. This is a mathematical diagnostic; probabilities are not refitted model predictions.}",
        r"\label{tab:frozen-counterfactual}",
        r"\begin{tabular}{lrrrr}\toprule",
        r"Cohort & Original $f(x)$ mean (SD) & Counterfactual $f(x)$ mean (SD) & Counterfactual $p$ mean (SD) & Counterfactual AUROC \\\midrule",
    ]
    for _, row in cf.iterrows():
        original = scores.query("cohort == @row.cohort").decision_score.to_numpy(float)
        lines.append(
            f"{row.cohort} & {original.mean():.3f} ({original.std(ddof=0):.3f}) & "
            f"{row.counterfactual_decision_mean:.3f} ({row.counterfactual_decision_sd:.3f}) & "
            f"{row.counterfactual_probability_mean:.3f} ({row.counterfactual_probability_sd:.3f}) & "
            f"{row.counterfactual_auroc:.3f}" + ROW_END
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables / "rank_svm_frozen_counterfactual.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def table_auc_contrasts(data: Path, tables: Path) -> None:
    frame = pd.read_csv(data / "rank_svm_xgb_auc_contrasts.csv")
    names = {"primary": "Primary", "shared_panel": "Shared panel", "drop_RPS11": r"$-$RPS11 refit"}
    cohort_names = {"macro": "Macro", **{c: c for c in COHORTS}}
    lines = [
        r"\begin{longtable}{llrr}",
        r"\caption{Paired AUROC differences between rank-SVM conditions and rank-XGBoost. Intervals use 5,000 class-stratified patient bootstrap draws and are conditional on fitted predictions.}\label{tab:auc-contrasts}\\",
        r"\toprule Condition & Cohort & $\Delta$AUROC & 95\% interval \\\midrule",
        r"\endfirsthead\toprule Condition & Cohort & $\Delta$AUROC & 95\% interval \\\midrule\endhead",
    ]
    for condition in ["primary", "shared_panel", "drop_RPS11"]:
        for cohort in [*COHORTS, "macro"]:
            row = frame.query("condition == @condition and cohort == @cohort").iloc[0]
            text = (f"{names[condition]} & {cohort_names[cohort]} & "
                    f"{row.auroc_difference_vs_rank_XGBoost:.3f} & [{row.q025:.3f}, {row.q975:.3f}]")
            lines.append(text + ROW_END)
        lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{longtable}"])
    (tables / "rank_svm_auc_contrasts.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    args = parser.parse_args()
    args.tables.mkdir(parents=True, exist_ok=True)
    summary = write_source_summary(args.data)
    table_gene_concordance(args.data, args.tables)
    table_source_sensitivity(summary, args.tables)
    table_rps11(args.data, args.tables)
    table_controlled_refits(args.data, args.tables)
    table_refit_classification_counts(args.data, args.tables)
    table_kernel_diagnostics(args.data, args.tables)
    table_auc_contrasts(args.data, args.tables)
    table_source_publication_interaction(args.data, args.tables)
    table_frozen_counterfactual(args.data, args.tables)


if __name__ == "__main__":
    main()
