"""Draw the main mechanism figure from the frozen rank-SVM diagnostics."""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COHORTS = ["TCGA_COAD", "GSE13294", "GSE13067", "GSE18088", "GSE26682", "GSE39084"]
EXTERNAL = COHORTS[1:]
COLORS = ["#2f5d7c", "#a85555", "#5e7c5e", "#b07a42", "#7866a8", "#6a6a6a"]


def read_data(path, name):
    return pd.read_csv(path / name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("inputs", type=Path,
                        help="Directory containing the six aligned expression TSV files.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .75, "xtick.major.width": .65, "ytick.major.width": .65,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })

    manifest = read_data(args.data, "cohort_manifest.csv").set_index("cohort").loc[COHORTS]
    rps = []
    for cohort in COHORTS:
        x = pd.read_csv(args.inputs / f"{cohort}_shared_expression.tsv", sep="\t", index_col=0)
        labels = pd.read_csv(args.inputs / f"{cohort}_labels.csv").set_index("sample_id").loc[x.index, "label"]
        ranks = x.rank(axis=1, pct=True)
        rps.append(pd.DataFrame({"cohort": cohort, "label": labels.to_numpy(),
                                 "raw": x["RPS11"].to_numpy(),
                                 "rank": ranks["RPS11"].to_numpy()}))
    rps = pd.concat(rps, ignore_index=True)

    contributions = read_data(args.data, "support_vector_distance_contributions.csv")
    patient = read_data(args.data, "support_vector_distance_patient.csv")
    summary = read_data(args.data, "support_vector_distance_summary.csv").set_index("cohort").loc[EXTERNAL]
    kernels = read_data(args.data, "rank_svm_kernel_distribution.csv")
    refits = read_data(args.data, "rank_svm_controlled_refits.csv")
    predictions = read_data(args.data, "predictions.csv")
    predictions = predictions.query("design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'svm_rbf'")

    fig = plt.figure(figsize=(7.35, 8.65))
    grid = fig.add_gridspec(4, 2, height_ratios=[1.05, 1.05, 1.02, 1.1],
                            hspace=.64, wspace=.32)
    axes = [fig.add_subplot(grid[i, j]) for i in range(4) for j in range(2)]

    def label(ax, letter, title):
        ax.set_title(f"{letter.upper()}  {title}", loc="left", fontsize=9.4,
                     fontweight="bold", pad=5, color="#243746")

    # A. Raw expression is shown within each cohort; the vertical scale is not
    # interpreted across platforms.
    ax = axes[0]
    groups = [rps.loc[rps.cohort == c, "raw"].to_numpy() for c in COHORTS]
    bp = ax.boxplot(groups, positions=np.arange(len(COHORTS)), widths=.55,
                    patch_artist=True, showfliers=False,
                    medianprops={"color": "#243746", "lw": 1.1},
                    whiskerprops={"color": "#7a8790", "lw": .75},
                    capprops={"color": "#7a8790", "lw": .75})
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color); patch.set_alpha(.35); patch.set_edgecolor(color)
    ax.set_xticks(range(len(COHORTS)), ["TCGA", *EXTERNAL], rotation=38, ha="right")
    ax.set_ylabel("RPS11 input value")
    label(ax, "A", "RPS11 expression")

    # B. Rank scale is compared directly across cohorts.
    ax = axes[1]
    groups = [rps.loc[rps.cohort == c, "rank"].to_numpy() for c in COHORTS]
    bp = ax.boxplot(groups, positions=np.arange(len(COHORTS)), widths=.55,
                    patch_artist=True, showfliers=False,
                    medianprops={"color": "#243746", "lw": 1.1},
                    whiskerprops={"color": "#7a8790", "lw": .75},
                    capprops={"color": "#7a8790", "lw": .75})
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color); patch.set_alpha(.35); patch.set_edgecolor(color)
    ax.set_xticks(range(len(COHORTS)), ["TCGA", *EXTERNAL], rotation=38, ha="right")
    ax.set_ylabel("Within-sample percentile rank")
    ax.text(.98, .06, "TCGA SD = 0.000410", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.4, color="#a85555")
    label(ax, "B", "RPS11 rank")

    # C. All 200 fitted features, not just the highlighted feature.
    ax = axes[2]
    agg = contributions.groupby("gene", as_index=False).agg(
        rank_sd=("discovery_scale", "first"),
        distance_share=("fraction_total_squared_distance", "mean"))
    ax.scatter(agg.rank_sd, agg.distance_share, s=14, color="#7d8a91", alpha=.72,
               edgecolors="none")
    r = agg.loc[agg.gene == "RPS11"].iloc[0]
    ax.scatter([r.rank_sd], [r.distance_share], s=46, color="#a85555",
               edgecolor="white", linewidth=.55, zorder=3)
    ax.annotate("RPS11", (r.rank_sd, r.distance_share), xytext=(7, -10),
                textcoords="offset points", fontsize=8, color="#a85555")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Discovery rank SD")
    ax.set_ylabel("Mean distance share")
    label(ax, "C", "Variance and distance")

    # D. Patient-level distribution and the cohort aggregate used in the text.
    ax = axes[3]
    for i, cohort in enumerate(EXTERNAL):
        g = patient.loc[patient.cohort == cohort, "rps11_fraction"].to_numpy()
        rng = np.random.default_rng(20261008 + i)
        xx = i + rng.uniform(-.12, .12, len(g))
        ax.scatter(xx, g, s=8, alpha=.28, color=COLORS[i + 1], edgecolors="none")
        ax.errorbar(i, summary.loc[cohort, "rps11_patient_mean"],
                    yerr=[[summary.loc[cohort, "rps11_patient_mean"] - summary.loc[cohort, "rps11_patient_q025"]],
                          [summary.loc[cohort, "rps11_patient_q975"] - summary.loc[cohort, "rps11_patient_mean"]]],
                    fmt="o", color="#243746", ms=4, capsize=2, lw=.9, zorder=3)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(len(EXTERNAL)), EXTERNAL, rotation=38, ha="right")
    ax.set_ylabel("RPS11 share of nearest-SV distance")
    ax.text(.98, .06, "dots: patients; bars: mean and 95% range", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.2, color="#5d6870")
    label(ax, "D", "Patient-level contribution")

    # E. Show kernel collapse on one common logarithmic scale.
    ax = axes[4]
    k = kernels.copy()
    k["log10_kernel"] = k["log_kernel_similarity"] / np.log(10)
    k["group"] = np.where(k.kernel_type.eq("discovery within"), "TCGA within", "TCGA to GEO")
    order = ["TCGA within", "TCGA to GEO"]
    data = [k.loc[k.group == name, "log10_kernel"].to_numpy() for name in order]
    bp = ax.boxplot(data, vert=False, positions=[1, 0], widths=.48, patch_artist=True,
                    showfliers=False, medianprops={"color": "#243746", "lw": 1.1})
    for patch, color in zip(bp["boxes"], ["#5e7c5e", "#a85555"]):
        patch.set_facecolor(color); patch.set_alpha(.35); patch.set_edgecolor(color)
    ax.set_yticks([1, 0], order)
    ax.set_xlabel("log$_{10}$ kernel similarity")
    ax.text(.98, .09, "external values are near zero", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.2, color="#5d6870")
    label(ax, "E", "Kernel similarity")

    # F. Full probability scale with a local inset for the tiny external spread.
    ax = axes[5]
    for i, cohort in enumerate(EXTERNAL):
        g = predictions.loc[predictions.cohort == cohort]
        for lab, marker, color in [(0, "o", "#5e9bc1"), (1, "^", "#d99665")]:
            z = g.loc[g.label == lab, "probability"]
            rng = np.random.default_rng(20261008 + i + lab)
            ax.scatter(i + rng.uniform(-.13, .13, len(z)), z, s=8, alpha=.48,
                       marker=marker, color=color, edgecolors="none")
    ax.axhline(.525435, color="#a85555", lw=.9, ls="--")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(len(EXTERNAL)), EXTERNAL, rotation=38, ha="right")
    ax.set_ylabel("Predicted MSI probability")
    ax.text(.98, .93, "locked threshold = 0.525", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.3, color="#a85555")
    inset = ax.inset_axes([.54, .10, .42, .34])
    for i, cohort in enumerate(EXTERNAL):
        z = predictions.loc[predictions.cohort == cohort, "probability"]
        rng = np.random.default_rng(20261008 + i)
        inset.scatter(i + rng.uniform(-.13, .13, len(z)), z, s=5, alpha=.45,
                      color=COLORS[i + 1], edgecolors="none")
    inset.set_ylim(.21, .235); inset.set_xticks(range(len(EXTERNAL)), [])
    inset.set_ylabel("expanded", fontsize=6.5); inset.tick_params(labelsize=6)
    inset.axhline(.222864, color="#243746", lw=.65, ls=":")
    label(ax, "F", "Predicted probability")

    # G. Small controlled refit, clearly separated from frozen-model diagnosis.
    ax = axes[6]
    order = ["original", "drop_RPS11", "drop_CCDC68", "drop_ARNTL2", "scale_floor_0.01"]
    rr = refits.set_index("variant").reindex(order).reset_index()
    y = np.arange(len(rr))
    ax.scatter(rr.macro_auroc, y + .10, color="#2f5d7c", s=27, label="AUROC")
    ax.scatter(rr.macro_balanced_accuracy, y - .10, color="#a85555", s=27, label="locked BA")
    ax.axvline(.5, color="#9aa4aa", lw=.7, ls=":")
    ax.set_yticks(y, ["original", "−RPS11", "−control 1", "−control 2", "scale floor"])
    ax.set_xlim(.45, 1.0); ax.set_xlabel("Macro external performance")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.text(.98, .94, "same C and γ; development threshold re-estimated", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.0, color="#5d6870")
    label(ax, "G", "Controlled refits")

    # Keep the last grid cell empty to avoid a forced dense panel.
    axes[7].axis("off")
    fig.suptitle("RPS11 and rank-SVM cross-cohort geometry", x=.02, ha="left",
                 y=.995, fontsize=11.5, fontweight="bold", color="#243746")
    fig.savefig(args.output / "Figure_4_mechanism.pdf", bbox_inches="tight")
    fig.savefig(args.output / "Figure_4_mechanism.png", dpi=500, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
