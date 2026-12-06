"""Rebuild the MSI manuscript figure system as a coherent Nature-style visual argument."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd


matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7.0,
    "axes.labelsize": 7.2,
    "axes.linewidth": 0.75,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "lines.linewidth": 1.1,
})


# Figure contracts required by nature-skills: one claim and one evidence chain.
FIGURE_CONTRACTS = {
    "Figure_1": {"claim": "High internal discrimination does not guarantee external transportability.",
                 "archetype": "schematic-led composite", "hero": "internal-versus-external performance"},
    "Figure_2": {"claim": "Representation changes learner ordering, and feature selection is part of the SVM interaction.",
                 "archetype": "asymmetric quantitative", "hero": "representation-by-learner interaction"},
    "Figure_3": {"claim": "Ranking preserves cohort identity while retaining concordant MSI-associated gene effects.",
                 "archetype": "asymmetric mixed-modality", "hero": "gene-effect concordance"},
    "Figure_4": {"claim": "Low-variance discovery scaling collapses external RBF geometry and probability transport.",
                 "archetype": "mechanism chain", "hero": "gene-level distance contribution"},
    "Figure_5": {"claim": "Discrimination, probability accuracy and locked decisions are separable properties.",
                 "archetype": "quantitative synthesis", "hero": "three-metric pipeline comparison"},
}

require_matplotlib_panel_alignment = None


# One stable visual language across the entire manuscript.
INK = "#25313C"
MUTED = "#707B84"
LIGHT = "#DDE2E5"
PALE = "#F4F6F7"
FAIL = "#A64B3C"
SUCCESS = "#65764B"
AMBER = "#B48635"
BLUE = "#49688F"
FIXED = "#5E7186"
TARGET = "#B48635"
RANK = "#65764B"
REP_COLORS = {
    "fixed_log_expression": FIXED,
    "target_cohort_adaptive_zscore": TARGET,
    "single_sample_rank": RANK,
}
REP_NAMES = {
    "fixed_log_expression": "Log",
    "target_cohort_adaptive_zscore": "Cohort z-score",
    "single_sample_rank": "Rank",
}
MODELS = ["elastic_net", "svm_rbf", "xgboost"]
MODEL_NAMES = {"elastic_net": "Elastic Net", "svm_rbf": "RBF-SVM", "xgboost": "XGBoost"}
MODEL_MARKERS = {"elastic_net": "o", "svm_rbf": "s", "xgboost": "^"}
REPS = ["fixed_log_expression", "target_cohort_adaptive_zscore", "single_sample_rank"]
COHORTS = ["GSE13294", "GSE13067", "GSE18088", "GSE26682", "GSE39084"]
COHORT_SHORT = {c: c.replace("GSE", "") for c in COHORTS}
COHORT_COLORS = {
    "GSE13294": "#49688F",
    "GSE13067": "#B48635",
    "GSE18088": "#65764B",
    "GSE26682": "#806B91",
    "GSE39084": "#7A7A7A",
    "TCGA_COAD": "#263B50",
}


def read_csv(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"{name}.csv")


def panel(ax, letter: str, x_pt: float = -18, y_pt: float = 7) -> None:
    """Place an uppercase panel label at a fixed physical offset."""
    offset = ScaledTranslation(x_pt / 72, y_pt / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter.upper(), transform=ax.transAxes + offset, ha="left", va="bottom",
            fontsize=9.2, fontweight="bold", color=INK, clip_on=False)
    ax.set_gid(letter.upper())


def clean(ax, grid: bool = False) -> None:
    ax.tick_params(color=INK, labelcolor=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(.75)
    ax.set_box_aspect(1)
    if grid:
        ax.grid(axis="x", color="#E5E8EA", lw=0.55, zorder=0)
        ax.set_axisbelow(True)


def save_figure(fig, out_dir: Path, name: str, *, audit_axes=None, panel_ids=None,
                row_groups=None, column_groups=None, exemptions=()) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = out_dir / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig, axes=audit_axes, panel_ids=panel_ids, row_groups=row_groups,
            column_groups=column_groups, exemptions=exemptions,
            json_out=qa_dir / f"{name}.alignment.json",
            overlay_svg=qa_dir / f"{name}.alignment.svg",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5,
            require_panel_labels=False, strict=True,
        )
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight", pad_inches=0.025, facecolor="white")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.025, facecolor="white")
    fig.savefig(out_dir / f"{name}.png", dpi=500, bbox_inches="tight", pad_inches=0.025, facecolor="white")
    fig.savefig(out_dir / f"{name}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.025,
                facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def primary_tables(data_dir: Path):
    metrics = read_csv(data_dir, "metrics")
    primary = metrics.query("design == 'TCGA_to_GEO' and model in @MODELS").copy()
    macro = primary.groupby(["representation", "model"], sort=False).mean(numeric_only=True)
    tuning = read_csv(data_dir, "tuning_results")
    tuning = tuning.query("design == 'TCGA_to_GEO'").groupby(
        ["representation", "model"], sort=False).cv_auroc.max()
    return metrics, primary, macro, tuning


def draw_flow_box(ax, xy, wh, text, face, edge=INK, fontsize=6.5, weight="normal"):
    x, y = xy; w, h = wh
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.012",
                         transform=ax.transAxes, facecolor=face, edgecolor=edge, lw=0.65)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize, color=INK, fontweight=weight)


def arrow(ax, start, end, color=MUTED):
    ax.add_patch(FancyArrowPatch(start, end, transform=ax.transAxes, arrowstyle="-|>",
                                mutation_scale=7, lw=0.7, color=color))


def figure_2(data_dir: Path, out_dir: Path) -> None:
    _, primary, macro, _ = primary_tables(data_dir)
    effects = read_csv(data_dir, "paired_effects")
    control = read_csv(data_dir, "fixed_feature_control_metrics")

    fig = plt.figure(figsize=(7.18, 2.65))
    gs = fig.add_gridspec(1, 3, wspace=.62)

    ax_a = fig.add_subplot(gs[0, 0]); ax = ax_a; panel(ax, "A"); clean(ax)
    x = np.arange(len(REPS))
    model_colors = {"elastic_net": BLUE, "svm_rbf": FAIL, "xgboost": SUCCESS}
    for model in MODELS:
        vals = [macro.loc[(rep, model), "auroc"] for rep in REPS]
        ax.plot(x, vals, marker=MODEL_MARKERS[model], ms=5.2, lw=1.6,
                color=model_colors[model], label=MODEL_NAMES[model], zorder=3)
    ax.axhline(.5, color="#A9B0B5", lw=.75, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(x, [REP_NAMES[r] for r in REPS])
    ax.set_ylim(.45, 1.01); ax.set_xlim(-.15, 2.15)
    ax.set_ylabel("External macro AUROC")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.32), ncol=3,
              fontsize=5.8, columnspacing=.45, handletextpad=.25)

    ax_b = fig.add_subplot(gs[0, 1]); ax = ax_b; panel(ax, "B"); clean(ax, grid=True)
    ax.tick_params(axis="y", pad=24)
    interaction = effects[
        effects["metric"].eq("auroc")
        & effects["contrast"].str.contains("(single_sample_rank - fixed_log_expression) × (xgboost - svm_rbf)", regex=False)
    ].copy()
    interaction["estimate"] = -interaction["estimate"]
    interaction["lower"], interaction["upper"] = -interaction["upper"], -interaction["lower"]
    interaction["order"] = interaction["cohort"].map({"macro": 0, **{c: i + 1 for i, c in enumerate(COHORTS)}})
    interaction = interaction.sort_values("order")
    ypos = np.arange(len(interaction))[::-1]
    for yi, (_, row) in zip(ypos, interaction.iterrows()):
        color = FAIL if row.cohort == "macro" else BLUE
        ax.plot([row.lower, row.upper], [yi, yi], color=color, lw=1.9, zorder=2)
        ax.scatter(row.estimate, yi, s=25, color=color, edgecolor="white", lw=.45, zorder=3)
    ax.axvline(0, color="#9BA4AA", lw=.75, ls=(0,(2,2)))
    ax.set_yticks(ypos, ["Macro" if c == "macro" else COHORT_SHORT[c] for c in interaction.cohort])
    ax.set_xlabel("AUROC interaction contrast")
    ax.set_xlim(-.70, .08)

    ax_c = fig.add_subplot(gs[0, 2]); ax = ax_c; panel(ax, "C"); clean(ax, grid=True)
    base = primary.query("model == 'svm_rbf' and representation == 'single_sample_rank'").set_index("cohort")
    shared = control.query("design == 'TCGA_to_GEO' and model == 'svm_rbf' and representation == 'single_sample_rank'").set_index("cohort")
    ypos = np.arange(len(COHORTS))[::-1]
    for yi, cohort in zip(ypos, COHORTS):
        x0, x1 = base.loc[cohort, "auroc"], shared.loc[cohort, "auroc"]
        ax.plot([x0, x1], [yi, yi], color="#B8C0C5", lw=1.2, zorder=1)
        ax.scatter(x0, yi, s=28, facecolor="white", edgecolor=FIXED, lw=1.15, zorder=3)
        ax.scatter(x1, yi, s=28, facecolor=RANK, edgecolor="white", lw=.45, zorder=4)
    ax.set_yticks(ypos, [COHORT_SHORT[c] for c in COHORTS])
    ax.set_xlim(.45, 1.02); ax.set_ylim(-.65, len(COHORTS)-.35)
    ax.set_xlabel("Rank-SVM AUROC")
    ax.legend(handles=[
        Line2D([0],[0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=FIXED, label="Specific panel"),
        Line2D([0],[0], marker="o", color="none", markerfacecolor=RANK,
               markeredgecolor="white", label="Shared panel")],
        loc="upper center", bbox_to_anchor=(.5,-.24), ncol=2,
        fontsize=5.8, handletextpad=.30)
    save_figure(fig, out_dir, "Figure_2", audit_axes=[ax_a, ax_b, ax_c],
                panel_ids=["A", "B", "C"],
                row_groups=[{"id":"equal-square-row","panels":["A","B","C"]}])


def figure_3(data_dir: Path, out_dir: Path) -> None:
    pca = read_csv(data_dir, "source_pca_coordinates")
    concord = read_csv(data_dir, "phenotype_concordance")
    effects = read_csv(data_dir, "phenotype_effects")
    source = read_csv(data_dir, "source_classifier_stratified")

    fig = plt.figure(figsize=(7.18, 5.15))
    gs = fig.add_gridspec(2, 3, left=.09, right=.99, top=.89, bottom=.16,
                          hspace=.88, wspace=.68)

    pca_axes = []
    effect_axes = []
    pca_reps = [("fixed_log_expression", "log expression"), ("single_sample_rank", "within-sample rank")]
    for idx, (rep, label) in enumerate(pca_reps):
        ax = fig.add_subplot(gs[0, idx]); pca_axes.append(ax); panel(ax, chr(65+idx)); clean(ax)
        for cohort in ["TCGA_COAD", *COHORTS]:
            g = pca.query("representation == @rep and cohort == @cohort")
            ax.scatter(g.pc1, g.pc2, s=7, color=COHORT_COLORS[cohort], alpha=.55,
                       edgecolor="none", rasterized=True)
        v1 = pca.query("representation == @rep").pc1_variance_pct.iloc[0]
        v2 = pca.query("representation == @rep").pc2_variance_pct.iloc[0]
        ax.set_xlabel(f"PC1 ({label}; {v1:.1f}%)")
        ax.set_ylabel(f"PC2 ({v2:.1f}%)")

    # Compare both representations in the same genes and same external cohort.
    effects_by_rep = {}
    for rep in ["unadjusted", "rank"]:
        sub = effects.query("representation == @rep")
        tcga = sub.query("cohort == 'TCGA_COAD'").set_index("gene").hedges_g
        ext = sub.query("cohort == 'GSE13294'").set_index("gene").hedges_g
        effects_by_rep[rep] = (tcga, ext)
    common = set.intersection(*[
        set(pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna().index)
        for a, b in effects_by_rep.values()
    ])
    common = sorted(common)
    all_values = np.concatenate([
        np.r_[a.loc[common].to_numpy(), b.loc[common].to_numpy()]
        for a, b in effects_by_rep.values()
    ])
    lim = float(np.nanmax(np.abs(all_values)))
    effect_panels = [
        ("unadjusted", "log", gs[0, 2], "C"),
        ("rank", "rank", gs[1, 0], "D"),
    ]
    for rep, label, placement, panel_id in effect_panels:
        ax = fig.add_subplot(placement); effect_axes.append(ax); panel(ax, panel_id); clean(ax)
        tcga, ext = effects_by_rep[rep]
        joined = pd.DataFrame({"x": tcga.loc[common], "y": ext.loc[common]})
        top = tcga.loc[common].abs().nlargest(max(1, int(len(common)*.10))).index
        ax.scatter(joined.x, joined.y, s=1.1, color="#7E94A2", alpha=.16,
                   edgecolor="none", rasterized=True)
        ax.scatter(joined.loc[top, "x"], joined.loc[top, "y"], s=2.1,
                   color=AMBER, alpha=.55, edgecolor="none", rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], color=FAIL, lw=.75, ls=(0,(2,2)))
        ax.set_xscale("symlog", linthresh=.1); ax.set_yscale("symlog", linthresh=.1)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel(f"TCGA $g$ ({label})")
        ax.set_ylabel(f"GSE13294 $g$ ({label})")

    ax_e = fig.add_subplot(gs[1, 1]); ax = ax_e; panel(ax, "E"); clean(ax, grid=True)
    strata = ["MSS", "MSI"]
    x = np.arange(len(strata)); width = .30
    for j, rep in enumerate(["fixed_log_expression", "single_sample_rank"]):
        vals = [float(source.query("label_stratum == @s and representation == @rep").source_balanced_accuracy.iloc[0]) for s in strata]
        ax.bar(x + (j-.5)*width, vals, width, color=[FIXED, RANK][j], edgecolor="white", linewidth=.3)
    chance = float(source.chance_balanced_accuracy.iloc[0])
    ax.axhline(chance, color="#9BA4AA", lw=.75, ls=(0,(2,2)))
    ax.set_xticks(x, strata); ax.set_ylim(0, 1.02); ax.set_ylabel("Source balanced accuracy")
    ax.set_yticks(np.linspace(0,1,6))
    ax.legend(handles=[
        Line2D([0],[0], marker="s", color="none", markerfacecolor=FIXED,
               markeredgecolor=FIXED, label="Log"),
        Line2D([0],[0], marker="s", color="none", markerfacecolor=RANK,
               markeredgecolor=RANK, label="Rank")],
        loc="upper center", bbox_to_anchor=(.5,-.22), ncol=2, fontsize=5.6, handletextpad=.3)

    ax_f = fig.add_subplot(gs[1, 2]); ax = ax_f; panel(ax, "F"); clean(ax, grid=True)
    c = concord.query("subset == 'common_all'")
    ylabels = [COHORT_SHORT[q] for q in COHORTS]
    ypos = np.arange(len(COHORTS))[::-1]
    for yi, cohort in zip(ypos, COHORTS):
        for rep, offset, color in [("unadjusted", .10, FIXED), ("rank", -.10, RANK)]:
            val = c.query("cohort == @cohort and representation == @rep").spearman
            if len(val):
                ax.scatter(float(val.iloc[0]), yi + offset, s=24, color=color,
                           edgecolor="white", linewidth=.35, zorder=3)
        a = float(c.query("cohort == @cohort and representation == 'unadjusted'").spearman.iloc[0])
        b = float(c.query("cohort == @cohort and representation == 'rank'").spearman.iloc[0])
        ax.plot([a,b],[yi+.10,yi-.10],color=LIGHT,lw=1.2,zorder=1)
    ax.set_yticks(ypos, ylabels)
    ax.set_xlim(0,1); ax.set_ylim(-.6,len(COHORTS)-.4)
    ax.set_xlabel("Spearman correlation of gene effects")
    ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=FIXED,
                              markeredgecolor=FIXED,label="Log"),
                       Line2D([0],[0],marker="o",color="none",markerfacecolor=RANK,
                              markeredgecolor=RANK,label="Rank")],
              loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,fontsize=5.8,handletextpad=.3)
    handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=COHORT_COLORS[c],
                    markeredgecolor="none",label=("TCGA" if c=="TCGA_COAD" else COHORT_SHORT[c]))
             for c in ["TCGA_COAD",*COHORTS]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,.995),
               fontsize=5.2, ncol=6, columnspacing=.7, handletextpad=.25, frameon=False)
    save_figure(fig, out_dir, "Figure_3", audit_axes=fig.axes,
                panel_ids=["A", "B", "C", "D", "E", "F"],
                row_groups=[{"id":"top-row","panels":["A","B","C"]},
                            {"id":"bottom-row","panels":["D","E","F"]}],
                column_groups=[{"id":"left-column","panels":["A","D"]},
                               {"id":"middle-column","panels":["B","E"]},
                               {"id":"right-column","panels":["C","F"]}])


def figure_4(data_dir: Path, source_data_dir: Path, out_dir: Path) -> None:
    contrib = read_csv(data_dir, "support_vector_distance_contributions")
    predictions = read_csv(data_dir, "predictions")
    refits = read_csv(data_dir, "rank_svm_controlled_refits")

    fig = plt.figure(figsize=(7.18, 7.18))
    gs = fig.add_gridspec(2, 3, hspace=.78, wspace=.70)
    cohorts = ["TCGA_COAD", *COHORTS]

    # A: input displacement before the SVM geometry is formed.
    rps = read_csv(source_data_dir, "rps11_sample_ranks").rename(
        columns={"rps11_percentile_rank": "rank"})
    ax_a = fig.add_subplot(gs[0, 0]); ax = ax_a; panel(ax, "A"); clean(ax)
    groups = [rps.query("cohort == @c")["rank"].to_numpy() for c in cohorts]
    vp = ax.violinplot(groups, positions=np.arange(6), showextrema=False, widths=.76)
    for body, c in zip(vp["bodies"], [COHORT_COLORS[c] for c in cohorts]):
        body.set_facecolor(c); body.set_edgecolor("none"); body.set_alpha(.48)
    ax.scatter(np.arange(6), [np.median(g) for g in groups], s=15, color=INK, zorder=3)
    ax.set_xticks(range(6), ["TCGA", *[COHORT_SHORT[c] for c in COHORTS]], rotation=45,
                  ha="right", rotation_mode="anchor", fontsize=5.2)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_ylim(0, 1.02); ax.set_ylabel("RPS11 percentile rank")

    agg = contrib.groupby("gene", as_index=False).agg(
        training_sd=("discovery_scale", "first"),
        distance_share=("fraction_total_squared_distance", "mean"),
    )

    # B: the small training scale corresponds to a large standardization weight.
    ax_b = fig.add_subplot(gs[0, 1]); ax = ax_b; panel(ax, "B"); clean(ax, grid=True)
    ax.scatter(agg.training_sd, 1 / agg.training_sd, s=12, color="#AEB6BB", alpha=.70,
               edgecolor="none", rasterized=True)
    rr = agg.query("gene == 'RPS11'").iloc[0]
    ax.scatter(rr.training_sd, 1 / rr.training_sd, s=48, color=FAIL, edgecolor="white", lw=.55, zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Training rank SD"); ax.set_ylabel("1 / training rank SD")

    # C: all selected genes, ranked by their contribution to external squared distance.
    ax_c = fig.add_subplot(gs[0, 2]); ax = ax_c; panel(ax, "C"); clean(ax, grid=True)
    ranked = agg.sort_values("distance_share", ascending=False).reset_index(drop=True)
    xpos = np.arange(1, len(ranked) + 1)
    colors = np.where(ranked.gene.eq("RPS11"), FAIL, "#B8C0C5")
    ax.scatter(xpos, ranked.distance_share * 100, s=9, color=colors, edgecolor="none", rasterized=True)
    rpos = int(ranked.index[ranked.gene.eq("RPS11")][0]) + 1
    rval = float(ranked.loc[rpos - 1, "distance_share"] * 100)
    ax.annotate("RPS11", (rpos, rval), xytext=(5, -10), textcoords="offset points",
                color=FAIL, fontsize=6.8, fontweight="bold")
    ax.set_yscale("log"); ax.set_xlabel("Gene rank by contribution"); ax.set_ylabel("Distance contribution (%)")

    # D: exact within-development and development-by-external pair distributions.
    ax_d = fig.add_subplot(gs[1, 0]); ax = ax_d; panel(ax, "D"); clean(ax, grid=True)
    k = read_csv(data_dir, "rank_svm_kernel_pair_summary").set_index("pair_set")
    groups = [("TCGA within", "Within TCGA\n12,720 pairs", BLUE),
              ("TCGA x five GEO cohorts", "TCGA × GEO\n77,760 pairs", FAIL)]
    for yi, (key, label, color) in enumerate(groups):
        row = k.loc[key]
        lo, med, hi = row.neglog10_kernel_q025, row.neglog10_kernel_median, row.neglog10_kernel_q975
        ax.plot([lo, hi], [yi, yi], color=color, lw=2.0, zorder=2)
        ax.scatter(med, yi, s=28, color=color, edgecolor="white", lw=.45, zorder=3)
    ax.set_xscale("log"); ax.set_yticks([0, 1], [z[1] for z in groups])
    ax.set_xlabel("−log10 K")

    # E: preserve the user-selected expanded probability view. Only x is jittered;
    # every point retains its saved probability on the y-axis.
    ax_e = fig.add_subplot(gs[1, 1]); ax = ax_e; panel(ax, "E"); clean(ax)
    pred = predictions.query("design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'svm_rbf'").copy()
    threshold_values = pred["threshold"].to_numpy(dtype=float)
    threshold = float(threshold_values[np.isfinite(threshold_values)][0])
    for i, cohort in enumerate(COHORTS):
        g = pred.query("cohort == @cohort").sort_values("sample_id")
        x = i + np.linspace(-.16, .16, len(g))
        y = g["probability"].to_numpy()
        labels = g["label"].to_numpy(dtype=int)
        for label, marker, color in [(0, "o", BLUE), (1, "^", AMBER)]:
            mask = labels == label
            if mask.any():
                ax.scatter(x[mask], y[mask], s=8, marker=marker, color=color, alpha=.58,
                           edgecolor="white", linewidth=.2, rasterized=True)
        ax.text(i, .015, f"n={len(g)}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=5.4, color=MUTED)
    center = float(pred.probability.mean())
    low, high = center - .012, center + .012
    ax.set_ylim(low, high)
    ax.set_yticks(np.linspace(low, high, 5))
    ax.set_xticks(range(5), [COHORT_SHORT[c] for c in COHORTS], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("MSI probability"); ax.set_xlabel("External cohort")
    ax.text(.98, .96, f"Locked threshold = {threshold:.3f}\n(off displayed scale)",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.3, color=INK,
            bbox={"boxstyle":"square,pad=.22","facecolor":"white","edgecolor":LIGHT,"linewidth":.55})
    ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,
                              markeredgecolor="white",label="MSS"),
                       Line2D([0],[0],marker="^",color="none",markerfacecolor=AMBER,
                              markeredgecolor="white",label="MSI")],
              loc="upper left",frameon=False,ncol=2,fontsize=5.5,handletextpad=.25)

    # F: relation between training variance and external distance contribution.
    ax_f = fig.add_subplot(gs[1, 2]); ax = ax_f; panel(ax, "F"); clean(ax)
    agg = contrib.groupby("gene", as_index=False).agg(
        training_sd=("discovery_scale", "first"),
        distance_share=("fraction_total_squared_distance", "mean"))
    ax.scatter(agg.training_sd, agg.distance_share, s=12, color="#AEB6BB", alpha=.72,
               edgecolor="none", rasterized=True)
    rr = agg.query("gene == 'RPS11'").iloc[0]
    ax.scatter(rr.training_sd, rr.distance_share, s=40, color=FAIL, edgecolor="white", lw=.5, zorder=3)
    ax.annotate("RPS11", (rr.training_sd, rr.distance_share), xytext=(5,5),
                textcoords="offset points", fontsize=6.2, color=FAIL, fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Training rank SD"); ax.set_ylabel("Distance contribution")
    save_figure(fig, out_dir, "Figure_4", audit_axes=[ax_a, ax_b, ax_c, ax_d, ax_e, ax_f],
                panel_ids=["A", "B", "C", "D", "E", "F"],
                row_groups=[{"id":"top-row","panels":["A","B","C"]}, {"id":"bottom-row","panels":["D","E","F"]}],
                column_groups=[{"id":"left-column","panels":["A","D"]}, {"id":"middle-column","panels":["B","E"]}, {"id":"right-column","panels":["C","F"]}])


def figure_5(data_dir: Path, out_dir: Path) -> None:
    summary = read_csv(data_dir, "rank_svm_scenario_metrics")
    conditions = ["primary", "shared_panel", "drop_RPS11"]
    colors = {"primary": FAIL, "shared_panel": BLUE, "drop_RPS11": SUCCESS}
    labels = {"primary": "Primary", "shared_panel": "Shared panel", "drop_RPS11": "−RPS11 refit"}
    cohorts = ["macro", *COHORTS]
    ypos = np.arange(len(cohorts))[::-1]
    offsets = {"primary": .16, "shared_panel": 0.0, "drop_RPS11": -.16}

    def plot_interval(ax, point: float, y: float, lo: float, hi: float,
                      color: str, marker_size: float) -> None:
        # Draw the percentile interval independently of the point estimate;
        # the bootstrap interval need not contain the plug-in estimate.
        ax.hlines(y, lo, hi, color=color, lw=.8, zorder=2)
        cap = .035
        ax.vlines([lo, hi], y-cap, y+cap, color=color, lw=.8, zorder=2)
        ax.scatter([point], [y], s=marker_size**2, color=color, edgecolor="white",
                   linewidth=.35, zorder=3)

    fig = plt.figure(figsize=(7.18, 5.15))
    gs = fig.add_gridspec(2, 3, hspace=.78, wspace=.68)
    axes = []
    metrics = [
        ("auroc", "External AUROC", (.45, 1.01), .5),
        ("balanced_accuracy", "Balanced accuracy", (.45, 1.01), .5),
        ("brier_skill", "Brier skill", (-1.6, .85), 0.0),
    ]
    for j, (metric, xlabel, xlim, reference) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, j]); axes.append(ax); panel(ax, chr(65+j)); clean(ax, grid=True)
        for yi, cohort in zip(ypos, cohorts):
            row_base = summary.query("cohort == @cohort")
            for condition in conditions:
                row = row_base.query("condition == @condition").iloc[0]
                y = yi + offsets[condition]
                plot_interval(ax, float(row[metric]), float(y),
                              float(row[f"{metric}_q025"]),
                              float(row[f"{metric}_q975"]), colors[condition], 3.4)
        ax.axvline(reference, color="#9BA4AA", lw=.7, ls=(0,(2,2)), zorder=0)
        ax.set_xlim(*xlim); ax.set_ylim(-.55,len(cohorts)-.45); ax.set_xlabel(xlabel)
        if j == 0:
            ax.set_yticks(ypos, ["Macro" if c == "macro" else COHORT_SHORT[c] for c in cohorts], fontsize=5.5)
        else:
            ax.set_yticks(ypos, []); ax.tick_params(axis="y", length=0)

    # D: sensitivity and specificity, with patient-stratified intervals.
    ax_d = fig.add_subplot(gs[1, 0]); axes.append(ax_d); panel(ax_d, "D"); clean(ax_d, grid=True)
    row = summary.query("cohort == 'macro'")
    for yi, metric in enumerate(["sensitivity", "specificity"]):
        for condition in conditions:
            r = row.query("condition == @condition").iloc[0]
            plot_interval(ax_d, float(r[metric]), float(yi + offsets[condition]*.75),
                          float(r[f"{metric}_q025"]), float(r[f"{metric}_q975"]),
                          colors[condition], 4.0)
    ax_d.set_xlim(0,1); ax_d.set_ylim(-.55,1.55); ax_d.set_yticks([0,1],["Sensitivity","Specificity"])
    ax_d.set_xlabel("Mean across cohorts")

    # E: GSE13294 sample probabilities. Only x is offset to make coincident points visible.
    ax_e = fig.add_subplot(gs[1, 1]); axes.append(ax_e); panel(ax_e, "E"); clean(ax_e)
    primary = read_csv(data_dir,"predictions").query(
        "design == 'TCGA_to_GEO' and cohort == 'GSE13294' and representation == 'single_sample_rank' and model == 'svm_rbf'")
    shared = read_csv(data_dir,"fixed_feature_control_predictions").query(
        "design == 'TCGA_to_GEO' and cohort == 'GSE13294' and representation == 'single_sample_rank' and model == 'svm_rbf' and feature_panel == 'full_discovery_fixed_200'")
    refit = read_csv(data_dir,"rank_svm_controlled_refit_predictions").query(
        "variant == 'drop_RPS11' and cohort == 'GSE13294'")
    pred_sets = {"primary": primary, "shared_panel": shared, "drop_RPS11": refit}
    for i, condition in enumerate(conditions):
        g = pred_sets[condition].sort_values("sample_id")
        x = i + np.linspace(-.20,.20,len(g))
        yy = g.label.to_numpy(dtype=int)
        pp = g.probability.to_numpy(dtype=float)
        for label, marker, color in [(0,"o",BLUE),(1,"^",AMBER)]:
            mask = yy == label
            ax_e.scatter(x[mask],pp[mask],s=7,marker=marker,color=color,alpha=.55,
                         edgecolor="white",linewidth=.18,rasterized=True)
        threshold = float(g.threshold.iloc[0])
        ax_e.plot([i-.23,i+.23],[threshold,threshold],color=colors[condition],lw=1.0,ls=(0,(2,1.5)))
    ax_e.set_xticks(range(3),[labels[c] for c in conditions],rotation=25,ha="right",rotation_mode="anchor",fontsize=5.3)
    ax_e.set_ylim(0,1); ax_e.set_ylabel("Predicted probability")
    ax_e.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,
                                markeredgecolor="white",label="MSS"),
                         Line2D([0],[0],marker="^",color="none",markerfacecolor=AMBER,
                                markeredgecolor="white",label="MSI")],
                loc="upper center",bbox_to_anchor=(.5,-.25),ncol=2,fontsize=5.5,handletextpad=.25)

    # F: five equal-count calibration bins for the same cohort and three systems.
    ax_f = fig.add_subplot(gs[1, 2]); axes.append(ax_f); panel(ax_f, "F"); clean(ax_f)
    curves = read_csv(data_dir,"rank_svm_gse13294_calibration")
    ax_f.plot([0,1],[0,1],color="#9BA4AA",lw=.7,ls=(0,(2,2)))
    for condition in conditions:
        g = curves.query("condition == @condition").sort_values("mean_probability")
        ax_f.plot(g.mean_probability,g.observed_fraction,color=colors[condition],
                  lw=1.0,label=labels[condition])
        for _, point in g.iterrows():
            ax_f.scatter(point.mean_probability,point.observed_fraction,
                         s=12 + 1.2*point.n,facecolor="none",edgecolor=colors[condition],
                         linewidth=.5,zorder=3)
    ax_f.set_xlim(0,1); ax_f.set_ylim(0,1)
    ax_f.set_xlabel("Predicted probability"); ax_f.set_ylabel("Observed MSI fraction")
    ax_f.legend(loc="upper center",bbox_to_anchor=(.5,-.25),ncol=1,fontsize=5.2,handletextpad=.25)
    fig.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=colors[c],
                               markeredgecolor="white",label=labels[c]) for c in conditions],
               loc="upper center",bbox_to_anchor=(.50,1.01),ncol=3,fontsize=5.7,
               handletextpad=.25,columnspacing=.6)
    save_figure(fig,out_dir,"Figure_5",audit_axes=axes,panel_ids=list("ABCDEF"),
                row_groups=[{"id":"top-row","panels":["A","B","C"]},
                            {"id":"bottom-row","panels":["D","E","F"]}],
                column_groups=[{"id":"left-column","panels":["A","D"]},
                               {"id":"middle-column","panels":["B","E"]},
                               {"id":"right-column","panels":["C","F"]}])


def supplement_1(data_dir: Path,out_dir: Path) -> None:
    curves=read_csv(data_dir,"calibration_curves").query(
        "design == 'TCGA_to_GEO' and model == 'elastic_net' and representation in ['fixed_log_expression','single_sample_rank']")
    fig,axes=plt.subplots(2,3,figsize=(7.18,4.65),gridspec_kw={"hspace":.58,"wspace":.42})
    for i,(ax,cohort) in enumerate(zip(axes.flat,COHORTS)):
        clean(ax); panel(ax,chr(65+i))
        ax.plot([0,1],[0,1],color="#A9B0B5",lw=.75,ls=(0,(2,2)))
        for rep in ["fixed_log_expression","single_sample_rank"]:
            g=curves.query("cohort == @cohort and representation == @rep").sort_values("predicted_probability")
            ax.plot(g.predicted_probability,g.smoothed_observed_probability,color=REP_COLORS[rep],lw=1.35,label=REP_NAMES[rep])
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel(f"{COHORT_SHORT[cohort]} predicted probability")
        ax.set_ylabel("Smoothed observed fraction")
    axes.flat[5].axis("off")
    axes.flat[0].legend(loc="upper left")
    active=[ax for ax in axes.flat[:5]]
    save_figure(fig,out_dir,"Figure_S1",audit_axes=active,panel_ids=list("ABCDE"),
                row_groups=[{"id":"top-row","panels":["A","B","C"]},
                            {"id":"bottom-row","panels":["D","E"]}],
                exemptions=[{"panels":["D","E"],"checks":["panel-width"],
                             "reason":"The final grid cell is intentionally empty."}])


def supplement_2(data_dir: Path,out_dir: Path) -> None:
    metrics=read_csv(data_dir,"metrics")
    base=metrics.query("design == 'TCGA_to_GEO' and model == 'svm_rbf' and representation == 'single_sample_rank'").set_index("cohort")
    shared=read_csv(data_dir,"fixed_feature_control_metrics").query(
        "design == 'TCGA_to_GEO' and model == 'svm_rbf' and representation == 'single_sample_rank'").set_index("cohort")
    fig,axes=plt.subplots(1,3,figsize=(7.18,2.45),gridspec_kw={"wspace":.38})
    specs=[("auroc","AUROC",(.45,1.02)),("balanced_accuracy","Balanced accuracy",(.45,1.02)),
           ("brier_skill","Brier skill",(-1.6,.8))]
    for j,(ax,(metric,label,xlim)) in enumerate(zip(axes,specs)):
        clean(ax,grid=True); panel(ax,chr(65+j))
        y=np.arange(len(COHORTS))[::-1]
        for yi,cohort in zip(y,COHORTS):
            a,b=base.loc[cohort,metric],shared.loc[cohort,metric]
            ax.plot([a,b],[yi,yi],color=LIGHT,lw=2)
            ax.scatter(a,yi,s=25,facecolor="white",edgecolor=FIXED,lw=.9,zorder=3)
            ax.scatter(b,yi,s=25,color=RANK,edgecolor="white",lw=.4,zorder=3)
        ax.set_xlim(*xlim); ax.set_xlabel(label)
        if j==0: ax.set_yticks(y,[COHORT_SHORT[c] for c in COHORTS])
        else: ax.set_yticks(y,[]); ax.tick_params(axis="y",length=0)
        if metric=="brier_skill": ax.axvline(0,color="#9BA4AA",lw=.75,ls=(0,(2,2)))
    handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor="white",markeredgecolor=FIXED,label="Specific panel"),
             Line2D([0],[0],marker="o",color="none",markerfacecolor=RANK,markeredgecolor=RANK,label="Shared panel")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.52,1.02),ncol=2)
    save_figure(fig,out_dir,"Figure_S4",audit_axes=list(axes),panel_ids=["A","B","C"],
                row_groups=[{"id":"metric-row","panels":["A","B","C"]}])


def supplement_3(data_dir: Path,source_data_dir: Path,out_dir: Path) -> None:
    cohorts=["TCGA_COAD",*COHORTS]
    rps=read_csv(source_data_dir,"rps11_sample_ranks").rename(columns={
        "rps11_input_value":"raw", "rps11_percentile_rank":"rank"})
    contrib=read_csv(data_dir,"support_vector_distance_contributions")
    fig,axes=plt.subplots(1,3,figsize=(7.18,3.0),gridspec_kw={"wspace":.50})
    for idx,(ax,col,ylabel) in enumerate([(axes[0],"raw","RPS11 input value"),(axes[1],"rank","Within-sample percentile rank")]):
        clean(ax); panel(ax,chr(65+idx))
        groups=[rps.query("cohort == @c")[col].to_numpy() for c in cohorts]
        vp=ax.violinplot(groups,positions=np.arange(6),showextrema=False,widths=.75)
        for body,c in zip(vp["bodies"],[COHORT_COLORS[c] for c in cohorts]):
            body.set_facecolor(c); body.set_edgecolor("none"); body.set_alpha(.45)
        med=[np.median(g) for g in groups]
        ax.scatter(np.arange(6),med,s=14,color=INK,zorder=3)
        ax.set_xticks(range(6),["TCGA",*[COHORT_SHORT[c] for c in COHORTS]],rotation=60,ha="right",rotation_mode="anchor")
        ax.set_ylabel(ylabel)
    ax=axes[2]; clean(ax); panel(ax,"C")
    agg=contrib.groupby("gene",as_index=False).agg(rank_sd=("discovery_scale","first"),
        distance_share=("fraction_total_squared_distance","mean"))
    ax.scatter(agg.rank_sd,agg.distance_share,s=10,color="#AEB6BB",alpha=.65,edgecolor="none",rasterized=True)
    rr=agg.query("gene == 'RPS11'").iloc[0]
    ax.scatter(rr.rank_sd,rr.distance_share,s=42,color=FAIL,edgecolor="white",lw=.5,zorder=3)
    ax.annotate("RPS11",(rr.rank_sd,rr.distance_share),xytext=(5,-9),textcoords="offset points",color=FAIL,fontsize=6.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.tick_params(labelsize=7.4)
    ax.set_xlabel("Training rank SD"); ax.set_ylabel("Distance contribution")
    save_figure(fig,out_dir,"Figure_S3",audit_axes=list(axes),panel_ids=["A","B","C"],
                row_groups=[{"id":"evidence-row","panels":["A","B","C"]}])


def supplement_4(data_dir: Path,out_dir: Path) -> None:
    t=read_csv(data_dir,"threshold_stability_summary").set_index("cohort").loc[COHORTS]
    fig,axes=plt.subplots(1,2,figsize=(5.0,2.55),gridspec_kw={"wspace":.55})
    ax=axes[0]; clean(ax,grid=True); panel(ax,"A")
    row=t.iloc[0]
    ax.plot([row.threshold_q025,row.threshold_q975],[0,0],color=BLUE,lw=2)
    ax.scatter(row.threshold_median,0,s=32,color=BLUE,zorder=3)
    ax.scatter(row.locked_threshold,0,s=32,facecolor="white",edgecolor=FAIL,lw=1.1,zorder=3)
    ax.set_yticks([]); ax.set_xlim(.1,1.0); ax.set_xlabel("Discovery threshold")
    handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,label="Bootstrap median"),
             Line2D([0],[0],marker="o",color="none",markerfacecolor="white",markeredgecolor=FAIL,label="Locked")]
    ax.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,-.48),ncol=1)
    ax=axes[1]; clean(ax,grid=True); panel(ax,"B")
    y=np.arange(5)[::-1]
    for yi,cohort in zip(y,COHORTS):
        row=t.loc[cohort]
        ax.plot([row.balanced_accuracy_q025,row.balanced_accuracy_q975],[yi,yi],color=BLUE,lw=2)
        ax.scatter(row.balanced_accuracy_median,yi,s=28,color=BLUE,zorder=3)
        ax.scatter(row.balanced_accuracy_at_locked,yi,s=28,facecolor="white",edgecolor=FAIL,lw=1.0,zorder=3)
    ax.set_yticks(y,[COHORT_SHORT[c] for c in COHORTS]); ax.set_xlim(.5,1.02)
    ax.set_xlabel("Balanced accuracy")
    save_figure(fig,out_dir,"Figure_S2",audit_axes=list(axes),panel_ids=["A","B"],
                row_groups=[{"id":"threshold-row","panels":["A","B"]}])


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--figure-source-data",type=Path,required=True,
                   help="Figure 1A source-data directory, including per-sample RPS11 ranks")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--nature-skills",type=Path,default=None,
                   help="Optional path to nature-skills for panel-alignment auditing")
    p.add_argument("--rebuild-figure-4",action="store_true",
                   help="Recreate Figure 4; skipped by default to preserve the selected final figure")
    args=p.parse_args()
    if args.nature_skills is not None:
        global require_matplotlib_panel_alignment
        audit_path=args.nature_skills/"skills"/"nature-figure"/"scripts"/"audit_panel_alignment.py"
        spec=importlib.util.spec_from_file_location("nature_panel_audit",audit_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load nature-skills auditor: {audit_path}")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        require_matplotlib_panel_alignment=module.require_matplotlib_panel_alignment
    figure_2(args.data,args.output)
    figure_3(args.data,args.output)
    if args.rebuild_figure_4:
        figure_4(args.data,args.figure_source_data,args.output)
    figure_5(args.data,args.output)
    supplement_1(args.data,args.output)
    supplement_2(args.data,args.output)
    supplement_3(args.data,args.figure_source_data,args.output)
    supplement_4(args.data,args.output)


if __name__=="__main__":
    main()
