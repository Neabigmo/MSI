"""Rebuild the MSI manuscript figure system as a coherent Nature-style visual argument."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import FormatStrFormatter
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
    _, primary, macro, tuning = primary_tables(data_dir)
    effects = read_csv(data_dir, "paired_effects")
    control = read_csv(data_dir, "fixed_feature_control_metrics")

    fig = plt.figure(figsize=(7.18, 4.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=.38, wspace=.62)

    ax_a = fig.add_subplot(gs[0, :]); ax = ax_a; panel(ax, "A"); clean(ax, grid=True)
    model_colors = {"elastic_net": BLUE, "svm_rbf": FAIL, "xgboost": SUCCESS}
    row_specs = [(rep, model) for rep in REPS for model in MODELS]
    row_y = np.arange(len(row_specs))[::-1]
    for yi, (rep, model) in zip(row_y, row_specs):
        dev_oof = float(tuning.loc[(rep, model)])
        geo_macro = float(macro.loc[(rep, model), "auroc"])
        color = model_colors[model]
        ax.plot([dev_oof, geo_macro], [yi, yi], color="#C7CDD1", lw=1.15, zorder=1)
        ax.scatter(dev_oof, yi, s=27, facecolor="white", edgecolor=color,
                   linewidth=.95, zorder=3)
        ax.scatter(geo_macro, yi, s=25, color=color, edgecolor="white",
                   linewidth=.35, zorder=4)
    ax.axvline(.5, color="#9BA4AA", lw=.7, ls=(0,(2,2)), zorder=0)
    ax.set_yticks(row_y, [f"{REP_NAMES[rep]} · {MODEL_NAMES[model]}" for rep, model in row_specs])
    ax.tick_params(axis="y", labelsize=6.0, length=0)
    ax.set_xlim(.45, 1.005); ax.set_ylim(-.6, len(row_specs)-.4)
    ax.set_xlabel("AUROC")
    ax.set_box_aspect(.34)
    fig.legend(handles=[
        Line2D([0],[0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=INK, label="Development OOF"),
        Line2D([0],[0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor="white", label="Five-GEO macro")],
        loc="upper right", bbox_to_anchor=(.985,.995), ncol=2, fontsize=5.8,
        handletextpad=.3, columnspacing=.8)

    ax_b = fig.add_subplot(gs[1, 0]); ax = ax_b; panel(ax, "B"); clean(ax, grid=True)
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

    ax_c = fig.add_subplot(gs[1, 1]); ax = ax_c; panel(ax, "C"); clean(ax, grid=True)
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
                row_groups=[{"id":"comparison-row","panels":["A"]},
                            {"id":"interpretation-row","panels":["B","C"]}],
                exemptions=[{"panels":["A"],"checks":["panel-width"],
                             "reason":"The paired development-to-external comparison spans the full row."}])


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
        ticks = np.array([-3, -1, -.1, 0, .1, 1, 3], dtype=float)
        ticks = ticks[np.abs(ticks) <= lim]
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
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
    c = concord.query("subset == 'top_decile'")
    ylabels = [COHORT_SHORT[q] for q in COHORTS]
    ypos = np.arange(len(COHORTS))[::-1]
    for yi, cohort in zip(ypos, COHORTS):
        for rep, offset, color in [("unadjusted", .10, FIXED), ("rank", -.10, RANK)]:
            val = c.query("cohort == @cohort and representation == @rep").direction_agreement
            if len(val):
                ax.scatter(float(val.iloc[0]), yi + offset, s=24, color=color,
                           edgecolor="white", linewidth=.35, zorder=3)
        a = float(c.query("cohort == @cohort and representation == 'unadjusted'").direction_agreement.iloc[0])
        b = float(c.query("cohort == @cohort and representation == 'rank'").direction_agreement.iloc[0])
        ax.plot([a,b],[yi+.10,yi-.10],color=LIGHT,lw=1.2,zorder=1)
    ax.set_yticks(ypos, ylabels)
    ax.set_xlim(.90,1.005); ax.set_xticks([.90,.95,1.0]); ax.set_ylim(-.6,len(COHORTS)-.4)
    ax.set_xlabel("Top-decile direction agreement")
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
    fit = read_csv(data_dir, "rank_svm_fit_summary").iloc[0]
    patient_distance = read_csv(data_dir, "support_vector_distance_patient")
    fig = plt.figure(figsize=(7.18, 4.75))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=.82, wspace=.78)
    cohorts = ["TCGA_COAD", *COHORTS]

    # A: RPS11 within-sample ranks, shown alongside the five external cohorts.
    rps = read_csv(source_data_dir, "rps11_sample_ranks").rename(
        columns={"rps11_percentile_rank": "rank"})
    ax_a = fig.add_subplot(gs[0, :2]); ax = ax_a; panel(ax, "A"); clean(ax)
    rank_groups = [rps.query("cohort == @c")["rank"].to_numpy() for c in cohorts]
    violin = ax.violinplot(rank_groups, positions=np.arange(len(cohorts)),
                           showextrema=False, widths=.76)
    for body, cohort in zip(violin["bodies"], cohorts):
        body.set_facecolor(COHORT_COLORS[cohort]); body.set_edgecolor("none"); body.set_alpha(.48)
    ax.scatter(np.arange(len(cohorts)), [np.median(g) for g in rank_groups],
               s=14, color=INK, zorder=3)
    ax.set_xticks(range(len(cohorts)), ["TCGA", *[COHORT_SHORT[c] for c in COHORTS]],
                  rotation=45, ha="right", rotation_mode="anchor", fontsize=5.1)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylim(0, 1.02); ax.set_ylabel("RPS11 percentile rank")

    # B: user-approved expanded probability view. Y values are read directly from
    # the saved predictions; deterministic horizontal offsets are used only to show samples.
    ax_b = fig.add_subplot(gs[0, 2:]); ax = ax_b; panel(ax, "B"); clean(ax)
    pred = predictions.query(
        "design == 'TCGA_to_GEO' and representation == 'single_sample_rank' and model == 'svm_rbf'").copy()
    thresholds = pred["threshold"].to_numpy(dtype=float)
    threshold = float(thresholds[np.isfinite(thresholds)][0])
    for i, cohort in enumerate(COHORTS):
        g = pred.query("cohort == @cohort").sort_values("sample_id")
        x = i + np.linspace(-.34, .34, len(g))
        y = g["probability"].to_numpy(dtype=float)
        labels = g["label"].to_numpy(dtype=int)
        for label, marker, color in [(0, "o", BLUE), (1, "^", AMBER)]:
            mask = labels == label
            if mask.any():
                ax.scatter(x[mask], y[mask], s=8, marker=marker, color=color, alpha=.58,
                           edgecolor="white", linewidth=.2, rasterized=True)
        ax.text(i, .035, f"n={len(g)}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=5.4, color=MUTED)
    ax.set_ylim(.211, .235)
    ax.set_yticks([.211, .217, .223, .229, .235])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xticks(range(5), [COHORT_SHORT[c] for c in COHORTS], rotation=34,
                  ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.set_ylabel("Predicted MSI probability"); ax.set_xlabel("External cohort")
    ax.text(.98, .96, f"Locked threshold = {threshold:.3f}\n(off displayed scale)",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.3, color=INK,
            bbox={"boxstyle":"square,pad=.22","facecolor":"white","edgecolor":LIGHT,"linewidth":.55})
    ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,
                              markeredgecolor="white",label="MSS"),
                       Line2D([0],[0],marker="^",color="none",markerfacecolor=AMBER,
                              markeredgecolor="white",label="MSI")],
              loc="upper left",frameon=False,ncol=2,fontsize=5.5,handletextpad=.25)
    ax.set_box_aspect(.55)

    # C: each patient's maximum kernel similarity to any fitted support vector.
    ax_c = fig.add_subplot(gs[1, :2]); ax = ax_c; panel(ax, "C"); clean(ax)
    gamma = float(fit.gamma)
    patient_distance["neglog10_max_similarity"] = (
        gamma * patient_distance["nearest_squared_distance"] / np.log(10.0))
    ypos = np.arange(len(COHORTS))[::-1]
    for yi, cohort in zip(ypos, COHORTS):
        g = patient_distance.query("cohort == @cohort").sort_values("sample_id")
        # The categorical-axis offset is visual only; every x value is the exact
        # transformed nearest-support-vector distance for that sample.
        yoff = ((np.arange(len(g)) % 11) / 10 - .5) * .22
        ax.scatter(g.neglog10_max_similarity, yi + yoff, s=6, color=COHORT_COLORS[cohort],
                   alpha=.43, edgecolor="none", rasterized=True)
    train_reference = -np.log10(float(fit.train_kernel_offdiag_mean))
    ax.axvline(train_reference, color=FAIL, lw=.9, ls=(0,(2,1.5)),
               label="Training mean off-diagonal K")
    ax.set_xscale("log"); ax.set_xlim(.1, 5000)
    ax.set_xticks([.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    ax.set_yticks(ypos, [COHORT_SHORT[c] for c in COHORTS])
    ax.set_xlabel("−log10(max RBF similarity)")
    ax.text(.04,.035,f"Training mean K = {float(fit.train_kernel_offdiag_mean):.3f}",
            transform=ax.transAxes,ha="left",va="bottom",fontsize=5.0,color=FAIL)

    # D: selected genes ordered by their mean share of external squared distance.
    ax_d = fig.add_subplot(gs[1, 2:4]); ax = ax_d; panel(ax, "D"); clean(ax, grid=True)
    gene_share = contrib.groupby("gene", as_index=False).agg(
        distance_share=("fraction_total_squared_distance", "mean"))
    ranked = gene_share.sort_values("distance_share", ascending=False).reset_index(drop=True)
    xpos = np.arange(1, len(ranked) + 1)
    share_pct = ranked.distance_share.to_numpy() * 100
    color = np.where(ranked.gene.eq("RPS11"), FAIL, "#B8C0C5")
    ax.scatter(xpos, share_pct, s=9, color=color, edgecolor="none", rasterized=True)
    rps_pos = int(ranked.index[ranked.gene.eq("RPS11")][0]) + 1
    ax.annotate("RPS11", (rps_pos, float(share_pct[rps_pos - 1])), xytext=(5, -10),
                textcoords="offset points", color=FAIL, fontsize=6.2, fontweight="bold")
    ax.set_yscale("log"); ax.set_xlabel("Genes, ranked by contribution")
    ax.set_ylabel("Mean distance contribution (%)")

    # E: intervention summaries from the latest saved refits. Thin ranges show
    # the five cohort estimates; filled markers show the corresponding macro mean.
    ax_e = fig.add_subplot(gs[1, 4:]); ax = ax_e; panel(ax, "E"); clean(ax, grid=True)
    variant_order = ["refit_reference", "drop_RPS11", "drop_CCDC68", "drop_ARNTL2", "scale_floor_0.01"]
    variant_names = {"refit_reference":"All features", "drop_RPS11":"Drop RPS11",
                     "drop_CCDC68":"Drop CCDC68", "drop_ARNTL2":"Drop ARNTL2",
                     "scale_floor_0.01":"SD floor 0.01"}
    metric_specs = [("auroc", "macro_auroc", BLUE, "o"),
                    ("balanced_accuracy", "macro_balanced_accuracy", AMBER, "s")]
    ybase = np.arange(len(variant_order))[::-1]
    for yi, variant in zip(ybase, variant_order):
        row = refits.query("variant == @variant").iloc[0]
        for offset, (metric, macro_col, color, marker) in zip([.10, -.10], metric_specs):
            values = np.array([float(row[f"{c}_{metric}"]) for c in COHORTS])
            ax.plot([values.min(), values.max()], [yi + offset, yi + offset],
                    color=color, alpha=.42, lw=1.5, zorder=1)
            ax.scatter(float(row[macro_col]), yi + offset, s=23, marker=marker,
                       color=color, edgecolor="white", linewidth=.35, zorder=3)
    ax.axvline(.5, color="#9BA4AA", lw=.7, ls=(0,(2,2)))
    ax.set_yticks(ybase, [variant_names[v] for v in variant_order], fontsize=5.1)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(.45, 1.005); ax.set_ylim(-.55, len(variant_order)-.45)
    ax.set_xlabel("External performance")
    ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,
                              markeredgecolor="white",label="AUROC"),
                       Line2D([0],[0],marker="s",color="none",markerfacecolor=AMBER,
                              markeredgecolor="white",label="Locked balanced accuracy")],
              loc="upper right",fontsize=5.0,handletextpad=.25)

    save_figure(fig, out_dir, "Figure_4", audit_axes=[ax_a, ax_b, ax_c, ax_d, ax_e],
                panel_ids=["A", "B", "C", "D", "E"],
                row_groups=[{"id":"probability-row","panels":["A","B"]},
                            {"id":"mechanism-row","panels":["C","D","E"]}],
                exemptions=[{"panels":["B"],"checks":["panel-width"],
                             "reason":"The expanded-scale probability panel spans four grid columns."}])


def update_rank_svm_calibration_csv(data_dir: Path) -> pd.DataFrame:
    """Rebuild Figure 5F bins from the saved patient-level predictions."""
    primary = read_csv(data_dir, "predictions").query(
        "design == 'TCGA_to_GEO' and cohort == 'GSE13294' and representation == 'single_sample_rank' and model == 'svm_rbf'")
    shared = read_csv(data_dir, "fixed_feature_control_predictions").query(
        "design == 'TCGA_to_GEO' and cohort == 'GSE13294' and representation == 'single_sample_rank' and model == 'svm_rbf' and feature_panel == 'full_discovery_fixed_200'")
    drop_rps11 = read_csv(data_dir, "rank_svm_controlled_refit_predictions").query(
        "variant == 'drop_RPS11' and cohort == 'GSE13294'")
    prediction_sets = {"primary": primary, "shared_panel": shared, "drop_RPS11": drop_rps11}
    rows = []
    for condition, frame in prediction_sets.items():
        probabilities = frame.probability.to_numpy(dtype=float)
        if len(probabilities) == 0:
            raise ValueError(f"No saved predictions available for calibration condition: {condition}")
        if np.ptp(probabilities) <= 1e-6:
            groups = [frame]
        else:
            edges = np.unique(np.quantile(probabilities, np.linspace(0, 1, 6)))
            if len(edges) <= 1:
                groups = [frame]
            else:
                bins = pd.cut(probabilities, bins=edges, labels=False, include_lowest=True)
                groups = [frame.iloc[np.flatnonzero(bins == b)] for b in sorted(pd.Series(bins).dropna().unique())]
        for bin_id, group in enumerate(groups):
            rows.append({
                "condition": condition,
                "cohort": "GSE13294",
                "bin": bin_id,
                "n": int(len(group)),
                "mean_probability": float(group.probability.mean()),
                "observed_fraction": float(group.label.mean()),
                "threshold": float(group.threshold.iloc[0]),
            })
    result = pd.DataFrame(rows)
    result.to_csv(data_dir / "rank_svm_gse13294_calibration.csv", index=False, float_format="%.10g")
    return result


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

    # E: jointly display discrimination and locked-threshold classification.
    ax_e = fig.add_subplot(gs[1, 1]); axes.append(ax_e); panel(ax_e, "E"); clean(ax_e)
    ax_e.plot([.45, 1.0], [.45, 1.0], color="#9BA4AA", lw=.7, ls=(0,(2,2)), zorder=0)
    for condition in conditions:
        sub = summary.query("condition == @condition")
        cohort_rows = sub.query("cohort != 'macro'")
        ax_e.scatter(cohort_rows.auroc, cohort_rows.balanced_accuracy, s=17,
                     color=colors[condition], alpha=.55, edgecolor="white",
                     linewidth=.3, zorder=2)
        macro_row = sub.query("cohort == 'macro'").iloc[0]
        ax_e.scatter(float(macro_row.auroc), float(macro_row.balanced_accuracy),
                     s=42, marker="D", color=colors[condition], edgecolor="white",
                     linewidth=.45, zorder=3)
    ax_e.set_xlim(.45, 1.0); ax_e.set_ylim(.45, 1.0); ax_e.set_box_aspect(1)
    ax_e.set_xlabel("AUROC"); ax_e.set_ylabel("Locked balanced accuracy")
    ax_e.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=INK,
                                markeredgecolor="white",label="Cohort"),
                         Line2D([0],[0],marker="D",color="none",markerfacecolor=INK,
                                markeredgecolor="white",label="Macro")],
                loc="upper left",fontsize=5.3,handletextpad=.3)

    # F: tied primary scores form one pooled calibration bin; variable scores
    # retain equal-frequency bins generated from the saved sample-level predictions.
    ax_f = fig.add_subplot(gs[1, 2]); axes.append(ax_f); panel(ax_f, "F"); clean(ax_f)
    curves = update_rank_svm_calibration_csv(data_dir)
    ax_f.plot([0,1],[0,1],color="#9BA4AA",lw=.7,ls=(0,(2,2)))
    for condition in conditions:
        g = curves.query("condition == @condition").sort_values("mean_probability")
        if len(g) > 1:
            ax_f.plot(g.mean_probability,g.observed_fraction,color=colors[condition],
                      lw=1.0,label=labels[condition])
        for _, point in g.iterrows():
            ax_f.scatter(point.mean_probability,point.observed_fraction,
                         s=12 + 1.2*point.n,facecolor="none",edgecolor=colors[condition],
                         linewidth=.5,zorder=3)
    ax_f.set_xlim(0,1); ax_f.set_ylim(0,1)
    ax_f.set_xlabel("Predicted probability"); ax_f.set_ylabel("Observed MSI fraction")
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
    predictions=read_csv(data_dir,"predictions").query(
        "design == 'TCGA_to_GEO' and model == 'elastic_net' and representation in ['fixed_log_expression','single_sample_rank']")
    fig,axes=plt.subplots(2,3,figsize=(7.18,4.65),gridspec_kw={"hspace":.58,"wspace":.42})
    for i,(ax,cohort) in enumerate(zip(axes.flat,COHORTS)):
        clean(ax); panel(ax,chr(65+i))
        ax.plot([0,1],[0,1],color="#A9B0B5",lw=.75,ls=(0,(2,2)))
        for rep in ["fixed_log_expression","single_sample_rank"]:
            g=curves.query("cohort == @cohort and representation == @rep").sort_values("predicted_probability")
            ax.plot(g.predicted_probability,g.smoothed_observed_probability,color=REP_COLORS[rep],lw=1.35,label=REP_NAMES[rep])
            scores=predictions.query("cohort == @cohort and representation == @rep").probability.to_numpy(dtype=float)
            rug_y=-.025 if rep=="fixed_log_expression" else -.050
            ax.plot(scores,np.full(len(scores),rug_y),linestyle="none",marker="|",markersize=2.5,
                    markeredgewidth=.45,color=REP_COLORS[rep],alpha=.24,
                    transform=ax.get_xaxis_transform(),clip_on=False,rasterized=True)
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


def supplement_3(data_dir: Path,source_data_dir: Path,out_dir: Path) -> None:
    original=read_csv(data_dir,"rank_svm_external_scores")
    counterfactual=read_csv(data_dir,"rank_svm_frozen_counterfactual").set_index("cohort").loc[COHORTS]
    patient_distance=read_csv(data_dir,"support_vector_distance_patient")
    gamma=float(read_csv(data_dir,"rank_svm_fit_summary").gamma.iloc[0])
    patient_distance["original_neglog10_kernel"]=(
        gamma*patient_distance.nearest_squared_distance/np.log(10.0))
    patient_distance["counterfactual_neglog10_kernel_same_sv"]=(
        gamma*patient_distance.nearest_squared_distance*(1-patient_distance.rps11_fraction)/np.log(10.0))
    original_summary=original.groupby("cohort").agg(
        decision_mean=("decision_score","mean"), decision_sd=("decision_score","std"),
        probability_mean=("probability","mean"), probability_sd=("probability","std"))
    auc=read_csv(data_dir,"rank_svm_scenario_metrics").query(
        "condition == 'primary' and cohort != 'macro'").set_index("cohort")

    fig,axes=plt.subplots(2,2,figsize=(7.18,4.55),gridspec_kw={"hspace":.48,"wspace":.34})
    fig.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,
                               markeredgecolor="white",label="Original"),
                        Line2D([0],[0],marker="s",color="none",markerfacecolor=AMBER,
                               markeredgecolor="white",label="RPS11 term removed")],
               loc="upper center",bbox_to_anchor=(.5,.99),ncol=2,fontsize=6.2,handletextpad=.35)
    ybase=np.arange(len(COHORTS))[::-1]
    ax=axes[0,0]; clean(ax,grid=True); panel(ax,"A")
    for yi,cohort in zip(ybase,COHORTS):
        group=patient_distance.query("cohort == @cohort")
        for yoff,column,color,marker in [
            (.11,"original_neglog10_kernel",BLUE,"o"),
            (-.11,"counterfactual_neglog10_kernel_same_sv",AMBER,"s")]:
            values=group[column].to_numpy(dtype=float)
            med=float(np.median(values)); lo,hi=np.quantile(values,[.025,.975])
            ax.errorbar(med,yi+yoff,xerr=[[med-lo],[hi-med]],fmt=marker,ms=3.0,
                        color=color,ecolor=color,capsize=1.3,lw=.75,zorder=3)
    ax.set_yticks(ybase,[COHORT_SHORT[c] for c in COHORTS])
    ax.set_ylim(-.55,len(COHORTS)-.45); ax.set_xlabel(r"$-\log_{10}$ RBF similarity")

    specs=[(axes[0,1],"B","decision_mean","decision_sd","counterfactual_decision_mean",
            "counterfactual_decision_sd","Decision score (mean ± SD)"),
           (axes[1,0],"C","probability_mean","probability_sd","counterfactual_probability_mean",
            "counterfactual_probability_sd","MSI probability (mean ± SD)")]
    for ax,letter,mean_col,sd_col,cf_mean,cf_sd,xlabel in specs:
        clean(ax,grid=True); panel(ax,letter)
        for yi,cohort in zip(ybase,COHORTS):
            old=original_summary.loc[cohort]
            new=counterfactual.loc[cohort]
            ax.errorbar(float(old[mean_col]),yi+.11,xerr=float(old[sd_col]),fmt="o",ms=3.2,
                        color=BLUE,ecolor=BLUE,capsize=1.5,lw=.8,zorder=3)
            ax.errorbar(float(new[cf_mean]),yi-.11,xerr=float(new[cf_sd]),fmt="s",ms=3.0,
                        color=AMBER,ecolor=AMBER,capsize=1.5,lw=.8,zorder=3)
        ax.set_yticks(ybase,[COHORT_SHORT[c] for c in COHORTS])
        ax.set_ylim(-.55,len(COHORTS)-.45); ax.set_xlabel(xlabel)
    axes[0,1].set_yticklabels([])
    all_score_bounds=[]
    for cohort in COHORTS:
        old=original_summary.loc[cohort]
        new=counterfactual.loc[cohort]
        all_score_bounds.extend([old.decision_mean-old.decision_sd,old.decision_mean+old.decision_sd,
                                 new.counterfactual_decision_mean-new.counterfactual_decision_sd,
                                 new.counterfactual_decision_mean+new.counterfactual_decision_sd])
    axes[0,1].set_xlim(min(all_score_bounds)-.08,max(all_score_bounds)+.08)
    axes[1,0].set_xlim(0,1.02)

    ax=axes[1,1]; clean(ax,grid=True); panel(ax,"D")
    for yi,cohort in zip(ybase,COHORTS):
        old_auc=float(auc.loc[cohort,"auroc"])
        new_auc=float(counterfactual.loc[cohort,"counterfactual_auroc"])
        ax.plot([old_auc,new_auc],[yi+.11,yi-.11],color=LIGHT,lw=1.1,zorder=1)
        ax.scatter(old_auc,yi+.11,s=18,color=BLUE,edgecolor="white",linewidth=.3,zorder=3)
        ax.scatter(new_auc,yi-.11,s=18,marker="s",color=AMBER,edgecolor="white",linewidth=.3,zorder=3)
    ax.axvline(.5,color="#9BA4AA",lw=.7,ls=(0,(2,2)))
    ax.set_yticks(ybase,[COHORT_SHORT[c] for c in COHORTS])
    ax.set_yticklabels([])
    ax.set_ylim(-.55,len(COHORTS)-.45); ax.set_xlim(0,1.02); ax.set_xlabel("AUROC")
    save_figure(fig,out_dir,"Figure_S3",audit_axes=list(axes.flat),panel_ids=["A","B","C","D"],
                row_groups=[{"id":"frozen-counterfactual-top","panels":["A","B"]},
                            {"id":"frozen-counterfactual-bottom","panels":["C","D"]}])


def supplement_4(data_dir: Path,out_dir: Path) -> None:
    t=read_csv(data_dir,"threshold_stability_summary").set_index("cohort").loc[COHORTS]
    draws=read_csv(data_dir,"threshold_stability_draws")
    fig,axes=plt.subplots(1,2,figsize=(5.0,2.55),gridspec_kw={"wspace":.55})
    ax=axes[0]; clean(ax,grid=True); panel(ax,"A")
    row=t.iloc[0]
    ax.hist(draws.threshold.to_numpy(dtype=float),bins=np.linspace(0,1,26),
            color=BLUE,alpha=.72,edgecolor="white",linewidth=.35)
    ax.axvline(row.threshold_median,color=INK,lw=1.1,label="Bootstrap median")
    ax.axvline(row.locked_threshold,color=FAIL,lw=1.1,ls=(0,(2,1.5)),label="Locked")
    ax.set_xlim(0,1); ax.set_xlabel("Discovery threshold"); ax.set_ylabel("Bootstrap draws")
    ax.legend(loc="upper right",fontsize=5.2,handlelength=1.2)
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
                   help="Directory containing per-sample RPS11 ranks")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    figure_2(args.data,args.output)
    figure_3(args.data,args.output)
    figure_4(args.data,args.figure_source_data,args.output)
    figure_5(args.data,args.output)
    supplement_1(args.data,args.output)
    supplement_3(args.data,args.figure_source_data,args.output)
    supplement_4(args.data,args.output)


if __name__=="__main__":
    main()
