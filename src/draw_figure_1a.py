"""Build a data-driven HTML/SVG overview figure from the saved MSI study files."""
from __future__ import annotations

import argparse
import base64
import html
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import cairosvg
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


W, H = 2400, 1160
COHORTS = ["TCGA_COAD", "GSE13294", "GSE13067", "GSE18088", "GSE26682", "GSE39084"]
GEO = COHORTS[1:]
# All six are present in the frozen 11,316-gene intersection used by the study.
GENES = ["MLH1", "MSH2", "MSH6", "RPS11", "TGFBR2", "ARNTL2"]
REPS = [
    ("fixed_log_expression", "Log expression"),
    ("target_cohort_adaptive_zscore", "Cohort z-score"),
    ("single_sample_rank", "Within-sample rank"),
]
MODELS = [
    ("elastic_net", "Elastic Net", "#8E3038", "circle"),
    ("svm_rbf", "RBF-SVM", "#4C5D68", "square"),
    ("xgboost", "XGBoost", "#234E70", "triangle"),
]
CLASS_COLORS = {"MSS": "#234E70", "MSI": "#9B2F32"}
INK = "#202326"
MUTED = "#5E6265"
RULE = "#A9AAAB"
PALE = "#ECEAE3"
PANEL_LOG = "#335C78"
PANEL_Z_NEG = "#315D7A"
PANEL_Z_ZERO = "#F4F0E6"
PANEL_Z_POS = "#9B2F32"
PANEL_RANK = "#9B2F32"
MODEL_COLORS = {"elastic_net": "#8E3038", "svm_rbf": "#4C5D68"}


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def mix_color(a: str, b: str, t: float) -> str:
    t = float(np.clip(t, 0, 1))
    aa = tuple(int(a[i:i+2], 16) for i in (1, 3, 5))
    bb = tuple(int(b[i:i+2], 16) for i in (1, 3, 5))
    cc = tuple(round(x + (y - x) * t) for x, y in zip(aa, bb))
    return "#" + "".join(f"{v:02x}" for v in cc)


def sequential(value: float, lo: float, hi: float, end: str) -> str:
    t = 0.5 if not np.isfinite(value) or hi <= lo else (value - lo) / (hi - lo)
    return mix_color("#F5F1E8", end, t)


def diverging(value: float, limit: float = 2.0) -> str:
    x = float(np.clip(value, -limit, limit)) / limit
    return mix_color(PANEL_Z_ZERO, PANEL_Z_NEG, -x) if x < 0 else mix_color(PANEL_Z_ZERO, PANEL_Z_POS, x)


def svg_text(x: float, y: float, text: object, size: float = 18,
             weight: str = "normal", fill: str = INK, anchor: str = "start",
             italic: bool = False, family: str = "Arial, Helvetica, sans-serif") -> str:
    style = "font-style:italic;" if italic else ""
    scale = 1.65 if size <= 16 else 1.35
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
            f'font-family="{family}" font-size="{size * scale:.2f}" font-weight="{weight}" '
            f'fill="{fill}" style="{style}">{esc(text)}</text>')


def svg_rotated_text(x: float, y: float, text: object, size: float = 13,
                     fill: str = MUTED) -> str:
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="middle" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="{size * 1.25:.2f}" '
            f'fill="{fill}" transform="rotate(-90 {x:.2f} {y:.2f})">{esc(text)}</text>')


def svg_line(x1: float, y1: float, x2: float, y2: float,
             color: str = RULE, width: float = 1.1, dash: str = "") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{extra}/>')


def svg_rect(x: float, y: float, w: float, h: float, fill: str,
             stroke: str = "none", width: float = 0.8) -> str:
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def svg_circle(x: float, y: float, radius: float, fill: str,
               stroke: str = "none", width: float = 0.7, opacity: float = 1) -> str:
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}" opacity="{opacity:.3f}"/>')


def svg_polygon(points: list[tuple[float, float]], fill: str,
                stroke: str = "none", width: float = 0.6, opacity: float = 1) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (f'<polygon points="{coords}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" opacity="{opacity:.3f}"/>')


def svg_path(points: list[tuple[float, float]], color: str, width: float = 1.8,
             dash: str = "", fill: str = "none", close: bool = False) -> str:
    if not points:
        return ""
    d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in points)
    if close:
        d += " Z"
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{extra}/>')


def load_labels(data_dir: Path, cohort: str) -> pd.Series:
    path = data_dir / f"{cohort}_labels.csv"
    frame = pd.read_csv(path, dtype=str)
    id_col = next((c for c in frame.columns if c.lower() in {"sample_id", "sample", "geo_accession"}), None)
    label_col = next((c for c in frame.columns if c.lower() in {"label", "msi_status", "outcome"}), None)
    if id_col is None or label_col is None:
        raise ValueError(f"Label file needs sample ID and label columns: {path.name}")
    labels = frame.set_index(id_col)[label_col].astype(str).str.upper()
    labels = labels.loc[labels.isin(["MSI", "MSS"])]
    if not labels.index.is_unique:
        raise ValueError(f"Duplicate sample IDs in {path.name}")
    return labels


def load_matrix(data_dir: Path, cohort: str) -> pd.DataFrame:
    path = data_dir / f"{cohort}_shared_expression.tsv"
    # Keep the first identifier column as text; numeric dtype applies only to
    # expression values after parsing.
    matrix = pd.read_csv(path, sep="\t", index_col=0, dtype={"sample_id": str})
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)
    if not matrix.index.is_unique or not matrix.columns.is_unique:
        raise ValueError(f"Expression matrix has duplicate identifiers: {path.name}")
    if matrix.shape[1] != 11316:
        raise ValueError(f"{cohort} has {matrix.shape[1]} genes, expected 11,316")
    if set(GENES) - set(matrix.columns):
        raise ValueError(f"{cohort} is missing one of the displayed genes")
    labels = load_labels(data_dir, cohort)
    missing = labels.index.difference(matrix.index)
    if len(missing):
        raise ValueError(f"{cohort} is missing {len(missing)} labelled expression rows")
    matrix = matrix.loc[labels.index]
    return matrix.astype(np.float64)


def choose_six(labels: pd.Series) -> list[str]:
    """Select three evenly spaced sorted IDs per class, independent of values."""
    chosen: list[str] = []
    for label in ["MSS", "MSI"]:
        ids = sorted(labels.index[labels.eq(label)].astype(str))
        if len(ids) < 3:
            raise ValueError(f"Need at least three {label} samples for a matrix thumbnail")
        positions = np.rint(np.linspace(0, len(ids) - 1, 3)).astype(int)
        if len(set(positions)) != 3:
            raise ValueError("The deterministic thumbnail rule did not yield unique samples")
        chosen.extend(ids[i] for i in positions)
    return chosen


def transform_matrix(matrix: pd.DataFrame, representation: str) -> pd.DataFrame:
    if representation == "fixed_log_expression":
        return matrix
    if representation == "target_cohort_adaptive_zscore":
        mean = matrix.mean(axis=0)
        sd = matrix.std(axis=0, ddof=0).mask(lambda x: x < 1e-6, 1.0)
        return (matrix - mean) / sd
    if representation == "single_sample_rank":
        return matrix.rank(axis=1, method="average", pct=True)
    raise ValueError(representation)


def source_summary(results_dir: Path) -> pd.DataFrame:
    manifest = pd.read_csv(results_dir / "cohort_manifest.csv")
    return manifest.set_index("cohort").loc[COHORTS].reset_index()


def build_auc_table(results_dir: Path) -> pd.DataFrame:
    metrics = pd.read_csv(results_dir / "metrics.csv")
    ext = metrics[(metrics.design == "TCGA_to_GEO") & metrics.cohort.isin(GEO) &
                  metrics.representation.isin([r for r, _ in REPS]) &
                  metrics.model.isin([m[0] for m in MODELS])]
    out = (ext.groupby(["representation", "model"], as_index=False)
           .agg(auroc=("auroc", "mean"), n_cohorts=("cohort", "nunique")))
    if len(out) != 9 or not (out.n_cohorts == 5).all():
        raise ValueError("Formal AUROC table must contain all nine pipelines and five GEO cohorts")
    return out


def sample_alias_map(data_dir: Path, cohorts: list[str]) -> tuple[pd.DataFrame, dict]:
    rows, aliases = [], {}
    for cohort in cohorts:
        labels = load_labels(data_dir, cohort)
        ordered = sorted(labels.index.astype(str))
        prefix = "T" if cohort == "TCGA_COAD" else cohort.replace("GSE", "G")
        for i, sample_id in enumerate(ordered, start=1):
            alias = f"{prefix}{i:03d}"
            aliases[(cohort, sample_id)] = alias
            rows.append({"sample_alias": alias, "cohort": cohort,
                         "source_sample_id": sample_id, "label": labels.loc[sample_id]})
    return pd.DataFrame(rows), aliases


def build_pca(data_dir: Path, results_dir: Path, source_aliases: dict) -> tuple[pd.DataFrame, list[str]]:
    panel = pd.read_csv(results_dir / "fixed_feature_control_panel.csv")
    genes = (panel.loc[panel.panel_id.eq("full_discovery"), "gene"]
             .drop_duplicates().astype(str).tolist())
    if len(genes) != 200:
        raise ValueError(f"The common visualization panel must contain 200 genes, got {len(genes)}")
    labels = {c: load_labels(data_dir, c) for c in COHORTS}
    matrices = {c: load_matrix(data_dir, c) for c in COHORTS}
    rows = []
    for rep, _ in REPS:
        train_raw = transform_matrix(matrices["TCGA_COAD"], rep)
        train = train_raw.loc[:, genes]
        scale = StandardScaler().fit(train)
        train_scaled = scale.transform(train)
        pca = PCA(n_components=2, svd_solver="full").fit(train_scaled)
        transformed = [("TCGA_COAD", train_scaled, train.index)]
        for cohort in GEO:
            ext_raw = transform_matrix(matrices[cohort], rep).loc[:, genes]
            ext_scaled = scale.transform(ext_raw)
            transformed.append((cohort, ext_scaled, ext_raw.index))
        for cohort, values, sample_ids in transformed:
            xy = pca.transform(values)
            for sample_id, (pc1, pc2) in zip(sample_ids, xy):
                rows.append({
                    "representation": rep,
                    "cohort": cohort,
                    "sample_alias": source_aliases[(cohort, str(sample_id))],
                    "label": labels[cohort].loc[str(sample_id)],
                    "pc1": float(pc1), "pc2": float(pc2),
                    "pc1_variance_pct": float(pca.explained_variance_ratio_[0] * 100),
                    "pc2_variance_pct": float(pca.explained_variance_ratio_[1] * 100),
                    "panel": "fixed 200-gene panel selected from TCGA log expression",
                    "display_scaler": "StandardScaler fitted on TCGA",
                })
    return pd.DataFrame(rows), genes


def selected_prediction_sets(results_dir: Path) -> tuple[dict, dict]:
    predictions = pd.read_csv(results_dir / "predictions.csv")
    selected = predictions[
        (predictions.design == "TCGA_to_GEO") &
        (predictions.cohort == "GSE13294") &
        (predictions.representation == "single_sample_rank") &
        (predictions.model.isin(["elastic_net", "svm_rbf"]))
    ].copy()
    if set(selected.model) != {"elastic_net", "svm_rbf"}:
        raise ValueError("Expected rank Elastic Net and rank-SVM predictions for GSE13294")
    frames = {m: selected[selected.model.eq(m)].sort_values("sample_id").copy()
              for m in ["elastic_net", "svm_rbf"]}
    # The consolidated metrics export rounded the nearly constant RBF-SVM
    # probabilities to a single value. Restore the full-precision saved scores
    # from the formal diagnostic output before plotting or calculating ROC.
    exact_path = results_dir / "rank_svm_external_scores.csv"
    if exact_path.exists():
        exact = pd.read_csv(exact_path)
        exact = exact[exact.cohort.eq("GSE13294")][["sample_id", "probability"]]
        frames["svm_rbf"] = (frames["svm_rbf"].drop(columns="probability")
                             .merge(exact, on="sample_id", how="left", validate="one_to_one"))
        if frames["svm_rbf"].probability.isna().any():
            raise ValueError("Full-precision rank-SVM scores do not cover all GSE13294 samples")
    if any(len(x) != 155 or x.sample_id.duplicated().any() for x in frames.values()):
        raise ValueError("GSE13294 must contain 155 unique external predictions per model")
    for model, frame in frames.items():
        if frame.label.nunique() != 2 or frame.threshold.nunique() != 1:
            raise ValueError(f"Invalid labels or non-locked thresholds for {model}")
    return selected, frames


def calibration_bins(prediction: pd.DataFrame, model: str) -> pd.DataFrame:
    p = prediction.probability.to_numpy(float)
    y = prediction.label.to_numpy(int)
    span = float(np.ptp(p))
    if span < 1e-6:
        groups = [np.arange(len(p))]
    else:
        order = np.argsort(p, kind="mergesort")
        groups = [g for g in np.array_split(order, min(5, len(p))) if len(g)]
    rows = []
    for i, ids in enumerate(groups, start=1):
        rows.append({
            "model": model, "bin": i, "n": int(len(ids)),
            "mean_predicted": float(p[ids].mean()),
            "observed_msi_fraction": float(y[ids].mean()),
            "score_min": float(p[ids].min()), "score_max": float(p[ids].max()),
            "binning": "single pooled point for near-constant scores" if span < 1e-6 else "five equal-count bins",
        })
    return pd.DataFrame(rows)


def draw_heatmap(parts: list[str], x: float, y: float, cell_w: float, cell_h: float,
                 values: np.ndarray, genes: list[str], aliases: list[str],
                 labels: list[str], mode: str, matrix_caption: str,
                 font_size: float = 14) -> None:
    if matrix_caption:
        parts.append(svg_text(x, y, matrix_caption, 16, "bold"))
    left = x + 72
    top = y + 27
    for j, alias in enumerate(aliases):
        cx = left + j * cell_w + cell_w / 2
        parts.append(svg_text(cx, top, alias, 12.5, fill=MUTED, anchor="middle"))
        parts.append(svg_rect(left + j * cell_w, top + 5, cell_w, 7,
                              CLASS_COLORS[labels[j]], stroke="white", width=.35))
    body_y = top + 14
    if mode == "log":
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    elif mode == "z":
        lo, hi = -2.0, 2.0
    else:
        lo, hi = 0.0, 1.0
    for i, gene in enumerate(genes):
        cy = body_y + i * cell_h
        parts.append(svg_text(x + 66, cy + cell_h * .72, gene, font_size, fill=INK, anchor="end"))
        for j in range(values.shape[1]):
            value = float(values[i, j])
            color = (sequential(value, lo, hi, PANEL_LOG) if mode == "log" else
                     diverging(value) if mode == "z" else
                     sequential(value, 0, 1, PANEL_RANK))
            parts.append(svg_rect(left + j * cell_w, cy, cell_w, cell_h,
                                  color, stroke="#FFFFFF", width=.7))
    parts.append(svg_rect(left, body_y, values.shape[1] * cell_w,
                          values.shape[0] * cell_h, "none", stroke="#676A6C", width=.8))


def draw_heatmap_legend(parts: list[str], x: float, y: float, width: float,
                        mode: str, values: np.ndarray) -> None:
    steps = 32
    for i in range(steps):
        t = i / (steps - 1)
        if mode == "log":
            color = mix_color("#F5F1E8", PANEL_LOG, t)
        elif mode == "z":
            color = diverging(-2 + 4*t)
        else:
            color = mix_color("#F5F1E8", PANEL_RANK, t)
        parts.append(svg_rect(x + width * i / steps, y, width / steps + .2, 7, color))
    if mode == "log":
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
        parts.append(svg_text(x, y + 22, f"{lo:.1f}", 12, fill=MUTED))
        parts.append(svg_text(x + width, y + 22, f"{hi:.1f}", 12, fill=MUTED, anchor="end"))
    elif mode == "z":
        parts.append(svg_text(x, y + 22, "−2", 12, fill=MUTED))
        parts.append(svg_text(x + width/2, y + 22, "0", 12, fill=MUTED, anchor="middle"))
        parts.append(svg_text(x + width, y + 22, "+2", 12, fill=MUTED, anchor="end"))
    else:
        parts.append(svg_text(x, y + 22, "0", 12, fill=MUTED))
        parts.append(svg_text(x + width, y + 22, "1", 12, fill=MUTED, anchor="end"))


def draw_pca_panel(parts: list[str], data: pd.DataFrame, representation: str,
                   x: float, y: float, title: str) -> None:
    g = data[data.representation.eq(representation)]
    panel_w, panel_h = 188, 225
    plot_x, plot_y = x + 28, y + 43
    plot_w, plot_h = panel_w - 39, 142
    parts.append(svg_text(x + panel_w/2, y + 19, title, 14.2, "bold", anchor="middle"))
    xlo, xhi = float(g.pc1.min()), float(g.pc1.max())
    ylo, yhi = float(g.pc2.min()), float(g.pc2.max())
    dx = max((xhi-xlo)*.06, 1e-6); dy = max((yhi-ylo)*.06, 1e-6)
    xlo -= dx; xhi += dx; ylo -= dy; yhi += dy
    for tick in [0.0, .5, 1.0]:
        yy = plot_y + plot_h * (1-tick)
        parts.append(svg_line(plot_x, yy, plot_x + plot_w, yy, "#E1DFD8", .55))
    parts.append(svg_line(plot_x, plot_y, plot_x, plot_y+plot_h, INK, 1.0))
    parts.append(svg_line(plot_x, plot_y+plot_h, plot_x+plot_w, plot_y+plot_h, INK, 1.0))
    for _, row in g.iterrows():
        px = plot_x + (row.pc1 - xlo)/(xhi-xlo)*plot_w
        py = plot_y + plot_h - (row.pc2-ylo)/(yhi-ylo)*plot_h
        color = CLASS_COLORS[row.label]
        if row.cohort == "TCGA_COAD":
            parts.append(svg_circle(px, py, 1.9, color, opacity=.58))
        else:
            parts.append(svg_polygon([(px, py-2.3), (px-2.1, py+1.8), (px+2.1, py+1.8)],
                                     "white", stroke=color, width=.75, opacity=.82))
    row0 = g.iloc[0]
    parts.append(svg_text(plot_x + plot_w/2, plot_y+plot_h+29,
                          f"PC1 {row0.pc1_variance_pct:.1f}%", 11.8, fill=MUTED, anchor="middle"))
    parts.append(svg_rotated_text(x + 12, plot_y + plot_h/2,
                                  f"PC2 {row0.pc2_variance_pct:.1f}%", 10.8))


def draw_roc(parts: list[str], pred: dict, x: float, y: float, w: float, h: float) -> dict:
    ax_x, ax_y, ax_w, ax_h = x, y, w, h
    parts.append(svg_line(ax_x, ax_y, ax_x, ax_y+ax_h, INK, 1.1))
    parts.append(svg_line(ax_x, ax_y+ax_h, ax_x+ax_w, ax_y+ax_h, INK, 1.1))
    for tick in [0, .5, 1]:
        xx = ax_x + tick*ax_w
        yy = ax_y + ax_h - tick*ax_h
        parts.append(svg_line(xx, ax_y+ax_h, xx, ax_y+ax_h+4, INK, .8))
        parts.append(svg_text(xx, ax_y+ax_h+17, f"{tick:.1f}", 12, fill=MUTED, anchor="middle"))
        parts.append(svg_line(ax_x-4, yy, ax_x, yy, INK, .8))
        parts.append(svg_text(ax_x-7, yy+4, f"{tick:.1f}", 12, fill=MUTED, anchor="end"))
    parts.append(svg_line(ax_x, ax_y+ax_h, ax_x+ax_w, ax_y, "#86898B", 1.0, "5 4"))
    out = {}
    for model in ["elastic_net", "svm_rbf"]:
        frame = pred[model]
        ytrue = frame.label.to_numpy(int)
        score = frame.probability.to_numpy(float)
        fpr, tpr, _ = roc_curve(ytrue, score)
        points = [(ax_x + float(a)*ax_w, ax_y+ax_h-float(b)*ax_h)
                  for a, b in zip(fpr, tpr)]
        color = MODEL_COLORS[model]
        parts.append(svg_path(points, color, 2.0))
        out[model] = float(roc_auc_score(ytrue, score))
    parts.append(svg_text(ax_x+ax_w/2, ax_y+ax_h+34, "1 − specificity", 14, fill=MUTED, anchor="middle"))
    parts.append(svg_rotated_text(ax_x-24, ax_y+ax_h/2, "Sensitivity", 12.5))
    return out


def draw_calibration(parts: list[str], bins: pd.DataFrame,
                     x: float, y: float, w: float, h: float) -> None:
    parts.append(svg_line(x, y, x, y+h, INK, 1.1))
    parts.append(svg_line(x, y+h, x+w, y+h, INK, 1.1))
    for tick in [0, .5, 1]:
        xx = x + tick*w; yy = y+h-tick*h
        parts.append(svg_line(xx, y+h, xx, y+h+4, INK, .8))
        parts.append(svg_text(xx, y+h+17, f"{tick:.1f}", 12, fill=MUTED, anchor="middle"))
        parts.append(svg_line(x-4, yy, x, yy, INK, .8))
        parts.append(svg_text(x-7, yy+4, f"{tick:.1f}", 12, fill=MUTED, anchor="end"))
    parts.append(svg_line(x, y+h, x+w, y, "#86898B", 1.0, "5 4"))
    for model in ["elastic_net", "svm_rbf"]:
        g = bins[bins.model.eq(model)].sort_values("mean_predicted")
        pts = [(x+float(row.mean_predicted)*w,
                y+h-float(row.observed_msi_fraction)*h) for row in g.itertuples()]
        color = MODEL_COLORS[model]
        if len(pts) > 1:
            parts.append(svg_path(pts, color, 1.7))
        for point, (_, row) in zip(pts, g.iterrows()):
            parts.append(svg_circle(point[0], point[1], 4.0, color, stroke="white", width=.7))
    parts.append(svg_text(x+w/2, y+h+34, "Mean predicted probability", 13.5,
                          fill=MUTED, anchor="middle"))
    parts.append(svg_rotated_text(x-24, y+h/2, "Observed MSI fraction", 12.2))


def draw_ordered_probability(parts: list[str], frame: pd.DataFrame, model: str,
                             threshold: float, x: float, y: float, w: float, h: float,
                             title_label: str | None = None) -> None:
    label = "Rank Elastic Net" if model == "elastic_net" else "Rank-SVM"
    label = title_label or label
    color = MODEL_COLORS[model]
    probability = frame.probability.to_numpy(float)
    span = float(np.ptp(probability))
    expanded = model == "svm_rbf" and span < 1e-5
    title = f"{label}  ·  t = {threshold:.3f}"
    parts.append(svg_text(x, y-12, title, 14, "bold", fill=color))
    px, py, pw, ph = x+36, y, w-43, h
    if expanded:
        lo = float(probability.min())
        hi = float(probability.max())
        if span == 0:
            # Exact ties in this cohort: keep every point at its observed value
            # and use a readable local axis rather than inventing variation.
            ylo, yhi = .211, .235
            ticks = [.211, .223, .235]
            tick_labels = [f"{v:.3f}" for v in ticks]
        else:
            pad = max(span*.18, 2e-9)
            ylo, yhi = lo-pad, hi+pad
            ticks = np.linspace(lo, hi, 3)
            tick_labels = [f"{v:.8f}" for v in ticks]
    else:
        ylo, yhi = 0.0, 1.0
        ticks = [0.0, .5, 1.0]
        tick_labels = [f"{v:.1f}" for v in ticks]
    for tick, tick_label in zip(ticks, tick_labels):
        yy = py+ph*(1-(float(tick)-ylo)/(yhi-ylo))
        parts.append(svg_line(px, yy, px+pw, yy, "#E1DFD8", .7))
        parts.append(svg_text(px-7, yy+4, tick_label, 11.5, fill=MUTED, anchor="end"))
    if ylo <= threshold <= yhi:
        thresh_y = py+ph*(1-(threshold-ylo)/(yhi-ylo))
        parts.append(svg_line(px, thresh_y, px+pw, thresh_y, color, 1.0, "4 3"))
    g = frame.sort_values(["probability", "sample_id"], kind="mergesort")
    if len(g) > 1:
        points = [(px+i/(len(g)-1)*pw,
                   py+ph*(1-(float(row.probability)-ylo)/(yhi-ylo)))
                  for i, row in enumerate(g.itertuples())]
        parts.append(svg_path(points, color, 1.0))
    n = len(g)
    for i, row in enumerate(g.itertuples()):
        xx = px+(i/(n-1) if n > 1 else .5)*pw
        yy = py+ph*(1-(float(row.probability)-ylo)/(yhi-ylo))
        parts.append(svg_circle(xx, yy, 2.35, CLASS_COLORS["MSI" if int(row.label) == 1 else "MSS"],
                                stroke="white", width=.35, opacity=.83))
    parts.append(svg_line(px, py+ph, px+pw, py+ph, INK, 1.0))
    parts.append(svg_text(px+pw/2, py+ph+23, "Patients ordered by score", 11.0,
                          fill=MUTED, anchor="middle"))


def build_figure(data_dir: Path, results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    source_data = out_dir / "figure_1a_source_data"
    source_data.mkdir(parents=True, exist_ok=True)
    manifest = source_summary(results_dir)
    matrices = {c: load_matrix(data_dir, c) for c in COHORTS}
    labels = {c: load_labels(data_dir, c) for c in COHORTS}
    selected = {c: choose_six(labels[c]) for c in ["TCGA_COAD", "GSE13294"]}
    rps11_rows = []
    for cohort in COHORTS:
        ranks = matrices[cohort].rank(axis=1, method="average", pct=True)["RPS11"]
        for sample_id, value in ranks.items():
            rps11_rows.append({"cohort": cohort, "sample_id": str(sample_id),
                               "label": labels[cohort].loc[sample_id],
                               "rps11_input_value": float(matrices[cohort].loc[sample_id, "RPS11"]),
                               "rps11_percentile_rank": float(value)})
    pd.DataFrame(rps11_rows).to_csv(source_data / "rps11_sample_ranks.csv", index=False)

    # These diagnostic slides belong to the same TCGA cases as S1 (MSS) and
    # S4 (MSI) in the selected RNA-seq heatmap. The slide and RNA aliquots are
    # distinct materials linked by their patient-level TCGA case identifier.
    histology_dir = source_data / "histology"
    slide_specs = {
        "MSS": {"sample_id": "TCGA-A6-2671-01A", "case_id": "TCGA-A6-2671",
                "file_id": "e45b588f-c7db-4cea-a78c-bfecd1a46da6",
                "asset": "TCGA-A6-2671_MSS_display.png", "alias": "S1",
                "tile_y": 0, "crop_xyxy": "20,15,445,395"},
        "MSI": {"sample_id": "TCGA-A6-2672-01A", "case_id": "TCGA-A6-2672",
                "file_id": "39a4f424-780f-44fe-8d60-1e2ffe8ce6c6",
                "asset": "TCGA-A6-2672_MSI_display.png", "alias": "S4",
                "tile_y": 0, "crop_xyxy": "18,8,445,398"},
    }
    expected_aliases = {"MSS": selected["TCGA_COAD"][0], "MSI": selected["TCGA_COAD"][3]}
    for status, spec in slide_specs.items():
        if expected_aliases[status] != spec["sample_id"]:
            raise ValueError(f"The selected {status} expression sample no longer matches its documented TCGA slide case")
        if labels["TCGA_COAD"].loc[spec["sample_id"]] != status:
            raise ValueError(f"TCGA label mismatch for documented {status} slide")
        if not (histology_dir / spec["asset"]).exists():
            raise FileNotFoundError(f"Required GDC slide crop is missing: {spec['asset']}")
    histology_rows = []
    for status, spec in slide_specs.items():
        histology_rows.append({
            "status": status, "rna_sample_id": spec["sample_id"],
            "sample_alias": spec["alias"], "case_id": spec["case_id"],
            "gdc_slide_file_id": spec["file_id"],
            "tile_url": f"https://portal.gdc.cancer.gov/auth/api/v0/tile/{spec['file_id']}?level=11&x=0&y={spec['tile_y']}",
            "tile_level": 11, "tile_x": 0, "tile_y": spec["tile_y"],
            "crop_xyxy": spec["crop_xyxy"], "image_asset": spec["asset"],
            "interpretation": "illustrative diagnostic-slide crop; not a model input",
        })
    pd.DataFrame(histology_rows).to_csv(source_data / "histology_samples.csv", index=False)

    if (results_dir / "rank_svm_external_scores.csv").exists():
        shutil.copy2(results_dir / "rank_svm_external_scores.csv", source_data / "rank_svm_external_scores.csv")
    selection_rows = []
    for cohort, ids in selected.items():
        for i, sample_id in enumerate(ids, start=1):
            selection_rows.append({
                "cohort": cohort, "sample_alias": f"S{i}",
                "source_sample_id": sample_id, "label": labels[cohort].loc[sample_id],
                "selection_rule": "evenly spaced source IDs within class after lexical sorting; 3 MSI and 3 MSS",
            })
    pd.DataFrame(selection_rows).to_csv(source_data / "selected_samples.csv", index=False)

    # Transform complete cohort matrices first; then display the same six
    # genes and six GSE13294 samples in each representation.
    central = {}
    geo_matrix = matrices["GSE13294"]
    for rep, _ in REPS:
        transformed = transform_matrix(geo_matrix, rep)
        central[rep] = transformed.loc[selected["GSE13294"], GENES].T.to_numpy(float)
    matrix_rows = []
    for cohort, ids in selected.items():
        for i, sample_id in enumerate(ids, start=1):
            for gene in GENES:
                matrix_rows.append({
                    "cohort": cohort, "sample_alias": f"S{i}", "source_sample_id": sample_id,
                    "label": labels[cohort].loc[sample_id], "representation": "processed expression",
                    "gene": gene, "value": float(matrices[cohort].loc[sample_id, gene]),
                })
    for rep, _ in REPS:
        for i, sample_id in enumerate(selected["GSE13294"], start=1):
            for gene_i, gene in enumerate(GENES):
                matrix_rows.append({
                    "cohort": "GSE13294", "sample_alias": f"S{i}", "source_sample_id": sample_id,
                    "label": labels["GSE13294"].loc[sample_id], "representation": rep,
                    "gene": gene, "value": float(central[rep][gene_i, i-1]),
                })
    pd.DataFrame(matrix_rows).to_csv(source_data / "matrix_display_values.csv", index=False)

    aliases_frame, source_aliases = sample_alias_map(data_dir, COHORTS)
    aliases_frame.to_csv(source_data / "sample_aliases.csv", index=False)
    pca, pca_genes = build_pca(data_dir, results_dir, source_aliases)
    pca.to_csv(source_data / "pca_coordinates.csv", index=False)
    auc = build_auc_table(results_dir)
    auc.to_csv(source_data / "formal_external_macro_auroc.csv", index=False)
    _, pred = selected_prediction_sets(results_dir)
    roc_rows, prediction_rows, calibration_frames = [], [], []
    for model, frame in pred.items():
        y = frame.label.to_numpy(int)
        p = frame.probability.to_numpy(float)
        fpr, tpr, thresholds = roc_curve(y, p)
        auc_value = roc_auc_score(y, p)
        for a, b, t in zip(fpr, tpr, thresholds):
            roc_rows.append({"model": model, "cohort": "GSE13294", "representation": "single_sample_rank",
                             "fpr": float(a), "tpr": float(b), "roc_threshold": float(t), "auroc": float(auc_value)})
        calibration_frames.append(calibration_bins(frame, model))
        for i, row in enumerate(frame.sort_values("sample_id").itertuples(), start=1):
            prediction_rows.append({
                "sample_alias": f"GSE13294_{i:03d}", "source_sample_id": row.sample_id,
                "cohort": "GSE13294", "representation": "single_sample_rank", "model": model,
                "label": int(row.label), "probability": float(row.probability),
                "locked_threshold": float(row.threshold), "locked_prediction": int(row.probability >= row.threshold),
            })
    pd.DataFrame(roc_rows).to_csv(source_data / "roc_points.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(source_data / "external_predictions.csv", index=False)
    calib = pd.concat(calibration_frames, ignore_index=True)
    calib.to_csv(source_data / "calibration_bins.csv", index=False)

    def image_uri(path: Path) -> str:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="190mm" height="{190*H/W:.2f}mm" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
        '<title id="title">Study overview: cross-cohort transcriptomic MSI classification</title>',
        '<desc id="desc">Matched public TCGA diagnostic-slide crops, real cohort expression matrices, three full-matrix representations, TCGA-fitted PCA projections, nine formal model results, and patient-level external prediction assessments.</desc>',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#53585B"/></marker></defs>',
        svg_rect(0, 0, W, H, "white"), svg_text(12, 42, "A", 28, "bold"),
    ]
    regions = [(25, 475, "Cohorts, same task"),
               (495, 985, "Three views of expression"),
               (1005, 1760, "Feature space × learner"),
               (1780, 2375, "External prediction")]
    for x0, x1, title in regions:
        parts.append(svg_text((x0+x1)/2, 54, title, 21.5, "bold", anchor="middle"))
        parts.append(svg_line(x0, 78, x1, 78, INK, 1.1))
    for x in [485, 995, 1770]:
        parts.append(svg_line(x, 96, x, H-28, "#C9C8C2", .7))
    # Small arrows keep the left-to-right data flow visible without crossing plots.
    for x in [486, 996, 1771]:
        parts.append(f'<line x1="{x-6}" y1="648" x2="{x+6}" y2="648" stroke="#53585B" stroke-width="1.2" marker-end="url(#arrow)"/>')

    # 1. Real histology from GDC slides of the selected TCGA cases.
    tcga = manifest.set_index("cohort").loc["TCGA_COAD"]
    image_specs = [
        ("MSI", "S4", 50, slide_specs["MSI"]),
        ("MSS", "S1", 270, slide_specs["MSS"]),
    ]
    for status, alias, x, spec in image_specs:
        uri = image_uri(histology_dir / spec["asset"])
        parts.append(f'<image x="{x}" y="112" width="170" height="155" href="{uri}" preserveAspectRatio="xMidYMid slice"><title>{status} diagnostic-slide crop from TCGA case {spec["case_id"]}</title></image>')
        parts.append(svg_rect(x, 112, 170, 155, "none", stroke="#777A7B", width=.8))
        parts.append(svg_text(x+85, 292, f"{status}  ·  {alias}", 16.5, "bold", anchor="middle"))

    parts.append(svg_text(45, 338, "TCGA-COAD  ·  RNA-seq", 17, "bold"))
    parts.append(svg_text(458, 338, f"n={int(tcga.n)}", 16, "bold", anchor="end"))
    parts.append(svg_text(45, 360, f"{int(tcga.msi)} MSI  ·  {int(tcga.mss)} MSS", 13.5, fill=MUTED))
    bar_x, bar_y, bar_w, bar_h = 45, 371, 405, 11
    parts.append(svg_rect(bar_x, bar_y, bar_w*tcga.mss/tcga.n, bar_h, CLASS_COLORS["MSS"]))
    parts.append(svg_rect(bar_x+bar_w*tcga.mss/tcga.n, bar_y,
                          bar_w*tcga.msi/tcga.n, bar_h, CLASS_COLORS["MSI"]))
    geo_total = manifest[manifest.cohort.isin(GEO)][["n", "msi", "mss"]].sum()
    parts.append(svg_text(45, 418, "GEO cohorts  ·  microarray", 16, "bold"))
    parts.append(svg_text(458, 418, f"n={int(geo_total.n)}", 15.5, "bold", anchor="end"))
    parts.append(svg_text(45, 440, f"{int(geo_total.msi)} MSI  ·  {int(geo_total.mss)} MSS", 13.5, fill=MUTED))
    bar_y = 451
    parts.append(svg_rect(bar_x, bar_y, bar_w*geo_total.mss/geo_total.n, bar_h, CLASS_COLORS["MSS"]))
    parts.append(svg_rect(bar_x+bar_w*geo_total.mss/geo_total.n, bar_y,
                          bar_w*geo_total.msi/geo_total.n, bar_h, CLASS_COLORS["MSI"]))
    y0 = 493
    for i, row in enumerate(manifest[manifest.cohort.isin(GEO)].itertuples()):
        yy = y0 + i*23
        parts.append(svg_text(45, yy, row.cohort, 13.2, fill=INK))
        parts.append(svg_text(458, yy, f"n={int(row.n)}  ·  {int(row.msi)}/{int(row.mss)}", 13.2,
                              fill=MUTED, anchor="end"))
    parts.append(svg_line(45, 612, 458, 612, "#C9C8C2", .7))
    parts.append(svg_text(45, 638, "11,316 shared genes", 16.2, "bold"))
    parts.append(svg_text(45, 658, "Processed data; platform scales remain distinct.", 11.8, fill=MUTED))

    for cohort, title, top_y in [
        ("TCGA_COAD", "TCGA-COAD  ·  processed input", 680),
        ("GSE13294", "GSE13294  ·  processed input", 885),
    ]:
        ids = selected[cohort]
        values = matrices[cohort].loc[ids, GENES].T.to_numpy(float)
        display_labels = [labels[cohort].loc[sid] for sid in ids]
        parts.append(svg_text(45, top_y, title, 14.2, "bold"))
        draw_heatmap(parts, 35, top_y+5, 47, 17, values, GENES,
                     [f"S{i}" for i in range(1, 7)], display_labels, "log", "", 11.8)
        draw_heatmap_legend(parts, 107, top_y+160, 280, "log", values)

    # 2. Apply each transformation to the complete GSE13294 matrix before
    # selecting the matched gene/sample thumbnail.
    sample_ids = selected["GSE13294"]
    sample_labels = [labels["GSE13294"].loc[sid] for sid in sample_ids]
    transform_specs = [
        ("fixed_log_expression", "Log expression", "log", "Fixed values"),
        ("target_cohort_adaptive_zscore", "Cohort z-score", "z", "Batch z-score"),
        ("single_sample_rank", "Within-sample rank", "rank", "Within-profile rank"),
    ]
    for idx, (rep, label, mode, formula) in enumerate(transform_specs):
        top = 130 + idx*315
        values = central[rep]
        parts.append(svg_text(510, top, label, 17.2, "bold"))
        draw_heatmap(parts, 505, top+8, 36, 18, values, GENES,
                     [f"S{i}" for i in range(1, 7)], sample_labels, mode, "", 12.2)
        parts.append(svg_text(820, top+74, formula, 11.5, fill=INK))
        if rep == "target_cohort_adaptive_zscore":
            parts.append(svg_text(820, top+98, "155 unlabelled samples", 12.5, fill=MUTED))
        elif rep == "single_sample_rank":
            parts.append(svg_text(820, top+98, "within each full profile", 12.5, fill=MUTED))
        draw_heatmap_legend(parts, 577, top+170, 220, mode, values)
    parts.append(svg_text(510, 1090, "Same six genes and samples; transforms use the complete matrix.",
                          12.6, fill=MUTED))

    # 3. Real projections and results for every representation–learner pair.
    parts.append(svg_circle(1024, 104, 4.1, CLASS_COLORS["MSI"]))
    parts.append(svg_text(1035, 109, "MSI", 12.4, fill=INK))
    parts.append(svg_circle(1082, 104, 4.1, CLASS_COLORS["MSS"]))
    parts.append(svg_text(1093, 109, "MSS", 12.4, fill=INK))
    parts.append(svg_circle(1150, 104, 3.6, "#666666"))
    parts.append(svg_text(1160, 109, "TCGA", 12.4, fill=INK))
    parts.append(svg_polygon([(1225, 100), (1221, 108), (1229, 108)], "white", stroke="#666666", width=.8))
    parts.append(svg_text(1237, 109, "GEO", 12.4, fill=INK))
    for i, (rep, title) in enumerate(REPS):
        draw_pca_panel(parts, pca, rep, 1010+i*242, 125, title)
    parts.append(svg_text(1380, 365, "200-gene panel · scaler and PCA fitted in TCGA",
                          12.5, fill=MUTED, anchor="middle"))
    parts.append(svg_text(1380, 410, "External macro AUROC", 17, "bold", anchor="middle"))
    table_x, table_y, label_w, col_w, row_h = 1015, 475, 155, 185, 74
    for j, (model, model_name, _, _) in enumerate(MODELS):
        parts.append(svg_text(table_x+label_w+j*col_w+col_w/2, table_y-12,
                              model_name, 14.5, "bold", anchor="middle"))
    auc_rows = []
    for i, (rep, rep_label) in enumerate(REPS):
        yy = table_y+i*row_h
        row_name = {"fixed_log_expression": "Log",
                    "target_cohort_adaptive_zscore": "Z-score",
                    "single_sample_rank": "Rank"}[rep]
        parts.append(svg_text(table_x+label_w-10, yy+39, row_name, 13.6, fill=INK, anchor="end"))
        for j, (model, _, model_color, _) in enumerate(MODELS):
            value = float(auc.loc[auc.representation.eq(rep) & auc.model.eq(model), "auroc"].iloc[0])
            auc_rows.append({"representation": rep, "model": model, "n_external_cohorts": 5, "macro_auroc": value})
            intensity = float(np.clip((value-.5)/.5, 0, 1))
            fill = mix_color("#F4F1E8", model_color, .10 + .42*intensity)
            xx = table_x+label_w+j*col_w
            parts.append(svg_rect(xx, yy, col_w-8, row_h-7, fill, stroke="#9B9B97", width=.6))
            parts.append(svg_text(xx+(col_w-8)/2, yy+45, f"{value:.3f}", 18, "bold",
                                  fill="#202326", anchor="middle"))
    pd.DataFrame(auc_rows).to_csv(source_data / "macro_auroc_grid.csv", index=False)
    parts.append(svg_text(1020, 735, "200 genes selected inside each development fold.", 12.8, fill=MUTED))
    parts.append(svg_text(1020, 758, "Elastic Net and SVM scaled; XGBoost unscaled.", 12.8, fill=MUTED))

    # 4. Empirical patient-level assessment from the largest GEO cohort.
    parts.append(svg_text(1800, 108, "GSE13294  ·  n=155  ·  rank inputs", 14.8, "bold"))
    parts.append(svg_text(1800, 147, "Discrimination", 16.5, "bold"))
    aucs = draw_roc(parts, pred, 1858, 174, 205, 145)
    for i, model in enumerate(["elastic_net", "svm_rbf"]):
        yy = 220 + i*30
        parts.append(svg_line(2090, yy, 2120, yy, MODEL_COLORS[model], 2.2))
        name = "Rank EN" if model == "elastic_net" else "Rank-SVM"
        parts.append(svg_text(2130, yy+5, f"{name}  {aucs[model]:.3f}", 12.8, fill=INK))
    parts.append(svg_text(1800, 393, "Calibration", 16.5, "bold"))
    draw_calibration(parts, calib, 1858, 420, 205, 145)
    for i, model in enumerate(["elastic_net", "svm_rbf"]):
        yy = 466 + i*29
        parts.append(svg_line(2090, yy, 2120, yy, MODEL_COLORS[model], 2.2))
        name = "Rank EN" if model == "elastic_net" else "Rank-SVM"
        parts.append(svg_text(2130, yy+5, name, 12.8, fill=INK))
    parts.append(svg_text(2090, 534, "One pooled bin for tied SVM scores.", 11.4, fill=MUTED))
    parts.append(svg_text(1800, 668, "Fixed-threshold classification", 16.5, "bold"))
    threshold_values = {model: float(frame.threshold.iloc[0]) for model, frame in pred.items()}
    draw_ordered_probability(parts, pred["elastic_net"], "elastic_net",
                             threshold_values["elastic_net"], 1795, 710, 275, 170,
                             title_label="Rank EN")
    draw_ordered_probability(parts, pred["svm_rbf"], "svm_rbf",
                             threshold_values["svm_rbf"], 2080, 710, 275, 170,
                             title_label="Rank-SVM")
    parts.append(svg_circle(1870, 934, 4.1, CLASS_COLORS["MSS"]))
    parts.append(svg_text(1881, 939, "MSS", 12.5, fill=INK))
    parts.append(svg_circle(1950, 934, 4.1, CLASS_COLORS["MSI"]))
    parts.append(svg_text(1961, 939, "MSI", 12.5, fill=INK))
    parts.append(svg_text(1800, 978,
                          "Discovery OOF thresholds; Rank-SVM threshold off-scale.",
                          11.6, fill=MUTED))

    parts.append("</svg>")
    svg = "\n".join(parts)
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Study overview: cross-cohort transcriptomic MSI classification</title>
<style>
html,body{{margin:0;background:#fff}} main{{width:100%;max-width:190mm;margin:0 auto}}
svg{{display:block;width:100%;height:auto;background:#fff}}
@media print{{@page{{size:landscape;margin:0}} main{{max-width:none}}}}
</style></head><body><main>{svg}</main></body></html>"""
    (out_dir / "figure_1a.html").write_text(html_doc, encoding="utf-8")
    (out_dir / "figure_1a.svg").write_text(svg, encoding="utf-8")
    cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), write_to=str(out_dir / "figure_1a.pdf"))
    png_path = out_dir / "figure_1a.png"
    cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(png_path), output_width=4200)
    Image.open(png_path).save(png_path, dpi=(600, 600))

    svm_probability = pred["svm_rbf"].probability.to_numpy(float)
    svm_span = float(np.ptp(svm_probability))
    svm_note = (f"In GSE13294, all rank-SVM probabilities equal {svm_probability[0]:.8f} at saved precision."
                if svm_span == 0 else f"The GSE13294 rank-SVM probability span is {svm_span:.3g}.")
    (out_dir / "figure_1a_caption.txt").write_text(
        "Study overview of cross-cohort transcriptomic MSI classification. The MSI and MSS images are low-resolution crops from public GDC diagnostic slides for TCGA cases TCGA-A6-2672 and TCGA-A6-2671, respectively; these are the same patient-level cases as selected RNA-seq samples S4 and S1, although slide and RNA aliquots are distinct. Images are illustrative and were not classifier inputs. Cohort counts and expression matrices come from the included processed data. Input heatmaps show six selected genes in six TCGA-COAD and GSE13294 samples using platform-specific colour scales. The three representation heatmaps use the same six GSE13294 samples and genes after transforming the complete 11,316-gene matrix; cohort z-scores use all 155 unlabelled samples and within-sample ranks use average ties. PCA uses a common 200-gene panel selected from TCGA log expression, with scaling and PCA fitted in TCGA and applied unchanged to GEO; these projections are descriptive. The AUROC grid summarizes the nine formal pipelines with equal weighting across five GEO cohorts. ROC, calibration and ordered probability panels use actual rank Elastic Net and rank-SVM predictions in GSE13294. "
        + svm_note + " Probability coordinates are unmodified; the rank-SVM panel uses an expanded local y-axis without vertical jitter, and its locked threshold is off-scale. Both thresholds were fixed using discovery out-of-fold predictions.\n",
        encoding="utf-8")
    (out_dir / "figure_1a_data_sources.md").write_text(
        "# Figure 1A data sources and calculations\n\n"
        "- **Cohort counts:** the released cohort manifest; TCGA-COAD has 160 samples and the five GEO cohorts have 486.\n"
        "- **Histology:** two public TCGA-COAD diagnostic slide crops retrieved from the GDC tile endpoint at level 11, tile x=0, y=0. The MSI slide is GDC file `39a4f424-780f-44fe-8d60-1e2ffe8ce6c6` (case TCGA-A6-2672); the MSS slide is GDC file `e45b588f-c7db-4cea-a78c-bfecd1a46da6` (case TCGA-A6-2671). These cases match selected RNA-seq samples S4 and S1 at the patient level; slide and RNA aliquots are distinct materials. The displayed crops are documented in `histology_samples.csv`, are illustrative only, and were not classifier inputs.\n"
        "- **Expression matrices:** processed six-cohort shared-gene matrices, not raw sequencing reads or CEL files.\n"
        "- **Heatmap samples:** within each cohort, sample IDs are sorted lexically within MSS and MSI; three evenly spaced IDs are selected from each class. Heatmap aliases are S1–S6. The two platforms use independent colour scales.\n"
        "- **Displayed genes:** MLH1, MSH2, MSH6, RPS11, TGFBR2 and ARNTL2; all occur in the frozen shared-gene matrix.\n"
        "- **Transformation tiles:** the same six GSE13294 samples and six displayed genes. Cohort z-scores use all 155 unlabelled profiles with population standard deviation and the study's small-variance floor. Ranks use average ties over all 11,316 genes in each sample before cells are selected for display.\n"
        "- **PCA:** the common 200-gene panel selected by ANOVA from TCGA log expression. Each representation is applied to complete cohort matrices; a scaler and PCA are fitted on TCGA and applied unchanged to GEO. PCA is descriptive and is not passed to a classifier.\n"
        "- **RPS11 rank distribution:** sample-wise percentile ranks computed across the complete 11,316-gene profile for every labelled sample; this compact table is also the input to the manuscript mechanism figure.\n"
        "- **AUROC grid:** saved formal results for all nine representation–learner pipelines; AUROC is averaged equally over the five GEO cohorts.\n"
        "- **ROC, calibration and classification:** saved patient-level predictions for GSE13294, the largest external cohort, using rank Elastic Net and rank-SVM. Rank-SVM scores are restored from the full-precision formal `rank_svm_external_scores.csv`; ROC points are empirical. Calibration uses five equal-count bins for rank Elastic Net; tied rank-SVM scores are shown as one pooled point. Probability values are never changed or vertically jittered.\n",
        encoding="utf-8")
    print(f"Created HTML, SVG, vector PDF and 600-DPI PNG in {out_dir}")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Directory containing shared expression matrices and labels")
    parser.add_argument("--results", type=Path, required=True,
                        help="Directory containing final metrics.csv, predictions.csv and fixed_feature_control_panel.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_figure(args.data, args.results, args.output)


if __name__ == "__main__":
    main()
