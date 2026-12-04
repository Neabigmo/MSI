# Scientific Reports analyses

The existing training entry points in the repository produce the primary TCGA-to-GEO benchmark, multi-cohort GEO analyses and the feature-panel and diagnostic controls. The scripts in this directory reproduce the secondary analysis and figures from archived predictions and result tables.

From the repository root, with NumPy, pandas and Matplotlib installed:

```sh
python scientific_reports/paired_effects.py results/generated results/generated
python scientific_reports/draw.py results/generated figures/scientific_reports
```

The calibration table beside the plotting script is the one used in the article. The paired bootstrap conditions on the stored predictions and observed cohorts. The plotting script produces PDF and PNG files locally.
