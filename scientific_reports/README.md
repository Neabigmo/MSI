# Scientific Reports analyses

The existing training entry points in the repository produce the primary TCGA-to-GEO benchmark, multi-cohort GEO analyses and the feature-panel and diagnostic controls. The scripts in this directory reproduce the secondary analysis and figures from the final predictions, aligned matrices and result tables.

From the repository root, with NumPy, pandas and Matplotlib installed:

```sh
python scientific_reports/paired_effects.py results/generated results/generated
python scientific_reports/draw.py results/generated figures/scientific_reports
```

The calibration table beside the plotting script is the one used in the article. The paired bootstrap conditions on the stored predictions and observed cohorts. The plotting script produces PDF and PNG files locally.

The gene-level phenotype and geometry panels use the included derived concordance and distance summaries. To regenerate those summaries from the six processed expression matrices described in REPRODUCE.md, run:

`python scientific_reports/expression_geometry.py <processed-input-directory> results/generated results/generated`

The geometry analysis refits the locked discovery setting and checks the reconstructed probabilities against the saved external predictions before writing patient-level support-vector distance results, RPS11 counterfactuals and controlled diagnostic refits. `draw_mechanism.py` then rebuilds the data-driven mechanism Figure 4. The author-edited Figure 1 and Figure 5 are preserved as final figure assets and are not overwritten by the generic renderer.
