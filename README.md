# Data Representation and Feature Selection Alter Cross-Cohort Comparisons of Transcriptomic MSI Classifiers

This repository provides the core analysis code, public accession metadata, derived result tables, and current figures for the Scientific Reports manuscript. Raw expression matrices, CEL files, and restricted clinical records are not included.

## Rebuild the current figures

Create the Python environment with `conda env create -f environment.yml`, then run from the repository root:

```bash
python src/draw_figure_1a.py --html figures/generated/current_manuscript/figure_1a.html --output-dir figures/generated/current_manuscript
python src/draw_main_figures.py --data results/manuscript_current --figure-source-data figures/generated/current_manuscript/figure_1a_source_data --output figures/generated/current_manuscript
```

The supplied derived tables are sufficient for these figure commands. They produce five main figures and three Supplementary figures (S1–S3). Figure 1A uses the author-edited, self-contained HTML and its included source assets.

Rebuild manuscript tables from the same derived tables with:

```bash
python src/generate_manuscript_tables.py --data results/manuscript_current --tables <output-directory>
```

The source-publication-weighted interaction estimate can be recalculated from the released patient-level predictions with `src/source_publication_weighted_interaction.py`.

## Full model retraining

The complete retraining workflow requires six processed cohort expression matrices and label files prepared according to `docs/DATA_INTERFACE.md`. GEO inputs can be constructed with `src/data_ingest.py`; construction and alignment of the TCGA expression matrix requires a separate source-specific step. See `REPRODUCE.md` and `DATA_SOURCES.md` for the supported input interface and limits. Do not interpret the figure-only workflow as full raw-data reproducibility.

Target-adaptive z-scoring uses unlabelled target-batch statistics and is transductive. The rank transformation is sample-wise only from the supplied GEO series-matrix input onward; upstream series-matrix processing may have used cohort-level information. The six-study shared gene space was defined from feature availability in these retrospective cohorts and then frozen.
