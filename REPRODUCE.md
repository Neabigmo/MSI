# Reproduction guide

Repository: https://github.com/Neabigmo/MSI

The repository contains code, public accession metadata, and derived result tables. Raw expression matrices, CEL files, and restricted clinical data are not distributed.

## Environment

Create the recorded environment:

```bash
conda env create -f environment.yml
conda activate msi-transportability
```

The environment file records software dependencies; it does not describe a specific workstation.

## Rebuild figures from the released derived tables

From the repository root:

```bash
python src/draw_figure_1a.py --html figures/generated/current_manuscript/figure_1a.html --output-dir figures/generated/current_manuscript
python src/draw_main_figures.py --data results/manuscript_current --figure-source-data figures/generated/current_manuscript/figure_1a_source_data --output figures/generated/current_manuscript
```

The commands regenerate main Figures 2–5 and Supplementary Figures S1–S3; the first command renders Figure 1A. The derived CSV files required by these commands are included under `results/manuscript_current/` and the Figure 1A source-data directory. This workflow does not refit models.

Rebuild the manuscript tables with:

```bash
python src/generate_manuscript_tables.py --data results/manuscript_current --tables <output-directory>
```

Recalculate the four-publication-weighted interaction bootstrap from the saved patient predictions with:

```bash
python src/source_publication_weighted_interaction.py --predictions results/manuscript_current/predictions.csv --output <output.csv>
```

## Retraining from processed expression inputs

Prepare six cohort matrices at `data/processed/coad_msi_probe_mean/<COHORT>_shared_expression.tsv`, with samples in rows, the frozen gene symbols in columns, and sample IDs as the row index. Each corresponding `<COHORT>_labels.csv` must contain the accession ID and binary MSI label. The GEO ingestion helper applies the fixed GPL570 annotation and within-sample probe aggregation:

```bash
python src/data_ingest.py --output-root data/processed/coad_msi_probe_mean
```

Validate the accession labels and cohort counts against `data/metadata/cohort_manifest.csv`. The TCGA expression matrix and label join require a source-specific construction step; that step is not automated here. After preparing valid matrices, run the numbered analysis scripts described in `README.md` or call the corresponding `src/run_formal.py`, `src/postprocess_formal.py`, `src/fixed_feature_control.py`, and `src/threshold_stability.py` entry points.

Do not claim complete raw-data reproducibility from the derived-table figure workflow. GEO series matrices may already contain cohort-level preprocessing; the sample-wise rank transform begins at those supplied inputs. Target-adaptive z-scoring uses unlabelled statistics from the full target batch and is transductive. The shared gene universe was fixed retrospectively from feature availability in the six cohorts.
