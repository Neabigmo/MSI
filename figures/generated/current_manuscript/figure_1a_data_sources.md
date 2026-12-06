# Figure 1A source data

- **Cohort counts:** the released cohort manifest; TCGA-COAD has 160 samples and the five GEO cohorts have 486.
- **Histology:** two public TCGA-COAD diagnostic-slide crops retrieved from the GDC tile endpoint. The MSI and MSS cases match selected RNA-seq samples at the patient level; slide and RNA aliquots are distinct. The crops are illustrative and were not classifier inputs.
- **Expression matrices:** processed six-cohort shared-gene matrices, not raw sequencing reads or CEL files. The 11,316-gene feature space was frozen from feature availability across the six studies.
- **Heatmaps:** six displayed genes across six selected samples. The representation heatmaps use the same six GSE13294 samples; cohort z-scores use all 155 unlabelled profiles and within-sample ranks use average ties over all 11,316 genes.
- **PCA:** descriptive projections of the three representations using TCGA-fitted scaling and PCA, applied unchanged to GEO. Classifier feature screening selects 200 genes inside each development fit; PCA is not a classifier input.
- **AUROC matrix:** saved formal results for all nine representation–learner pipelines, averaged equally over the five GEO cohorts.
- **External evaluation panels:** saved patient-level predictions for GSE13294 using rank Elastic Net and rank-SVM. The ROC is empirical; calibration uses five equal-count bins for Elastic Net and one pooled bin for tied SVM scores. The ordered-probability panel shows the discovery-locked thresholds. Probability values are unmodified and no vertical jitter is used.
- **Standalone HTML:** contains one inline SVG and embeds both slide images as data URIs; it has no external resource references. `draw_figure_1a.py` renders the SVG, PDF and PNG from this HTML.
