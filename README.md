# Blood metals and blood pressure in US adults: a statistical learning analysis of NHANES 2021–2023

Course project (statistical learning) by **Raj Subedi**, PhD student in Epidemiology, School of Public Health, Georgia State University.

This project asks whether five metals measured in blood (lead, cadmium, mercury, selenium and manganese) are associated with systolic blood pressure (SBP) and hypertension in US adults. It uses the August 2021–August 2023 cycle of the National Health and Nutrition Examination Survey (NHANES), and compares the main methods from the course on the same question:

- linear regression and subset selection (exhaustive, forward, backward)
- ridge regression, the lasso and the elastic net
- generalized additive models (GAMs)
- classification: logistic regression, LDA, QDA, naive Bayes, KNN
- a survey-weighted sensitivity analysis using the NHANES complex design

## Key findings

| | Result |
|---|---|
| Sample | 5,547 adults aged 20+ with all five blood metals |
| Lead → SBP | +1.73 mmHg per IQR increase (95% CI 0.99, 2.47); survey-weighted +1.83 (1.01, 2.66) |
| Lead × sex | Weighted: women +3.21 mmHg (2.26, 4.16), men +0.51 (−0.78, 1.80); difference p = 0.002 |
| Cadmium | No linear association, but a J-shaped curve in the GAM (edf 3.5; ΔAIC +18.5 if forced linear), and its curve varies with age |
| Selenium | Associated with hypertension: weighted OR per IQR 1.14 (1.05, 1.25) |
| Selection methods | Best subset (BIC) and lasso agree on lead², cadmium², selenium² and lead × sex |
| Prediction | Metals add little: test R² for SBP 0.253 → 0.259–0.267; hypertension AUC +0.009 at most |
| Classification | Logistic regression and LDA best (AUC ≈ 0.78); QDA, naive Bayes and KNN lower |

Full results: [`NHANES_metals_BP_report.md`](NHANES_metals_BP_report.md). Slides: `NHANES_metals_BP_presentation.pptx` (talking points in the speaker notes).

## Repository structure

```
├── NHANES_metals_BP_ML.Rproj        RStudio project (sets the working directory)
├── R/                               analysis scripts, run in order
├── output/
│   ├── figures/                     all figures (PNG)
│   └── tables/                      all result tables (CSV)
├── data/
│   ├── raw/                         NHANES .xpt files (downloaded by script 01; not tracked)
│   └── processed/                   analysis datasets (created by scripts 01–01b; not tracked)
├── NHANES_metals_BP_report.md       full write-up (convert to Word with pandoc)
└── NHANES_metals_BP_presentation.pptx
```

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `R/01_download_merge.R` | Downloads 10 NHANES 2021–2023 files from CDC, merges them, derives outcomes and covariates, applies inclusion criteria | `data/processed/*.rds`, `participant_flow.csv` |
| `R/01b_impute.R` | Multiple imputation of covariates (`mice`, m = 10) with diagnostics | `imputed_mice.rds`, `analysis_imputed1.rds`, imputation plots |
| `R/02_descriptives.R` | Table 1, metal distributions, correlations, exploratory plots | `table1_by_hypertension.csv`, `metal_*.csv`, figures |
| `R/03_linear_and_penalized.R` | Linear regression (pooled over imputations) with sensitivity analyses, subset selection, ridge, lasso, elastic net, prediction comparison, lasso stability | `linear_associations_per_IQR.csv`, `prediction_comparison.csv`, ... |
| `R/04_gam.R` | GAMs: curves, linearity checks, effect sizes, sex-specific curves, metal × age surfaces, robustness across imputations | `gam_*.csv`, `gam_*.png` |
| `R/05_classification.R` | Odds ratios; logistic regression, LDA, QDA, naive Bayes, KNN; ROC curves | `classification_comparison.csv`, `roc_curves.png` |
| `R/06_survey_weighted.R` | Survey-weighted descriptives and models (domain analysis) | `weighted_*.csv` |

## How to reproduce

```bash
git clone https://github.com/rajsubediresearch/nhanes-metals-bp-ml.git
```

1. Open `NHANES_metals_BP_ML.Rproj` in RStudio or Positron. All paths are relative to the project folder.
2. Run the scripts in order: `01`, `01b`, `02`, `03`, `04`, `05`, `06`. Restart R before each script, so that packages loaded by one script (e.g. `MASS` in script 05) don't mask functions in the next.
3. Script 01 downloads the data from CDC (about 11 MB) on first run; later runs reuse the files in `data/raw/`.

Run times on a recent laptop: imputation about 4–5 minutes, GAMs about 2 minutes, everything else under a minute.

**Software:** R 4.6.1. Packages: `haven`, `dplyr`, `mice`, `leaps`, `glmnet`, `mgcv`, `MASS`, `e1071`, `class`, `survey`, `corrplot`. Each script installs any that are missing.

## Methods notes

- **Outcome.** SBP is the mean of up to three oscillometric readings; 10 mmHg is added for participants taking antihypertensive medication (Tobin et al., *Stat Med* 2005). Hypertension = SBP ≥ 130 or DBP ≥ 80 mmHg or on medication (140/90 as sensitivity).
- **Exposures.** Log blood metals, scaled so each effect is per IQR increase (25th → 75th percentile).
- **Covariates.** Age, age², sex, race/Hispanic origin, education, income-to-poverty ratio, BMI, smoking, log serum cotinine, alcohol, diabetes, eGFR (CKD-EPI 2021, race-free).
- **Missing data.** Covariates imputed with `mice` (10 imputations); course methods use imputation 1; main regression estimates are pooled with Rubin's rules; complete-case (n = 4,037) as sensitivity.
- **Selection.** Confounders and metal main effects are always kept; only 15 extra terms (metal², metal × age, metal × sex) are selected or penalized.
- **Survey design.** Phlebotomy weights (WTPH2YR), PSUs and strata; design built on all 11,933 participants, then restricted to the analysis sample.

## Data source

National Center for Health Statistics. *National Health and Nutrition Examination Survey, August 2021–August 2023.* Centers for Disease Control and Prevention. https://wwwn.cdc.gov/nchs/nhanes/

NHANES public-use data are freely available. The raw and processed data files are not stored in this repository; script 01 downloads them directly from CDC.

## License

The code in this repository is released under the [MIT License](LICENSE). NHANES data are public-use data from the National Center for Health Statistics and are not covered by this license.
