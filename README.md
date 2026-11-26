# Blood metals and blood pressure in US adults: a statistical learning analysis of NHANES 2021–2023

Course project (statistical learning) by **Raj Subedi**, PhD student in Epidemiology, School of Public Health, Georgia State University.

This project asks whether five metals measured in blood (lead, cadmium, mercury, selenium and manganese) are associated with systolic blood pressure (SBP) and hypertension in US adults. It uses the August 2021–August 2023 cycle of the National Health and Nutrition Examination Survey (NHANES), and compares the main methods from the course on the same question:

- linear regression and subset selection (exhaustive, forward, backward)
- ridge regression, the lasso and the elastic net
- generalized additive models (GAMs)
- tree ensembles: random forest and XGBoost, with SHAP values and partial dependence
- a metal-mixture analysis with quantile g-computation
- classification: logistic regression, LDA, QDA, naive Bayes, KNN, random forest, XGBoost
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
| Tree ensembles | Random forest and XGBoost, told nothing about curves or interactions, recover the lead effect (IQR effect 1.55–1.84 mmHg), the cadmium J-shape, a steeper lead curve in women and a steeper cadmium curve in younger adults |
| Metal mixture | All five metals up one quartile together: SBP +1.86 mmHg (0.92, 2.79), hypertension OR 1.22 (1.08, 1.38); driven mainly by lead; stronger in women (+2.44 vs +1.25) |
| Prediction | Metals add little: cross-validated R² gain for SBP 0.003 (OLS) to 0.007 (random forest); hypertension AUC +0.012 at most |
| Classification | Logistic regression, LDA and XGBoost best (AUC ≈ 0.78); QDA, naive Bayes, KNN and random forest lower |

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
| `R/07_tree_ensembles.R` | Random forest and XGBoost for SBP and hypertension: tuning, test-set comparison with OLS/logistic, permutation importance and SHAP, partial dependence, lead × sex and cadmium × age patterns, repeated 5-fold CV of the metals' contribution | `tree_*.csv`, `tree_*.png` |
| `R/08_mixtures.R` | Quantile g-computation: joint effect of the five metals on SBP and hypertension, metal weights, women and men separately, pooled over imputations | `mixture_qgcomp*.csv`, `mixture_qgcomp_*.png` |

## How to reproduce

```bash
git clone https://github.com/rajsubediresearch/nhanes-metals-bp-ml.git
```

1. Open `NHANES_metals_BP_ML.Rproj` in RStudio or Positron. All paths are relative to the project folder.
2. Run the scripts in order: `01`, `01b`, `02`, `03`, `04`, `05`, `06`, `07`, `08`. Restart R before each script, so that packages loaded by one script (e.g. `MASS` in script 05) don't mask functions in the next.
3. Script 01 downloads the data from CDC (about 11 MB) on first run; later runs reuse the files in `data/raw/`.

Run times on a Mac mini (Apple silicon): imputation about 4–5 minutes, GAMs about 2 minutes, tree ensembles about 5 minutes, mixture analysis a few minutes, everything else under a minute.

Bayesian kernel machine regression (BKMR) was also tried for the mixture analysis but dropped: with n = 5,547 the MCMC took over five hours and its kernel variance parameter collapsed to zero. That attempt is not part of the repository.

**Software:** R 4.6.1. Packages: `haven`, `dplyr`, `mice`, `leaps`, `glmnet`, `mgcv`, `MASS`, `e1071`, `class`, `survey`, `corrplot`, `randomForest`, `xgboost`, `qgcomp`. Each script installs any that are missing.

## Methods notes

- **Outcome.** SBP is the mean of up to three oscillometric readings; 10 mmHg is added for participants taking antihypertensive medication (Tobin et al., *Stat Med* 2005). Hypertension = SBP ≥ 130 or DBP ≥ 80 mmHg or on medication (140/90 as sensitivity).
- **Exposures.** Log blood metals, scaled so each effect is per IQR increase (25th → 75th percentile).
- **Covariates.** Age, age², sex, race/Hispanic origin, education, income-to-poverty ratio, BMI, smoking, log serum cotinine, alcohol, diabetes, eGFR (CKD-EPI 2021, race-free).
- **Missing data.** Covariates imputed with `mice` (10 imputations); course methods use imputation 1; main regression estimates are pooled with Rubin's rules; complete-case (n = 4,037) as sensitivity.
- **Selection.** Confounders and metal main effects are always kept; only 15 extra terms (metal², metal × age, metal × sex) are selected or penalized.
- **Prediction.** All scripts use the same 80/20 train/test split (seed 2026); tuning uses the training data only. Script 07 adds 5-fold cross-validation repeated three times to estimate the metals' contribution.
- **Tree ensembles.** Given the covariates and metals only, with no squared or interaction terms. Shapes from partial dependence; importance from random-forest permutation and XGBoost SHAP values.
- **Mixture.** Quantile g-computation (metals in quartiles); ψ = change when all five metals increase by one quartile together.
- **Survey design.** Phlebotomy weights (WTPH2YR), PSUs and strata; design built on all 11,933 participants, then restricted to the analysis sample.

## Data source

National Center for Health Statistics. *National Health and Nutrition Examination Survey, August 2021–August 2023.* Centers for Disease Control and Prevention. https://wwwn.cdc.gov/nchs/nhanes/

NHANES public-use data are freely available. The raw and processed data files are not stored in this repository; script 01 downloads them directly from CDC.

## License

The code in this repository is released under the [MIT License](LICENSE). NHANES data are public-use data from the National Center for Health Statistics and are not covered by this license.
