# Blood Metals and Blood Pressure in US Adults, NHANES 2021–2023: Python Replication

**Raj Subedi** · November 2026

This report presents the results of the Python version of the analysis (`python/` folder). It is an
independent re-implementation of the R pipeline in [`../R/`](../R/): it downloads the NHANES files
itself, imputes the missing covariates itself and fits every model with Python libraries. The full
write-up, with introduction, discussion and references, is the R report,
[`../NHANES_metals_BP_report.md`](../NHANES_metals_BP_report.md). This document reports the Python
estimates, compares them with R, and adds the Bayesian kernel machine regression (BKMR) that could
not be completed in R.

All numbers below come from one end-to-end run of `run_all.sh` on a Mac mini (15 minutes in total).

## Summary

- The Python pipeline reproduces the R results. The participant flow is identical; the main
  estimate (lead and SBP) agrees to the second decimal; subset selection and the lasso choose the
  same terms; the survey-weighted estimates agree to the second decimal.
- An IQR increase in blood lead (0.49 to 1.18 µg/dL) was associated with **1.73 mmHg higher SBP**
  (95% CI 0.99, 2.47), and in the survey-weighted analysis with **3.21 mmHg (2.26, 4.16) in women**
  and 0.52 mmHg (−0.77, 1.81) in men.
- Cadmium had no linear association but a clear **J-shaped** curve (GAM edf 3.1; AIC worse by 20.3
  when forced linear).
- Increasing all five metals by one quartile was associated with **1.86 mmHg higher SBP**
  (0.93, 2.80) and an OR of 1.22 (1.08, 1.38) for hypertension.
- **BKMR** (new in Python, 7 minutes) selected lead and cadmium (posterior inclusion probability
  1.00 each) and excluded mercury, selenium and manganese (≤ 0.01). With all five metals at their
  90th percentile, SBP was **5.1 mmHg higher** (2.9, 7.3) than with all at their medians.
- Metals added little to individual-level prediction (cross-validated R² gain 0.003–0.006).

## Agreement with the R version

| Result | R | Python |
|---|---|---|
| Participants (all metals, SBP) / complete covariates | 5,547 / 4,037 | 5,547 / 4,037 |
| Lead, SBP per IQR (pooled over 10 imputations) | 1.73 (0.99, 2.47) | 1.73 (0.99, 2.47) |
| Lead, survey-weighted | 1.83 (1.01, 2.66) | 1.84 (1.02, 2.66) |
| Lead, survey-weighted, women | 3.21 (2.26, 4.16) | 3.21 (2.26, 4.16) |
| Selenium, OR for hypertension, survey-weighted | 1.142 (1.045, 1.248) | 1.142 (1.045, 1.248) |
| Weighted prevalence of hypertension (130/80) | 48.9% | 48.9 (46.8, 50.9)% |
| Best subset by BIC | lead², cadmium², selenium², lead × sex | identical |
| Lasso (λ min): candidate terms kept | 10 of 15 | the same 10 |
| GAM, cadmium: edf; ΔAIC if linear | 3.50; +18.5 | 3.12; +20.3 |
| GAM, lead curves by sex: ΔAIC | −15.7 | −15.3 |
| Mixture effect on SBP, per quartile (qgcomp) | 1.86 (0.92, 2.79) | 1.86 (0.93, 2.80) |
| Mixture effect, women / men | 2.44 / 1.25 | 2.46 / 1.22 |
| CV gain in R² from metals: OLS / RF / XGBoost | 0.003 / 0.007 / 0.004 | 0.003 / 0.006 / 0.006 |
| BKMR | stopped (5.5 h projected, sampler stuck) | completed in 7 min |

Small differences are expected: the imputations use different random draws, the GAM smoothing
parameters are chosen by GCV in pyGAM rather than REML in mgcv, and the 80/20 train/test split is
drawn with numpy (so the test sets, and test-set metrics such as R², differ from R's).

## Methods in brief

The design is the same as in the R report (Section 2 there). Adults aged 20+ in NHANES August
2021–August 2023, not pregnant, with blood lead, cadmium, mercury, selenium and manganese and with
SBP and antihypertensive medication status. SBP was corrected for treatment (+10 mmHg if treated);
hypertension was defined as SBP ≥ 130, DBP ≥ 80 or treatment. Models were adjusted for age, age²,
sex, race/Hispanic origin, education, income-to-poverty ratio, BMI, smoking, log cotinine, alcohol,
diabetes and eGFR. Metals were log-transformed and scaled to their IQR.

| Step | Script | Python implementation |
|---|---|---|
| Data download and merge | `01_download_merge.py` | pandas (reads the CDC `.xpt` files directly) |
| Multiple imputation (10 datasets) | `01b_impute.py` | own MICE: predictive mean matching, multinomial draws |
| Descriptives | `02_descriptives.py` | pandas, scipy |
| Linear, subset selection, ridge, lasso, elastic net | `03_linear_and_penalized.py` | statsmodels, exact subset search, scikit-learn |
| Generalized additive models | `04_gam.py` | pyGAM, smoothing chosen by GCV |
| Classification | `05_classification.py` | statsmodels, scikit-learn |
| Survey-weighted models | `06_survey_weighted.py` | own Taylor-linearization implementation |
| Random forest, XGBoost, SHAP | `07_tree_ensembles.py` | scikit-learn, xgboost |
| Quantile g-computation | `08_mixtures.py` | own implementation |
| BKMR | `08b_bkmr.py` | NumPyro / JAX |

Estimates from the imputed data were pooled with Rubin's rules unless stated otherwise.

# Results

## 1. Study population

**Table 1. Participant flow.**

| Step | N | Excluded |
|---|---:|---:|
| All participants, 2021–2023 | 11,933 | |
| Aged 20 years or older | 7,809 | 4,124 |
| Not pregnant | 7,768 | 41 |
| All five blood metals measured | 5,733 | 2,035 |
| SBP and medication status available | **5,547** | 186 |
| Complete covariates | 4,037 | 1,510 |

Covariates were missing mainly for the income-to-poverty ratio (12.7%) and alcohol (11.8%); these
were imputed (Appendix Figures A1–A2).

**Table 2. Characteristics by hypertension status (imputation 1).**

| Characteristic | Overall (n = 5,547) | No hypertension (n = 2,487) | Hypertension (n = 3,060) | p |
|---|---|---|---|---|
| Age, years, mean (SD) | 54.2 (16.9) | 47.0 (17.0) | 60.1 (14.4) | <0.001 |
| Female, n (%) | 3,029 (54.6) | 1,453 (58.4) | 1,576 (51.5) | <0.001 |
| BMI, mean (SD) | 29.7 (7.0) | 28.0 (6.5) | 31.1 (7.2) | <0.001 |
| eGFR, mean (SD) | 90.7 (21.1) | 97.7 (19.2) | 85.0 (20.8) | <0.001 |
| Diabetes, n (%) | 878 (15.8) | 186 (7.5) | 692 (22.6) | <0.001 |
| On BP medication, n (%) | 1,766 (31.8) | 0 (0.0) | 1,766 (57.7) | <0.001 |
| SBP, corrected, mean (SD) | 126.1 (19.8) | 111.5 (9.6) | 137.9 (18.0) | <0.001 |
| Lead, µg/dL, median [IQR] | 0.76 [0.49, 1.18] | 0.66 [0.43, 1.03] | 0.84 [0.55, 1.26] | <0.001 |
| Cadmium, µg/L, median [IQR] | 0.27 [0.17, 0.46] | 0.25 [0.16, 0.41] | 0.29 [0.18, 0.50] | <0.001 |
| Mercury, µg/L, median [IQR] | 0.56 [0.23, 1.33] | 0.57 [0.23, 1.35] | 0.55 [0.23, 1.33] | 0.89 |
| Selenium, µg/L, median [IQR] | 177.8 [164.4, 193.2] | 177.1 [164.3, 192.5] | 178.2 [164.6, 193.7] | 0.27 |
| Manganese, µg/L, median [IQR] | 8.79 [7.11, 10.99] | 8.77 [7.12, 10.99] | 8.82 [7.09, 10.99] | 0.84 |

The full table, including race, education, smoking and alcohol, is in
[`output/tables/table1_by_hypertension.csv`](output/tables/table1_by_hypertension.csv).

## 2. Metal distributions and correlations

**Table 3. Blood metal concentrations.**

| Metal | Geometric mean | P25 | Median | P75 | P95 | % below LOD |
|---|---:|---:|---:|---:|---:|---:|
| Lead (µg/dL) | 0.77 | 0.49 | 0.76 | 1.18 | 2.36 | 0.0 |
| Cadmium (µg/L) | 0.30 | 0.17 | 0.27 | 0.46 | 1.28 | 0.7 |
| Mercury (µg/L) | 0.58 | 0.23 | 0.56 | 1.33 | 4.28 | 18.0 |
| Selenium (µg/L) | 179.1 | 164.4 | 177.8 | 193.2 | 221.9 | 0.0 |
| Manganese (µg/L) | 8.90 | 7.11 | 8.79 | 10.99 | 15.87 | 0.0 |

Lead and cadmium were the most correlated pair (Spearman ρ = 0.35); all other correlations were
below 0.20 in absolute value (Figure 1).

![Figure 1. Spearman correlations between the five blood metals.](output/figures/metal_correlations.png)

*Figure 1. Spearman correlations between the five blood metals.*

![Figure 2. Distributions of the five blood metals.](output/figures/metal_histograms.png)

*Figure 2. Distributions of the five blood metals (log scale).*

## 3. Adjusted linear associations

**Table 4. SBP difference (mmHg, 95% CI) per IQR increase in each metal.**

| Metal | Pooled over 10 imputations | p | Complete case (n = 4,037) | Without eGFR | Uncorrected SBP |
|---|---|---:|---|---|---|
| Lead | **1.73 (0.99, 2.47)** | <0.001 | 1.41 (0.58, 2.23) | 1.74 (1.01, 2.48) | 1.71 (1.01, 2.40) |
| Cadmium | 0.23 (−0.62, 1.08) | 0.60 | 0.24 (−0.72, 1.20) | 0.21 (−0.64, 1.05) | 0.30 (−0.51, 1.10) |
| Mercury | 0.17 (−0.60, 0.93) | 0.67 | 0.44 (−0.39, 1.28) | 0.20 (−0.56, 0.96) | 0.11 (−0.62, 0.83) |
| Selenium | 0.53 (−0.01, 1.07) | 0.056 | 0.40 (−0.20, 1.00) | 0.54 (0.00, 1.08) | 0.42 (−0.09, 0.93) |
| Manganese | 0.63 (0.01, 1.25) | 0.046 | 0.23 (−0.47, 0.93) | 0.61 (−0.01, 1.23) | 0.71 (0.12, 1.29) |

Lead was associated with SBP in every sensitivity analysis. Manganese was borderline and lost its
association in the complete-case analysis.

## 4. Subset selection and penalized regression

Fifteen candidate terms were added to the model with the five metals: the square of each metal,
each metal × age and each metal × sex. Exhaustive, forward and backward search chose the same
models. BIC kept four terms (**lead², cadmium², selenium² and lead × sex**); Cp and adjusted R²
kept eight (Figure 3).

![Figure 3. Subset selection criteria.](output/figures/subset_selection_criteria.png)

*Figure 3. Subset selection criteria by number of candidate terms (exhaustive search).*

At the cross-validated λ min, the lasso kept 10 of the 15 terms, including all four chosen by BIC,
and kept the same 10 in all 10 imputed datasets. At λ 1se it kept none in 5 of the 10 imputations
and only cadmium² in the other 5.

**Table 5. Coefficients of the metal terms (mmHg; metals in IQR units).**

| Term | OLS (all terms) | Ridge | Lasso (λ min) | Lasso (λ 1se) | Elastic net |
|---|---:|---:|---:|---:|---:|
| Lead | 0.15 | 0.74 | 0.50 | 1.75 | 0.61 |
| Cadmium | −0.67 | −0.53 | −0.49 | 0.22 | −0.49 |
| Mercury | 0.21 | 0.14 | 0.21 | 0.19 | 0.22 |
| Selenium | 0.93 | 0.84 | 0.92 | 0.54 | 0.90 |
| Manganese | 1.22 | 1.03 | 1.02 | 0.61 | 1.01 |
| Lead² | 0.83 | 0.48 | 0.59 | 0 | 0.54 |
| Cadmium² | 0.94 | 0.66 | 0.83 | 0 | 0.77 |
| Mercury² | −0.44 | −0.29 | −0.09 | 0 | −0.11 |
| Selenium² | −0.26 | −0.17 | −0.19 | 0 | −0.18 |
| Manganese² | 0.06 | 0.00 | 0 | 0 | 0 |
| Lead × age | −0.01 | 0.06 | 0 | 0 | 0 |
| Cadmium × age | 0.35 | 0.29 | 0.28 | 0 | 0.28 |
| Mercury × age | 0.01 | 0.01 | 0 | 0 | 0 |
| Selenium × age | −0.32 | −0.23 | −0.23 | 0 | −0.22 |
| Manganese × age | 0.18 | 0.13 | 0.06 | 0 | 0.07 |
| Lead × female | 2.13 | 1.34 | 1.74 | 0 | 1.58 |
| Cadmium × female | 1.03 | 0.92 | 0.73 | 0 | 0.77 |
| Mercury × female | 0.14 | 0.20 | 0 | 0 | 0 |
| Selenium × female | 0.26 | 0.11 | 0 | 0 | 0 |
| Manganese × female | −1.07 | −0.72 | −0.65 | 0 | −0.64 |

*The five main effects were not penalized. They are evaluated at the reference values of the other
terms (mean metal level, age 50, men), so they differ from Table 4.*

![Figure 4. Cross-validation curves.](output/figures/glmnet_cv_curves.png)

*Figure 4. Ten-fold cross-validation curves for ridge, lasso and elastic net.*

![Figure 5. Lasso coefficient paths.](output/figures/lasso_paths_metal_terms.png)

*Figure 5. Lasso coefficient paths for the 15 candidate terms.*

**Table 6. Test-set prediction of SBP (20% held-out data).**

| Model | Test MSE | Test RMSE (mmHg) | Test R² |
|---|---:|---:|---:|
| OLS: confounders only | 308.1 | 17.55 | 0.202 |
| OLS: + 5 metals | 306.9 | 17.52 | 0.205 |
| OLS: + 5 metals + all 15 candidate terms | 305.2 | 17.47 | 0.210 |
| Best subset (BIC) | 305.3 | 17.47 | 0.209 |
| Ridge (λ min) | 305.0 | 17.46 | 0.210 |
| Lasso (λ min) | 304.6 | 17.45 | **0.211** |
| Lasso (λ 1se) | 306.9 | 17.52 | 0.205 |
| Elastic net (α = 0.6) | 304.7 | 17.46 | 0.211 |

Adding the metals improved test R² by less than 0.01. The R² values are lower than in the R report
(0.25–0.27) because the held-out 20% is a different random sample; the comparison between models
within each table is what matters.

## 5. Generalized additive models

![Figure 6. GAM curves.](output/figures/gam_metal_curves.png)

*Figure 6. GAM partial effects of each log₂ metal and age on SBP, with 95% bands and data rug.*

**Table 7. GAM results for each metal.**

| Metal | edf | ΔAIC if forced linear | SBP difference, P75 vs P25 | SBP difference, P90 vs P10 |
|---|---:|---:|---|---|
| Lead | 2.77 | +2.7 | 1.60 (0.85, 2.35) | 3.02 (1.63, 4.41) |
| Cadmium | 3.12 | **+20.3** | −0.32 (−1.34, 0.69) | 0.08 (−1.68, 1.84) |
| Mercury | 1.32 | −0.1 | 0.20 (−0.57, 0.96) | 0.31 (−1.03, 1.66) |
| Selenium | 1.88 | +5.1 | 0.76 (0.20, 1.33) | 1.45 (0.36, 2.54) |
| Manganese | 1.13 | −0.1 | 0.63 (0.01, 1.25) | 1.23 (0.02, 2.45) |

*A positive ΔAIC means the curve fits better than a straight line. pyGAM's p-values are too small
when smoothing parameters are estimated, so edf and ΔAIC are reported instead.*

- **Lead** rose steadily across its range; a log-linear model is an adequate summary.
- **Cadmium** was J-shaped: SBP fell to a minimum at about 0.3 µg/L (log₂ ≈ −1.7) and rose above it.
  A straight line averages the two parts, which is why the linear coefficient in Table 4 is null.
  The rise at the lowest values rests on few observations, some below the limit of detection.
- **Selenium** rose and then flattened (inverted-U shape), **manganese** was linear and
  **mercury** showed no association.
- The results were the same in all 10 imputed datasets (edf ranges ≤ 0.005).

**Differences by sex and age.** Separate curves for women and men improved the fit for lead
(ΔAIC −15.3) and, less, for cadmium (−5.5) and manganese (−2.8); not for mercury or selenium. In women,
SBP rose with lead across the whole range (Figure 7). Metal × age surfaces changed AIC by less
than 3 for every metal.

![Figure 7. Lead curves by sex.](output/figures/gam_lead_by_sex.png)

*Figure 7. GAM partial effect of log₂ lead on SBP in men and women.*

| Lead × age | Cadmium × age |
|---|---|
| ![Lead by age surface](output/figures/gam_lead_age_surface.png) | ![Cadmium by age surface](output/figures/gam_cadmium_age_surface.png) |

*Figure 8. Predicted SBP by log₂ lead and age (left) and by log₂ cadmium and age (right).*

## 6. Classification of hypertension

**Table 8. Adjusted odds ratios for hypertension per IQR increase (pooled over imputations).**

| Metal | Hypertension 130/80 | p | Hypertension 140/90 | p |
|---|---|---:|---|---:|
| Lead | 1.037 (0.940, 1.144) | 0.47 | 1.045 (0.941, 1.160) | 0.41 |
| Cadmium | 1.041 (0.929, 1.166) | 0.49 | 1.031 (0.915, 1.162) | 0.61 |
| Mercury | 0.972 (0.879, 1.075) | 0.58 | 0.979 (0.881, 1.089) | 0.70 |
| Selenium | **1.122 (1.044, 1.206)** | 0.002 | **1.094 (1.017, 1.178)** | 0.016 |
| Manganese | 1.098 (1.010, 1.193) | 0.028 | 1.028 (0.943, 1.121) | 0.53 |

**Table 9. Test-set classification of hypertension (130/80).**

| Method | Predictors | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---:|---:|---:|---:|
| Logistic regression | Confounders | 0.711 | 0.791 | 0.607 | **0.768** |
| | + metals | 0.711 | 0.786 | 0.613 | **0.768** |
| LDA | Confounders | 0.712 | 0.799 | 0.598 | 0.767 |
| | + metals | 0.709 | 0.791 | 0.600 | 0.767 |
| QDA | Confounders | 0.693 | 0.693 | 0.695 | 0.744 |
| | + metals | 0.683 | 0.678 | 0.690 | 0.741 |
| Naive Bayes | Confounders | 0.689 | 0.688 | 0.690 | 0.747 |
| | + metals | 0.683 | 0.693 | 0.669 | 0.744 |
| KNN (k = 101) | Confounders | 0.703 | 0.772 | 0.613 | 0.742 |
| | + metals | 0.697 | 0.764 | 0.609 | 0.738 |

As in R, logistic regression and LDA classified best and the metals did not improve classification.

![Figure 9. ROC curves.](output/figures/roc_curves.png)

*Figure 9. ROC curves on the test set (confounders + metals).*

## 7. Survey-weighted analysis

Design-based estimates used the phlebotomy weights, strata and PSUs (Taylor linearization,
15 degrees of freedom), with the analysis sample treated as a domain of the full design.

**Table 10. Weighted population estimates.**

| Measure | Weighted estimate (95% CI) | Unweighted |
|---|---|---:|
| Geometric mean lead, µg/dL | 0.710 (0.683, 0.738) | 0.772 |
| Geometric mean cadmium, µg/L | 0.268 (0.257, 0.279) | 0.295 |
| Hypertension (130/80), % | 48.9 (46.8, 50.9) | 55.2 |
| Hypertension (140/90), % | 33.6 (31.2, 36.0) | 40.8 |
| On BP medication, % | 25.3 (23.7, 26.9) | 31.8 |
| Mean SBP, corrected, mmHg | 123.7 (122.8, 124.5) | 126.1 |

**Table 11. Unweighted vs survey-weighted estimates per IQR increase.**

| Metal | SBP, unweighted | SBP, weighted | p | OR, unweighted | OR, weighted | p |
|---|---|---|---:|---|---|---:|
| Lead | 1.73 (0.99, 2.47) | **1.84 (1.02, 2.66)** | <0.001 | 1.037 (0.940, 1.144) | 1.004 (0.900, 1.121) | 0.93 |
| Cadmium | 0.23 (−0.62, 1.08) | 0.46 (−0.41, 1.34) | 0.27 | 1.041 (0.929, 1.166) | 1.045 (0.917, 1.191) | 0.48 |
| Mercury | 0.17 (−0.60, 0.93) | 0.34 (−0.39, 1.08) | 0.33 | 0.972 (0.879, 1.075) | 0.948 (0.798, 1.125) | 0.52 |
| Selenium | 0.53 (−0.01, 1.07) | 0.47 (−0.17, 1.11) | 0.14 | 1.122 (1.044, 1.206) | **1.142 (1.045, 1.248)** | 0.006 |
| Manganese | 0.63 (0.01, 1.25) | 0.45 (−0.26, 1.16) | 0.20 | 1.098 (1.010, 1.193) | 1.063 (0.936, 1.208) | 0.32 |

**Table 12. Survey-weighted SBP difference per IQR increase in lead, by sex.**

| Group | Estimate (95% CI) | p |
|---|---|---:|
| Men | 0.52 (−0.77, 1.81) | 0.40 |
| Women | **3.21 (2.26, 4.16)** | <0.001 |
| Difference (women − men) | 2.69 (1.17, 4.21) | 0.002 |

## 8. Tree ensembles

**Table 13. Test-set prediction of SBP.**

| Model | Predictors | Tuning | Test RMSE (mmHg) | Test R² |
|---|---|---|---:|---:|
| OLS | Confounders | – | 17.55 | 0.202 |
| Random forest | Confounders | mtry = 6, 500 trees | 17.30 | 0.225 |
| XGBoost | Confounders | depth 2, 355 trees | 17.33 | 0.223 |
| OLS | + 5 metals | – | 17.52 | 0.205 |
| Random forest | + 5 metals | mtry = 11, 500 trees | 17.41 | 0.215 |
| XGBoost | + 5 metals | depth 2, 447 trees | 17.28 | **0.227** |

**Table 14. Contribution of the metals to prediction: 5-fold cross-validation repeated 3 times.**

| Outcome | Model | Without metals | With metals | Gain, mean (SD) | Folds improved |
|---|---|---:|---:|---|---:|
| SBP (R²) | OLS | 0.231 | 0.233 | 0.003 (0.003) | 12/15 |
| SBP (R²) | Random forest | 0.241 | 0.247 | 0.006 (0.009) | 12/15 |
| SBP (R²) | XGBoost | 0.243 | 0.249 | 0.006 (0.006) | 12/15 |
| Hypertension (AUC) | Logistic regression | 0.772 | 0.772 | 0.000 (0.002) | 10/15 |
| Hypertension (AUC) | Random forest | 0.742 | 0.759 | 0.017 (0.006) | 15/15 |
| Hypertension (AUC) | XGBoost | 0.769 | 0.770 | 0.000 (0.003) | 9/15 |

Metals improved prediction only slightly. The random forest gained most for hypertension, but it
started from the lowest AUC and did not reach logistic regression.

**Importance.** Age and sex were the most important predictors in both models. Lead was the most
important metal: 3rd of 16 predictors in XGBoost (mean |SHAP| 1.2 mmHg) and 4th in the random
forest. Cadmium ranked 7th in XGBoost and 9th in the random forest; the other metals ranked low.

![Figure 10. Variable importance and SHAP.](output/figures/tree_importance_shap.png)

*Figure 10. Random-forest permutation importance, XGBoost mean |SHAP|, and SHAP values for lead.*

**Shapes.** The partial-dependence curves learned by the trees, with no curves or interactions
specified, agreed with the GAMs (Figure 11; Table 15): lead was flat below about 0.7 µg/dL and rose
above it, cadmium was flat and then rose above about 0.4 µg/L, and the other metals were nearly
flat.

![Figure 11. Partial dependence of SBP on each metal.](output/figures/tree_pd_metals.png)

*Figure 11. Partial dependence of SBP on each metal (5th–95th percentile): XGBoost (blue), random
forest (green) and the linear model (dashed), centred at the median.*

**Table 15. Partial-dependence effect of each metal on SBP (mmHg).**

| Metal | OLS, P75 vs P25 | Random forest | XGBoost | Range P5–P95, random forest | Range P5–P95, XGBoost |
|---|---:|---:|---:|---:|---:|
| Lead | 1.67 | 2.12 | 2.05 | 3.69 | 3.46 |
| Cadmium | 0.50 | 0.75 | 1.12 | 1.44 | 1.54 |
| Mercury | 0.49 | 0.61 | 0.57 | 0.93 | 0.73 |
| Selenium | 0.54 | 0.38 | 0.14 | 1.69 | 3.01 |
| Manganese | 0.49 | 0.32 | 0.22 | 1.15 | 0.86 |

**Effect modification.** The random forest learned a steeper lead curve in women than in men (IQR
effect 2.42 vs 1.68 mmHg); XGBoost (2.08 vs 2.01) did not. Neither model showed a consistent age
pattern for cadmium (random forest 0.98, 0.38 and 0.90 mmHg at 20–39, 40–59 and 60+ years).

![Figure 12. Effect modification in the tree ensembles.](output/figures/tree_pd_effect_modification.png)

*Figure 12. Partial dependence of SBP on lead by sex (top) and on cadmium by age group (bottom).*

## 9. Metal mixture: quantile g-computation

**Table 16. Change per one-quartile increase in all five metals together.**

| Outcome | Sample | n | Estimate (95% CI) | p |
|---|---|---:|---|---:|
| SBP, mmHg | All (pooled, 10 imputations) | 5,547 | **1.86 (0.93, 2.80)** | <0.001 |
| SBP, mmHg | Women | 3,029 | 2.46 (1.21, 3.72) | <0.001 |
| SBP, mmHg | Men | 2,518 | 1.22 (−0.15, 2.59) | 0.082 |
| Hypertension, OR | All (pooled, 10 imputations) | 5,547 | **1.22 (1.08, 1.38)** | 0.002 |

Lead carried about half of the positive weight (0.49), followed by selenium (0.26) and manganese
(0.16); cadmium had a small negative coefficient, consistent with its J-shape (Figure 13). In
women, selenium (0.35) and lead (0.33) contributed about equally; in men, manganese (0.54) and lead
(0.46) did.

![Figure 13. Mixture weights.](output/figures/mixture_qgcomp_weights.png)

*Figure 13. Coefficient of each metal in the mixture model (SBP change per quartile).*

**Is the joint dose–response linear?** A model with linear and squared quartile terms, with
bootstrap confidence intervals (200 resamples), found a convex joint dose–response: the quadratic
term was 1.22 mmHg (bootstrap SE 0.54, p = 0.024). Mean SBP changed little from the first to the
second quartile and rose more steeply at the third and fourth (Figure 14). The R version's check used
a linear conditional model, which cannot detect this curvature.

![Figure 14. Joint dose-response.](output/figures/mixture_qgcomp_dose_response.png)

*Figure 14. Mean predicted SBP when all five metals are set to each joint quartile, with 95%
bootstrap intervals and the quadratic fit.*

## 10. Bayesian kernel machine regression (new in Python)

BKMR estimates the joint effect of the metals as a smooth surface h(z), allowing non-linearity and
interactions between metals, and selects metals through inclusion indicators. In R the `bkmr`
package was dropped: 10,000 iterations were projected to take 5.5 hours and the sampler got stuck.
The Python version (`08b_bkmr.py`) fits the same model with three changes that make it fast:
a Gaussian predictive process with 100 knots, analytic integration of h and the covariate
coefficients, and the NUTS sampler (with Gibbs updates for the inclusion indicators) compiled with
JAX.

**Model.** SBP = Xβ + h(z) + ε, with z the five log metals (standardized), X the same confounders
as above (imputation 1, n = 5,547), and a Gaussian kernel K(z, z′) = exp(−Σ δⱼ rⱼ (zⱼ − z′ⱼ)²).
The inclusion indicator δⱼ ~ Bernoulli(0.5) gives each metal's posterior inclusion probability
(PIP). Two chains of 1,000 warm-up and 1,000 kept draws ran in 7 minutes.

**Convergence.** All parameters had r̂ between 0.999 and 1.001 and effective sample sizes above
1,100 (Figure 15).

![Figure 15. BKMR trace plots.](output/figures/mixture_bkmr_trace.png)

*Figure 15. Trace plots of the two chains for τ (variance of h), σ (residual SD) and lead's r × δ.*

**Table 17. Posterior inclusion probabilities.**

| Metal | PIP |
|---|---:|
| Lead | **1.00** |
| Cadmium | **1.00** |
| Mercury | 0.00 |
| Selenium | 0.01 |
| Manganese | 0.00 |

BKMR kept lead and cadmium and excluded the other three metals. The linear and qgcomp signals for
selenium and manganese were weak enough that the model preferred a surface without them.

![Figure 16. BKMR overall and single-metal effects.](output/figures/mixture_bkmr_overall.png)

*Figure 16. Left: SBP difference when all five metals are at a given percentile, vs all at their
medians. Right: SBP difference from the 25th to the 75th percentile of one metal, with the other
metals fixed at their 25th, 50th or 75th percentiles.*

**Table 18. Overall mixture effect: all metals at a given percentile vs all at the median (mmHg).**

| Percentile | 10th | 20th | 30th | 40th | 60th | 70th | 80th | 90th |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Estimate | 0.42 | 0.27 | 0.10 | 0.05 | 0.16 | 0.72 | **2.08** | **5.11** |
| 95% CrI | −1.57, 2.14 | −1.03, 1.44 | −0.78, 1.00 | −0.38, 0.58 | −0.32, 0.73 | −0.19, 1.77 | 0.59, 3.62 | 2.90, 7.34 |

The overall effect was flat up to the median and rose steeply above the 70th percentile, the same
convex shape as in quantile g-computation (Figure 14).

**Table 19. Single-metal effects: SBP difference, 75th vs 25th percentile of one metal (mmHg).**

| Metal | Others at 25th | Others at 50th | Others at 75th |
|---|---|---|---|
| Lead | 0.94 (−0.49, 2.40) | 1.51 (−0.11, 3.08) | **2.36 (0.49, 4.36)** |
| Cadmium | −1.27 (−2.95, 0.35) | −1.39 (−2.96, 0.30) | 0.14 (−1.43, 1.89) |

The lead effect grew as the other metals increased, which points to an interaction between lead
and cadmium. Cadmium's negative 25th-to-75th contrast at low and median levels reflects the dip
of its J-shaped curve (Figure 17).

![Figure 17. BKMR univariate curves.](output/figures/mixture_bkmr_univariate.png)

*Figure 17. Univariate exposure–response curves from BKMR (other metals at their medians), with
95% credible bands; the y-axes differ between panels.*

## Conclusions

The independent Python implementation confirms the R analysis. Blood lead was associated with
higher SBP, concentrated in women. Cadmium's association was J-shaped rather than linear. The five
metals had a modest, convex joint association with SBP, driven by lead. Metals added little to
individual-level prediction. BKMR, feasible in Python where it was not in R, independently selected
lead and cadmium as the metals that matter and showed the joint effect rising above the 70th
percentile of exposure.

## Reproducing these results

See [`README.md`](README.md) for the one-time setup (uv, Python 3.12 and all packages on the
external drive). Then, from this folder:

```bash
source env.sh
nohup caffeinate -i zsh run_all.sh > output/run_all.log 2>&1 &
```

All tables are in [`output/tables/`](output/tables/) and all figures in
[`output/figures/`](output/figures/).

## Appendix: imputation diagnostics

![Figure A1. MICE convergence.](output/figures/mice_convergence.png)

*Figure A1. Mean and SD of imputed values across the 20 MICE iterations (10 chains).*

![Figure A2. Observed vs imputed distributions.](output/figures/mice_density.png)

*Figure A2. Distributions of observed (black) and imputed (coloured) values.*

![Figure A3. KNN cross-validation.](output/figures/knn_cv_error.png)

*Figure A3. Cross-validated KNN error by k.*
