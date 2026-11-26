---
title: "Blood Metals and Blood Pressure in US Adults: A Statistical Learning Analysis of NHANES 2021–2023"
author: "Raj Subedi"
date: "November 2026"
---

# Abstract

**Background.** Lead and cadmium are established cardiovascular toxicants, but the shape of their associations with blood pressure, and whether these differ by sex and age, is less clear. Selenium, mercury and manganese have been studied far less.

**Methods.** We analyzed 5,547 adults aged 20 years and older from the National Health and Nutrition Examination Survey (NHANES) August 2021–August 2023 with blood lead, cadmium, total mercury, selenium and manganese measurements. Systolic blood pressure (SBP) was corrected for antihypertensive treatment (+10 mmHg if treated). Missing covariates were multiply imputed. We compared adjusted linear regression, subset selection (exhaustive, forward, backward), ridge regression, the lasso and elastic net, generalized additive models (GAMs), tree ensembles (random forest, XGBoost), quantile g-computation for the five metals as a mixture, and seven classifiers of hypertension (logistic regression, LDA, QDA, naive Bayes, KNN, random forest, XGBoost). The main estimates were repeated with the NHANES survey design.

**Results.** An interquartile-range (IQR) increase in blood lead (0.49 to 1.18 µg/dL) was associated with 1.73 mmHg higher SBP (95% CI 0.99, 2.47; survey-weighted 1.83, 1.01 to 2.66). The association was concentrated in women (weighted 3.21 mmHg, 2.26 to 4.16) and absent in men (0.51 mmHg, −0.78 to 1.80; difference p = 0.002). Cadmium had no linear association but a clearly non-linear, J-shaped relationship (GAM effective degrees of freedom 3.5; ΔAIC +18.5 when forced linear), and its curve varied with age. Subset selection and the lasso consistently selected the same additional terms: squared lead, cadmium and selenium, and lead × sex. Random forest and XGBoost, given no information about curves or interactions, recovered the same patterns: a lead effect of similar size (partial-dependence IQR effect 1.55–1.84 mmHg), a J-shaped cadmium curve, a steeper lead curve in women and a steeper cadmium curve in younger adults. Increasing all five metals together by one quartile was associated with 1.86 mmHg higher SBP (0.92, 2.79) and higher odds of hypertension (OR 1.22, 1.08 to 1.38), driven mainly by lead and stronger in women (2.44 vs 1.25 mmHg). Metals added little to the prediction of SBP (cross-validated R² gain 0.003–0.007 across linear regression, random forest and XGBoost) or hypertension (test AUC change ≤ 0.012); logistic regression, LDA and XGBoost classified best (AUC 0.78). Selenium was associated with higher odds of hypertension (weighted OR per IQR 1.14, 1.05 to 1.25).

**Conclusions.** Blood lead is associated with higher SBP in US women at current, low exposure levels, and cadmium's association is non-linear, which a linear model misses. Penalized regression, GAMs and tree ensembles identified these patterns consistently, the five metals together had a modest joint association with SBP driven by lead, and metals were weak predictors of blood pressure at the individual level.

# 1. Introduction

Hypertension affects nearly half of US adults and is a leading modifiable risk factor for cardiovascular disease. Environmental metals are suspected contributors. Lead exposure has been linked to higher blood pressure and cardiovascular disease in many studies [1], and cadmium accumulates in the kidney with possible effects on vascular function. Evidence for mercury, selenium and manganese is sparser and less consistent.

Three questions remain open. First, most analyses assume a linear dose–response on the log scale, which can miss thresholds or curvature. Second, associations may differ by sex and age; lead, for example, is stored in bone and can be released during physiological changes such as menopause. Third, metals are measured together, and the relevant model, including which non-linear terms and interactions matter, is not known in advance.

Statistical learning methods are well suited to these questions [2]. Subset selection and penalized regression can choose among many candidate terms; GAMs estimate dose–response curves without assuming their shape; tree ensembles such as random forests and boosting learn non-linearity and interactions without any terms being specified; mixture methods such as quantile g-computation estimate the joint effect of correlated co-exposures; and classification methods test whether metals improve the identification of people with hypertension. The August 2021–August 2023 NHANES cycle, the first after the COVID-19 pandemic, provides current national data with blood measurements of five metals.

**Aims.** Using NHANES 2021–2023, we (1) estimated adjusted associations of five blood metals with SBP and hypertension; (2) used subset selection and penalized regression to identify non-linear and interaction terms; (3) characterized dose–response shapes and their variation by sex and age with GAMs; (4) checked these shapes and interactions with tree ensembles that were not told about them; (5) estimated the joint association of the five metals as a mixture; (6) compared prediction and classification with and without metals; and (7) checked the main results under the NHANES complex survey design.

# 2. Methods

## 2.1 Data source and study population

NHANES is a continuous, nationally representative survey of the US civilian non-institutionalized population, combining interviews, physical examinations and laboratory tests. We used the August 2021–August 2023 cycle (files with suffix `_L`). Of 11,933 participants, we included adults aged 20 years or older who were not pregnant, had all five blood metals measured, and had SBP and antihypertensive medication status available (Table 1). This gave **5,547 participants**; 4,037 had complete data on all covariates.

**Table 1. Participant flow.**

| Step | N | Excluded |
|---|---:|---:|
| All participants, NHANES 2021–2023 | 11,933 | |
| Aged 20 years or older | 7,809 | 4,124 |
| Not pregnant | 7,768 | 41 |
| All five blood metals measured | 5,733 | 2,035 |
| SBP and medication status available | 5,547 | 186 |
| Complete covariates (complete-case sample) | 4,037 | 1,510 |

## 2.2 Exposures: blood metals

Blood lead, cadmium, total mercury, selenium and manganese were measured by inductively coupled plasma mass spectrometry (file `PBCD_L`). Values below the limit of detection (LOD) were assigned LOD/√2 by NCHS; this affected 18.0% of mercury values, 0.7% of cadmium values, and none of the others. Metals were log-transformed. For comparability across metals, effects are expressed **per interquartile-range (IQR) increase** in the log metal, i.e. moving from the 25th to the 75th percentile (Table 3). Because the spread of the metals differs greatly (the 75th percentile is 1.2 times the 25th for selenium but 5.8 times for mercury), a per-doubling scale would not be comparable across metals.

## 2.3 Outcomes

**Systolic blood pressure.** SBP was the mean of up to three oscillometric readings (`BPXO_L`; 99.7% of participants had all three). Participants taking prescribed antihypertensive medication (`BPQ_L`: BPQ150) had 10 mmHg added to SBP (and 5 mmHg to diastolic BP), a standard correction for treatment effects in studies of quantitative blood pressure traits [3]. Excluding treated participants would remove many older adults and bias associations toward the null; adjusting for medication would adjust for a consequence of the outcome.

**Hypertension.** Hypertension was defined as SBP ≥ 130 mmHg, diastolic BP ≥ 80 mmHg, or current use of antihypertensive medication [4]. A 140/90 mmHg definition was used as a sensitivity analysis.

## 2.4 Covariates

Covariates were chosen a priori as potential confounders: age (with a quadratic term), sex, race and Hispanic origin, education, family income-to-poverty ratio, body mass index (BMI), smoking status (never, former, current), serum cotinine (log), alcohol use (never, not in the past year, current), diabetes (self-report or treatment), and estimated glomerular filtration rate (eGFR; CKD-EPI 2021 creatinine equation without race [5]). Because eGFR may lie on the pathway between cadmium and blood pressure, models were also run without it.

## 2.5 Missing data

Among the 5,547 participants, covariates were missing for 27% (mostly income-to-poverty ratio, 12.7%, and alcohol, 11.8%; Appendix Table A1). Participants with missing covariates had slightly higher SBP and lead, so a complete-case analysis could be biased. We used multiple imputation by chained equations [6] with 10 imputations and 20 iterations: predictive mean matching for continuous covariates (cotinine on the log scale) and multinomial models for categorical covariates. The imputation model included all covariates, the log metals, and the outcomes. Diagnostics showed good convergence and plausible imputed distributions (Appendix Figures A1–A2).

The statistical learning methods were applied to the first completed dataset. The main regression estimates were pooled over all 10 imputations using Rubin's rules, and the complete-case sample was used as a sensitivity analysis.

## 2.6 Statistical analysis

**Linear regression (baseline).** SBP was regressed on the five metals (per IQR) and all covariates.

**Candidate terms.** To examine non-linearity and effect modification, we created 15 candidate terms: the square of each centered metal, each metal × age (centered at 50 years, per 10 years), and each metal × sex. The covariates and the five metal main effects were kept in every model, so that selected interactions and squared terms were always accompanied by their main effects (the hierarchy principle).

**Subset selection.** Using `regsubsets` [7], we searched the 15 candidate terms by exhaustive search, forward stepwise and backward stepwise selection, with covariates and main effects forced in. Models were compared by Mallows' Cp, BIC and adjusted R².

**Penalized regression.** Ridge regression, the lasso and the elastic net were fitted with `glmnet` [8], penalizing only the 15 candidate terms (penalty factor 0 for covariates and main effects). The tuning parameter λ was chosen by 10-fold cross-validation (`lambda.min`, and the more conservative `lambda.1se`), and the elastic net mixing parameter α by cross-validation over 0.1–0.9. Stability of the lasso selection was assessed by repeating it in each of the 10 imputed datasets.

**Prediction comparison.** The data were split 80/20 into training and test sets. All methods were tuned on the training set only and compared by test mean squared error (MSE) and test R².

**Generalized additive models.** GAMs were fitted with `mgcv` using REML smoothness selection [9], with a penalized regression spline for each log metal and for age, and the other covariates entered linearly. For each metal we report the effective degrees of freedom (edf; edf ≈ 1 indicates a straight line) and the change in AIC when that metal was forced to be linear. Effect sizes were computed as the difference in predicted SBP between percentiles of each metal, with confidence intervals from the model's covariance matrix. Sex differences were tested with separate curves for men and women (`s(metal, by = sex)`), and age differences with tensor-product interaction surfaces (`ti(metal, age)`). The main GAM was refitted in each imputed dataset.

**Classification.** Hypertension (130/80) was classified with logistic regression, linear discriminant analysis (LDA), quadratic discriminant analysis (QDA), naive Bayes and K-nearest neighbors (KNN) on the same 80/20 split. For KNN, predictors were standardized using training-set means and SDs, and k was chosen by 10-fold cross-validation. Each method was fitted with covariates only and with covariates plus metals, and compared by test accuracy, sensitivity, specificity and area under the ROC curve (AUC). Adjusted odds ratios were estimated by logistic regression pooled over the imputations.

**Tree ensembles.** Random forests [11] (`randomForest`, 500 trees) and gradient boosting with XGBoost [12] were fitted for SBP and for hypertension, with the same covariates and the five metals (IQR-scaled log values), and with covariates only. No non-linear or interaction terms were supplied. On the training set, the random-forest `mtry` was chosen by out-of-bag error and the XGBoost tree depth (1–4) and number of trees by 5-fold cross-validation with early stopping (learning rate 0.02, row and column subsampling 0.8). Models were evaluated on the same 80/20 split as above. Variable importance was measured by random-forest permutation importance and by the mean absolute SHAP value from XGBoost [13]. The shape of each metal's association was estimated by partial dependence [14] over the 5th–95th percentile, and its size by the partial-dependence difference between the 75th and 25th percentiles (comparable to Table 4). Effect modification was examined, without specifying it, by partial dependence of lead with sex set to female or male, and of cadmium within age groups (20–39, 40–59, 60+). Finally, the contribution of the metals to prediction was estimated by 5-fold cross-validation repeated three times, with the tuning parameters fixed.

**Mixture analysis.** The joint association of the five metals was estimated with quantile g-computation [15] (`qgcomp`): each metal is converted to quartiles, and the mixture effect ψ is the change in the outcome when all five metals increase by one quartile at the same time, adjusted for the same covariates. ψ was estimated for SBP and for hypertension (as an odds ratio), in imputation 1 and pooled over the 10 imputations with Rubin's rules, and separately in women and men. Each metal's contribution is reported as its coefficient per quartile and its weight within the positive or negative direction. A bootstrap model (200 resamples) with a quadratic term was used to check whether the joint dose–response was linear. Bayesian kernel machine regression [16] was also attempted, but with n = 5,547 its MCMC took over five hours and the kernel variance parameter repeatedly collapsed to zero; it is therefore not reported.

**Survey-weighted analysis.** The main linear and logistic models, and the lead × sex interaction, were refitted with the `survey` package [10] using the phlebotomy weights (WTPH2YR), masked variance units (SDMVPSU) and strata (SDMVSTRA). The design was built on all NHANES 2021–2023 participants and then restricted to the analysis sample (domain analysis). With 30 PSUs in 15 strata, inference used 15 design degrees of freedom.

**Software.** All analyses used R 4.6.1 with the packages haven, dplyr, mice, leaps, glmnet, mgcv, MASS, e1071, class, survey, corrplot, randomForest, xgboost and qgcomp. The analysis is organized as nine scripts (Appendix B).

# 3. Results

## 3.1 Participant characteristics

The 5,547 participants had a mean age of 54.2 years (SD 16.9); 54.6% were women and 31.8% were taking antihypertensive medication (Table 2). Participants with hypertension (55.2%) were older and had higher BMI, lower eGFR, more diabetes, and higher blood lead and cadmium than those without; mercury, selenium and manganese did not differ. With survey weights, the estimated prevalence of hypertension among US adults was 48.9% (95% CI 46.8, 50.9) by the 130/80 definition and 33.6% (31.2, 36.0) by the 140/90 definition (Appendix Table A3).

**Table 2. Characteristics of participants, overall and by hypertension status (130/80 mmHg; unweighted).**

| Characteristic | Overall | No hypertension | Hypertension | p |
|---|---|---|---|---|
| N | 5,547 | 2,487 | 3,060 | |
| Age, years, mean (SD) | 54.2 (16.9) | 47.0 (17.0) | 60.1 (14.4) | <0.001 |
| Female, n (%) | 3,029 (54.6) | 1,453 (58.4) | 1,576 (51.5) | <0.001 |
| Race/Hispanic origin, n (%) | | | | <0.001 |
| — Non-Hispanic White | 3,322 (59.9) | 1,486 (59.8) | 1,836 (60.0) | |
| — Non-Hispanic Black | 636 (11.5) | 213 (8.6) | 423 (13.8) | |
| — Mexican American | 375 (6.8) | 195 (7.8) | 180 (5.9) | |
| — Other Hispanic | 559 (10.1) | 286 (11.5) | 273 (8.9) | |
| — Non-Hispanic Asian | 305 (5.5) | 152 (6.1) | 153 (5.0) | |
| — Other/multiracial | 350 (6.3) | 155 (6.2) | 195 (6.4) | |
| College graduate or higher, n (%) | 2,014 (36.3) | 1,044 (42.0) | 970 (31.7) | <0.001 |
| Income-to-poverty ratio, mean (SD) | 2.9 (1.6) | 3.0 (1.7) | 2.9 (1.6) | 0.003 |
| BMI, kg/m², mean (SD) | 29.7 (7.1) | 28.0 (6.5) | 31.2 (7.2) | <0.001 |
| Current smoker, n (%) | 816 (14.7) | 347 (14.0) | 469 (15.3) | <0.001 |
| Current alcohol use, n (%) | 4,123 (74.3) | 1,931 (77.6) | 2,192 (71.6) | <0.001 |
| Diabetes, n (%) | 878 (15.8) | 186 (7.5) | 692 (22.6) | <0.001 |
| eGFR, mL/min/1.73 m², mean (SD) | 90.8 (21.1) | 97.7 (19.2) | 85.2 (20.9) | <0.001 |
| On antihypertensive medication, n (%) | 1,766 (31.8) | 0 (0.0) | 1,766 (57.7) | <0.001 |
| SBP, measured, mmHg, mean (SD) | 122.9 (18.0) | 111.5 (9.6) | 132.1 (18.0) | <0.001 |
| SBP, treatment-corrected, mmHg, mean (SD) | 126.1 (19.8) | 111.5 (9.6) | 137.9 (18.0) | <0.001 |
| Lead, µg/dL, median [IQR] | 0.76 [0.49, 1.18] | 0.66 [0.43, 1.03] | 0.84 [0.55, 1.26] | <0.001 |
| Cadmium, µg/L, median [IQR] | 0.27 [0.17, 0.46] | 0.25 [0.16, 0.41] | 0.29 [0.18, 0.50] | <0.001 |
| Mercury, µg/L, median [IQR] | 0.56 [0.23, 1.33] | 0.57 [0.23, 1.35] | 0.55 [0.23, 1.33] | 0.894 |
| Selenium, µg/L, median [IQR] | 177.8 [164.4, 193.2] | 177.1 [164.3, 192.5] | 178.2 [164.6, 193.7] | 0.269 |
| Manganese, µg/L, median [IQR] | 8.79 [7.11, 10.99] | 8.77 [7.12, 10.99] | 8.82 [7.09, 10.99] | 0.839 |

*Covariates from imputed dataset 1. p-values from t-tests, Wilcoxon tests or chi-square tests. Full categories for education, smoking and alcohol are in `output/tables/table1_by_hypertension.csv`.*

## 3.2 Blood metal distributions and correlations

All metals were right-skewed and approximately log-normal (Figure 1; Table 3). Lead rose steeply with age (Spearman r = 0.44) and was higher in men at every age; cadmium was higher in women (Appendix Table A2). Correlations between the log metals were weak, the largest being lead–cadmium (r = 0.35; Figure 2). Collinearity among the exposures was therefore not a major concern; the analytic challenge was rather the large number of possible non-linear and interaction terms.

**Table 3. Blood metal concentrations (unweighted) and IQR definitions.**

| Metal | Geometric mean | P25 | Median | P75 | P95 | % < LOD | P75 / P25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lead (µg/dL) | 0.772 | 0.490 | 0.755 | 1.176 | 2.362 | 0.0 | 2.40 |
| Cadmium (µg/L) | 0.295 | 0.171 | 0.269 | 0.462 | 1.282 | 0.7 | 2.69 |
| Mercury (µg/L) | 0.584 | 0.230 | 0.560 | 1.330 | 4.284 | 18.0 | 5.78 |
| Selenium (µg/L) | 179.1 | 164.4 | 177.8 | 193.2 | 221.9 | 0.0 | 1.18 |
| Manganese (µg/L) | 8.897 | 7.110 | 8.790 | 10.990 | 15.867 | 0.0 | 1.55 |

![**Figure 1.** Distributions of the five blood metals on the original scale (top) and log scale (bottom).](output/figures/metal_histograms.png){width=6.5in}

![**Figure 2.** Spearman correlations between the log blood metals.](output/figures/metal_correlations.png){width=4in}

![**Figure 3.** Treatment-corrected SBP against each log metal and against age, with lowess smooth (unadjusted).](output/figures/sbp_vs_metals.png){width=6.5in}

Unadjusted, SBP rose with lead (Spearman r = 0.27) and slightly with cadmium (r = 0.12), but these crude correlations are confounded by age, which was strongly associated with both SBP (r = 0.45) and lead (Figure 3).

## 3.3 Adjusted linear associations

After adjustment, an IQR increase in lead was associated with **1.73 mmHg higher SBP** (95% CI 0.99, 2.47; p < 0.001) (Table 4). This was robust in every sensitivity analysis (complete-case 1.41; without eGFR 1.71; uncorrected SBP 1.68). Manganese showed a borderline association (0.64 mmHg, 0.01 to 1.26) that disappeared in the complete-case analysis (0.23, −0.47 to 0.93). Selenium was borderline (0.53, −0.01 to 1.07). Cadmium and mercury showed no linear association.

**Table 4. Adjusted difference in SBP (mmHg, 95% CI) per IQR increase in each metal.**

| Metal | Pooled over 10 imputations (main) | p | Complete case (n = 4,037) | Without eGFR | Uncorrected SBP |
|---|---|---:|---|---|---|
| Lead | **1.73 (0.99, 2.47)** | <0.001 | 1.41 (0.58, 2.23) | 1.71 (0.97, 2.44) | 1.68 (0.98, 2.38) |
| Cadmium | 0.22 (−0.63, 1.07) | 0.62 | 0.24 (−0.72, 1.20) | 0.21 (−0.64, 1.05) | 0.29 (−0.51, 1.09) |
| Mercury | 0.17 (−0.60, 0.93) | 0.67 | 0.44 (−0.39, 1.28) | 0.17 (−0.59, 0.93) | 0.09 (−0.63, 0.81) |
| Selenium | 0.53 (−0.01, 1.07) | 0.056 | 0.40 (−0.20, 1.00) | 0.53 (−0.01, 1.07) | 0.41 (−0.10, 0.92) |
| Manganese | 0.64 (0.01, 1.26) | 0.045 | 0.23 (−0.47, 0.93) | 0.66 (0.04, 1.28) | 0.74 (0.16, 1.33) |

*All models adjusted for age, age², sex, race/Hispanic origin, education, income-to-poverty ratio, BMI, smoking, log cotinine, alcohol, diabetes and eGFR (except where noted).*

## 3.4 Subset selection and penalized regression

**Subset selection.** Exhaustive search, forward stepwise and backward stepwise selection chose identical models. BIC selected 4 of the 15 candidate terms (**lead², cadmium², selenium², lead × sex**); Cp and adjusted R² selected 8, adding cadmium × age, selenium × age, cadmium × sex and manganese × sex (Figure 4).

![**Figure 4.** Subset selection criteria by number of candidate terms added to the model (exhaustive search); red points mark the optimum.](output/figures/subset_selection_criteria.png){width=6.5in}

**Penalized regression.** At the cross-validated `lambda.min`, the lasso retained 10 of the 15 candidate terms, including all four chosen by BIC; the elastic net (selected α = 0.2) gave nearly identical estimates (Table 5; Figures 5–6). Ridge regression shrank all terms without setting any to zero. The lasso selection was perfectly stable: the same 10 terms were selected in all 10 imputed datasets. However, at the more conservative `lambda.1se`, none of the 15 terms was retained, indicating that the evidence for any single non-linear or interaction term is modest.

**Table 5. Coefficients of the metal terms by method (SBP, mmHg; metals in IQR units).**

| Term | OLS (all terms) | Ridge | Lasso (λ min) | Lasso (λ 1se) | Elastic net |
|---|---:|---:|---:|---:|---:|
| Lead | 0.14 | 0.66 | 0.43 | 1.72 | 0.47 |
| Cadmium | −0.67 | −0.56 | −0.50 | 0.22 | −0.51 |
| Mercury | 0.20 | 0.14 | 0.22 | 0.16 | 0.22 |
| Selenium | 0.92 | 0.90 | 0.95 | 0.53 | 0.96 |
| Manganese | 1.26 | 1.04 | 1.03 | 0.65 | 1.03 |
| Lead² | 0.81 | 0.57 | 0.65 | 0 | 0.64 |
| Cadmium² | 0.94 | 0.75 | 0.86 | 0 | 0.85 |
| Mercury² | −0.44 | −0.36 | −0.21 | 0 | −0.23 |
| Selenium² | −0.26 | −0.20 | −0.21 | 0 | −0.21 |
| Manganese² | 0.06 | 0.01 | 0 | 0 | 0 |
| Lead × age | 0.00 | 0.04 | 0 | 0 | 0 |
| Cadmium × age | 0.36 | 0.33 | 0.31 | 0 | 0.32 |
| Mercury × age | 0.01 | 0.01 | 0 | 0 | 0 |
| Selenium × age | −0.32 | −0.27 | −0.25 | 0 | −0.25 |
| Manganese × age | 0.17 | 0.15 | 0.09 | 0 | 0.10 |
| Lead × female | 2.11 | 1.35 | 1.75 | 0 | 1.70 |
| Cadmium × female | 1.02 | 0.90 | 0.72 | 0 | 0.75 |
| Mercury × female | 0.14 | 0.20 | 0 | 0 | 0 |
| Selenium × female | 0.26 | 0.11 | 0 | 0 | 0 |
| Manganese × female | −1.08 | −0.69 | −0.61 | 0 | −0.63 |

*Main effects (first five rows) were unpenalized and are never zero. Main effects are evaluated at the reference values of the other terms (mean metal level, age 50, men), so they differ from Table 4.*

![**Figure 5.** Ten-fold cross-validation curves for ridge, lasso and elastic net.](output/figures/glmnet_cv_curves.png){width=6.5in}

![**Figure 6.** Lasso coefficient paths for the 15 candidate terms; dashed lines mark λ min and λ 1se.](output/figures/lasso_paths_metal_terms.png){width=5.5in}

**Prediction.** Adding metals improved the prediction of SBP only marginally (Table 6). Covariates alone explained 25.3% of test-set variance; adding the five metals raised this to 25.9%, and the best model (BIC subset) to 26.7%. Ridge, lasso and elastic net performed similarly.

**Table 6. Test-set prediction of SBP (20% held-out data).**

| Model | Test MSE | Test RMSE (mmHg) | Test R² |
|---|---:|---:|---:|
| OLS: covariates only | 307.1 | 17.52 | 0.253 |
| OLS: + 5 metals | 304.5 | 17.45 | 0.259 |
| OLS: + 5 metals + all 15 candidate terms | 303.3 | 17.42 | 0.262 |
| Best subset (BIC; 5 metals + 4 terms) | 301.5 | 17.36 | **0.267** |
| Ridge (λ min) | 302.7 | 17.40 | 0.264 |
| Lasso (λ min) | 302.4 | 17.39 | 0.264 |
| Lasso (λ 1se) | 304.6 | 17.45 | 0.259 |
| Elastic net (α = 0.2) | 302.5 | 17.39 | 0.264 |

## 3.5 Generalized additive models

The GAM explained 24.8% of the deviance in SBP (adjusted R² 0.244); basis-dimension checks were satisfactory for all smooth terms. The estimated curves are shown in Figure 7 and summarized in Table 7.

- **Lead** rose steadily across its range (edf 2.3, p < 0.001), slightly more steeply above the median; forcing it to be linear changed AIC by only +1.4, so a log-linear model is an adequate summary.
- **Cadmium** was clearly non-linear (edf 3.5, p < 0.001; ΔAIC +18.5 if forced linear). SBP was flat at low concentrations and rose above approximately 0.3 µg/L (J-shape). This explains why the linear cadmium coefficient was null (Table 4): a straight line averages a flat lower range with a rising upper range. The upturn at the lowest values falls in the region of values below the LOD and should not be interpreted.
- **Selenium** showed an inverted-U shape (edf 2.7, p = 0.024; ΔAIC +3.7), with wide confidence bands at both extremes.
- **Manganese** was linear (edf 1.0, p = 0.034) and **mercury** showed no association (p = 0.83).

These results were essentially identical in all 10 imputed datasets (edf ranges ≤ 0.05; Appendix Table A4).

![**Figure 7.** GAM partial effects of each log₂ metal and age on SBP, with 95% confidence bands and data rug.](output/figures/gam_metal_curves.png){width=6.5in}

**Table 7. GAM results for each metal.**

| Metal | edf | p | ΔAIC if forced linear | SBP difference, P75 vs P25 (95% CI) | SBP difference, P90 vs P10 (95% CI) |
|---|---:|---:|---:|---|---|
| Lead | 2.33 | <0.001 | +1.42 | 1.49 (0.54, 2.43) | 2.79 (1.29, 4.29) |
| Cadmium | 3.50 | <0.001 | **+18.52** | −0.31 (−1.53, 0.91) | 0.13 (−1.77, 2.03) |
| Mercury | 1.08 | 0.83 | −0.14 | 0.14 (−0.63, 0.92) | 0.24 (−1.11, 1.60) |
| Selenium | 2.66 | 0.024 | +3.69 | 0.87 (0.14, 1.60) | 1.65 (0.44, 2.87) |
| Manganese | 1.00 | 0.034 | −0.10 | 0.67 (0.05, 1.29) | 1.32 (0.10, 2.53) |

*A positive ΔAIC means the smooth curve fits better than a straight line. For cadmium, percentile contrasts understate the association because of the J-shape; the curve (Figure 7) is the appropriate summary.*

**Differences by sex.** Allowing separate curves for men and women improved the fit for lead (ΔAIC −15.7, p < 0.001) and, to a lesser extent, cadmium (ΔAIC −5.4, p = 0.018), but not for the other metals (Table 8). In women, SBP rose with lead across the whole range; in men, the curve was flat up to about the median and rose only at higher concentrations (Figure 8).

**Table 8. Sex- and age-specific curves (GAM).**

| Metal | Sex-specific curves: ΔAIC | p | Metal × age surface: edf | p | ΔAIC |
|---|---:|---:|---:|---:|---:|
| Lead | **−15.67** | <0.001 | 1.61 | 0.69 | +2.54 |
| Cadmium | −5.39 | 0.018 | 1.02 | **0.010** | −3.23 |
| Mercury | +1.39 | 0.34 | 2.76 | 0.27 | −0.23 |
| Selenium | +3.56 | 0.72 | 1.02 | **0.023** | −3.04 |
| Manganese | −1.68 | 0.095 | 1.85 | 0.23 | +0.15 |

*Negative ΔAIC = the more flexible model fits better.*

![**Figure 8.** GAM partial effect of log₂ lead on SBP in men (left) and women (right).](output/figures/gam_lead_by_sex.png){width=6.5in}

**Differences by age.** The lead curve did not change with age (ti term p = 0.69). In contrast, the shapes of the cadmium (p = 0.010) and selenium (p = 0.023) curves varied with age (Figures 9–10). Thus, effect modification was by sex for lead and by age for cadmium.

![**Figure 9.** Predicted SBP by log₂ lead and age (GAM with lead × age interaction surface).](output/figures/gam_lead_age_surface.png){width=5in}

![**Figure 10.** Predicted SBP by log₂ cadmium and age (GAM with cadmium × age interaction surface).](output/figures/gam_cadmium_age_surface.png){width=5in}

## 3.6 Classification of hypertension

**Adjusted odds ratios.** No metal except selenium was associated with hypertension (Table 9). Lead, despite its association with continuous SBP, was not associated with hypertension (OR per IQR 1.04, 0.94 to 1.14). Selenium was associated with higher odds (OR 1.12, 1.04 to 1.21), also under the 140/90 definition (1.10, 1.02 to 1.18). Manganese was associated under the 130/80 definition only.

**Table 9. Adjusted odds ratios (95% CI) for hypertension per IQR increase, pooled over imputations.**

| Metal | Hypertension 130/80 | p | Hypertension 140/90 | p |
|---|---|---:|---|---:|
| Lead | 1.037 (0.940, 1.144) | 0.47 | 1.045 (0.941, 1.160) | 0.41 |
| Cadmium | 1.038 (0.926, 1.162) | 0.52 | 1.028 (0.913, 1.159) | 0.64 |
| Mercury | 0.973 (0.879, 1.076) | 0.59 | 0.979 (0.881, 1.089) | 0.70 |
| Selenium | **1.122 (1.044, 1.206)** | 0.002 | **1.095 (1.017, 1.178)** | 0.016 |
| Manganese | 1.099 (1.011, 1.195) | 0.026 | 1.029 (0.944, 1.122) | 0.52 |

**Classifier comparison.** Logistic regression and LDA performed best (test AUC 0.776–0.777, accuracy 0.73), followed by KNN (AUC 0.765; k = 75 selected by cross-validation, Appendix Figure A3), naive Bayes (0.758) and QDA (0.746) (Table 10; Figure 11). Adding metals increased AUC by at most 0.009.

**Table 10. Test-set classification of hypertension (130/80).**

| Method | Predictors | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---:|---:|---:|---:|
| Logistic regression | Covariates | 0.720 | 0.801 | 0.622 | 0.774 |
| | + metals | 0.725 | 0.806 | 0.626 | 0.776 |
| LDA | Covariates | 0.720 | 0.800 | 0.624 | 0.775 |
| | + metals | **0.729** | **0.816** | 0.624 | **0.777** |
| QDA | Covariates | 0.679 | 0.680 | **0.678** | 0.745 |
| | + metals | 0.683 | 0.693 | 0.672 | 0.746 |
| Naive Bayes | Covariates | 0.679 | 0.693 | 0.662 | 0.752 |
| | + metals | 0.696 | 0.714 | 0.674 | 0.758 |
| KNN | Covariates (k = 101) | 0.711 | 0.793 | 0.612 | 0.756 |
| | + metals (k = 75) | 0.724 | 0.796 | 0.636 | 0.765 |

![**Figure 11.** ROC curves for the five classifiers (covariates + metals), test set.](output/figures/roc_curves.png){width=4.5in}

The near-identical performance of logistic regression and LDA suggests an approximately linear boundary between classes. QDA's class-specific covariance matrices added variance without reducing bias, and naive Bayes' independence assumption is violated by the correlated covariates (age, BMI, eGFR, diabetes).

## 3.7 Survey-weighted analysis

The main findings were unchanged under the NHANES survey design (Table 11). The weighted lead–SBP association was 1.83 mmHg per IQR (1.01, 2.66), and the selenium–hypertension odds ratio was 1.14 (1.05, 1.25). Manganese was no longer associated with SBP or hypertension.

**Table 11. Unweighted vs. survey-weighted estimates per IQR increase (pooled over imputations).**

| Metal | SBP, unweighted | SBP, weighted | p (weighted) | OR, unweighted | OR, weighted | p (weighted) |
|---|---|---|---:|---|---|---:|
| Lead | 1.73 (0.99, 2.47) | **1.83 (1.01, 2.66)** | <0.001 | 1.037 (0.940, 1.144) | 1.004 (0.899, 1.122) | 0.94 |
| Cadmium | 0.22 (−0.63, 1.07) | 0.45 (−0.41, 1.32) | 0.28 | 1.038 (0.926, 1.162) | 1.043 (0.914, 1.189) | 0.51 |
| Mercury | 0.17 (−0.60, 0.93) | 0.35 (−0.38, 1.07) | 0.33 | 0.973 (0.879, 1.076) | 0.948 (0.798, 1.127) | 0.52 |
| Selenium | 0.53 (−0.01, 1.07) | 0.47 (−0.17, 1.11) | 0.14 | 1.122 (1.044, 1.206) | **1.142 (1.045, 1.248)** | 0.006 |
| Manganese | 0.64 (0.01, 1.26) | 0.45 (−0.25, 1.16) | 0.19 | 1.099 (1.011, 1.195) | 1.064 (0.936, 1.209) | 0.32 |

In the weighted model with a lead × sex interaction, the association was confined to women (Table 12).

**Table 12. Survey-weighted SBP difference (mmHg) per IQR increase in lead, by sex.**

| Group | Estimate (95% CI) | p |
|---|---|---:|
| Men | 0.51 (−0.78, 1.80) | 0.41 |
| Women | **3.21 (2.26, 4.16)** | <0.001 |
| Difference (women − men) | 2.70 (1.18, 4.21) | 0.002 |

## 3.8 Tree ensembles

**Prediction.** On the test set, the random forest with metals had the highest R² for SBP (0.275), followed by XGBoost (0.270) and linear regression (0.259) (Table 13). Over repeated cross-validation, however, the metals added little to any model: R² increased by 0.003 for linear regression, 0.007 for the random forest and 0.004 for XGBoost (Table 14). For hypertension, XGBoost (test AUC 0.778) matched logistic regression and LDA, while the random forest was lower (0.768); metals changed the AUC of logistic regression and XGBoost by less than 0.001 in cross-validation and that of the random forest by 0.010, from a lower baseline.

**Table 13. Test-set prediction of SBP by tree ensembles (same 20% held-out data as Table 6).**

| Model | Predictors | Tuning | Test MSE | Test RMSE (mmHg) | Test R² |
|---|---|---|---:|---:|---:|
| OLS | Covariates | – | 307.1 | 17.52 | 0.253 |
| OLS | + 5 metals | – | 304.5 | 17.45 | 0.259 |
| Random forest | Covariates | mtry = 2, 500 trees | 306.7 | 17.51 | 0.254 |
| Random forest | + 5 metals | mtry = 4, 500 trees | 298.2 | 17.27 | **0.275** |
| XGBoost | Covariates | depth 3, 314 trees | 303.0 | 17.41 | 0.263 |
| XGBoost | + 5 metals | depth 3, 285 trees | 300.1 | 17.32 | 0.270 |

**Table 14. Contribution of the metals to prediction: 5-fold cross-validation repeated 3 times (15 folds).**

| Outcome | Model | Without metals | With metals | Gain, mean (SD) | Folds improved |
|---|---|---:|---:|---|---:|
| SBP (R²) | OLS | 0.231 | 0.234 | 0.003 (0.003) | 13/15 |
| SBP (R²) | Random forest | 0.237 | 0.244 | 0.007 (0.006) | 14/15 |
| SBP (R²) | XGBoost | 0.246 | 0.250 | 0.004 (0.006) | 10/15 |
| Hypertension (AUC) | Logistic regression | 0.771 | 0.771 | −0.000 (0.002) | 6/15 |
| Hypertension (AUC) | Random forest | 0.751 | 0.761 | 0.010 (0.004) | 15/15 |
| Hypertension (AUC) | XGBoost | 0.769 | 0.769 | 0.000 (0.002) | 6/15 |

**Importance.** Age and sex were the most important predictors of SBP in both models. Lead was the most important metal and ranked 4th of 16 predictors in both: behind age, sex and eGFR in the random forest, and behind age, sex and BMI in XGBoost (mean |SHAP| 1.0 mmHg). Cadmium ranked 5th in the random forest but 11th in XGBoost; mercury, selenium and manganese ranked low in both (Figure 12).

**Shapes.** The partial-dependence curves learned by the trees agreed with the GAMs (Figure 13; Table 15). For lead, the IQR effect was close to the linear estimate (random forest 1.84, XGBoost 1.55, linear 1.68 mmHg), but both models showed a threshold-like shape: SBP was flat below about 0.8 µg/dL and rose above it. For cadmium, both models found a J-shaped curve, flat and then rising above about 0.4 µg/L (IQR effect 0.41 and 0.46 mmHg), which the linear model missed (−0.13). Mercury and manganese curves were nearly flat. For selenium, XGBoost showed lower SBP at the lowest selenium concentrations.

**Table 15. Partial-dependence effect of each metal on SBP (mmHg): 75th vs 25th percentile, and total range over the 5th–95th percentile.**

| Metal | OLS (training set) | Random forest | XGBoost | Range P5–P95, random forest | Range P5–P95, XGBoost |
|---|---:|---:|---:|---:|---:|
| Lead | 1.68 | 1.84 | 1.55 | 3.01 | 2.76 |
| Cadmium | −0.13 | 0.41 | 0.46 | 1.34 | 1.46 |
| Mercury | 0.01 | 0.42 | 0.15 | 0.95 | 0.73 |
| Selenium | 0.53 | 0.61 | 0.43 | 1.45 | 2.34 |
| Manganese | 0.53 | 0.16 | 0.04 | 0.80 | 0.72 |

**Effect modification.** Without any interaction being specified, both models learned a steeper lead curve in women than in men (IQR effect: random forest 2.37 vs 1.15 mmHg; XGBoost 1.73 vs 1.35), and the random forest a steeper cadmium curve in younger than in older adults (0.80 at 20–39 years vs 0.21 at 60+; XGBoost 0.60 vs 0.38) (Figure 14). The sex difference was smaller in XGBoost than in the survey-weighted regression (Table 12), so the tree results are best read as consistent support for, rather than an independent estimate of, the lead × sex interaction.

![**Figure 12.** Variable importance for SBP: random-forest permutation importance (left), XGBoost mean |SHAP| on the test set (centre), and SHAP values for lead by sex (right). Metals in red.](output/figures/tree_importance_shap.png){width=6.5in}

![**Figure 13.** Partial dependence of SBP on each metal (5th–95th percentile): XGBoost (blue), random forest (green) and the linear model (dashed), centred at the median.](output/figures/tree_pd_metals.png){width=6.5in}

![**Figure 14.** Partial dependence of SBP on lead by sex (top) and on cadmium by age group (bottom), XGBoost (left) and random forest (right).](output/figures/tree_pd_effect_modification.png){width=6.5in}

## 3.9 Metal mixture

Increasing all five metals together by one quartile was associated with **1.86 mmHg higher SBP** (95% CI 0.92, 2.79; p < 0.001, pooled over the 10 imputations) and with higher odds of hypertension (OR 1.22, 1.08 to 1.38) (Table 16). The joint association was stronger in women (2.44 mmHg, 1.19 to 3.70) than in men (1.25, −0.12 to 2.63). The joint dose–response was close to linear across the quartiles (Figure 15).

**Table 16. Quantile g-computation: change per one-quartile increase in all five metals together.**

| Outcome | Sample | n | Estimate (95% CI) | p |
|---|---|---:|---|---:|
| SBP, mmHg | All (imputation 1) | 5,547 | 1.86 (0.93, 2.80) | <0.001 |
| SBP, mmHg | All (pooled, 10 imputations) | 5,547 | **1.86 (0.92, 2.79)** | <0.001 |
| SBP, mmHg | Women | 3,029 | 2.44 (1.19, 3.70) | <0.001 |
| SBP, mmHg | Men | 2,518 | 1.25 (−0.12, 2.63) | 0.074 |
| Hypertension, OR | All (imputation 1) | 5,547 | 1.22 (1.08, 1.38) | 0.002 |
| Hypertension, OR | All (pooled, 10 imputations) | 5,547 | **1.22 (1.08, 1.38)** | 0.002 |

Lead carried about half of the positive weight (0.48), followed by selenium (0.26) and manganese (0.18); cadmium had a small negative coefficient, consistent with its J-shaped rather than linear association (Table 17; Figure 16). In women, selenium and lead contributed about equally; in men, manganese and lead were the main contributors.

**Table 17. Contribution of each metal to the mixture effect on SBP (coefficient per quartile, mmHg, and weight within its direction).**

| Metal | All: β (weight) | Women: β (weight) | Men: β (weight) |
|---|---|---|---|
| Lead | 0.95 (0.48) | 0.80 (0.33) | 0.73 (0.46) |
| Cadmium | −0.10 (1.00, negative) | 0.13 (0.06) | −0.30 (0.88, negative) |
| Mercury | 0.15 (0.08) | 0.20 (0.08) | −0.04 (0.12, negative) |
| Selenium | 0.51 (0.26) | 0.86 (0.35) | 0.00 (0.00) |
| Manganese | 0.35 (0.18) | 0.45 (0.19) | 0.85 (0.54) |

*Weights sum to 1 within the positive and within the negative direction.*

![**Figure 15.** Quantile g-computation: mean SBP by joint quartile of the five metals with pointwise 95% CI (bootstrap model with a quadratic term).](output/figures/mixture_qgcomp_dose_response.png){width=4.5in}

![**Figure 16.** Coefficient of each metal (SBP change per quartile) in the mixture model: all participants, women and men; ψ is the overall mixture effect.](output/figures/mixture_qgcomp_weights.png){width=6.5in}

# 4. Discussion

## 4.1 Main findings

In a nationally representative sample of US adults with low, current-era exposures, blood lead was consistently associated with higher systolic blood pressure, about 1.7–1.8 mmHg per IQR increase. This association was robust to imputation, complete-case analysis, adjustment for kidney function, treatment correction and survey weighting. Its most notable feature was a strong sex difference: in women, an IQR increase in lead was associated with 3.2 mmHg higher SBP, while in men there was no clear association. The GAM showed that in women the association extends across the full exposure range, with no apparent threshold.

Cadmium, null in the linear model, had a clearly non-linear, J-shaped association with SBP, rising only above roughly 0.3 µg/L, and its curve changed with age. This illustrates a substantive point: a linear model would have led to the conclusion that cadmium is unrelated to blood pressure.

Selenium was associated with higher odds of hypertension, robustly across definitions and under survey weighting, with an inverted-U relationship with SBP. Mercury showed no association, and the manganese associations were not robust.

Tree ensembles, which were given no information about curves or interactions, found the same structure: a lead effect of similar size with a threshold-like rise above about 0.8 µg/dL, a J-shaped cadmium curve, a steeper lead curve in women and a steeper cadmium curve in younger adults. Considered as a mixture, the five metals together were associated with 1.86 mmHg higher SBP per joint quartile, somewhat more than lead alone, with lead carrying about half of the weight.

## 4.2 Interpretation

The sex difference for lead is biologically plausible. Most of the body's lead is stored in bone, and bone turnover increases around and after menopause, releasing lead into the blood. A single blood lead measurement may therefore reflect both current exposure and mobilized stores differently in women than in men. Our data cannot separate these mechanisms, and the age × lead interaction was null, so this explanation remains a hypothesis.

Lead was associated with continuous SBP but not with hypertension as a binary outcome. Dichotomizing a continuous outcome discards information: a 2–3 mmHg shift moves relatively few people across a threshold. The hypertension definition also incorporates diastolic pressure and medication use. Continuous blood pressure is the more sensitive outcome for small environmental effects.

## 4.3 What the statistical learning methods contributed

- **Subset selection and the lasso agreed.** All selection approaches (exhaustive, forward and backward search; lasso; elastic net) identified the same core terms (squared lead, cadmium and selenium, and lead × sex), and the lasso selection was identical in all 10 imputations. Agreement across methods with different assumptions increases confidence that these are real features rather than artefacts of one method. The `lambda.1se` result, which retained none of these terms, is a useful caution that the individual effects are modest.
- **GAMs made the non-linearity visible.** The quadratic terms chosen by the selection methods flagged curvature; the GAMs showed its actual shape (the J-shape for cadmium, the inverted U for selenium) and located effect modification (sex for lead, age for cadmium).
- **Tree ensembles confirmed the structure without being told.** Random forest and XGBoost were not given any squared or interaction terms, yet their partial-dependence curves reproduced the GAM shapes and the effect modification by sex (lead) and age (cadmium). Agreement between a model that pre-specifies terms and one that learns them reduces the chance that these features are artefacts of model choice.
- **The mixture model put the metals together.** Quantile g-computation showed a joint association slightly larger than lead alone, dominated by lead, with selenium and manganese contributing smaller positive effects. Because it assumes a linear effect of each metal's quartile, it does not capture cadmium's J-shape, which is better described by the GAM and tree models.
- **Prediction and association are different questions.** Metals improved the prediction of SBP and the classification of hypertension only marginally (test R² +0.006 to +0.021 on a single split; cross-validated R² +0.003 to +0.007; AUC ≤ +0.012). Even the most flexible models gained little from the metals. This is expected: environmental exposures shift population distributions of blood pressure by small amounts, while individual blood pressure is dominated by age, BMI and other factors. A small predictive contribution is consistent with a meaningful population-level association.
- **Simple models classified best.** Logistic regression and LDA matched XGBoost and outperformed QDA, naive Bayes, KNN and the random forest, illustrating the bias–variance trade-off: extra flexibility did not pay off for an approximately linear boundary.

## 4.4 Strengths and limitations

Strengths include current national data from the first post-pandemic NHANES cycle; five metals measured in the same blood sample; correction for antihypertensive treatment rather than exclusion; multiple imputation with complete-case and survey-weighted sensitivity analyses; and the use of several complementary methods whose agreement strengthens the conclusions.

Limitations:

1. **Cross-sectional design.** Temporal order between exposure and blood pressure cannot be established, and reverse causation (e.g. kidney function affecting metal levels) cannot be excluded.
2. **Single blood measurement.** Blood lead mainly reflects recent exposure and mobilization; bone lead, a better marker of cumulative exposure, was not available.
3. **Treatment correction.** The +10 mmHg correction is an approximation of the true treatment effect, which varies between people and drug classes.
4. **Residual confounding.** Diet (e.g. fish intake, which affects mercury and selenium), occupation and other environmental exposures were not measured.
5. **Multiple comparisons.** Many terms and models were examined; borderline findings (manganese, the selenium curve) should be interpreted cautiously.
6. **Survey design.** The statistical learning methods, including the tree ensembles and the mixture model, were applied without survey weights. The main estimates were confirmed with weights, but the weighted analyses have only 15 design degrees of freedom.
7. **Values below the LOD.** For mercury (18%) these were imputed by NCHS as LOD/√2, which may distort the lower end of its curve.
8. **Mixture methods.** Quantile g-computation assumes each metal acts linearly across quartiles, which does not suit cadmium's J-shape. Bayesian kernel machine regression, which relaxes this, did not converge in a reasonable time at this sample size.

## 4.5 Future work

Planned extensions include sex-stratified models with menopause status, to test the bone-lead explanation; diastolic blood pressure as a second outcome; sensitivity analyses excluding cadmium values below the LOD; survey-weighted versions of the tree ensembles; non-linear mixture models (e.g. BKMR on a subsample or with tuned priors); and pooling the 2021–2023 cycle with earlier NHANES cycles for greater power.

# 5. Conclusions

Among US adults in 2021–2023, higher blood lead was associated with higher systolic blood pressure, mainly in women, at exposure levels well below historical ones. Cadmium had a non-linear association that a linear model failed to detect, and selenium was associated with hypertension. Together, the five metals had a modest joint association with SBP, driven mainly by lead. Statistical learning methods were most valuable not for prediction, where metals added little even to flexible tree ensembles, but for identifying, consistently across selection methods, GAMs and tree ensembles, the non-linear and sex-specific structure of these associations.

# Code and data availability

All analysis code, result tables and figures are available at https://github.com/rajsubediresearch/nhanes-metals-bp-ml (MIT License). NHANES 2021–2023 data are publicly available from the National Center for Health Statistics (https://wwwn.cdc.gov/nchs/nhanes/); the code downloads them directly.

# References

1. Navas-Acien A, Guallar E, Silbergeld EK, Rothenberg SJ. Lead exposure and cardiovascular disease — a systematic review. *Environmental Health Perspectives*. 2007;115(3):472–482.
2. James G, Witten D, Hastie T, Tibshirani R. *An Introduction to Statistical Learning with Applications in R*. 2nd ed. Springer; 2021.
3. Tobin MD, Sheehan NA, Scurrah KJ, Burton PR. Adjusting for treatment effects in studies of quantitative traits: antihypertensive therapy and systolic blood pressure. *Statistics in Medicine*. 2005;24(19):2911–2935.
4. Whelton PK, Carey RM, Aronow WS, et al. 2017 ACC/AHA/AAPA/ABC/ACPM/AGS/APhA/ASH/ASPC/NMA/PCNA guideline for the prevention, detection, evaluation, and management of high blood pressure in adults. *Hypertension*. 2018;71(6):e13–e115.
5. Inker LA, Eneanya ND, Coresh J, et al. New creatinine- and cystatin C–based equations to estimate GFR without race. *New England Journal of Medicine*. 2021;385:1737–1749.
6. van Buuren S, Groothuis-Oudshoorn K. mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software*. 2011;45(3):1–67.
7. Lumley T, based on Fortran code by Miller A. leaps: Regression subset selection. R package.
8. Friedman J, Hastie T, Tibshirani R. Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software*. 2010;33(1):1–22.
9. Wood SN. *Generalized Additive Models: An Introduction with R*. 2nd ed. Chapman and Hall/CRC; 2017.
10. Lumley T. Analysis of complex survey samples. *Journal of Statistical Software*. 2004;9(1):1–19.
11. Breiman L. Random forests. *Machine Learning*. 2001;45(1):5–32.
12. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. In: *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2016:785–794.
13. Lundberg SM, Lee SI. A unified approach to interpreting model predictions. In: *Advances in Neural Information Processing Systems 30*. 2017:4765–4774.
14. Friedman JH. Greedy function approximation: a gradient boosting machine. *Annals of Statistics*. 2001;29(5):1189–1232.
15. Keil AP, Buckley JP, O'Brien KM, Ferguson KK, Zhao S, White AJ. A quantile-based g-computation approach to addressing the effects of exposure mixtures. *Environmental Health Perspectives*. 2020;128(4):047004.
16. Bobb JF, Valeri L, Claus Henn B, et al. Bayesian kernel machine regression for estimating the health effects of multi-pollutant mixtures. *Biostatistics*. 2015;16(3):493–508.

# Appendix A. Supplementary tables and figures

**Table A1. Missing covariate values among the 5,547 participants (before imputation).**

| Covariate | Missing, n | Missing, % |
|---|---:|---:|
| Income-to-poverty ratio | 703 | 12.7 |
| Alcohol use | 657 | 11.8 |
| eGFR (serum creatinine) | 311 | 5.6 |
| Cotinine | 235 | 4.2 |
| BMI | 49 | 0.9 |
| Smoking | 7 | 0.1 |
| Education | 2 | <0.1 |
| Age, sex, race, diabetes | 0 | 0 |

**Table A2. Geometric mean blood metals by age group and sex (unweighted).**

| Age | Sex | n | Lead (µg/dL) | Cadmium (µg/L) | Mercury (µg/L) | Selenium (µg/L) | Manganese (µg/L) |
|---|---|---:|---:|---:|---:|---:|---:|
| 20–39 | Male | 615 | 0.608 | 0.181 | 0.515 | 182.4 | 8.40 |
| 20–39 | Female | 739 | 0.455 | 0.239 | 0.481 | 179.4 | 10.00 |
| 40–59 | Male | 723 | 0.818 | 0.251 | 0.652 | 181.6 | 8.59 |
| 40–59 | Female | 899 | 0.645 | 0.373 | 0.522 | 178.3 | 9.65 |
| 60–80 | Male | 1,180 | 1.089 | 0.306 | 0.687 | 179.7 | 8.24 |
| 60–80 | Female | 1,391 | 0.923 | 0.371 | 0.605 | 176.2 | 8.85 |

**Table A3. Survey-weighted estimates for US adults aged 20+ (95% CI).**

| Measure | Weighted | Unweighted |
|---|---|---|
| Geometric mean lead, µg/dL | 0.710 (0.683, 0.738) | 0.772 |
| Geometric mean cadmium, µg/L | 0.268 (0.257, 0.279) | 0.295 |
| Geometric mean mercury, µg/L | 0.556 (0.503, 0.614) | 0.584 |
| Geometric mean selenium, µg/L | 178.9 (177.1, 180.7) | 179.1 |
| Geometric mean manganese, µg/L | 8.99 (8.87, 9.12) | 8.90 |
| Hypertension (130/80), % | 48.9 (46.8, 50.9) | 55.2 |
| Hypertension (140/90), % | 33.6 (31.2, 36.0) | 40.8 |
| On antihypertensive medication, % | 25.3 (23.7, 26.9) | 31.8 |
| Mean SBP, treatment-corrected, mmHg | 123.7 (122.8, 124.5) | 126.1 |

**Table A4. Robustness of the main GAM across the 10 imputed datasets.**

| Metal | edf, range | p-value, range |
|---|---|---|
| Lead | 2.32–2.37 | 1.4 × 10⁻⁵ – 2.2 × 10⁻⁵ |
| Cadmium | 3.48–3.53 | 0.00019–0.00028 |
| Mercury | 1.07–1.10 | 0.75–0.87 |
| Selenium | 2.64–2.66 | 0.022–0.028 |
| Manganese | 1.00–1.00 | 0.033–0.044 |

![**Figure A1.** Convergence of the imputation chains (mean and SD of imputed values by iteration) for income-to-poverty ratio, eGFR, log cotinine and BMI.](output/figures/mice_convergence.png){width=5.5in}

![**Figure A2.** Distributions of observed (blue) and imputed (red) values.](output/figures/mice_density.png){width=6in}

![**Figure A3.** KNN: 10-fold cross-validation error by number of neighbours (covariates + metals).](output/figures/knn_cv_error.png){width=4.5in}

![**Figure A4.** Tuning of the tree ensembles for SBP: random-forest out-of-bag MSE by `mtry` (left) and XGBoost cross-validated RMSE by maximum tree depth (right), with and without metals.](output/figures/tree_tuning.png){width=6in}

# Appendix B. Analysis code

Repository: https://github.com/rajsubediresearch/nhanes-metals-bp-ml

All scripts are in the `R/` folder and are run in order from the project folder (open `NHANES_metals_BP_ML.Rproj`). Restart R before each script.

| Script | Purpose |
|---|---|
| `01_download_merge.R` | Download NHANES 2021–2023 files, merge, derive variables, apply inclusion criteria |
| `01b_impute.R` | Multiple imputation of covariates (mice, m = 10) and diagnostics |
| `02_descriptives.R` | Table 2, metal distributions, correlations, exploratory plots |
| `03_linear_and_penalized.R` | Linear regression, subset selection, ridge, lasso, elastic net, prediction comparison |
| `04_gam.R` | Generalized additive models: curves, linearity, sex and age interactions |
| `05_classification.R` | Logistic regression, LDA, QDA, naive Bayes, KNN; odds ratios |
| `06_survey_weighted.R` | Survey-weighted sensitivity analysis |
| `07_tree_ensembles.R` | Random forest and XGBoost: prediction, variable importance (SHAP), partial dependence, effect modification, repeated cross-validation |
| `08_mixtures.R` | Quantile g-computation: joint effect of the five metals, weights, sex-stratified, pooled over imputations |
