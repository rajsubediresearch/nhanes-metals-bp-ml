# Python version of the pipeline

An independent Python implementation of the same analysis as the R scripts in `../R/`:
it downloads the NHANES 2021–2023 files itself, imputes the missing covariates itself, and
writes its own tables and figures. Nothing here reads R's output, so the two versions can
be compared as two separate implementations.

Everything (code, virtual environment, data, outputs) stays inside this `python/` folder.

## Setup (once)

`uv` is used because it installs a matching Python version by itself. Everything is kept on the external drive (uv itself, the Python it downloads, its cache and the venv):

```bash
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/Volumes/fast/.uv-bin UV_NO_MODIFY_PATH=1 sh
source /Volumes/fast/projects/NHANES_metals_BP_ML/python/env.sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

XGBoost needs the OpenMP library `libomp.dylib`. Instead of installing it with Homebrew, link the
copy that ships inside scikit-learn into the drive's Python folder (redo this if `.venv` is recreated):

```bash
ln -s "$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs/libomp.dylib" /Volumes/fast/.uv-python/cpython-3.12.16-macos-aarch64-none/lib/libomp.dylib
python -c "import sklearn.ensemble, xgboost, pygam, numpyro; print('ok')"
```

In every new Terminal tab: `source /Volumes/fast/projects/NHANES_metals_BP_ML/python/env.sh`
(sets the paths, moves into this folder and activates the venv). Run the heavier scripts with
`nice -n 19 python ...` when another job is using the cores.

In VS Code or Positron, pick `python/.venv/bin/python` as the interpreter.

## Run

Run the scripts in order from this folder (`source .venv/bin/activate` first):

```bash
python 01_download_merge.py
python 01b_impute.py
python 02_descriptives.py
python 03_linear_and_penalized.py
python 04_gam.py
python 05_classification.py
python 06_survey_weighted.py
python 07_tree_ensembles.py
python 08_mixtures.py
python 08b_bkmr.py pilot     # quick sampler check
python 08b_bkmr.py           # full BKMR run
```

| Script | Content | Python tools |
|---|---|---|
| `01_download_merge.py` | Download 10 NHANES files, merge, derive variables, participant flow | pandas |
| `01b_impute.py` | Multiple imputation (10 datasets, 20 iterations): PMM and multinomial draws, as mice | numpy, scikit-learn |
| `02_descriptives.py` | Table 1, metal distributions, correlations, exploratory plots | pandas, scipy |
| `03_linear_and_penalized.py` | Pooled regression, sensitivity analyses, best subset / forward / backward, ridge, lasso, elastic net, prediction, lasso stability | statsmodels, scikit-learn |
| `04_gam.py` | GAM curves, linearity checks, effect sizes, sex-specific curves, metal × age surfaces | pyGAM |
| `05_classification.py` | Pooled odds ratios; logistic, LDA, QDA, naive Bayes, KNN; ROC | statsmodels, scikit-learn |
| `06_survey_weighted.py` | Survey-weighted models (Taylor linearization, domain analysis) | own implementation |
| `07_tree_ensembles.py` | Random forest and XGBoost: prediction, importance, SHAP, partial dependence, repeated CV | scikit-learn, xgboost |
| `08_mixtures.py` | Quantile g-computation: mixture effect, weights, by sex, non-linearity check | own implementation |
| `08b_bkmr.py` | Bayesian kernel machine regression | NumPyro / JAX |

Outputs go to `output/tables/` and `output/figures/` (same file names as the R version);
downloaded and processed data to `data/` (not tracked by git).

## How it differs from the R version

The results should agree closely but not exactly with R:

- **Imputation:** no Python package reproduces mice, so `01b` implements its default
  methods (PMM with 5 donors, multinomial logistic draws). Different random draws mean
  slightly different imputed values.
- **Train/test split:** made with numpy's random generator, so the 20% test set is
  different from R's; prediction metrics differ for that reason too.
- **Subset selection and penalized regression:** exact exhaustive search; the
  unpenalized confounders are partialled out first, which is equivalent to glmnet's
  `penalty.factor = 0`.
- **GAMs:** pyGAM with smoothing parameters chosen by GCV (mgcv uses REML). pyGAM's
  p-values are too small when smoothing is estimated, so edf and AIC changes are the
  main summaries.
- **Survey design:** Python has no `survey` package equivalent, so `06` implements
  design-based estimation directly. Its weighted descriptives reproduce R's to the
  last decimal, which validates the implementation.
- **Tree ensembles:** factors are one-hot encoded; random-forest permutation importance
  is computed on the test set (R uses out-of-bag samples).
- **qgcomp:** implemented directly. The non-linearity check uses squared quartile
  terms in the conditional model, so it can actually detect curvature (R's version,
  with a linear conditional model, could not).
- **BKMR:** a re-implementation (different priors, predictive-process approximation,
  NUTS sampler), so it is a cross-check rather than a copy of R's bkmr.
