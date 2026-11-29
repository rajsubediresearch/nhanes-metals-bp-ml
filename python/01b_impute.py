"""01b_impute.py
Multiple imputation of the missing COVARIATES by chained equations (Python twin of R/01b).

There is no Python port of R's mice with the same methods, so a compact version
is implemented here, following mice's defaults:
  - continuous (pir, bmi, ln_cotinine, egfr): predictive mean matching (PMM) with a
    Bayesian linear-regression draw and 5 donors (mice "pmm", type-1 matching)
  - categorical with > 2 levels (educ, smoke, alcohol): multinomial logistic
    regression, imputed values drawn from the predicted probabilities ("polyreg")
  - cotinine follows ln_cotinine passively (cotinine = exp(ln_cotinine))
  - predictors: all covariates, the five log metals and the outcomes
    (sbp_adj, dbp_adj, bp_med); m = 10 imputations, 20 iterations each.

Outputs: data/processed/imputed_datasets.pkl   list of 10 completed datasets
         data/processed/analysis_imputed1.pkl  imputation 1
         output/tables/missingness_covariates.csv, mice_categorical_check.csv
         output/figures/mice_convergence.png, mice_density.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import PROC, TAB, FIG, COVARS, LN_METALS, LEVELS, M_IMP

warnings.filterwarnings("ignore", category=UserWarning)

pre = pd.read_pickle(PROC / "analysis_preimpute.pkl")
pre["ln_cotinine"] = np.log(pre["cotinine"])

miss = pd.DataFrame({"Variable": COVARS,
                     "N.missing": pre[COVARS].isna().sum().values,
                     "Pct.missing": (100 * pre[COVARS].isna().mean()).round(1).values})
print(miss.to_string(index=False))
miss.to_csv(TAB / "missingness_covariates.csv", index=False)

IMP_COVARS = [v for v in COVARS if v != "cotinine"] + ["ln_cotinine"]
PREDICTORS = IMP_COVARS + LN_METALS + ["sbp_adj", "dbp_adj", "bp_med"]
CATEG = [v for v in IMP_COVARS if v in LEVELS]
# variables to impute, in data order (as mice visits them), ln_cotinine last
TO_IMPUTE = [v for v in IMP_COVARS if pre[v].isna().any()]
print("imputing:", TO_IMPUTE)


def design(d, target):
    """Numeric predictor matrix (with intercept) for imputing `target`."""
    cols = []
    for v in PREDICTORS:
        if v == target:
            continue
        if v in LEVELS:
            dm = pd.get_dummies(pd.Categorical(d[v], categories=LEVELS[v]), drop_first=True,
                                dtype=float)
            dm.columns = [f"{v}_{c}" for c in dm.columns]
            cols.append(dm)
        else:
            cols.append(d[[v]].astype(float).reset_index(drop=True))
    X = pd.concat([c.reset_index(drop=True) for c in cols], axis=1).to_numpy()
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)   # standardize for stable fits
    return np.column_stack([np.ones(len(X)), X])


def pmm(y_obs, X_obs, X_mis, rng, donors=5, ridge=1e-5):
    """mice.impute.pmm: Bayesian regression draw, then match on predicted means."""
    xtx = X_obs.T @ X_obs
    xtx += ridge * np.diag(np.diag(xtx))
    V = np.linalg.inv(xtx)
    bhat = V @ X_obs.T @ y_obs
    resid = y_obs - X_obs @ bhat
    df = max(len(y_obs) - X_obs.shape[1], 1)
    sigma = np.sqrt(resid @ resid / rng.chisquare(df))
    bstar = bhat + sigma * np.linalg.cholesky(V + 1e-12 * np.eye(len(V))) @ rng.standard_normal(len(bhat))
    yhat_obs = X_obs @ bhat          # type-1 matching
    yhat_mis = X_mis @ bstar
    out = np.empty(len(X_mis))
    for i, yh in enumerate(yhat_mis):
        idx = np.argpartition(np.abs(yhat_obs - yh), donors)[:donors]
        out[i] = y_obs[rng.choice(idx)]
    return out


def polyreg(y_obs, X_obs, X_mis, rng):
    """mice.impute.polyreg: multinomial logit, draw from the predicted probabilities."""
    fit = LogisticRegression(C=1e6, max_iter=500).fit(X_obs[:, 1:], y_obs)
    p = fit.predict_proba(X_mis[:, 1:])
    u = rng.random(len(p))[:, None]
    return fit.classes_[(p.cumsum(1) < u).sum(1)]


def impute_once(seed, maxit=20, track=("pir", "egfr", "ln_cotinine", "bmi")):
    rng = np.random.default_rng(seed)
    d = pre.copy()
    for v in IMP_COVARS:                       # categorical as plain object arrays while imputing
        if v in LEVELS:
            d[v] = d[v].astype(object)
    miss_mask = {v: d[v].isna().to_numpy() for v in TO_IMPUTE}
    for v in TO_IMPUTE:                        # start: random draws from the observed values
        obs = d.loc[~miss_mask[v], v].to_numpy()
        d.loc[miss_mask[v], v] = rng.choice(obs, miss_mask[v].sum())
    chain = {v: [] for v in track}
    for it in range(maxit):
        for v in TO_IMPUTE:
            m = miss_mask[v]
            X = design(d, v)
            if v in CATEG:
                d.loc[m, v] = polyreg(d.loc[~m, v].to_numpy(), X[~m], X[m], rng)
            else:
                d.loc[m, v] = pmm(d.loc[~m, v].to_numpy(float), X[~m], X[m], rng)
        for v in track:
            vals = d.loc[miss_mask[v], v].astype(float)
            chain[v].append((vals.mean(), vals.std()))
    d["cotinine"] = np.exp(d["ln_cotinine"].astype(float))     # passive
    for v, lev in LEVELS.items():
        d[v] = pd.Categorical(d[v], categories=lev)
    for v in ["pir", "bmi", "ln_cotinine", "egfr"]:
        d[v] = d[v].astype(float)
    return d, chain, miss_mask


imps, chains = [], []
for i in range(M_IMP):
    d, ch, miss_mask = impute_once(seed=20261102 + i)
    imps.append(d)
    chains.append(ch)
    print(f"imputation {i + 1} done")

# ---- diagnostics ------------------------------------------------------------------
track = ["pir", "egfr", "ln_cotinine", "bmi"]
fig, ax = plt.subplots(4, 2, figsize=(10, 11))
for r, v in enumerate(track):
    for c, lab in enumerate(["mean", "sd"]):
        for ch in chains:
            ax[r, c].plot(range(1, 21), [x[c] for x in ch[v]], lw=1)
        ax[r, c].set_title(f"{v}: {lab} of imputed values")
        ax[r, c].set_xlabel("iteration")
fig.tight_layout()
fig.savefig(FIG / "mice_convergence.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for a, v in zip(ax, track):
    obs = pre[v].dropna().astype(float)
    a.hist(obs, bins=50, density=True, histtype="step", color="tab:blue", lw=2, label="observed")
    for d in imps:
        a.hist(d.loc[miss_mask[v], v], bins=30, density=True, histtype="step", color="tab:red",
               alpha=0.4)
    a.set_title(v)
ax[0].legend()
fig.tight_layout()
fig.savefig(FIG / "mice_density.png", dpi=130)
plt.close(fig)

rows = []
for v in ["educ", "smoke", "alcohol"]:
    obs = pre[v].value_counts(normalize=True)
    impd = imps[0].loc[pre[v].isna(), v].value_counts(normalize=True)
    for lev in LEVELS[v]:
        rows.append({"Variable": v, "Level": lev, "Observed.pct": round(100 * obs.get(lev, 0), 1),
                     "Imputed.pct": round(100 * impd.get(lev, 0), 1)})
cat_check = pd.DataFrame(rows)
print(cat_check.to_string(index=False))
cat_check.to_csv(TAB / "mice_categorical_check.csv", index=False)

# ---- save ---------------------------------------------------------------------------
pd.to_pickle(imps, PROC / "imputed_datasets.pkl")
imps[0].to_pickle(PROC / "analysis_imputed1.pkl")
print("missing after imputation:", int(imps[0][COVARS].isna().sum().sum()))
print(imps[0][["pir", "bmi", "cotinine", "egfr"]].describe().round(2))
