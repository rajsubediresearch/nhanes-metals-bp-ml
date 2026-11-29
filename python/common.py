"""Shared settings and helpers for the Python version of the NHANES metals-BP pipeline.

All paths are relative to this folder (python/), so the scripts can be run from
anywhere:  python 03_linear_and_penalized.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "output" / "tables"
FIG = ROOT / "output" / "figures"
for d in (RAW, PROC, TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

METALS = ["lead", "cadmium", "mercury", "selenium", "manganese"]
LN_METALS = [f"ln_{m}" for m in METALS]
QM = [f"q_{m}" for m in METALS]
METAL_LABS = {"lead": "Lead", "cadmium": "Cadmium", "mercury": "Mercury",
              "selenium": "Selenium", "manganese": "Manganese"}
METAL_UNITS = {"lead": "ug/dL", "cadmium": "ug/L", "mercury": "ug/L",
               "selenium": "ug/L", "manganese": "ug/L"}
COVARS = ["age", "sex", "race", "educ", "pir", "bmi", "smoke",
          "cotinine", "alcohol", "diabetes", "egfr"]

# factor levels (first level = reference), as in the R scripts
LEVELS = {
    "sex": ["Male", "Female"],
    "race": ["NH White", "NH Black", "Mexican American", "Other Hispanic",
             "NH Asian", "Other/Multiracial"],
    "educ": ["Less than high school", "High school/GED", "Some college",
             "College graduate+"],
    "smoke": ["Never", "Former", "Current"],
    "alcohol": ["Never", "Not in past year", "Current"],
}

# confounders (patsy/statsmodels formula syntax), as in scripts 03-08 of the R version
CONFOUNDERS = ("age + I(age**2) + female + C(race) + C(educ) + pir + bmi + C(smoke)"
               " + ln_cotinine + C(alcohol) + diabetes + egfr")

M_IMP = 10          # number of imputations
SEED_SPLIT = 2026   # seed for the 80/20 train/test split


def set_levels(d):
    """Make the categorical covariates pandas Categoricals with the R level order."""
    d = d.copy()
    for v, lev in LEVELS.items():
        if v in d:
            d[v] = pd.Categorical(d[v], categories=lev)
    return d


def load_imputations():
    """List of the M_IMP completed datasets written by 01b_impute.py."""
    imp = pd.read_pickle(PROC / "imputed_datasets.pkl")
    return [set_levels(d) for d in imp]


def iqr_scaling(ref):
    """Mean and IQR of each log metal in the reference (imputation 1) data."""
    lm = {m: np.log(ref[m]).mean() for m in METALS}
    li = {m: np.subtract(*np.percentile(np.log(ref[m]), [75, 25])) for m in METALS}
    return lm, li


def prep(d, log_mean, log_iqr):
    """Add IQR-scaled log metals (q_*), female indicator and log cotinine."""
    d = set_levels(d)
    for m in METALS:
        d[f"q_{m}"] = (np.log(d[m]) - log_mean[m]) / log_iqr[m]
    d["female"] = (d["sex"] == "Female").astype(int)
    d["ln_cotinine"] = np.log(d["cotinine"])
    return d


def rubin(est, var, df_complete=np.inf):
    """Rubin's rules for one parameter. est, var: arrays over imputations.
    Returns (estimate, se, df, p)."""
    est, var = np.asarray(est, float), np.asarray(var, float)
    m = len(est)
    qbar, ubar, b = est.mean(), var.mean(), est.var(ddof=1)
    tot = ubar + (1 + 1 / m) * b
    df = np.inf if b == 0 else (m - 1) * (1 + ubar / ((1 + 1 / m) * b)) ** 2
    df = min(df, df_complete)
    se = np.sqrt(tot)
    p = 2 * stats.t.sf(abs(qbar / se), df)
    return qbar, se, df, p


def ci_text(est, se, df=np.inf, digits=2, exp=False):
    q = stats.t.ppf(0.975, df) if np.isfinite(df) else stats.norm.ppf(0.975)
    lo, hi = est - q * se, est + q * se
    if exp:
        est, lo, hi = np.exp(est), np.exp(lo), np.exp(hi)
    return f"{est:.{digits}f} ({lo:.{digits}f}, {hi:.{digits}f})"


def auc(score, truth):
    """Area under the ROC curve (Mann-Whitney formulation); truth coded 0/1."""
    score, truth = np.asarray(score), np.asarray(truth)
    r = stats.rankdata(score)
    n1, n0 = (truth == 1).sum(), (truth == 0).sum()
    return (r[truth == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def r2(pred, y):
    y = np.asarray(y)
    return 1 - np.mean((y - pred) ** 2) / np.mean((y - y.mean()) ** 2)


def log_axis(ax):
    """Log-scale x axis with plain-number tick labels (0.5, 1, 2 rather than 5x10^-1)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def train_test_split_idx(n, seed=SEED_SPLIT, frac=0.8):
    """Same 80/20 split for every script (it will not match R's split)."""
    rng = np.random.default_rng(seed)
    train = np.sort(rng.choice(n, size=round(frac * n), replace=False))
    test = np.setdiff1d(np.arange(n), train)
    return train, test
