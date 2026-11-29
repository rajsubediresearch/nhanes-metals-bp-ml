"""08_mixtures.py
The five blood metals as a mixture: quantile g-computation (Python twin of R/08).

qgcomp has no Python port, so the method of Keil et al. (2020) is implemented here:
  - each metal is converted to quartiles scored 0-3 (cut points at the 25th, 50th
    and 75th percentiles, intervals closed on the right as in qgcomp::quantize)
  - psi = change in the outcome when ALL five metals increase by one quartile
    together = sum of the five quartile coefficients in a linear (or logistic)
    model with the covariates (qgcomp.noboot); its variance is 1' V 1
  - weights = each coefficient's share of the positive (or negative) total
  - non-linearity check (qgcomp.boot style): conditional model with linear AND
    squared quartile terms, marginal structural model psi1*q + psi2*q^2 fitted by
    g-computation, bootstrap (B = 200) for confidence intervals

  1. Mixture effect on SBP and hypertension: imputation 1, pooled over imputations
  2. Women and men separately
  3. Metal weights
  4. Is the joint dose-response linear?
BKMR (the second mixture method) is in 08b_bkmr.py.
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from common import TAB, FIG, METALS, METAL_LABS, iqr_scaling, prep, rubin, load_imputations

warnings.filterwarnings("ignore")
imps = load_imputations()
log_mean, log_iqr = iqr_scaling(imps[0])
QV = [f"qq_{m}" for m in METALS]           # quartile scores 0-3

conf = ("age + I(age**2) + female + C(race) + C(educ) + pir + bmi + C(smoke)"
        " + ln_cotinine + C(alcohol) + diabetes + egfr")
conf_sex = conf.replace(" + female", "")


def quantize(d):
    """Quartile scores 0-3 per metal, cut points from the data being analysed."""
    d = d.copy()
    for m in METALS:
        br = np.quantile(d[m], [0.25, 0.5, 0.75])
        d[f"qq_{m}"] = np.searchsorted(br, d[m], side="left")
    return d


def qg_noboot(d, outcome, covs=conf, family="gaussian"):
    d = quantize(prep(d, log_mean, log_iqr))
    f = f"{outcome} ~ {' + '.join(QV)} + {covs}"
    fam = sm.families.Gaussian() if family == "gaussian" else sm.families.Binomial()
    fit = smf.glm(f, d, family=fam).fit()
    b, V = fit.params[QV], fit.cov_params().loc[QV, QV]
    psi, var = b.sum(), float(np.ones(5) @ V @ np.ones(5))
    pos, neg = b[b > 0].sum(), b[b < 0].sum()
    w = np.where(b > 0, b / pos if pos else 0, b / neg if neg else 0)
    return {"psi": psi, "var": var, "beta": b.to_numpy(), "weight": w, "n": len(d)}


def row(res, outcome_lab, sample, logit=False, df=np.inf):
    psi, se = res["psi"], np.sqrt(res["var"])
    lo, hi = psi - 1.96 * se, psi + 1.96 * se
    p = 2 * stats.norm.sf(abs(psi / se))
    if logit:
        txt = f"{np.exp(psi):.3f} ({np.exp(lo):.3f}, {np.exp(hi):.3f})"
    else:
        txt = f"{psi:.2f} ({lo:.2f}, {hi:.2f})"
    return {"Outcome": outcome_lab, "Sample": sample, "n": res["n"], "Estimate": txt, "p.value": float(f"{p:.3g}")}


def pooled(outcome, family):
    fits = [qg_noboot(d, outcome, family=family) for d in imps]
    e, se, df, p = rubin([f["psi"] for f in fits], [f["var"] for f in fits])
    return {"psi": e, "var": se ** 2, "n": fits[0]["n"]}


# ---- 1-2. Mixture effects ---------------------------------------------------------------------
d1 = imps[0]
qg_sbp = qg_noboot(d1, "sbp_adj")
qg_htn = qg_noboot(d1, "htn130", family="binomial")
qg_w = qg_noboot(d1[d1.sex == "Female"], "sbp_adj", covs=conf_sex)
qg_m = qg_noboot(d1[d1.sex == "Male"], "sbp_adj", covs=conf_sex)
tab = pd.DataFrame([
    row(qg_sbp, "SBP (mmHg per quartile)", "All (imputation 1)"),
    row(pooled("sbp_adj", "gaussian"), "SBP (mmHg per quartile)", "All (pooled, 10 imputations)"),
    row(qg_w, "SBP (mmHg per quartile)", "Women"),
    row(qg_m, "SBP (mmHg per quartile)", "Men"),
    row(qg_htn, "Hypertension (OR per quartile)", "All (imputation 1)", logit=True),
    row(pooled("htn130", "binomial"), "Hypertension (OR per quartile)", "All (pooled, 10 imputations)",
        logit=True)])
print(tab.to_string(index=False))
tab.to_csv(TAB / "mixture_qgcomp.csv", index=False)

# ---- 3. Weights ------------------------------------------------------------------------------------
wrows = []
for lab, r in [("All", qg_sbp), ("Women", qg_w), ("Men", qg_m)]:
    for m, b, w in zip(METALS, r["beta"], r["weight"]):
        wrows.append({"Sample": lab, "Metal": METAL_LABS[m], "Beta.per.quartile": round(b, 3),
                      "Direction": "positive" if b >= 0 else "negative",
                      "Weight.within.direction": round(w, 3)})
wtab = pd.DataFrame(wrows)
print(wtab.to_string(index=False))
wtab.to_csv(TAB / "mixture_qgcomp_weights.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(21, 6.5))
lim = (min(0, wtab["Beta.per.quartile"].min()) * 1.1, wtab["Beta.per.quartile"].max() * 1.1)
for a, (lab, r) in zip(ax, [("All", qg_sbp), ("Women", qg_w), ("Men", qg_m)]):
    x = wtab[wtab.Sample == lab].sort_values("Beta.per.quartile")
    a.barh(x.Metal, x["Beta.per.quartile"],
           color=np.where(x["Beta.per.quartile"] >= 0, "firebrick", "steelblue"))
    a.axvline(0, color="k")
    a.set(xlim=lim, xlabel="SBP change per quartile (mmHg)", title=f"{lab}: mixture psi = {r['psi']:.2f} mmHg")
fig.tight_layout()
fig.savefig(FIG / "mixture_qgcomp_weights.png", dpi=100)
plt.close(fig)


# ---- 4. Non-linearity of the joint effect (g-computation + bootstrap) ----------------------------------
def msm_curve(d):
    """Conditional model with linear + squared quartile terms; returns mean predicted SBP when
    all metals are set to quartile 0..3, and the MSM coefficients (psi1, psi2)."""
    d = quantize(prep(d, log_mean, log_iqr))
    terms = " + ".join(QV + [f"I({q}**2)" for q in QV])
    fit = smf.ols(f"sbp_adj ~ {terms} + {conf}", d).fit()
    means = []
    for k in range(4):
        dk = d.copy()
        dk[QV] = k
        means.append(fit.predict(dk).mean())
    means = np.array(means)
    qs = np.arange(4)
    psi = np.polyfit(qs, means, 2)[::-1]        # intercept, psi1, psi2 (exact fit of 4 points, LS)
    return means, psi


means0, psi0 = msm_curve(d1)
rng = np.random.default_rng(2026)
B = 200
boot_means, boot_psi = [], []
for b in range(B):
    idx = rng.integers(0, len(d1), len(d1))
    m_, p_ = msm_curve(d1.iloc[idx].reset_index(drop=True))
    boot_means.append(m_)
    boot_psi.append(p_)
boot_means, boot_psi = np.array(boot_means), np.array(boot_psi)
se_psi = boot_psi.std(axis=0, ddof=1)
nl = pd.DataFrame({"Term": ["psi1 (linear)", "psi2 (quadratic)"],
                   "Estimate": psi0[1:3].round(3), "Bootstrap.SE": se_psi[1:3].round(3),
                   "p.value": [float(f"{2 * stats.norm.sf(abs(psi0[i] / se_psi[i])):.3g}") for i in (1, 2)]})
print(nl.to_string(index=False))
nl.to_csv(TAB / "mixture_qgcomp_nonlinearity.csv", index=False)

lo, hi = np.percentile(boot_means, [2.5, 97.5], axis=0)
fig, ax = plt.subplots(figsize=(7.5, 6))
qs = np.arange(4)
grid = np.linspace(0, 3, 50)
ax.plot(grid, psi0[0] + psi0[1] * grid + psi0[2] * grid ** 2, color="k", label="MSM fit (quadratic)")
ax.errorbar(qs, means0, yerr=[means0 - lo, hi - means0], fmt="o", color="firebrick", capsize=4,
            label="Mean predicted SBP, 95% bootstrap CI")
ax.set(xticks=qs, xticklabels=["Q1", "Q2", "Q3", "Q4"], xlabel="Joint quartile of all five metals",
       ylabel="Systolic BP (mmHg)", title="Quantile g-computation: joint dose-response")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "mixture_qgcomp_dose_response.png", dpi=130)
plt.close(fig)
