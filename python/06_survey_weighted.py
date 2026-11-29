"""06_survey_weighted.py
Survey-weighted sensitivity analysis with the NHANES complex design (Python twin of R/06).

Python has no equivalent of R's survey::svyglm, so design-based estimation is
implemented here directly (svy_glm, svy_mean): weighted estimating equations with
Taylor-linearization (sandwich) variances, PSUs nested in strata, with-replacement
approximation, and domain estimation -- the design is built on ALL NHANES
participants with a phlebotomy weight and the analysis sample is a domain, exactly
as subset(design, ...) does in R. Design df = #PSUs - #strata.

  1. Weighted descriptives (geometric mean metals, hypertension prevalence)
  2. Weighted linear model: SBP per IQR of each metal (pooled over imputations)
  3. Weighted logistic model: hypertension OR per IQR
  4. Weighted lead x sex interaction
  5. Weighted vs. unweighted comparison table
"""
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from common import (RAW, TAB, METALS, QM, iqr_scaling, prep, rubin, ci_text, load_imputations)

imps = load_imputations()
log_mean, log_iqr = iqr_scaling(imps[0])
ref = imps[0]

conf = ("age + I(age**2) + female + C(race) + C(educ) + pir + bmi + C(smoke)"
        " + ln_cotinine + C(alcohol) + diabetes + egfr")
f_lin = "sbp_adj ~ " + " + ".join(QM) + " + " + conf
f_log = "htn130 ~ " + " + ".join(QM) + " + " + conf
f_int = "sbp_adj ~ " + " + ".join(QM) + " + q_lead:female + " + conf

# ---- full NHANES frame for the design ------------------------------------------------
demo = pd.read_sas(RAW / "DEMO_L.xpt", format="xport", encoding="infer")[["SEQN", "SDMVPSU", "SDMVSTRA"]]
pbcd = pd.read_sas(RAW / "PBCD_L.xpt", format="xport", encoding="infer")[["SEQN", "WTPH2YR"]]
full = demo.merge(pbcd, on="SEQN", how="left")
full["WTPH2YR"] = full["WTPH2YR"].fillna(0)
full = full[full["WTPH2YR"] > 0].reset_index(drop=True)      # zero weight: not in the design
full["SEQN"] = full["SEQN"].astype(int)
psu_id = full["SDMVSTRA"].astype(int).astype(str) + "_" + full["SDMVPSU"].astype(int).astype(str)
strata = full["SDMVSTRA"].to_numpy()
w_full = full["WTPH2YR"].to_numpy()
n_psu, n_str = psu_id.nunique(), full["SDMVSTRA"].nunique()
DF_DESIGN = n_psu - n_str
print(f"design: {len(full)} people with phlebotomy weight, {n_psu} PSUs, {n_str} strata, df = {DF_DESIGN}")


def linearized_cov(scores):
    """Between-PSU, within-stratum variance of the score totals (with-replacement)."""
    S = pd.DataFrame(scores)
    S["psu"], S["str"] = psu_id.to_numpy(), strata
    tot = S.groupby(["str", "psu"]).sum()
    V = np.zeros((scores.shape[1], scores.shape[1]))
    for h, g in tot.groupby(level=0):
        z = g.to_numpy()
        nh = len(z)
        if nh > 1:
            dz = z - z.mean(axis=0)
            V += nh / (nh - 1) * dz.T @ dz
    return V


def domain_frame(d):
    """Full design frame with the analysis data attached; domain indicator `dom`."""
    d = prep(d, log_mean, log_iqr)
    d = d.drop(columns=["SDMVPSU", "SDMVSTRA", "WTPH2YR", "WTMEC2YR"], errors="ignore")
    fr = full[["SEQN"]].merge(d.assign(dom=1), on="SEQN", how="left")
    fr["dom"] = fr["dom"].fillna(0).astype(int)
    return fr


def svy_glm(formula, fr, family="gaussian"):
    """Design-based GLM on the domain. Returns params and covariance (pandas)."""
    dom = fr["dom"].to_numpy() == 1
    y, X = patsy.dmatrices(formula, fr.loc[dom], return_type="dataframe")
    y, Xm = y.iloc[:, 0].to_numpy(), X.to_numpy()
    w = w_full[dom]
    fam = sm.families.Gaussian() if family == "gaussian" else sm.families.Binomial()
    fit = sm.GLM(y, Xm, family=fam, freq_weights=w / w.mean()).fit()
    beta = fit.params
    mu = fit.fittedvalues
    var_mu = np.ones_like(mu) if family == "gaussian" else mu * (1 - mu)
    A = (Xm * (w * var_mu)[:, None]).T @ Xm
    U = np.zeros((len(fr), Xm.shape[1]))
    U[dom] = Xm * (w * (y - mu))[:, None]
    Ainv = np.linalg.inv(A)
    cov = Ainv @ linearized_cov(U) @ Ainv
    return pd.Series(beta, index=X.columns), pd.DataFrame(cov, index=X.columns, columns=X.columns)


def svy_mean(values, fr):
    """Weighted domain mean (ratio estimator) with linearized SE."""
    dom = fr["dom"].to_numpy() == 1
    yv = np.zeros(len(fr))
    yv[dom] = np.asarray(values, float)
    wd = w_full * dom
    est = (wd * yv).sum() / wd.sum()
    z = wd * (yv - est) / wd.sum()
    se = np.sqrt(linearized_cov(z[:, None])[0, 0])
    return est, se


frames = [domain_frame(d) for d in imps]

# ---- 1. Weighted descriptives (imputation 1; normal-based CIs as svymean's confint) -----
fr1 = frames[0]
d1 = fr1[fr1.dom == 1]
rows = []
for m in METALS:
    e, se = svy_mean(np.log(d1[m]), fr1)
    rows.append((f"Geometric mean, {m}",
                 f"{np.exp(e):.3f} ({np.exp(e - 1.96 * se):.3f}, {np.exp(e + 1.96 * se):.3f})",
                 f"{np.exp(np.log(ref[m]).mean()):.3f}"))
for v, lab in [("htn130", "Hypertension (130/80), %"), ("htn140", "Hypertension (140/90), %"),
               ("bp_med", "On BP medication, %")]:
    e, se = svy_mean(d1[v], fr1)
    rows.append((lab, f"{100 * e:.1f} ({100 * (e - 1.96 * se):.1f}, {100 * (e + 1.96 * se):.1f})",
                 f"{100 * ref[v].mean():.1f}"))
e, se = svy_mean(d1["sbp_adj"], fr1)
rows.append(("Mean SBP (corrected)", f"{e:.1f} ({e - 1.96 * se:.1f}, {e + 1.96 * se:.1f})",
             f"{ref['sbp_adj'].mean():.1f}"))
wdesc = pd.DataFrame(rows, columns=["Measure", "Estimate", "Unweighted"])
print(wdesc.to_string(index=False))
wdesc.to_csv(TAB / "weighted_descriptives.csv", index=False)


def pooled(fits, term, df_cap, exp=False, digits=2):
    e, se, df, p = rubin([b[term] for b, V in fits], [V.loc[term, term] for b, V in fits], df_cap)
    return ci_text(e, se, df, digits, exp), p


# ---- 2-3. Weighted linear and logistic models -----------------------------------------------
fits_lin = [svy_glm(f_lin, fr) for fr in frames]
fits_log = [svy_glm(f_log, fr, "binomial") for fr in frames]

# ---- 4. Lead x sex ----------------------------------------------------------------------------
fits_int = [svy_glm(f_int, fr) for fr in frames]
men = pooled(fits_int, "q_lead", DF_DESIGN)
diff = pooled(fits_int, "q_lead:female", DF_DESIGN)
L = lambda b: b["q_lead"] + b["q_lead:female"]
Lv = lambda V: (V.loc["q_lead", "q_lead"] + V.loc["q_lead:female", "q_lead:female"]
                + 2 * V.loc["q_lead", "q_lead:female"])
e, se, df, p = rubin([L(b) for b, V in fits_int], [Lv(V) for b, V in fits_int], DF_DESIGN)
lead_sex = pd.DataFrame({"Group": ["Men", "Women", "Difference (women - men)"],
                         "SBP.per.IQR.lead": [men[0], ci_text(e, se, df), diff[0]],
                         "p.value": [float(f"{men[1]:.3g}"), float(f"{p:.3g}"), float(f"{diff[1]:.3g}")]})
print(lead_sex.to_string(index=False))
lead_sex.to_csv(TAB / "weighted_lead_by_sex.csv", index=False)

# ---- 5. Weighted vs unweighted ----------------------------------------------------------------
unw_lin = [smf.ols(f_lin, prep(d, log_mean, log_iqr)).fit() for d in imps]
unw_log = [smf.glm(f_log, prep(d, log_mean, log_iqr), family=sm.families.Binomial()).fit() for d in imps]
as_bv = lambda fs: [(f.params, f.cov_params()) for f in fs]
rows = []
for q, m in zip(QM, METALS):
    wl, wg = pooled(fits_lin, q, DF_DESIGN), pooled(fits_log, q, DF_DESIGN, exp=True, digits=3)
    rows.append({"Metal": m,
                 "SBP.unweighted": pooled(as_bv(unw_lin), q, unw_lin[0].df_resid)[0],
                 "SBP.weighted": wl[0], "p.weighted.SBP": float(f"{wl[1]:.3g}"),
                 "OR.unweighted": pooled(as_bv(unw_log), q, np.inf, exp=True, digits=3)[0],
                 "OR.weighted": wg[0], "p.weighted.OR": float(f"{wg[1]:.3g}")})
cmp = pd.DataFrame(rows)
print(cmp.to_string(index=False))
cmp.to_csv(TAB / "weighted_vs_unweighted.csv", index=False)
