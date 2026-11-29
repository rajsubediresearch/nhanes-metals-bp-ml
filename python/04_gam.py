"""04_gam.py
Non-linear metal-BP relationships with generalized additive models (Python twin of R/04),
using pyGAM (penalized B-splines):
  1. Main GAM: a smooth curve for each log2 metal and age, other confounders linear
  2. Is each metal linear? edf and AIC change when forced linear
  3. Effect sizes: SBP difference, 75th vs 25th and 90th vs 10th percentile
  4. Do the curves differ by sex? (extra smooth for women: s(metal, by = female))
  5. Do the curves change with age? (tensor-product metal x age surface)
  6. Robustness: the main GAM refitted on all 10 imputations

Differences from mgcv: smoothness is chosen by GCV with a per-term coordinate search
(mgcv uses REML), and pyGAM's p-values are known to be too small when smoothing
parameters are estimated, so edf and AIC changes are the main summaries here.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pygam import LinearGAM, s, l, te
from scipy import stats

from common import TAB, FIG, METALS, METAL_LABS, LEVELS, load_imputations

LAM_GRID = np.logspace(-2, 5, 13)
imps = load_imputations()


def build_X(d):
    """Columns: 0-4 log2 metals, 5 age, 6 female, then the linear confounders."""
    cols = {f"l2_{m}": np.log2(d[m]) for m in METALS}
    cols["age"] = d["age"]
    cols["female"] = (d["sex"] == "Female").astype(float)
    for v in ["pir", "bmi", "diabetes", "egfr"]:
        cols[v] = d[v].astype(float)
    cols["ln_cotinine"] = np.log(d["cotinine"])
    for v in ["race", "educ", "smoke", "alcohol"]:
        for lev in LEVELS[v][1:]:
            cols[f"{v}_{lev}"] = (d[v] == lev).astype(float)
    return pd.DataFrame(cols)


Xdf = build_X(imps[0])
X = Xdf.to_numpy()
y = imps[0]["sbp_adj"].to_numpy()
LIN = list(range(6, X.shape[1]))     # female + other confounders, unpenalized linear


def make_terms(spec, lams):
    """spec: list of ('s', i) / ('l', i) / ('by', i, j) / ('te', i, j) for the non-linear part;
    lams: one smoothing parameter per non-linear term."""
    t, k = None, 0
    for sp in spec:
        if sp[0] == "l":
            term = l(sp[1], lam=0)
        else:
            lam = lams[k]
            k += 1
            if sp[0] == "s":
                term = s(sp[1], n_splines=20, lam=lam)
            elif sp[0] == "by":
                term = s(sp[1], by=sp[2], n_splines=20, lam=lam)
            else:
                term = te(sp[1], sp[2], n_splines=[8, 8], lam=[lam, lam])
        t = term if t is None else t + term
    for j in LIN:
        t = t + l(j, lam=0)
    return t


def fit_gam(spec, X, y, lams=None, passes=2):
    """Fit, choosing each smooth's lambda by GCV with a coordinate search."""
    n_pen = sum(sp[0] != "l" for sp in spec)
    pen_idx = [i for i, sp in enumerate(spec) if sp[0] != "l"]
    lam = list(lams) if lams is not None else [10.0] * n_pen

    def fit_with(lv):
        return LinearGAM(make_terms(spec, lv)).fit(X, y)

    best = fit_with(lam)
    for _ in range(passes):
        for k in range(n_pen):
            for cand in LAM_GRID:
                trial = lam.copy()
                trial[k] = cand
                g = fit_with(trial)
                if g.statistics_["GCV"] < best.statistics_["GCV"]:
                    best, lam = g, trial
    best.lam_chosen = lam
    best.pen_idx = pen_idx
    return best


def term_edf(g, i):
    return g.statistics_["edof_per_coef"][g.terms.get_coef_indices(i)].sum()


def term_p(g, i):
    return g.statistics_["p_values"][i]


MAIN = [("s", i) for i in range(6)]
print("fitting main GAM ...")
gam_main = fit_gam(MAIN, X, y)
aic_main = gam_main.statistics_["AIC"]
print("lambdas:", np.round(gam_main.lam_chosen, 3), " AIC:", round(aic_main, 1),
      " pseudo R2:", round(gam_main.statistics_["pseudo_r2"]["explained_deviance"], 3))

# ---- reference covariate row (medians / most common level), as in R ------------------------
ref = Xdf.median()
for c in Xdf.columns:
    if set(np.unique(Xdf[c])) <= {0.0, 1.0}:
        ref[c] = 0.0
for v in ["race", "educ", "smoke", "alcohol"]:
    mode = imps[0][v].value_counts().idxmax()
    if mode in LEVELS[v][1:]:
        ref[f"{v}_{mode}"] = 1.0
ref["female"] = float((imps[0]["sex"] == "Female").mean() > 0.5)


def curve(g, col, grid, fixed=None, ci=True):
    """Predicted SBP over a grid of one column, others at `ref` (or `fixed`),
    centred at its mean over the grid; returns est, lo, hi."""
    Xg = np.tile(ref.to_numpy(), (len(grid), 1))
    Xg[:, col] = grid
    if fixed:
        for c, v in fixed.items():
            Xg[:, c] = v
    B = g._modelmat(Xg).toarray()
    B = B - B.mean(axis=0)
    est = B @ g.coef_
    se = np.sqrt(np.einsum("ij,jk,ik->i", B, g.statistics_["cov"], B))
    return est, est - 1.96 * se, est + 1.96 * se


# ---- 1. Curves ----------------------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(15, 9))
for i, a in enumerate(ax.ravel()):
    col = X[:, i]
    grid = np.linspace(np.percentile(col, 0.5), np.percentile(col, 99.5), 100)
    est, lo, hi = curve(gam_main, i, grid)
    a.fill_between(grid, lo, hi, color="lightblue")
    a.plot(grid, est, color="k")
    a.axhline(0, ls="--", color="0.4")
    a.plot(col, np.full_like(col, a.get_ylim()[0]), "|", color="k", ms=6, alpha=0.2)
    a.set(xlabel=f"log2 {METAL_LABS[METALS[i]]}" if i < 5 else "Age (years)",
          ylabel="Partial effect on SBP (mmHg)", title=METAL_LABS[METALS[i]] if i < 5 else "Age")
fig.tight_layout()
fig.savefig(FIG / "gam_metal_curves.png", dpi=110)
plt.close(fig)

# ---- 2. Linear or not? -----------------------------------------------------------------------
rows = []
for i, m in enumerate(METALS):
    spec = [("l", j) if j == i else ("s", j) for j in range(6)]
    start = [lam for k, lam in enumerate(gam_main.lam_chosen) if k != i]
    g_lin = fit_gam(spec, X, y, lams=start, passes=1)
    rows.append({"Metal": m, "edf": round(term_edf(gam_main, i), 2),
                 "p.value.pygam": float(f"{term_p(gam_main, i):.3g}"),
                 "AIC.change.if.linear": round(g_lin.statistics_["AIC"] - aic_main, 2)})
lin = pd.DataFrame(rows)
print(lin.to_string(index=False))
lin.to_csv(TAB / "gam_linearity_check.csv", index=False)

# ---- 3. Effect sizes ---------------------------------------------------------------------------
def contrast(g, col, lo_v, hi_v):
    Xg = np.tile(ref.to_numpy(), (2, 1))
    Xg[:, col] = [lo_v, hi_v]
    B = g._modelmat(Xg).toarray()
    dvec = B[1] - B[0]
    est = dvec @ g.coef_
    se = np.sqrt(dvec @ g.statistics_["cov"] @ dvec)
    return f"{est:.2f} ({est - 1.96 * se:.2f}, {est + 1.96 * se:.2f})"


eff = pd.DataFrame({
    "Metal": METALS,
    "P25": [round(imps[0][m].quantile(.25), 3) for m in METALS],
    "P75": [round(imps[0][m].quantile(.75), 3) for m in METALS],
    "SBP.diff.P75.vs.P25": [contrast(gam_main, i, *np.percentile(X[:, i], [25, 75])) for i in range(5)],
    "P10": [round(imps[0][m].quantile(.10), 3) for m in METALS],
    "P90": [round(imps[0][m].quantile(.90), 3) for m in METALS],
    "SBP.diff.P90.vs.P10": [contrast(gam_main, i, *np.percentile(X[:, i], [10, 90])) for i in range(5)]})
print(eff.to_string(index=False))
eff.to_csv(TAB / "gam_effect_sizes.csv", index=False)

# ---- 4. By sex -------------------------------------------------------------------------------------
FEM = 6
rows, gam_sex = [], {}
for i, m in enumerate(METALS):
    spec = MAIN + [("by", i, FEM)]
    g = fit_gam(spec, X, y, lams=list(gam_main.lam_chosen) + [10.0], passes=1)
    gam_sex[m] = g
    # likelihood-ratio-type test from AIC = -2 logLik + 2 edf: statistic = drop in -2 logLik
    ddf = g.statistics_["edof"] - gam_main.statistics_["edof"]
    lr = (aic_main - g.statistics_["AIC"]) + 2 * ddf
    p = stats.chi2.sf(max(lr, 0), max(ddf, 1e-3))
    rows.append({"Metal": m, "AIC.main": round(aic_main, 2), "AIC.by.sex": round(g.statistics_["AIC"], 2),
                 "p.approx": float(f"{p:.3g}"), "AIC.change": round(g.statistics_["AIC"] - aic_main, 2)})
by_sex = pd.DataFrame(rows)
print(by_sex.to_string(index=False))
by_sex.to_csv(TAB / "gam_by_sex.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
grid = np.linspace(np.percentile(X[:, 0], 0.5), np.percentile(X[:, 0], 99.5), 100)
for a, f, name, colr in zip(ax, [0.0, 1.0], ["men", "women"], ["lightblue", "pink"]):
    est, lo, hi = curve(gam_sex["lead"], 0, grid, fixed={FEM: f})
    a.fill_between(grid, lo, hi, color=colr)
    a.plot(grid, est, color="k")
    a.axhline(0, ls="--", color="0.4")
    a.set(xlabel="log2 Lead", ylabel="Partial effect on SBP (mmHg)", title=f"Lead: {name}")
fig.tight_layout()
fig.savefig(FIG / "gam_lead_by_sex.png", dpi=110)
plt.close(fig)

# ---- 5. Metal x age surfaces -----------------------------------------------------------------------
AGE = 5
rows, gam_ti = [], {}
for i, m in enumerate(METALS):
    spec = MAIN + [("te", i, AGE)]
    g = fit_gam(spec, X, y, lams=list(gam_main.lam_chosen) + [10.0], passes=1)
    gam_ti[m] = g
    # (pyGAM's p-value for a tensor term that overlaps the main smooths is not usable)
    rows.append({"Metal": m, "edf": round(term_edf(g, 6), 2),
                 "AIC.change": round(g.statistics_["AIC"] - aic_main, 2)})
ti_tab = pd.DataFrame(rows)
print(ti_tab.to_string(index=False))
ti_tab.to_csv(TAB / "gam_metal_age_interactions.csv", index=False)


def surface(m, fname):
    i = METALS.index(m)
    g = gam_ti[m]
    xs = np.linspace(np.percentile(X[:, i], 1), np.percentile(X[:, i], 99), 60)
    ages = np.linspace(20, 80, 60)
    XX, AA = np.meshgrid(xs, ages)
    Xg = np.tile(ref.to_numpy(), (XX.size, 1))
    Xg[:, i], Xg[:, AGE] = XX.ravel(), AA.ravel()
    Z = g.predict(Xg).reshape(XX.shape)
    # hide grid points far from the data (as mgcv's too.far = 0.1, on the unit square)
    sx = (X[:, i] - xs.min()) / np.ptp(xs)
    sa = (X[:, AGE] - 20) / 60
    gx, ga = (XX.ravel() - xs.min()) / np.ptp(xs), (AA.ravel() - 20) / 60
    dmin = np.array([np.min((sx - a) ** 2 + (sa - b) ** 2) for a, b in zip(gx, ga)])
    Z = np.ma.array(Z, mask=(np.sqrt(dmin) > 0.1).reshape(XX.shape))
    fig, ax = plt.subplots(figsize=(9, 7))
    cs = ax.contourf(XX, AA, Z, levels=20, cmap="viridis")
    ax.contour(XX, AA, Z, levels=10, colors="k", linewidths=0.5)
    fig.colorbar(cs, label="Predicted SBP (mmHg)")
    ax.set(xlabel=f"log2 {METAL_LABS[m]}", ylabel="Age (years)",
           title=f"Predicted SBP (mmHg) by {m} and age")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=110)
    plt.close(fig)


surface("lead", "gam_lead_age_surface.png")
surface("cadmium", "gam_cadmium_age_surface.png")

# ---- 6. Robustness across imputations ----------------------------------------------------------------
rows = []
for k, d in enumerate(imps):
    Xi = build_X(d).to_numpy()
    g = fit_gam(MAIN, Xi, d["sbp_adj"].to_numpy(), lams=gam_main.lam_chosen, passes=1)
    for i, m in enumerate(METALS):
        rows.append({"imputation": k + 1, "Metal": m, "edf": term_edf(g, i), "p": term_p(g, i)})
    print(f"imputation {k + 1} refitted")
rob = (pd.DataFrame(rows).groupby("Metal", sort=False)
       .agg(edf_min=("edf", "min"), edf_max=("edf", "max"), p_min=("p", "min"), p_max=("p", "max"))
       .round(3).reset_index())
print(rob.to_string(index=False))
rob.to_csv(TAB / "gam_robustness_10_imputations.csv", index=False)
