"""02_descriptives.py
Table 1, blood metal distributions, metal correlations, and a first look at
metals vs. blood pressure (Python twin of R/02). Data: imputation 1, unweighted.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from common import PROC, RAW, TAB, FIG, METALS, METAL_UNITS, METAL_LABS, set_levels

dat = set_levels(pd.read_pickle(PROC / "analysis_imputed1.pkl"))
print(dat.shape)
lab = {m: f"{METAL_LABS[m]} ({METAL_UNITS[m]})" for m in METALS}

dat["age_group"] = pd.cut(dat["age"], [19, 39, 59, 80], labels=["20-39", "40-59", "60-80"])
dat["htn"] = pd.Categorical(np.where(dat["htn130"] == 1, "Hypertension", "No hypertension"),
                            categories=["No hypertension", "Hypertension"])
dat["bp_med_f"] = pd.Categorical(np.where(dat["bp_med"] == 1, "Yes", "No"), ["No", "Yes"])
dat["diabetes_f"] = pd.Categorical(np.where(dat["diabetes"] == 1, "Yes", "No"), ["No", "Yes"])

# ---- 1. Table 1 by hypertension status ------------------------------------------
fmt_p = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
fmt_mean = lambda x: f"{x.mean():.1f} ({x.std():.1f})"
fmt_med = lambda x: f"{x.median():.2f} [{x.quantile(.25):.2f}, {x.quantile(.75):.2f}]"
g = dat["htn"]
levs = list(g.cat.categories)
rows = [{"Variable": "N", "Level": "", "Overall": str(len(dat)),
         **{l: str((g == l).sum()) for l in levs}, "p.value": ""}]
for v in ["age", "bmi", "pir", "egfr", "sbp", "dbp", "sbp_adj"]:
    p = stats.ttest_ind(dat.loc[g == levs[0], v], dat.loc[g == levs[1], v], equal_var=False).pvalue
    rows.append({"Variable": f"{v}, mean (SD)", "Level": "", "Overall": fmt_mean(dat[v]),
                 **{l: fmt_mean(dat.loc[g == l, v]) for l in levs}, "p.value": fmt_p(p)})
for v in METALS + ["cotinine"]:
    p = stats.mannwhitneyu(dat.loc[g == levs[0], v], dat.loc[g == levs[1], v]).pvalue
    rows.append({"Variable": f"{v}, median [IQR]", "Level": "", "Overall": fmt_med(dat[v]),
                 **{l: fmt_med(dat.loc[g == l, v]) for l in levs}, "p.value": fmt_p(p)})
for v in ["age_group", "sex", "race", "educ", "smoke", "alcohol", "diabetes_f", "bp_med_f"]:
    tab = pd.crosstab(dat[v], g)
    p = stats.chi2_contingency(tab)[1]
    for i, lv in enumerate(tab.index):
        rows.append({"Variable": f"{v}, n (%)" if i == 0 else "", "Level": lv,
                     "Overall": f"{tab.loc[lv].sum()} ({100 * tab.loc[lv].sum() / tab.values.sum():.1f})",
                     **{l: f"{tab.loc[lv, l]} ({100 * tab.loc[lv, l] / tab[l].sum():.1f})" for l in levs},
                     "p.value": fmt_p(p) if i == 0 else ""})
table1 = pd.DataFrame(rows)
print(table1.to_string(index=False))
table1.to_csv(TAB / "table1_by_hypertension.csv", index=False)

# ---- 2. Metal distributions ----------------------------------------------------------
lod = pd.read_sas(RAW / "PBCD_L.xpt", format="xport", encoding="infer")
lod = dat[["SEQN"]].merge(lod, on="SEQN", how="left")
pct_lod = [100 * (lod[c] == 1).mean() for c in
           ["LBDBPBLC", "LBDBCDLC", "LBDTHGLC", "LBDBSELC", "LBDBMNLC"]]
geo = lambda x: np.exp(np.log(x).mean())
metal_table = pd.DataFrame({
    "Metal": [lab[m] for m in METALS],
    "Geo.mean": [geo(dat[m]) for m in METALS],
    "P25": [dat[m].quantile(.25) for m in METALS],
    "Median": [dat[m].median() for m in METALS],
    "P75": [dat[m].quantile(.75) for m in METALS],
    "P95": [dat[m].quantile(.95) for m in METALS],
    "Max": [dat[m].max() for m in METALS],
    "Pct.below.LOD": pct_lod}).round(3)
print(metal_table.to_string(index=False))
metal_table.to_csv(TAB / "metal_distributions.csv", index=False)

gm_by = (dat.groupby(["age_group", "sex"], observed=True)
         .agg(n=("SEQN", "size"), **{m: (m, geo) for m in METALS}).round(3).reset_index())
print(gm_by.to_string(index=False))
gm_by.to_csv(TAB / "metal_geomeans_by_age_sex.csv", index=False)

fig, ax = plt.subplots(2, 5, figsize=(20, 9))
for j, m in enumerate(METALS):
    ax[0, j].hist(dat[m], bins=50, color="0.8", edgecolor="white")
    ax[0, j].set(title=lab[m], xlabel="Concentration")
    ax[1, j].hist(np.log(dat[m]), bins=50, color="steelblue", edgecolor="white")
    ax[1, j].set(title=f"log {lab[m]}", xlabel="log concentration")
fig.tight_layout()
fig.savefig(FIG / "metal_histograms.png", dpi=110)
plt.close(fig)

# ---- 3. Spearman correlations among log metals -------------------------------------------
cor = dat[[f"ln_{m}" for m in METALS]].corr(method="spearman")
cor.index = cor.columns = METALS
print(cor.round(2))
cor.round(3).to_csv(TAB / "metal_spearman_correlations.csv")
fig, ax = plt.subplots(figsize=(6.5, 6))
mask = np.tril(np.ones_like(cor, dtype=bool))
im = ax.imshow(np.ma.array(cor, mask=mask), cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(5):
    for j in range(5):
        if j > i:
            ax.text(j, i, f"{cor.iloc[i, j]:.2f}", ha="center", va="center")
ax.set_xticks(range(5), METALS, rotation=45)
ax.set_yticks(range(5), METALS)
ax.set_title("Spearman correlations, log blood metals")
fig.colorbar(im, shrink=0.8)
fig.tight_layout()
fig.savefig(FIG / "metal_correlations.png", dpi=150)
plt.close(fig)

# ---- 4. Corrected SBP vs each log metal (and age) -----------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
xs = [(f"log {lab[m]}", np.log(dat[m])) for m in METALS] + [("Age (years)", dat["age"])]
for a, (xl, x) in zip(ax.ravel(), xs):
    r = stats.spearmanr(x, dat["sbp_adj"])[0]
    a.scatter(x, dat["sbp_adj"], s=2, color="0.6")
    lo = lowess(dat["sbp_adj"], x, frac=2 / 3)
    a.plot(lo[:, 0], lo[:, 1], color="red", lw=2)
    a.set(xlabel=xl, ylabel="Systolic BP, corrected (mmHg)", title=f"Spearman r = {r:.2f}")
fig.tight_layout()
fig.savefig(FIG / "sbp_vs_metals.png", dpi=110)
plt.close(fig)

print({m: round(stats.spearmanr(np.log(dat[m]), dat["age"])[0], 2) for m in METALS})
