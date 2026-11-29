"""07_tree_ensembles.py
Random forest (scikit-learn) and XGBoost as an assumption-light check on the
regression and GAM findings (Python twin of R/07):
  1. SBP: RF and XGBoost, tuned on the training data, with and without metals; vs OLS
  2. Variable importance: grouped permutation importance (RF) and mean |SHAP| (XGBoost)
  3. Partial dependence of SBP on each metal; IQR effects comparable to script 03
  4. Effect modification without pre-specifying it: lead by sex, cadmium by age group
  5. Hypertension: RF and XGBoost AUC vs logistic regression
  6. Repeated 5-fold CV (3 repeats) of the gain from adding the metals

Differences from R: factors are one-hot encoded for both models (R's randomForest
splits factors natively), so `mtry` counts columns; RF permutation importance is
computed on the test set (R uses out-of-bag samples).
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from statsmodels.nonparametric.smoothers_lowess import lowess

from common import (TAB, FIG, METALS, QM, METAL_LABS, METAL_UNITS, iqr_scaling, prep,
                    load_imputations, auc, r2, train_test_split_idx, log_axis)

warnings.filterwarnings("ignore")
imps = load_imputations()
log_mean, log_iqr = iqr_scaling(imps[0])
dat = prep(imps[0], log_mean, log_iqr).reset_index(drop=True)

CONF_VARS = ["age", "female", "race", "educ", "pir", "bmi", "smoke", "ln_cotinine",
             "alcohol", "diabetes", "egfr"]
ALL_VARS = QM + CONF_VARS
SETS = {"Confounders only": CONF_VARS, "Confounders + 5 metals": ALL_VARS}

conf_lin = ("age + I(age**2) + female + C(race) + C(educ) + pir + bmi + C(smoke)"
            " + ln_cotinine + C(alcohol) + diabetes + egfr")
F_LIN = {"Confounders only": conf_lin, "Confounders + 5 metals": " + ".join(QM) + " + " + conf_lin}

# one-hot design used by both tree models; col_var maps each column to its variable
rhs = " + ".join(f"C({v})" if v in ("race", "educ", "smoke", "alcohol") else v for v in ALL_VARS)
Xdf = patsy.dmatrix(rhs, dat, return_type="dataframe").drop(columns="Intercept")
col_var = np.array([next(v for v in ALL_VARS if c == v or c.startswith(f"C({v})")) for c in Xdf.columns])
X_FULL = Xdf.to_numpy()
cols_of = lambda vars_: np.where(np.isin(col_var, vars_))[0]

train, test = train_test_split_idx(len(dat))
XGB_BASE = dict(eta=0.02, subsample=0.8, colsample_bytree=0.8, min_child_weight=10, seed=1)


# ---- tuning helpers ------------------------------------------------------------------------------
def tune_rf(cols, y, rows, classification=False, grid=(2, 3, 4, 6, 8, 11, 15)):
    grid = [m for m in grid if m <= len(cols)]
    oob = []
    for m in grid:
        if classification:
            rf = RandomForestClassifier(500, max_features=m, oob_score=True, random_state=1,
                                        n_jobs=-1).fit(X_FULL[np.ix_(rows, cols)], y)
            oob.append(1 - auc(rf.oob_decision_function_[:, 1], y))
        else:
            rf = RandomForestRegressor(500, max_features=m, min_samples_leaf=5, oob_score=True,
                                       random_state=1, n_jobs=-1).fit(X_FULL[np.ix_(rows, cols)], y)
            oob.append(np.mean((rf.oob_prediction_ - y) ** 2))
    return pd.DataFrame({"mtry": grid, "oob": oob}), grid[int(np.argmin(oob))]


def tune_xgb(cols, y, rows, objective, depths=(1, 2, 3, 4)):
    dtr = xgb.DMatrix(X_FULL[np.ix_(rows, cols)], label=y)
    res = []
    for dp in depths:
        cv = xgb.cv({**XGB_BASE, "objective": objective, "max_depth": dp}, dtr, num_boost_round=3000,
                    nfold=5, early_stopping_rounds=50, seed=1)
        err = cv.filter(regex=r"^test-.*-mean$").iloc[:, 0]
        res.append({"depth": dp, "nrounds": int(err.idxmin()) + 1, "cv_error": float(err.min())})
    g = pd.DataFrame(res)
    return g, g.loc[g.cv_error.idxmin()].to_dict()


def fit_rf(cols, y, rows, mtry, classification=False):
    if classification:
        return RandomForestClassifier(500, max_features=mtry, random_state=1, n_jobs=-1).fit(
            X_FULL[np.ix_(rows, cols)], y)
    return RandomForestRegressor(500, max_features=mtry, min_samples_leaf=5, random_state=1,
                                 n_jobs=-1).fit(X_FULL[np.ix_(rows, cols)], y)


def fit_xgb(cols, y, rows, objective, best):
    return xgb.train({**XGB_BASE, "objective": objective, "max_depth": int(best["depth"])},
                     xgb.DMatrix(X_FULL[np.ix_(rows, cols)], label=y),
                     num_boost_round=int(best["nrounds"]))


xgb_pred = lambda m, cols, rows: m.predict(xgb.DMatrix(X_FULL[np.ix_(rows, cols)]))

# ---- 1. SBP ------------------------------------------------------------------------------------------
y = dat["sbp_adj"].to_numpy()
y_tr, y_te = y[train], y[test]
rf_tune = {s: tune_rf(cols_of(v), y_tr, train) for s, v in SETS.items()}
xgb_tune = {s: tune_xgb(cols_of(v), y_tr, train, "reg:squarederror") for s, v in SETS.items()}
print("RF mtry:", {s: t[1] for s, t in rf_tune.items()})
print("XGBoost:", {s: t[1] for s, t in xgb_tune.items()})

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for s, st, c in zip(SETS, ["--", "-"], ["0.4", "darkgreen"]):
    g = rf_tune[s][0]
    ax[0].plot(g.mtry, g.oob, "o" + st, color=c, label=s)
    g = xgb_tune[s][0]
    ax[1].plot(g.depth, g.cv_error, "o" + st, color="0.4" if s == "Confounders only" else "blue", label=s)
ax[0].set(xlabel="mtry (columns tried at each split)", ylabel="Out-of-bag MSE", title="Random forest (SBP)")
ax[1].set(xlabel="Maximum tree depth", ylabel="5-fold CV RMSE (best number of trees)", title="XGBoost (SBP)")
for a in ax:
    a.legend()
fig.tight_layout()
fig.savefig(FIG / "tree_tuning.png", dpi=110)
plt.close(fig)

rf_sbp = {s: fit_rf(cols_of(v), y_tr, train, rf_tune[s][1]) for s, v in SETS.items()}
xgb_sbp = {s: fit_xgb(cols_of(v), y_tr, train, "reg:squarederror", xgb_tune[s][1]) for s, v in SETS.items()}
d_tr, d_te = dat.iloc[train], dat.iloc[test]
rows = []
for s, v in SETS.items():
    preds = {"OLS": smf.ols(f"sbp_adj ~ {F_LIN[s]}", d_tr).fit().predict(d_te).to_numpy(),
             "Random forest": rf_sbp[s].predict(X_FULL[np.ix_(test, cols_of(v))]),
             "XGBoost": xgb_pred(xgb_sbp[s], cols_of(v), test)}
    tuning = {"OLS": "", "Random forest": f"mtry = {rf_tune[s][1]}, 500 trees",
              "XGBoost": f"depth = {int(xgb_tune[s][1]['depth'])}, {int(xgb_tune[s][1]['nrounds'])} trees, eta = 0.02"}
    for mname, p in preds.items():
        mse = np.mean((y_te - p) ** 2)
        rows.append({"Model": mname, "Predictors": s, "Tuning": tuning[mname], "Test.MSE": round(mse, 2),
                     "Test.RMSE": round(np.sqrt(mse), 3), "Test.R2": round(r2(p, y_te), 3)})
sbp_tab = pd.DataFrame(rows)
print(sbp_tab.to_string(index=False))
sbp_tab.to_csv(TAB / "tree_prediction_sbp.csv", index=False)

# ---- 2. Importance -----------------------------------------------------------------------------------
cols_all = cols_of(ALL_VARS)
rf_full, xgb_full = rf_sbp["Confounders + 5 metals"], xgb_sbp["Confounders + 5 metals"]
Xte_all = X_FULL[np.ix_(test, cols_all)]
base_mse = np.mean((y_te - rf_full.predict(Xte_all)) ** 2)
rng = np.random.default_rng(1)
perm_imp = {}
for v in ALL_VARS:
    j = np.where(col_var[cols_all] == v)[0]
    inc = []
    for _ in range(10):
        Xp = Xte_all.copy()
        Xp[:, j] = Xp[rng.permutation(len(Xp))][:, j]       # permute the variable's columns together
        inc.append(100 * (np.mean((y_te - rf_full.predict(Xp)) ** 2) / base_mse - 1))
    perm_imp[v] = np.mean(inc)
contrib = xgb_full.predict(xgb.DMatrix(Xte_all), pred_contribs=True)[:, :-1]   # drop bias column
shap_var = pd.DataFrame({v: contrib[:, col_var[cols_all] == v].sum(axis=1) for v in ALL_VARS})
shap_imp = shap_var.abs().mean()
imp = pd.DataFrame({"Variable": ALL_VARS,
                    "RF.perm.IncMSE.pct.test": [round(perm_imp[v], 2) for v in ALL_VARS],
                    "XGB.mean.abs.SHAP.mmHg": shap_imp[ALL_VARS].round(3).to_numpy()})
imp["RF.rank"] = imp["RF.perm.IncMSE.pct.test"].rank(ascending=False).astype(int)
imp["XGB.rank"] = imp["XGB.mean.abs.SHAP.mmHg"].rank(ascending=False).astype(int)
imp = imp.sort_values("XGB.rank")
print(imp.to_string(index=False))
imp.to_csv(TAB / "tree_variable_importance.csv", index=False)

labs = {**{q: f"{METAL_LABS[m]} (blood)" for q, m in zip(QM, METALS)}, "age": "Age", "female": "Female",
        "race": "Race/ethnicity", "educ": "Education", "pir": "Income-to-poverty", "bmi": "BMI",
        "smoke": "Smoking", "ln_cotinine": "Cotinine (log)", "alcohol": "Alcohol",
        "diabetes": "Diabetes", "egfr": "eGFR"}
fig, ax = plt.subplots(1, 3, figsize=(22, 7))
for a, vals, xl, t in [(ax[0], pd.Series(perm_imp), "% increase in test MSE when permuted",
                        "Random forest: permutation importance"),
                       (ax[1], shap_imp, "Mean |SHAP| (mmHg)", "XGBoost: mean |SHAP| (test set)")]:
    o = vals[ALL_VARS].sort_values()
    a.barh([labs[v] for v in o.index], o.values, color=["firebrick" if v in QM else "0.75" for v in o.index])
    a.set(xlabel=xl, title=t)
lead_te, fem_te = d_te["lead"].to_numpy(), d_te["female"].to_numpy()
for f, c, lab_ in [(1, "firebrick", "Women"), (0, "steelblue", "Men")]:
    i = fem_te == f
    ax[2].scatter(lead_te[i], shap_var["q_lead"][i], s=6, color=c, alpha=0.4, label=lab_)
    lo = lowess(shap_var["q_lead"][i], np.log(lead_te[i]), frac=0.4)
    ax[2].plot(np.exp(lo[:, 0]), lo[:, 1], color=c, lw=2.5)
log_axis(ax[2])
ax[2].axhline(0, ls=":", color="k")
ax[2].set(xlabel="Blood lead (ug/dL, log scale)", ylabel="SHAP value for lead (mmHg)",
          title="XGBoost: contribution of lead, by sex")
ax[2].legend()
fig.tight_layout()
fig.savefig(FIG / "tree_importance_shap.png", dpi=100)
plt.close(fig)

# ---- 3. Partial dependence ------------------------------------------------------------------------------
grid_p = np.round(np.arange(0.05, 0.951, 0.05), 2)
i25, i50, i75 = [int(np.where(grid_p == p)[0][0]) for p in (0.25, 0.5, 0.75)]
pd_rows = np.random.default_rng(1).choice(train, 1500, replace=False)
col_index = {c: k for k, c in enumerate(Xdf.columns[cols_all])}


def pdep(model, var, grid, rows=pd_rows, setv=None, kind="rf"):
    Xb = X_FULL[np.ix_(rows, cols_all)].copy()
    if setv:
        for c, v in setv.items():
            Xb[:, col_index[c]] = v
    out = []
    for g in grid:
        Xb[:, col_index[var]] = g
        out.append((model.predict(Xb) if kind == "rf" else model.predict(xgb.DMatrix(Xb))).mean())
    return np.array(out)


ols_tr = smf.ols(f"sbp_adj ~ {F_LIN['Confounders + 5 metals']}", d_tr).fit()
pdres = {}
for q, m in zip(QM, METALS):
    grid = np.quantile(dat.loc[train, q], grid_p)
    rf_c, xg_c, lin = pdep(rf_full, q, grid), pdep(xgb_full, q, grid, kind="xgb"), ols_tr.params[q] * grid
    pdres[q] = pd.DataFrame({"p": grid_p, "conc": np.exp(grid * log_iqr[m] + log_mean[m]),
                             "RF": rf_c - rf_c[i50], "XGB": xg_c - xg_c[i50], "Linear": lin - lin[i50]})
iqr_eff = pd.DataFrame({
    "Metal": [METAL_LABS[m] for m in METALS],
    **{k: [round(pdres[q][c][i75] - pdres[q][c][i25], 2) for q in QM]
       for k, c in [("Linear.OLS", "Linear"), ("Random.forest", "RF"), ("XGBoost", "XGB")]},
    "RF.range.P5.P95": [round(np.ptp(pdres[q]["RF"]), 2) for q in QM],
    "XGB.range.P5.P95": [round(np.ptp(pdres[q]["XGB"]), 2) for q in QM]})
print(iqr_eff.to_string(index=False))
iqr_eff.to_csv(TAB / "tree_pd_iqr_effects.csv", index=False)

fig, ax = plt.subplots(2, 3, figsize=(18, 11))
yl = (min(pdres[q][["RF", "XGB", "Linear"]].min().min() for q in QM) - 0.2,
      max(pdres[q][["RF", "XGB", "Linear"]].max().max() for q in QM) + 0.2)
for a, q, m in zip(ax.ravel(), QM, METALS):
    x = pdres[q]
    a.plot(x.conc, x.XGB, color="blue", lw=2.5, label="XGBoost")
    a.plot(x.conc, x.RF, color="darkgreen", lw=2.5, label="Random forest")
    a.plot(x.conc, x.Linear, "--", color="0.3", lw=2, label="Linear (OLS)")
    a.axhline(0, ls=":", color="0.6")
    log_axis(a)
    a.set(ylim=yl, xlabel=f"{METAL_LABS[m]} ({METAL_UNITS[m]}, log scale)",
          ylabel="SBP difference vs. median (mmHg)", title=METAL_LABS[m])
ax[1, 2].axis("off")
ax[0, 0].legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "tree_pd_metals.png", dpi=100)
plt.close(fig)

# ---- 4. Effect modification ------------------------------------------------------------------------------
grid_lead = np.quantile(dat.loc[train, "q_lead"], grid_p)
pd_sex = {(k, sx): pdep(mod, "q_lead", grid_lead, setv={"female": f}, kind=k)
          for k, mod in [("rf", rf_full), ("xgb", xgb_full)] for sx, f in [("Men", 0), ("Women", 1)]}
age_grp = pd.cut(dat["age"], [19, 39, 59, np.inf], labels=["20-39", "40-59", "60+"])
grid_cd = np.quantile(dat.loc[train, "q_cadmium"], grid_p)
pd_age = {(k, a): pdep(mod, "q_cadmium", grid_cd, rows=np.intersect1d(pd_rows, np.where(age_grp == a)[0]),
                       kind=k)
          for k, mod in [("rf", rf_full), ("xgb", xgb_full)] for a in age_grp.cat.categories}
em = []
for (k, g), cur in list(pd_sex.items()) + list(pd_age.items()):
    em.append({"Curve": "Lead" if g in ("Men", "Women") else "Cadmium", "Group": g,
               "Model": "Random forest" if k == "rf" else "XGBoost",
               "IQR.effect.mmHg": round(float(cur[i75] - cur[i25]), 2)})
em = pd.DataFrame(em)
print(em.to_string(index=False))
em.to_csv(TAB / "tree_pd_effect_modification.csv", index=False)

conc_lead = np.exp(grid_lead * log_iqr["lead"] + log_mean["lead"])
conc_cd = np.exp(grid_cd * log_iqr["cadmium"] + log_mean["cadmium"])
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
for j, (k, lab_) in enumerate([("xgb", "XGBoost"), ("rf", "Random forest")]):
    for sx, c in [("Women", "firebrick"), ("Men", "steelblue")]:
        cur = pd_sex[(k, sx)]
        ax[0, j].plot(conc_lead, cur - cur[i50], color=c, lw=2.5, label=sx)
    ax[0, j].set(title=f"{lab_}: lead, by sex", xlabel="Blood lead (ug/dL, log scale)")
    for a, c in zip(age_grp.cat.categories, ["goldenrod", "darkorange", "darkred"]):
        cur = pd_age[(k, a)]
        ax[1, j].plot(conc_cd, cur - cur[i50], color=c, lw=2.5, label=f"Age {a}")
    ax[1, j].set(title=f"{lab_}: cadmium, by age group", xlabel="Blood cadmium (ug/L, log scale)")
for a in ax.ravel():
    log_axis(a)
    a.axhline(0, ls=":", color="0.6")
    a.set_ylabel("SBP difference vs. median (mmHg)")
    a.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "tree_pd_effect_modification.png", dpi=100)
plt.close(fig)

# ---- 5. Hypertension ---------------------------------------------------------------------------------------
h = dat["htn130"].astype(int).to_numpy()
h_tr, h_te = h[train], h[test]
rf_tune_h = {s: tune_rf(cols_of(v), h_tr, train, classification=True) for s, v in SETS.items()}
xgb_tune_h = {s: tune_xgb(cols_of(v), h_tr, train, "binary:logistic") for s, v in SETS.items()}
rows = []
for s, v in SETS.items():
    lg = smf.glm(f"htn130 ~ {F_LIN[s]}", d_tr, family=sm.families.Binomial()).fit()
    probs = {"Logistic": lg.predict(d_te).to_numpy(),
             "Random forest": fit_rf(cols_of(v), h_tr, train, rf_tune_h[s][1], True)
             .predict_proba(X_FULL[np.ix_(test, cols_of(v))])[:, 1],
             "XGBoost": xgb_pred(fit_xgb(cols_of(v), h_tr, train, "binary:logistic", xgb_tune_h[s][1]),
                                 cols_of(v), test)}
    for mname, p in probs.items():
        rows.append({"Model": mname, "Predictors": s, "Accuracy": round(np.mean((p >= .5) == h_te), 3),
                     "Sensitivity": round(np.mean(p[h_te == 1] >= .5), 3),
                     "Specificity": round(np.mean(p[h_te == 0] < .5), 3), "AUC": round(auc(p, h_te), 3)})
htn_tab = pd.DataFrame(rows)
print(htn_tab.to_string(index=False))
htn_tab.to_csv(TAB / "tree_classification_htn.csv", index=False)

# ---- 6. Repeated cross-validation of the metals' contribution ------------------------------------------------
def cv_one(model, outcome, s, tr, te):
    v = SETS[s]
    if outcome == "sbp_adj":
        yy = dat["sbp_adj"].to_numpy()
        if model == "Linear":
            p = smf.ols(f"sbp_adj ~ {F_LIN[s]}", dat.iloc[tr]).fit().predict(dat.iloc[te]).to_numpy()
        elif model == "Random forest":
            p = fit_rf(cols_of(v), yy[tr], tr, rf_tune[s][1]).predict(X_FULL[np.ix_(te, cols_of(v))])
        else:
            p = xgb_pred(fit_xgb(cols_of(v), yy[tr], tr, "reg:squarederror", xgb_tune[s][1]), cols_of(v), te)
        return r2(p, yy[te])
    yy = h
    if model == "Linear":
        p = smf.glm(f"htn130 ~ {F_LIN[s]}", dat.iloc[tr], family=sm.families.Binomial()).fit() \
            .predict(dat.iloc[te]).to_numpy()
    elif model == "Random forest":
        p = fit_rf(cols_of(v), yy[tr], tr, rf_tune_h[s][1], True).predict_proba(X_FULL[np.ix_(te, cols_of(v))])[:, 1]
    else:
        p = xgb_pred(fit_xgb(cols_of(v), yy[tr], tr, "binary:logistic", xgb_tune_h[s][1]), cols_of(v), te)
    return auc(p, yy[te])


rng = np.random.default_rng(2027)
folds = [rng.permutation(np.resize(np.arange(5), len(dat))) for _ in range(3)]
res = []
for outcome in ["sbp_adj", "htn130"]:
    for model in ["Linear", "Random forest", "XGBoost"]:
        for r, fo in enumerate(folds):
            for k in range(5):
                tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
                wo = cv_one(model, outcome, "Confounders only", tr, te)
                wi = cv_one(model, outcome, "Confounders + 5 metals", tr, te)
                res.append({"outcome": outcome, "model": model, "without": wo, "with": wi})
        print("CV done:", outcome, model)
res = pd.DataFrame(res)
res["gain"] = res["with"] - res["without"]
res["Outcome"] = np.where(res.outcome == "sbp_adj", "SBP (R^2)", "Hypertension (AUC)")
res["Model"] = np.where(res.model == "Linear", np.where(res.outcome == "sbp_adj", "OLS", "Logistic"), res.model)
cv_tab = (res.groupby(["Outcome", "Model"], sort=False)
          .agg(Without_metals=("without", "mean"), With_metals=("with", "mean"),
               Gain_mean=("gain", "mean"), Gain_SD=("gain", "std"),
               Folds_improved=("gain", lambda g: f"{(g > 0).sum()}/{len(g)}"))
          .round(4).reset_index())
print(cv_tab.to_string(index=False))
cv_tab.to_csv(TAB / "tree_cv_metal_contribution.csv", index=False)
