"""03_linear_and_penalized.py
Blood metals and corrected systolic BP (Python twin of R/03):
  1. Adjusted linear regression, pooled over the 10 imputations (Rubin's rules),
     plus complete-case / without-eGFR / uncorrected-SBP sensitivity analyses
  2. 15 candidate metal terms: x age, x sex, quadratic
  3. Subset selection (exhaustive, forward, backward), confounders + main effects forced in
  4. Ridge, lasso, elastic net with confounders + main effects unpenalized
  5. Prediction comparison on a held-out 20% test set
  6. Stability of the lasso selection across the 10 imputations

Unpenalized columns are handled exactly by partialling them out first
(Frisch-Waugh-Lovell), which is equivalent to glmnet's penalty.factor = 0.
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from sklearn.linear_model import enet_path

from common import (PROC, TAB, FIG, METALS, QM, M_IMP, iqr_scaling, prep, rubin,
                    ci_text, load_imputations, train_test_split_idx, set_levels)

imps = load_imputations()
log_mean, log_iqr = iqr_scaling(imps[0])

iqr_table = pd.DataFrame({
    "Metal": METALS,
    "P25": [round(imps[0][m].quantile(.25), 3) for m in METALS],
    "P75": [round(imps[0][m].quantile(.75), 3) for m in METALS],
    "Fold.change.P75.vs.P25": [round(np.exp(log_iqr[m]), 2) for m in METALS]})
print(iqr_table.to_string(index=False))
iqr_table.to_csv(TAB / "metal_iqr_definitions.csv", index=False)


def prep03(d):
    d = prep(d, log_mean, log_iqr)
    d["age10"] = (d["age"] - 50) / 10       # age centered at 50, per 10 years
    return d


dat = prep03(imps[0])
conf = ("age10 + I(age10**2) + female + C(race) + C(educ) + pir + bmi + C(smoke)"
        " + ln_cotinine + C(alcohol) + diabetes + egfr")
f_main = "sbp_adj ~ " + " + ".join(QM) + " + " + conf

# ---- 1. Adjusted linear regression ---------------------------------------------------
fits = [smf.ols(f_main, prep03(d)).fit() for d in imps]
pooled = {q: rubin([f.params[q] for f in fits], [f.bse[q] ** 2 for f in fits],
                   df_complete=fits[0].df_resid) for q in QM}

cc = prep03(set_levels(pd.read_pickle(PROC / "analysis_complete_case.pkl")))
lm_cc = smf.ols(f_main, cc).fit()
lm_noegfr = smf.ols(f_main.replace(" + egfr", ""), dat).fit()
lm_raw = smf.ols(f_main.replace("sbp_adj ~", "sbp ~"), dat).fit()
lm1 = fits[0]


def est(fit):
    ci = fit.conf_int()
    return [f"{fit.params[q]:.2f} ({ci.loc[q, 0]:.2f}, {ci.loc[q, 1]:.2f})" for q in QM]


assoc = pd.DataFrame({
    "Metal": METALS,
    "Pooled.MI": [ci_text(pooled[q][0], pooled[q][1], pooled[q][2]) for q in QM],
    "Pooled.p": [float(f"{pooled[q][3]:.3g}") for q in QM],
    "Imputation1": est(lm1), "Complete.case": est(lm_cc),
    "Without.eGFR": est(lm_noegfr), "Uncorrected.SBP": est(lm_raw)})
print(assoc.to_string(index=False))
assoc.to_csv(TAB / "linear_associations_per_IQR.csv", index=False)

# ---- 2. Candidate terms ---------------------------------------------------------------------
extra = ([f"{q}:age10" for q in QM] + [f"{q}:female" for q in QM] + [f"I({q}**2)" for q in QM])
f_full = f_main + " + " + " + ".join(extra)
y_df, X_df = patsy.dmatrices(f_full, dat, return_type="dataframe")
y = y_df.iloc[:, 0].to_numpy()
main_cols = patsy.dmatrices(f_main, dat, return_type="dataframe")[1].columns
is_cand = ~X_df.columns.isin(main_cols)          # the 15 extra terms (patsy's names)
metal_cols = [c for c in X_df.columns if c in QM or not c in main_cols]
print("candidate terms:", is_cand.sum(), " always-in columns (incl. intercept):", (~is_cand).sum())


def residualize(F, *arrs):
    """Residuals of each array after least-squares projection on the columns of F."""
    Q, _ = np.linalg.qr(F)
    return [a - Q @ (Q.T @ a) for a in arrs]


lm_full = smf.ols(f_full, dat).fit()

# ---- 3. Subset selection --------------------------------------------------------------------
def subset_search(F, C, y, names):
    """Best subsets of the candidate columns C, with F always in the model.
    Returns RSS of the best model of each size for exhaustive, forward and backward search."""
    ry, RC = residualize(F, y, C)
    G, g, yy = RC.T @ RC, RC.T @ ry, ry @ ry
    k = C.shape[1]

    def rss(S):
        S = list(S)
        if not S:
            return yy
        return yy - g[S] @ np.linalg.solve(G[np.ix_(S, S)], g[S])

    out = {}
    best = {j: (np.inf, ()) for j in range(k + 1)}
    for j in range(k + 1):
        for S in itertools.combinations(range(k), j):
            r = rss(S)
            if r < best[j][0]:
                best[j] = (r, S)
    out["exhaustive"] = best
    cur, fw = [], {0: (yy, ())}
    for j in range(1, k + 1):
        r, add = min((rss(cur + [a]), a) for a in range(k) if a not in cur)
        cur.append(add)
        fw[j] = (r, tuple(cur))
    out["forward"] = fw
    cur, bw = list(range(k)), {k: (rss(range(k)), tuple(range(k)))}
    for j in range(k - 1, -1, -1):
        r, drop = min((rss([c for c in cur if c != a]), a) for a in cur)
        cur.remove(drop)
        bw[j] = (r, tuple(cur))
    out["backward"] = bw
    return out


def criteria(best, n, p_forced, k_all):
    """regsubsets-style Cp, BIC and adjusted R2 for the best model of each size."""
    rss_full = best[k_all][0]
    sigma2 = rss_full / (n - p_forced - k_all)
    ks = np.arange(1, k_all + 1)
    rss = np.array([best[j][0] for j in ks])
    p = p_forced + ks
    return pd.DataFrame({"k": ks, "RSS": rss, "Cp": rss / sigma2 + 2 * p - n,
                         "BIC": n * np.log(rss / n) + p * np.log(n),
                         "AdjR2": 1 - (rss / (n - p)) / (tss / (n - 1))})


X = X_df.to_numpy()
Fx, Cx = X[:, ~is_cand], X[:, is_cand]
cand_names = list(X_df.columns[is_cand])
n = len(y)
tss = ((y - y.mean()) ** 2).sum()
sub = subset_search(Fx, Cx, y, cand_names)
crit = {m: criteria(sub[m], n, Fx.shape[1], Cx.shape[1]) for m in sub}
best_k = pd.DataFrame({m: {"Cp": int(c.loc[c.Cp.idxmin(), "k"]), "BIC": int(c.loc[c.BIC.idxmin(), "k"]),
                           "AdjR2": int(c.loc[c.AdjR2.idxmax(), "k"])} for m, c in crit.items()})
print("number of extra terms chosen:\n", best_k)
for crit_name, k in best_k["exhaustive"].items():
    print(crit_name, [cand_names[i] for i in sub["exhaustive"][k][1]])

ex = crit["exhaustive"]
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for a, col, best in zip(ax, ["Cp", "BIC", "AdjR2"], [ex.Cp.idxmin(), ex.BIC.idxmin(), ex.AdjR2.idxmax()]):
    a.plot(ex.k, ex[col], "o-", color="k")
    a.plot(ex.k[best], ex[col][best], "o", color="red", ms=12)
    a.set(xlabel="Number of extra terms", ylabel=col, title=col)
fig.tight_layout()
fig.savefig(FIG / "subset_selection_criteria.png", dpi=100)
plt.close(fig)

# ---- 4. Ridge, lasso, elastic net -----------------------------------------------------------
def glmnet_like(F, C, y, l1_ratio, lambdas=None, nlam=100):
    """Penalized fit of y on [F, C] with only C penalized (glmnet objective,
    C standardized internally as in glmnet). Returns lambdas, coef path for C
    (original scale), and intercept-and-F coefficients."""
    ry, RC = residualize(F, y, C)
    sd = RC.std(axis=0)
    Z = RC / sd
    nn = len(ry)
    if lambdas is None:
        lmax = np.max(np.abs(Z.T @ ry)) / nn / max(l1_ratio, 1e-3)
        lambdas = lmax * np.logspace(0, -4, nlam)
    if l1_ratio == 0:      # ridge: closed form, glmnet scaling
        ZtZ, Zty = Z.T @ Z, Z.T @ ry
        B = np.column_stack([np.linalg.solve(ZtZ + nn * l * np.eye(Z.shape[1]), Zty) for l in lambdas])
    else:
        _, B, _ = enet_path(Z, ry, l1_ratio=l1_ratio, alphas=lambdas, max_iter=10000, tol=1e-7)
    B = B / sd[:, None]
    G = np.linalg.lstsq(F, y[:, None] - C @ B, rcond=None)[0]     # unpenalized part, refit
    return np.asarray(lambdas), B, G


def cv_glmnet(F, C, y, folds, l1_ratio):
    lambdas, _, _ = glmnet_like(F, C, y, l1_ratio)
    err = []
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        _, B, G = glmnet_like(F[tr], C[tr], y[tr], l1_ratio, lambdas)
        pred = F[va] @ G + C[va] @ B
        err.append(((y[va][:, None] - pred) ** 2).mean(axis=0))
    err = np.array(err)
    cvm, cvsd = err.mean(0), err.std(0, ddof=1) / np.sqrt(err.shape[0])
    i_min = cvm.argmin()
    i_1se = np.where(cvm <= cvm[i_min] + cvsd[i_min])[0].min()   # largest lambda within 1 SE
    _, B, G = glmnet_like(F, C, y, l1_ratio, lambdas)
    return dict(lambdas=lambdas, cvm=cvm, cvsd=cvsd, i_min=i_min, i_1se=i_1se, B=B, G=G,
                l1_ratio=l1_ratio)


rng = np.random.default_rng(1)
folds = rng.permutation(np.resize(np.arange(10), n))
cv_ridge = cv_glmnet(Fx, Cx, y, folds, 0.0)
cv_lasso = cv_glmnet(Fx, Cx, y, folds, 1.0)
alpha_grid = np.round(np.arange(0.1, 1.0, 0.1), 1)
cv_en_all = [cv_glmnet(Fx, Cx, y, folds, a) for a in alpha_grid]
best_alpha_i = int(np.argmin([cv["cvm"].min() for cv in cv_en_all]))
cv_en, best_alpha = cv_en_all[best_alpha_i], alpha_grid[best_alpha_i]
print("elastic net alpha:", best_alpha)

fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for a, cv, t in zip(ax, [cv_ridge, cv_lasso, cv_en], ["Ridge", "Lasso", f"Elastic net, alpha = {best_alpha}"]):
    ll = np.log(cv["lambdas"])
    a.errorbar(ll, cv["cvm"], yerr=cv["cvsd"], fmt="o", color="red", ecolor="0.7", ms=3)
    for i in (cv["i_min"], cv["i_1se"]):
        a.axvline(ll[i], ls="--", color="k")
    a.set(xlabel="log(lambda)", ylabel="Mean-squared error", title=t)
fig.tight_layout()
fig.savefig(FIG / "glmnet_cv_curves.png", dpi=100)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9.5, 6.5))
for j, nm in enumerate(cand_names):
    ax.plot(np.log(cv_lasso["lambdas"]), cv_lasso["B"][j], lw=2, label=nm)
for i in (cv_lasso["i_min"], cv_lasso["i_1se"]):
    ax.axvline(np.log(cv_lasso["lambdas"][i]), ls="--", color="k")
ax.axhline(0, color="0.6")
ax.set(xlabel="log(lambda)", ylabel="Coefficient (mmHg)",
       title="Lasso paths of the 15 candidate terms (x age, x sex, quadratic)")
ax.legend(fontsize=7, ncol=3)
fig.tight_layout()
fig.savefig(FIG / "lasso_paths_metal_terms.png", dpi=110)
plt.close(fig)


def coef_terms(cv, which):
    i = cv["i_min"] if which == "min" else cv["i_1se"]
    b = pd.Series(np.r_[cv["G"][:, i], cv["B"][:, i]],
                  index=list(X_df.columns[~is_cand]) + cand_names)
    return b[metal_cols].round(3).to_numpy()


coefs = pd.DataFrame({"Term": metal_cols,
                      "OLS.full": lm_full.params[metal_cols].round(3).to_numpy(),
                      "Ridge.min": coef_terms(cv_ridge, "min"),
                      "Lasso.min": coef_terms(cv_lasso, "min"),
                      "Lasso.1se": coef_terms(cv_lasso, "1se"),
                      "ElasticNet.min": coef_terms(cv_en, "min")})
print(coefs.to_string(index=False))
coefs.to_csv(TAB / "metal_term_coefficients_by_method.csv", index=False)
ext = ~coefs.Term.isin(QM)
print("lasso (min) selects:", coefs.Term[ext & (coefs["Lasso.min"] != 0)].tolist())
print("lasso (1se) selects:", coefs.Term[ext & (coefs["Lasso.1se"] != 0)].tolist())

# ---- 5. Prediction: 80/20 split ----------------------------------------------------------------
train, test = train_test_split_idx(n)
yte = y[test]
mse = lambda pred: np.mean((yte - np.ravel(pred)) ** 2)
d_tr, d_te = dat.iloc[train], dat.iloc[test]
f_conf = "sbp_adj ~ " + conf
p_conf = smf.ols(f_conf, d_tr).fit().predict(d_te)
p_main = smf.ols(f_main, d_tr).fit().predict(d_te)
p_full = smf.ols(f_full, d_tr).fit().predict(d_te)

sub_tr = subset_search(Fx[train], Cx[train], y[train], cand_names)
crit_tr = criteria(sub_tr["exhaustive"], len(train), Fx.shape[1], Cx.shape[1])
k_bic = int(crit_tr.loc[crit_tr.BIC.idxmin(), "k"])
S = list(sub_tr["exhaustive"][k_bic][1])
Xs_tr, Xs_te = np.c_[Fx[train], Cx[train][:, S]], np.c_[Fx[test], Cx[test][:, S]]
p_sub = Xs_te @ np.linalg.lstsq(Xs_tr, y[train], rcond=None)[0]

fold_tr = np.random.default_rng(1).permutation(np.resize(np.arange(10), len(train)))
cvr = cv_glmnet(Fx[train], Cx[train], y[train], fold_tr, 0.0)
cvl = cv_glmnet(Fx[train], Cx[train], y[train], fold_tr, 1.0)
cve = cv_glmnet(Fx[train], Cx[train], y[train], fold_tr, best_alpha)
pen_pred = lambda cv, i: Fx[test] @ cv["G"][:, i] + Cx[test] @ cv["B"][:, i]

pred_table = pd.DataFrame({
    "Model": ["OLS: confounders only", "OLS: + 5 metals", "OLS: + 5 metals + all 15 extra terms",
              f"Best subset (BIC, 5 metals + {k_bic} extra terms)", "Ridge (lambda.min)",
              "Lasso (lambda.min)", "Lasso (lambda.1se)", f"Elastic net (alpha = {best_alpha})"],
    "Test.MSE": [mse(p_conf), mse(p_main), mse(p_full), mse(p_sub),
                 mse(pen_pred(cvr, cvr["i_min"])), mse(pen_pred(cvl, cvl["i_min"])),
                 mse(pen_pred(cvl, cvl["i_1se"])), mse(pen_pred(cve, cve["i_min"]))]})
pred_table["Test.RMSE"] = np.sqrt(pred_table["Test.MSE"])
pred_table["Test.R2"] = 1 - pred_table["Test.MSE"] / np.mean((yte - yte.mean()) ** 2)
pred_table = pred_table.round(3)
print(pred_table.to_string(index=False))
pred_table.to_csv(TAB / "prediction_comparison.csv", index=False)

# ---- 6. Lasso stability across imputations -----------------------------------------------------
sel_min, sel_1se = np.zeros(len(cand_names), int), np.zeros(len(cand_names), int)
for d in imps:
    yi, Xi = patsy.dmatrices(f_full, prep03(d), return_type="dataframe")
    Xi = Xi.to_numpy()
    cvi = cv_glmnet(Xi[:, ~is_cand], Xi[:, is_cand], yi.iloc[:, 0].to_numpy(), folds, 1.0)
    sel_min += cvi["B"][:, cvi["i_min"]] != 0
    sel_1se += cvi["B"][:, cvi["i_1se"]] != 0
stab = (pd.DataFrame({"Term": cand_names, "Selected.lambda.min": sel_min,
                      "Selected.lambda.1se": sel_1se})
        .sort_values(["Selected.lambda.min", "Selected.lambda.1se"], ascending=False))
print(stab.to_string(index=False))
stab.to_csv(TAB / "lasso_selection_stability.csv", index=False)
