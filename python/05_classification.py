"""05_classification.py
Hypertension (yes/no) with the classification methods from the course (Python twin of R/05):
  1. Adjusted odds ratios per IQR of each metal (logistic regression), pooled over imputations
  2. Logistic regression, LDA, QDA, naive Bayes, KNN on an 80/20 split
  3. Do the metals improve classification beyond the confounders? (change in test AUC)
  4. ROC curves
Outcome: htn130 (130/80 or medication); sensitivity: htn140. Data: imputation 1.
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from common import (TAB, FIG, METALS, QM, iqr_scaling, prep, rubin, load_imputations,
                    auc, train_test_split_idx)

warnings.filterwarnings("ignore")
imps = load_imputations()
log_mean, log_iqr = iqr_scaling(imps[0])
dat = prep(imps[0], log_mean, log_iqr)
print(dat["htn130"].value_counts(), dat["htn140"].value_counts())

conf = ("age + I(age**2) + female + C(race) + C(educ) + pir + bmi + C(smoke)"
        " + ln_cotinine + C(alcohol) + diabetes + egfr")
f_metals = " + ".join(QM) + " + " + conf

# ---- 1. Pooled odds ratios ---------------------------------------------------------------
def or_table(outcome):
    fits = [smf.glm(f"{outcome} ~ {f_metals}", prep(d, log_mean, log_iqr),
                    family=sm.families.Binomial()).fit() for d in imps]
    out = []
    for q in QM:
        e, se, df, p = rubin([f.params[q] for f in fits], [f.bse[q] ** 2 for f in fits])
        out.append((f"{np.exp(e):.3f} ({np.exp(e - 1.96 * se):.3f}, {np.exp(e + 1.96 * se):.3f})",
                    float(f"{p:.3g}")))
    return out


o130, o140 = or_table("htn130"), or_table("htn140")
or_tab = pd.DataFrame({"Metal": METALS, "OR.per.IQR": [o[0] for o in o130],
                       "p.value": [o[1] for o in o130], "OR.htn140": [o[0] for o in o140],
                       "p.htn140": [o[1] for o in o140]})
print(or_tab.to_string(index=False))
or_tab.to_csv(TAB / "logistic_odds_ratios_pooled.csv", index=False)

# ---- 2. Classifiers ----------------------------------------------------------------------------
train, test = train_test_split_idx(len(dat))
y = dat["htn130"].astype(int).to_numpy()
y_tr, y_te = y[train], y[test]
print("prevalence train/test:", y_tr.mean().round(3), y_te.mean().round(3))


def make_X(rhs):
    return patsy.dmatrix(rhs, dat, return_type="dataframe").drop(columns="Intercept").to_numpy()


def metrics(prob, truth, cut=0.5):
    pred = (prob >= cut).astype(int)
    return {"Accuracy": np.mean(pred == truth), "Sensitivity": np.mean(pred[truth == 1] == 1),
            "Specificity": np.mean(pred[truth == 0] == 0), "AUC": auc(prob, truth)}


def fit_all(X, label):
    Xtr, Xte = X[train], X[test]
    out = {}
    out["Logistic"] = sm.Logit(y_tr, sm.add_constant(Xtr)).fit(disp=0).predict(sm.add_constant(Xte))
    out["LDA"] = LinearDiscriminantAnalysis().fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
    out["QDA"] = QuadraticDiscriminantAnalysis(reg_param=1e-6).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
    out["NaiveBayes"] = GaussianNB().fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
    # KNN on standardized predictors (training means/SDs); k by 10-fold CV
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    k_grid = [5, 11, 21, 31, 51, 75, 101, 151]
    folds = np.random.default_rng(1).permutation(np.resize(np.arange(10), len(Ztr)))
    cv_err = [np.mean([np.mean(KNeighborsClassifier(k).fit(Ztr[folds != f], y_tr[folds != f])
                               .predict(Ztr[folds == f]) != y_tr[folds == f]) for f in range(10)])
              for k in k_grid]
    k_best = k_grid[int(np.argmin(cv_err))]
    out["KNN"] = KNeighborsClassifier(k_best).fit(Ztr, y_tr).predict_proba(Zte)[:, 1]
    tab = pd.DataFrame([{"Predictors": label, "Method": m, **metrics(p, y_te)} for m, p in out.items()])
    tab["k"] = np.where(tab.Method == "KNN", k_best, np.nan)
    return tab.round(3), out, pd.DataFrame({"k": k_grid, "cv.error": cv_err})


res_conf = fit_all(make_X(conf), "Confounders only")
res_met = fit_all(make_X(f_metals), "Confounders + 5 metals")
class_tab = pd.concat([res_conf[0], res_met[0]], ignore_index=True)
print(class_tab.to_string(index=False))
class_tab.to_csv(TAB / "classification_comparison.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(res_met[2]["k"], res_met[2]["cv.error"], "o-", color="k")
ax.set(xlabel="k (number of neighbours)", ylabel="10-fold CV error rate",
       title="KNN: choosing k (confounders + metals)")
fig.tight_layout()
fig.savefig(FIG / "knn_cv_error.png", dpi=130)
plt.close(fig)

# ---- 3. Change in AUC -------------------------------------------------------------------------
auc_cmp = pd.DataFrame({"Method": res_conf[0]["Method"], "AUC.confounders": res_conf[0]["AUC"],
                        "AUC.with.metals": res_met[0]["AUC"]})
auc_cmp["Change"] = (auc_cmp["AUC.with.metals"] - auc_cmp["AUC.confounders"]).round(3)
print(auc_cmp.to_string(index=False))

# ---- 4. ROC curves ---------------------------------------------------------------------------
cols = {"Logistic": "black", "LDA": "blue", "QDA": "red", "NaiveBayes": "darkgreen", "KNN": "orange"}
fig, ax = plt.subplots(figsize=(7.5, 7.5))
ax.plot([0, 1], [0, 1], ls="--", color="0.6")
for m, c in cols.items():
    p = res_met[1][m]
    cuts = np.sort(np.unique(np.r_[0, p, 1]))[::-1]
    fpr = [np.mean(p[y_te == 0] >= t) for t in cuts]
    tpr = [np.mean(p[y_te == 1] >= t) for t in cuts]
    a = res_met[0].loc[res_met[0].Method == m, "AUC"].item()
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{m} (AUC {a:.3f})")
ax.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
       title="ROC curves, hypertension (130/80), test set")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "roc_curves.png", dpi=130)
plt.close(fig)
