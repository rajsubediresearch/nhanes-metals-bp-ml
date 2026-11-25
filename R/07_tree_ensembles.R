# =============================================================================
# 07_tree_ensembles.R
# Tree ensembles (random forest, XGBoost) as a flexible, assumption-light check
# on the regression and GAM findings:
#   1. SBP: random forest and XGBoost, tuned on the training data, with and
#      without the metals; test performance next to OLS (same 80/20 split as
#      scripts 03 and 05)
#   2. Variable importance: random-forest permutation importance and mean
#      |SHAP| from XGBoost
#   3. Partial dependence: the shape of each metal-SBP curve learned by the
#      trees, next to the linear fit; IQR effects comparable to script 03
#   4. Effect modification without pre-specifying it: lead curve by sex,
#      cadmium curve by age group; SHAP values for lead coloured by sex
#   5. Hypertension (htn130): random forest and XGBoost AUC vs logistic regression
#   6. Robustness: do the metals improve prediction? Repeated 5-fold CV
#      (3 repeats) of the gain in R^2 (SBP) and AUC (hypertension)
#
# Outcomes: sbp_adj (script 03), htn130 (script 05).
# Data: imputation 1 (n = 5,547). Unweighted (prediction / exploration);
# the survey-weighted inference is in script 06.
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("dplyr", "randomForest", "xgboost")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(dplyr)
library(randomForest)
library(xgboost)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)

metals <- c("lead", "cadmium", "mercury", "selenium", "manganese")
qm     <- paste0("q_", metals)
metal.labs <- c(lead = "Lead", cadmium = "Cadmium", mercury = "Mercury",
                selenium = "Selenium", manganese = "Manganese")
metal.units <- c(lead = "ug/dL", cadmium = "ug/L", mercury = "ug/L",
                 selenium = "ug/L", manganese = "ug/L")

## Exposures in IQR units of the log metal (same scale as scripts 03 and 05).
## Trees do not need scaling; this only makes effects comparable across scripts.
ref.dat  <- readRDS("data/processed/analysis_imputed1.rds")
log.mean <- sapply(metals, function(m) mean(log(ref.dat[[m]])))
log.iqr  <- sapply(metals, function(m) IQR(log(ref.dat[[m]])))

prep <- function(d) {
  d <- as.data.frame(d)
  for (m in metals) d[[paste0("q_", m)]] <- (log(d[[m]]) - log.mean[m]) / log.iqr[m]
  d$female      <- as.integer(d$sex == "Female")
  d$ln_cotinine <- log(d$cotinine)
  d
}
dat <- prep(readRDS("data/processed/analysis_imputed1.rds"))

## predictor sets (the same confounders as scripts 03 and 05)
conf.vars  <- c("age", "female", "race", "educ", "pir", "bmi", "smoke",
                "ln_cotinine", "alcohol", "diabetes", "egfr")
all.vars   <- c(qm, conf.vars)
pred.sets  <- list("Confounders only" = conf.vars, "Confounders + 5 metals" = all.vars)

## linear reference models (as in scripts 03 and 05)
conf.lin <- "age + I(age^2) + female + race + educ + pir + bmi + smoke + ln_cotinine + alcohol + diabetes + egfr"
f.lin <- list("Confounders only"       = conf.lin,
              "Confounders + 5 metals" = paste(paste(qm, collapse = " + "), "+", conf.lin))

## numeric design matrix for XGBoost (factors dummy-coded; same columns for all rows)
f.all    <- as.formula(paste("~", paste(all.vars, collapse = " + ")))
mm       <- model.matrix(f.all, data = dat)
X.full   <- mm[, -1]
## variable that each matrix column comes from (dummy columns -> their factor)
col.var  <- setNames(attr(terms(f.all), "term.labels")[attr(mm, "assign")[-1]], colnames(X.full))
x.cols   <- function(vars) colnames(X.full)[col.var %in% vars]   # columns for a set of variables

## the same 80/20 split as scripts 03 and 05
set.seed(2026)
train <- sample(nrow(dat), round(0.8 * nrow(dat)))
test  <- setdiff(seq_len(nrow(dat)), train)
d.tr <- dat[train, ]; d.te <- dat[test, ]

r2  <- function(pred, y) 1 - mean((y - pred)^2) / mean((y - mean(y))^2)
auc <- function(score, truth) {                # truth coded 0/1
  r <- rank(score); n1 <- sum(truth == 1); n0 <- sum(truth == 0)
  (sum(r[truth == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}


##########################
## Tuning functions
##########################
### random forest: mtry chosen by out-of-bag error on the training data
tune.rf <- function(vars, y, d, classification = FALSE, ntree = 500,
                    mtry.grid = c(2, 3, 4, 6, 8, 11)) {
  mtry.grid <- mtry.grid[mtry.grid <= length(vars)]
  oob <- sapply(mtry.grid, function(m) {
    set.seed(1)
    rf <- randomForest(x = d[, vars], y = y, mtry = m, ntree = ntree)
    if (classification) 1 - auc(rf$votes[, "1"], as.integer(as.character(y)))  # OOB 1 - AUC
    else tail(rf$mse, 1)                                                      # OOB MSE
  })
  list(grid = data.frame(mtry = mtry.grid, oob = oob), best = mtry.grid[which.min(oob)])
}

### XGBoost: tree depth chosen by 5-fold CV on the training data; number of trees
### by early stopping. Learning rate 0.02 with row/column subsampling 0.8.
xgb.base <- function(objective) list(objective = objective, eta = 0.02, subsample = 0.8,
                                     colsample_bytree = 0.8, min_child_weight = 10)
tune.xgb <- function(cols, y, rows, objective, depth.grid = 1:4) {
  dtr <- xgb.DMatrix(X.full[rows, cols, drop = FALSE], label = y)
  res <- lapply(depth.grid, function(dp) {
    set.seed(1)
    cv <- xgb.cv(params = c(xgb.base(objective), max_depth = dp), data = dtr,
                 nrounds = 3000, nfold = 5, early_stopping_rounds = 50, verbose = 0)
    log <- as.data.frame(cv$evaluation_log)
    err <- log[[grep("^test_.*_mean$", names(log))[1]]]
    c(depth = dp, nrounds = which.min(err), cv.error = min(err))
  })
  grid <- as.data.frame(do.call(rbind, res))
  list(grid = grid, best = grid[which.min(grid$cv.error), ])
}
fit.xgb <- function(cols, y, rows, objective, depth, nrounds, seed = 1) {
  set.seed(seed)
  xgb.train(params = c(xgb.base(objective), max_depth = depth),
            data = xgb.DMatrix(X.full[rows, cols, drop = FALSE], label = y),
            nrounds = nrounds, verbose = 0)
}


##########################
## 1. SBP: random forest and XGBoost vs OLS
##########################
y.tr <- d.tr$sbp_adj; y.te <- d.te$sbp_adj

rf.tune  <- lapply(pred.sets, function(v) tune.rf(v, y.tr, d.tr))
xgb.tune <- lapply(pred.sets, function(v) tune.xgb(x.cols(v), y.tr, train, "reg:squarederror"))
sapply(rf.tune, `[[`, "best")                       # chosen mtry
do.call(rbind, lapply(xgb.tune, `[[`, "best"))      # chosen depth and number of trees

### tuning curves
png("output/figures/tree_tuning.png", width = 1600, height = 700, res = 150)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 2.5, 1))
g <- rf.tune[[2]]$grid
plot(g$mtry, g$oob, type = "b", pch = 19, col = "darkgreen",
     ylim = range(c(g$oob, rf.tune[[1]]$grid$oob)),
     xlab = "mtry (predictors tried at each split)", ylab = "Out-of-bag MSE",
     main = "Random forest (SBP)")
lines(rf.tune[[1]]$grid$mtry, rf.tune[[1]]$grid$oob, type = "b", pch = 1, lty = 2, col = "grey40")
legend("topright", names(pred.sets)[2:1], col = c("darkgreen", "grey40"), lty = 1:2, pch = c(19, 1), bty = "n")
g <- xgb.tune[[2]]$grid
plot(g$depth, g$cv.error, type = "b", pch = 19, col = "blue", xaxt = "n",
     ylim = range(c(g$cv.error, xgb.tune[[1]]$grid$cv.error)),
     xlab = "Maximum tree depth", ylab = "5-fold CV RMSE (best number of trees)",
     main = "XGBoost (SBP)")
axis(1, at = g$depth)
lines(xgb.tune[[1]]$grid$depth, xgb.tune[[1]]$grid$cv.error, type = "b", pch = 1, lty = 2, col = "grey40")
legend("topright", names(pred.sets)[2:1], col = c("blue", "grey40"), lty = 1:2, pch = c(19, 1), bty = "n")
dev.off()

### final fits on the full training set, evaluated on the test set
rf.sbp <- lapply(names(pred.sets), function(s) {
  set.seed(1)
  randomForest(x = d.tr[, pred.sets[[s]]], y = y.tr, mtry = rf.tune[[s]]$best,
               ntree = 500, importance = TRUE)
})
names(rf.sbp) <- names(pred.sets)
xgb.sbp <- lapply(names(pred.sets), function(s)
  fit.xgb(x.cols(pred.sets[[s]]), y.tr, train, "reg:squarederror",
          xgb.tune[[s]]$best$depth, xgb.tune[[s]]$best$nrounds))
names(xgb.sbp) <- names(pred.sets)
lm.sbp <- lapply(f.lin, function(f) lm(as.formula(paste("sbp_adj ~", f)), data = d.tr))

pred.te <- list()
for (s in names(pred.sets)) {
  pred.te[[paste("OLS:", s)]]           <- predict(lm.sbp[[s]], d.te)
  pred.te[[paste("Random forest:", s)]] <- predict(rf.sbp[[s]], d.te[, pred.sets[[s]]])
  pred.te[[paste("XGBoost:", s)]]       <- predict(xgb.sbp[[s]], X.full[test, x.cols(pred.sets[[s]]), drop = FALSE])
}
sbp.table <- data.frame(
  Model      = sub(":.*", "", names(pred.te)),
  Predictors = sub(".*: ", "", names(pred.te)),
  Tuning     = NA,
  Test.MSE   = round(sapply(pred.te, function(p) mean((y.te - p)^2)), 2),
  Test.RMSE  = round(sapply(pred.te, function(p) sqrt(mean((y.te - p)^2))), 3),
  Test.R2    = round(sapply(pred.te, r2, y = y.te), 3),
  row.names  = NULL)
for (s in names(pred.sets)) {
  sbp.table$Tuning[sbp.table$Model == "Random forest" & sbp.table$Predictors == s] <-
    paste0("mtry = ", rf.tune[[s]]$best, ", 500 trees")
  sbp.table$Tuning[sbp.table$Model == "XGBoost" & sbp.table$Predictors == s] <-
    paste0("depth = ", xgb.tune[[s]]$best$depth, ", ", xgb.tune[[s]]$best$nrounds, " trees, eta = 0.02")
}
sbp.table <- sbp.table[order(sbp.table$Predictors, sbp.table$Model), ]
sbp.table
write.csv(sbp.table, "output/tables/tree_prediction_sbp.csv", row.names = FALSE)


##########################
## 2. Variable importance (SBP, all predictors)
##########################
### random forest: permutation importance (% increase in OOB MSE)
rf.imp <- importance(rf.sbp[[2]], type = 1)[, 1]

### XGBoost: SHAP values on the test set; dummy columns summed back to their variable
cols.all <- x.cols(all.vars)
shap <- predict(xgb.sbp[[2]], X.full[test, cols.all], predcontrib = TRUE)
shap <- shap[, cols.all]                                   # drop the bias column
shap.var <- sapply(all.vars, function(v) rowSums(shap[, col.var[cols.all] == v, drop = FALSE]))
xgb.imp  <- colMeans(abs(shap.var))

imp.table <- data.frame(Variable = all.vars,
                        RF.perm.IncMSE.pct = round(rf.imp[all.vars], 2),
                        RF.rank = rank(-rf.imp[all.vars]),
                        XGB.mean.abs.SHAP.mmHg = round(xgb.imp[all.vars], 3),
                        XGB.rank = rank(-xgb.imp[all.vars]),
                        row.names = NULL)
imp.table <- imp.table[order(imp.table$XGB.rank), ]
imp.table
write.csv(imp.table, "output/tables/tree_variable_importance.csv", row.names = FALSE)

### figure: importance from both models + SHAP for lead by sex
var.labs <- c(setNames(paste(metal.labs, "(blood)"), qm), age = "Age", female = "Female",
              race = "Race/ethnicity", educ = "Education", pir = "Income-to-poverty",
              bmi = "BMI", smoke = "Smoking", ln_cotinine = "Cotinine (log)",
              alcohol = "Alcohol", diabetes = "Diabetes", egfr = "eGFR")
is.metal <- all.vars %in% qm
png("output/figures/tree_importance_shap.png", width = 2400, height = 900, res = 150)
par(mfrow = c(1, 3), mar = c(4.5, 10, 2.5, 1))
o <- order(rf.imp[all.vars])
barplot(rf.imp[all.vars][o], horiz = TRUE, las = 1, names.arg = var.labs[all.vars][o],
        col = ifelse(is.metal[o], "firebrick", "grey70"), border = NA, cex.names = 0.9,
        xlab = "% increase in OOB MSE when permuted", main = "Random forest: permutation importance")
o <- order(xgb.imp[all.vars])
barplot(xgb.imp[all.vars][o], horiz = TRUE, las = 1, names.arg = var.labs[all.vars][o],
        col = ifelse(is.metal[o], "firebrick", "grey70"), border = NA, cex.names = 0.9,
        xlab = "Mean |SHAP| (mmHg)", main = "XGBoost: mean |SHAP| (test set)")
par(mar = c(4.5, 4.5, 2.5, 1))
lead.te <- d.te$lead; fem.te <- d.te$female
plot(lead.te, shap.var[, "q_lead"], log = "x", pch = 16, cex = 0.6,
     col = ifelse(fem.te == 1, adjustcolor("firebrick", 0.5), adjustcolor("steelblue", 0.5)),
     xlab = "Blood lead (ug/dL, log scale)", ylab = "SHAP value for lead (mmHg)",
     main = "XGBoost: contribution of lead, by sex")
abline(h = 0, lty = 3)
for (f in 0:1) {
  i <- fem.te == f
  lo <- lowess(log(lead.te[i]), shap.var[i, "q_lead"], f = 0.4)
  lines(exp(lo$x), lo$y, lwd = 2.5, col = if (f == 1) "firebrick" else "steelblue")
}
legend("topleft", c("Women", "Men"), col = c("firebrick", "steelblue"), pch = 16, lwd = 2.5, bty = "n")
dev.off()


##########################
## 3. Partial dependence: shape of each metal-SBP curve
##########################
## Partial dependence = average prediction when everyone's value of the metal is
## set to a grid value, other predictors kept as observed (training data).
## Grid: 5th-95th percentile of the metal. Curves centred at the median (0 mmHg).
grid.p <- round(seq(0.05, 0.95, by = 0.05), 2)   # rounded so P25, P50, P75 match exactly
set.seed(1)
pd.rows <- sample(train, 1500)                  # subset of the training data, for speed

pd.rf <- function(model, var, grid, rows = pd.rows, set = NULL) {
  d <- dat[rows, all.vars]
  if (!is.null(set)) for (k in names(set)) d[[k]] <- set[[k]]
  sapply(grid, function(g) { d[[var]] <- g; mean(predict(model, d)) })
}
pd.xgb <- function(model, var, grid, rows = pd.rows, set = NULL) {
  X <- X.full[rows, cols.all]
  if (!is.null(set)) for (k in names(set)) X[, k] <- set[[k]]
  sapply(grid, function(g) { X[, var] <- g; mean(predict(model, X)) })
}

pd <- lapply(qm, function(v) {
  grid <- quantile(dat[train, v], grid.p, names = FALSE)
  rf  <- pd.rf(rf.sbp[[2]], v, grid)
  xg  <- pd.xgb(xgb.sbp[[2]], v, grid)
  lin <- coef(lm.sbp[[2]])[v] * grid
  mid <- which(grid.p == 0.5)
  data.frame(var = v, p = grid.p, q = grid,
             conc = exp(grid * log.iqr[sub("q_", "", v)] + log.mean[sub("q_", "", v)]),
             RF = rf - rf[mid], XGB = xg - xg[mid], Linear = lin - lin[mid])
})
names(pd) <- qm

### IQR effect from each curve: prediction at P75 minus P25 (comparable to script 03)
iqr.eff <- data.frame(
  Metal = metal.labs[metals],
  Linear.OLS    = sapply(pd, function(x) round(x$Linear[x$p == 0.75] - x$Linear[x$p == 0.25], 2)),
  Random.forest = sapply(pd, function(x) round(x$RF[x$p == 0.75]     - x$RF[x$p == 0.25], 2)),
  XGBoost       = sapply(pd, function(x) round(x$XGB[x$p == 0.75]    - x$XGB[x$p == 0.25], 2)),
  RF.range.P5.P95  = sapply(pd, function(x) round(diff(range(x$RF)), 2)),
  XGB.range.P5.P95 = sapply(pd, function(x) round(diff(range(x$XGB)), 2)),
  row.names = NULL)
iqr.eff
write.csv(iqr.eff, "output/tables/tree_pd_iqr_effects.csv", row.names = FALSE)

png("output/figures/tree_pd_metals.png", width = 2100, height = 1300, res = 150)
par(mfrow = c(2, 3), mar = c(4.5, 4.5, 2.5, 1))
yl <- range(unlist(lapply(pd, function(x) x[, c("RF", "XGB", "Linear")])))
for (v in qm) {
  x <- pd[[v]]; m <- sub("q_", "", v)
  plot(x$conc, x$XGB, type = "l", lwd = 2.5, col = "blue", log = "x", ylim = yl,
       xlab = paste0(metal.labs[m], " (", metal.units[m], ", log scale)"),
       ylab = "SBP difference vs. median (mmHg)", main = metal.labs[m])
  lines(x$conc, x$RF, lwd = 2.5, col = "darkgreen")
  lines(x$conc, x$Linear, lwd = 2, lty = 2, col = "grey30")
  abline(h = 0, lty = 3, col = "grey60")
  rug(quantile(dat[[m]], c(0.25, 0.5, 0.75)), lwd = 2)
}
plot.new()
legend("center", c("XGBoost", "Random forest", "Linear (OLS)"),
       col = c("blue", "darkgreen", "grey30"), lwd = c(2.5, 2.5, 2), lty = c(1, 1, 2),
       bty = "n", cex = 1.3, title = "Partial dependence, 5th-95th percentile")
dev.off()


##########################
## 4. Effect modification learned by the trees
##########################
### (a) lead curve for women and men (sex set to each value for everyone)
grid.lead <- quantile(dat[train, "q_lead"], grid.p, names = FALSE)
conc.lead <- exp(grid.lead * log.iqr["lead"] + log.mean["lead"])
pd.sex <- sapply(c(Men = 0, Women = 1), function(f)
  c(RF  = list(pd.rf(rf.sbp[[2]],  "q_lead", grid.lead, set = list(female = f))),
    XGB = list(pd.xgb(xgb.sbp[[2]], "q_lead", grid.lead, set = list(female = f)))))

### (b) cadmium curve within age groups (averaged over the people in each group)
age.grp <- cut(dat$age, c(19, 39, 59, Inf), labels = c("20-39", "40-59", "60+"))
grid.cd <- quantile(dat[train, "q_cadmium"], grid.p, names = FALSE)
conc.cd <- exp(grid.cd * log.iqr["cadmium"] + log.mean["cadmium"])
pd.age <- lapply(levels(age.grp), function(a) {
  rows <- intersect(pd.rows, which(age.grp == a))
  list(RF  = pd.rf(rf.sbp[[2]],  "q_cadmium", grid.cd, rows = rows),
       XGB = pd.xgb(xgb.sbp[[2]], "q_cadmium", grid.cd, rows = rows))
})
names(pd.age) <- levels(age.grp)

mid <- which(grid.p == 0.5); p25 <- which(grid.p == 0.25); p75 <- which(grid.p == 0.75)
em.table <- rbind(
  data.frame(Curve = "Lead", Group = rep(c("Men", "Women"), each = 2),
             Model = rep(c("Random forest", "XGBoost"), 2),
             IQR.effect.mmHg = round(c(sapply(c("Men", "Women"), function(g)
               sapply(c("RF", "XGB"), function(mm) { y <- pd.sex[[mm, g]]; y[p75] - y[p25] }))), 2)),
  data.frame(Curve = "Cadmium", Group = rep(levels(age.grp), each = 2),
             Model = rep(c("Random forest", "XGBoost"), 3),
             IQR.effect.mmHg = round(c(sapply(levels(age.grp), function(a)
               sapply(c("RF", "XGB"), function(mm) { y <- pd.age[[a]][[mm]]; y[p75] - y[p25] }))), 2)))
em.table
write.csv(em.table, "output/tables/tree_pd_effect_modification.csv", row.names = FALSE)

png("output/figures/tree_pd_effect_modification.png", width = 2000, height = 1400, res = 150)
par(mfrow = c(2, 2), mar = c(4.5, 4.5, 2.5, 1))
for (mm in c("XGB", "RF")) {
  lab <- if (mm == "XGB") "XGBoost" else "Random forest"
  y <- lapply(c("Men", "Women"), function(g) pd.sex[[mm, g]] - pd.sex[[mm, g]][mid])
  plot(conc.lead, y[[2]], type = "l", lwd = 2.5, col = "firebrick", log = "x",
       ylim = range(unlist(y)), xlab = "Blood lead (ug/dL, log scale)",
       ylab = "SBP difference vs. median (mmHg)", main = paste0(lab, ": lead, by sex"))
  lines(conc.lead, y[[1]], lwd = 2.5, col = "steelblue")
  abline(h = 0, lty = 3, col = "grey60")
  legend("topleft", c("Women", "Men"), col = c("firebrick", "steelblue"), lwd = 2.5, bty = "n")
}
for (mm in c("XGB", "RF")) {
  lab <- if (mm == "XGB") "XGBoost" else "Random forest"
  y <- lapply(levels(age.grp), function(a) pd.age[[a]][[mm]] - pd.age[[a]][[mm]][mid])
  cols <- c("goldenrod", "darkorange3", "darkred")
  plot(conc.cd, y[[1]], type = "n", log = "x", ylim = range(unlist(y)),
       xlab = "Blood cadmium (ug/L, log scale)", ylab = "SBP difference vs. median (mmHg)",
       main = paste0(lab, ": cadmium, by age group"))
  for (k in 1:3) lines(conc.cd, y[[k]], lwd = 2.5, col = cols[k])
  abline(h = 0, lty = 3, col = "grey60")
  legend("topleft", paste("Age", levels(age.grp)), col = cols, lwd = 2.5, bty = "n")
}
dev.off()


##########################
## 5. Hypertension (htn130): random forest and XGBoost vs logistic regression
##########################
h.tr <- d.tr$htn130; h.te <- d.te$htn130

rf.tune.h  <- lapply(pred.sets, function(v) tune.rf(v, factor(h.tr), d.tr, classification = TRUE))
xgb.tune.h <- lapply(pred.sets, function(v) tune.xgb(x.cols(v), h.tr, train, "binary:logistic"))
sapply(rf.tune.h, `[[`, "best")
do.call(rbind, lapply(xgb.tune.h, `[[`, "best"))

prob.te <- list()
for (s in names(pred.sets)) {
  lg <- glm(as.formula(paste("htn130 ~", f.lin[[s]])), data = d.tr, family = binomial)
  set.seed(1)
  rf <- randomForest(x = d.tr[, pred.sets[[s]]], y = factor(h.tr),
                     mtry = rf.tune.h[[s]]$best, ntree = 500)
  xg <- fit.xgb(x.cols(pred.sets[[s]]), h.tr, train, "binary:logistic",
                xgb.tune.h[[s]]$best$depth, xgb.tune.h[[s]]$best$nrounds)
  prob.te[[paste("Logistic:", s)]]      <- predict(lg, d.te, type = "response")
  prob.te[[paste("Random forest:", s)]] <- predict(rf, d.te[, pred.sets[[s]]], type = "prob")[, "1"]
  prob.te[[paste("XGBoost:", s)]]       <- predict(xg, X.full[test, x.cols(pred.sets[[s]]), drop = FALSE])
}
htn.table <- data.frame(
  Model      = sub(":.*", "", names(prob.te)),
  Predictors = sub(".*: ", "", names(prob.te)),
  Accuracy   = round(sapply(prob.te, function(p) mean((p >= 0.5) == h.te)), 3),
  Sensitivity = round(sapply(prob.te, function(p) mean(p[h.te == 1] >= 0.5)), 3),
  Specificity = round(sapply(prob.te, function(p) mean(p[h.te == 0] <  0.5)), 3),
  AUC        = round(sapply(prob.te, auc, truth = h.te), 3),
  row.names  = NULL)
htn.table <- htn.table[order(htn.table$Predictors, htn.table$Model), ]
htn.table
write.csv(htn.table, "output/tables/tree_classification_htn.csv", row.names = FALSE)


##########################
## 6. Do the metals improve prediction? Repeated 5-fold CV (3 repeats)
##########################
## Tuning parameters are fixed at the values chosen above. In each fold every
## model is fitted with and without the metals on the same training folds.
## Takes a few minutes (60 random forests).
cv.one <- function(model, outcome, set, tr, te) {
  v <- pred.sets[[set]]
  if (outcome == "sbp_adj") {
    y <- dat$sbp_adj
    p <- switch(model,
      Linear = predict(lm(as.formula(paste("sbp_adj ~", f.lin[[set]])), data = dat[tr, ]), dat[te, ]),
      "Random forest" = { set.seed(1)
        predict(randomForest(x = dat[tr, v], y = y[tr], mtry = rf.tune[[set]]$best, ntree = 500),
                dat[te, v]) },
      XGBoost = predict(fit.xgb(x.cols(v), y[tr], tr, "reg:squarederror",
                                xgb.tune[[set]]$best$depth, xgb.tune[[set]]$best$nrounds),
                        X.full[te, x.cols(v), drop = FALSE]))
    r2(p, y[te])
  } else {
    y <- dat$htn130
    p <- switch(model,
      Linear = predict(glm(as.formula(paste("htn130 ~", f.lin[[set]])), data = dat[tr, ],
                           family = binomial), dat[te, ], type = "response"),
      "Random forest" = { set.seed(1)
        predict(randomForest(x = dat[tr, v], y = factor(y[tr]), mtry = rf.tune.h[[set]]$best,
                             ntree = 500), dat[te, v], type = "prob")[, "1"] },
      XGBoost = predict(fit.xgb(x.cols(v), y[tr], tr, "binary:logistic",
                                xgb.tune.h[[set]]$best$depth, xgb.tune.h[[set]]$best$nrounds),
                        X.full[te, x.cols(v), drop = FALSE]))
    auc(p, y[te])
  }
}

set.seed(2027)
folds <- lapply(1:3, function(r) sample(rep(1:5, length.out = nrow(dat))))
cv.res <- expand.grid(rep = 1:3, fold = 1:5, outcome = c("sbp_adj", "htn130"),
                      model = c("Linear", "Random forest", "XGBoost"), stringsAsFactors = FALSE)
cv.res$without <- NA; cv.res$with <- NA
system.time(
for (i in seq_len(nrow(cv.res))) {
  fo <- folds[[cv.res$rep[i]]]
  tr <- which(fo != cv.res$fold[i]); te <- which(fo == cv.res$fold[i])
  cv.res$without[i] <- cv.one(cv.res$model[i], cv.res$outcome[i], "Confounders only", tr, te)
  cv.res$with[i]    <- cv.one(cv.res$model[i], cv.res$outcome[i], "Confounders + 5 metals", tr, te)
})
cv.res$gain <- cv.res$with - cv.res$without

cv.table <- cv.res %>%
  group_by(Outcome = ifelse(outcome == "sbp_adj", "SBP (R^2)", "Hypertension (AUC)"),
           Model = ifelse(model == "Linear" & outcome == "htn130", "Logistic",
                          ifelse(model == "Linear", "OLS", model))) %>%
  summarise(Without.metals = round(mean(without), 4),
            With.metals    = round(mean(with), 4),
            Gain.mean      = round(mean(gain), 4),
            Gain.SD        = round(sd(gain), 4),
            Folds.improved = paste0(sum(gain > 0), "/", n()),
            .groups = "drop") %>%
  arrange(desc(Outcome), Model)
cv.table
write.csv(cv.table, "output/tables/tree_cv_metal_contribution.csv", row.names = FALSE)

sessionInfo()
