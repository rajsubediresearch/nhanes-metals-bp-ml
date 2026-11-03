# =============================================================================
# 03_linear_and_penalized.R
# Blood metals and corrected systolic BP:
#   1. Adjusted linear regression (baseline), pooled over the 10 imputations,
#      plus a complete-case sensitivity analysis
#   2. Candidate metal terms: x age, x sex, quadratic (15 terms)
#   3. Subset selection (regsubsets), with confounders + metal main effects kept in
#   4. Ridge, lasso, elastic net (glmnet), confounders + main effects unpenalized
#   5. Prediction comparison on a held-out test set (80/20)
#   6. Stability of the lasso selection across the 10 imputations
#
# Outcome: sbp_adj (systolic BP, +10 mmHg if on BP medication)
# Main data: imputation 1 (n = 5,547); pooled estimates use all 10 imputations.
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("dplyr", "mice", "leaps", "glmnet")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(dplyr)
library(mice)
library(leaps)
library(glmnet)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)

metals <- c("lead", "cadmium", "mercury", "selenium", "manganese")

## Exposures in IQR units of the log metal: q_metal = (log(metal) - mean) / IQR.
## A coefficient = change in SBP for an IQR increase in the metal, i.e. moving
## from its 25th to its 75th percentile. This puts all five metals on a
## comparable scale (selenium's P75 is only 1.2x its P25, mercury's is 5.8x, so a
## 'doubling' means something very different for each). Centering keeps squared terms from being collinear with main effects.
## The mean and IQR come from the full analysis sample (n = 5,547) and are used
## for every dataset, so the scale is identical across analyses.
## Age centered at 50 and in 10-year units, so metal x age = change in the
## metal effect per 10 years of age.
ref.dat <- readRDS("data/processed/analysis_imputed1.rds")
log.mean <- sapply(metals, function(m) mean(log(ref.dat[[m]])))
log.iqr  <- sapply(metals, function(m) IQR(log(ref.dat[[m]])))

### what an IQR increase means for each metal
iqr.table <- data.frame(
  Metal = metals,
  P25 = round(sapply(metals, function(m) quantile(ref.dat[[m]], .25)), 3),
  P75 = round(sapply(metals, function(m) quantile(ref.dat[[m]], .75)), 3),
  Fold.change.P75.vs.P25 = round(exp(log.iqr), 2))
iqr.table
write.csv(iqr.table, "output/tables/metal_iqr_definitions.csv", row.names = FALSE)

prep <- function(d) {
  d <- as.data.frame(d)
  for (m in metals) d[[paste0("q_", m)]] <- (log(d[[m]]) - log.mean[m]) / log.iqr[m]
  d$age10       <- (d$age - 50) / 10
  d$female      <- as.integer(d$sex == "Female")
  d$ln_cotinine <- log(d$cotinine)
  d
}

dat <- prep(readRDS("data/processed/analysis_imputed1.rds"))
qm  <- paste0("q_", metals)

confounders <- "age10 + I(age10^2) + female + race + educ + pir + bmi + smoke + ln_cotinine + alcohol + diabetes + egfr"
## (eGFR may partly lie on the cadmium -> BP pathway; it is kept as a
##  confounder here and dropped in a sensitivity analysis below.)


##########################
## 1. Adjusted linear regression (baseline)
##########################
f.main <- as.formula(paste("sbp_adj ~", paste(qm, collapse = " + "), "+", confounders))

### (a) imputation 1
lm.main <- lm(f.main, data = dat)
summary(lm.main)

### (b) pooled over all 10 imputations (Rubin's rules): headline estimates
imp <- readRDS("data/processed/imputed_mice.rds")
## fit the same model on each completed dataset, then pool
fit.pool <- as.mira(lapply(1:imp$m, function(i) lm(f.main, data = prep(complete(imp, i)))))
pooled <- summary(pool(fit.pool), conf.int = TRUE)
names(pooled)[names(pooled) == "2.5 %"]  <- "conf.low"
names(pooled)[names(pooled) == "97.5 %"] <- "conf.high"
pooled.metals <- pooled[pooled$term %in% qm, c("term", "estimate", "conf.low", "conf.high", "p.value")]
pooled.metals

### (c) complete-case sensitivity analysis (n = 4,037)
cc <- prep(readRDS("data/processed/analysis_nhanes_2021_2023.rds"))
lm.cc <- lm(f.main, data = cc)
ci.cc <- confint(lm.cc)[qm, ]

### (d) sensitivity: without eGFR (possible mediator for cadmium)
lm.noegfr <- lm(update(f.main, . ~ . - egfr), data = dat)

### (e) sensitivity: uncorrected SBP
lm.raw <- lm(update(f.main, sbp ~ .), data = dat)

### one table: SBP difference (mmHg) per IQR increase in each metal
est <- function(fit) {
  ci <- confint(fit)[qm, ]
  sprintf("%.2f (%.2f, %.2f)", coef(fit)[qm], ci[, 1], ci[, 2])
}
assoc.table <- data.frame(
  Metal = metals,
  Pooled.MI       = sprintf("%.2f (%.2f, %.2f)", pooled.metals$estimate,
                            pooled.metals$conf.low, pooled.metals$conf.high),
  Pooled.p        = signif(pooled.metals$p.value, 3),
  Imputation1     = est(lm.main),
  Complete.case   = est(lm.cc),
  Without.eGFR    = est(lm.noegfr),
  Uncorrected.SBP = est(lm.raw))
assoc.table
write.csv(assoc.table, "output/tables/linear_associations_per_IQR.csv", row.names = FALSE)


##########################
## 2. Candidate metal terms for selection
##########################
## Always in the model: the confounders AND the 5 metal main effects.
## Up for selection: 5 x age + 5 x sex + 5 quadratic = 15 candidate terms.
## Keeping the main effects in respects the hierarchy principle: a selected
## interaction or squared term is only interpretable if its main effect is in
## the model too. (In a first test run without this, the lasso and best subset
## kept lead^2 and lead x female but dropped the lead main effect.)
extra.terms <- c(paste0(qm, ":age10"), paste0(qm, ":female"), paste0("I(", qm, "^2)"))
f.full <- as.formula(paste("sbp_adj ~", paste(c(qm, extra.terms), collapse = " + "),
                           "+", confounders))

X.all <- model.matrix(f.full, data = dat)[, -1]
y     <- dat$sbp_adj
is.cand   <- colnames(X.all) %in% extra.terms              # penalized / selected
metal.col <- colnames(X.all) %in% c(qm, extra.terms)       # all 20 metal columns, for tables
sum(is.cand)          # 15 candidate terms
sum(!is.cand)         # always-in columns: confounders + 5 metal main effects

### full model with all 20 terms (for reference)
lm.full <- lm(f.full, data = dat)
round(coef(summary(lm.full))[colnames(X.all)[metal.col], ], 4)


##########################
## 3. Subset selection (regsubsets), confounders + main effects forced in
##########################
## Columns are reordered so the always-in columns come first and are forced in.
X.sub <- cbind(X.all[, !is.cand], X.all[, is.cand])
n.conf <- sum(!is.cand)

sub.results <- list()
for (meth in c("exhaustive", "forward", "backward")) {
  ## nvmax counts the forced-in columns too; summary row k = model with k extra terms
  rs <- regsubsets(x = X.sub, y = y, force.in = 1:n.conf, nvmax = n.conf + 15,
                   method = meth, really.big = TRUE)
  ss <- summary(rs)
  sub.results[[meth]] <- list(fit = rs, summary = ss,
                              best = c(Cp = which.min(ss$cp), BIC = which.min(ss$bic),
                                       AdjR2 = which.max(ss$adjr2)))
}
sapply(sub.results, function(r) r$best)    # number of EXTRA terms chosen

### extra terms chosen by each criterion (exhaustive search)
ex <- sub.results$exhaustive
chosen.terms <- function(k) {
  nm <- names(coef(ex$fit, k))
  nm[nm %in% colnames(X.all)[is.cand]]
}
lapply(ex$best, chosen.terms)

png("output/figures/subset_selection_criteria.png", width = 1800, height = 600, res = 150)
par(mfrow = c(1, 3), mar = c(4.5, 4.5, 2.5, 1))
plot(ex$summary$cp, type = "b", pch = 19, xlab = "Number of extra terms", ylab = "Cp", main = "Cp")
points(ex$best["Cp"], min(ex$summary$cp), col = "red", pch = 19, cex = 2)
plot(ex$summary$bic, type = "b", pch = 19, xlab = "Number of extra terms", ylab = "BIC", main = "BIC")
points(ex$best["BIC"], min(ex$summary$bic), col = "red", pch = 19, cex = 2)
plot(ex$summary$adjr2, type = "b", pch = 19, xlab = "Number of extra terms", ylab = "Adjusted R2",
     main = "Adjusted R2")
points(ex$best["AdjR2"], max(ex$summary$adjr2), col = "red", pch = 19, cex = 2)
dev.off()


##########################
## 4. Ridge, lasso and elastic net (full data)
##########################
## penalty.factor = 0 keeps the confounders and metal main effects in every
## model, unshrunk; only the 15 extra terms are penalized.
pf <- as.numeric(is.cand)

set.seed(1)
foldid <- sample(rep(1:10, length.out = nrow(X.all)))   # same folds for every alpha

cv.ridge <- cv.glmnet(X.all, y, alpha = 0, penalty.factor = pf, foldid = foldid)
cv.lasso <- cv.glmnet(X.all, y, alpha = 1, penalty.factor = pf, foldid = foldid)

### elastic net: choose alpha by CV
alpha.grid <- seq(0.1, 0.9, by = 0.1)
cv.en.list <- lapply(alpha.grid, function(a)
  cv.glmnet(X.all, y, alpha = a, penalty.factor = pf, foldid = foldid))
en.cvm <- sapply(cv.en.list, function(cv) min(cv$cvm))
best.alpha <- alpha.grid[which.min(en.cvm)]
cv.en <- cv.en.list[[which.min(en.cvm)]]
best.alpha

png("output/figures/glmnet_cv_curves.png", width = 1800, height = 600, res = 150)
par(mfrow = c(1, 3), mar = c(4.5, 4.5, 4, 1))
plot(cv.ridge); title("Ridge", line = 2.5)
plot(cv.lasso); title("Lasso", line = 2.5)
plot(cv.en);    title(paste0("Elastic net, alpha = ", best.alpha), line = 2.5)
dev.off()

### lasso coefficient paths for the 15 extra terms
lasso.path <- glmnet(X.all, y, alpha = 1, penalty.factor = pf)
png("output/figures/lasso_paths_metal_terms.png", width = 1400, height = 1000, res = 150)
cand.idx <- which(is.cand)
B <- as.matrix(coef(lasso.path))[-1, ][cand.idx, ]
matplot(log(lasso.path$lambda), t(B), type = "l", lty = 1, lwd = 2,
        col = rainbow(length(cand.idx)),
        xlab = "log(lambda)", ylab = "Coefficient (mmHg)",
        main = "Lasso paths of the 15 candidate terms (x age, x sex, quadratic)")
abline(v = log(c(cv.lasso$lambda.min, cv.lasso$lambda.1se)), lty = 2)
abline(h = 0, col = "grey")
dev.off()

### coefficients of all 20 metal columns at lambda.min and lambda.1se
### (main effects are unpenalized, so they are never zero)
coef.terms <- function(cv, s) {
  b <- as.matrix(coef(cv, s = s))[-1, 1]
  round(b[colnames(X.all)[metal.col]], 3)
}
glmnet.coefs <- data.frame(
  Term          = colnames(X.all)[metal.col],
  OLS.full      = round(coef(lm.full)[colnames(X.all)[metal.col]], 3),
  Ridge.min     = coef.terms(cv.ridge, "lambda.min"),
  Lasso.min     = coef.terms(cv.lasso, "lambda.min"),
  Lasso.1se     = coef.terms(cv.lasso, "lambda.1se"),
  ElasticNet.min = coef.terms(cv.en, "lambda.min"))
rownames(glmnet.coefs) <- NULL
glmnet.coefs
write.csv(glmnet.coefs, "output/tables/metal_term_coefficients_by_method.csv", row.names = FALSE)

### extra terms selected by the lasso
extra <- glmnet.coefs$Term %in% extra.terms
glmnet.coefs$Term[extra & glmnet.coefs$Lasso.min != 0]
glmnet.coefs$Term[extra & glmnet.coefs$Lasso.1se != 0]


##########################
## 5. Prediction: 80/20 train/test split
##########################
## Does adding the metal terms improve PREDICTION of SBP beyond the confounders?
set.seed(2026)
train <- sample(nrow(X.all), round(0.8 * nrow(X.all)))
test  <- setdiff(seq_len(nrow(X.all)), train)
Xtr <- X.all[train, ]; ytr <- y[train]
Xte <- X.all[test, ];  yte <- y[test]
mse <- function(pred) mean((yte - pred)^2)

### least squares: confounders only / + 5 metal main effects / + all 15 extra terms
d.tr <- dat[train, ]; d.te <- dat[test, ]
f.conf <- as.formula(paste("sbp_adj ~", confounders))
p.conf <- predict(lm(f.conf,  data = d.tr), d.te)
p.main <- predict(lm(f.main,  data = d.tr), d.te)
p.full <- predict(lm(f.full,  data = d.tr), d.te)

### best subset (BIC) refit on the training data
rs.tr <- regsubsets(x = cbind(Xtr[, !is.cand], Xtr[, is.cand]), y = ytr,
                    force.in = 1:n.conf, nvmax = n.conf + 15, method = "exhaustive",
                    really.big = TRUE)
k.bic <- which.min(summary(rs.tr)$bic)
b.sub <- coef(rs.tr, k.bic)
p.sub <- cbind(1, Xte[, names(b.sub)[-1], drop = FALSE]) %*% b.sub

### penalized models, tuned by CV on the training data only
set.seed(1)
fold.tr <- sample(rep(1:10, length.out = length(train)))
cvr <- cv.glmnet(Xtr, ytr, alpha = 0,          penalty.factor = pf, foldid = fold.tr)
cvl <- cv.glmnet(Xtr, ytr, alpha = 1,          penalty.factor = pf, foldid = fold.tr)
cve <- cv.glmnet(Xtr, ytr, alpha = best.alpha, penalty.factor = pf, foldid = fold.tr)

pred.table <- data.frame(
  Model = c("OLS: confounders only", "OLS: + 5 metals", "OLS: + 5 metals + all 15 extra terms",
            paste0("Best subset (BIC, 5 metals + ", k.bic, " extra terms)"),
            "Ridge (lambda.min)", "Lasso (lambda.min)", "Lasso (lambda.1se)",
            paste0("Elastic net (alpha = ", best.alpha, ")")),
  Test.MSE = c(mse(p.conf), mse(p.main), mse(p.full), mse(p.sub),
               mse(predict(cvr, Xte, s = "lambda.min")),
               mse(predict(cvl, Xte, s = "lambda.min")),
               mse(predict(cvl, Xte, s = "lambda.1se")),
               mse(predict(cve, Xte, s = "lambda.min"))))
pred.table$Test.RMSE <- sqrt(pred.table$Test.MSE)
pred.table$Test.R2   <- 1 - pred.table$Test.MSE / mean((yte - mean(yte))^2)
pred.table[, -1] <- round(pred.table[, -1], 3)
pred.table
write.csv(pred.table, "output/tables/prediction_comparison.csv", row.names = FALSE)


##########################
## 6. Stability of the lasso selection across the 10 imputations
##########################
## An extra term selected in (almost) every imputation is a robust finding;
## one selected in only a few is fragile.
sel <- lapply(1:imp$m, function(i) {
  di <- prep(complete(imp, i))
  Xi <- model.matrix(f.full, data = di)[, -1]
  cvi <- cv.glmnet(Xi, di$sbp_adj, alpha = 1, penalty.factor = pf, foldid = foldid)
  cbind(min = as.matrix(coef(cvi, s = "lambda.min"))[-1, 1][extra.terms] != 0,
        se1 = as.matrix(coef(cvi, s = "lambda.1se"))[-1, 1][extra.terms] != 0)
})
stability <- data.frame(Term = extra.terms,
                        Selected.lambda.min = rowSums(sapply(sel, function(s) s[, "min"])),
                        Selected.lambda.1se = rowSums(sapply(sel, function(s) s[, "se1"])))
stability <- stability[order(-stability$Selected.lambda.min, -stability$Selected.lambda.1se), ]
rownames(stability) <- NULL
stability
write.csv(stability, "output/tables/lasso_selection_stability.csv", row.names = FALSE)
