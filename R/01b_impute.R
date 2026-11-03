# =============================================================================
# 01b_impute.R
# Multiple imputation of missing COVARIATES with mice.
#
# Input : data/processed/analysis_preimpute_2021_2023.rds   (from 01_download_merge.R)
# Output: data/processed/imputed_mice.rds        all imputations (mids object),
#                                                 for the pooled estimates in the paper
#         data/processed/analysis_imputed1.rds   one completed dataset,
#                                                 for the course methods (CV, lasso, GAM, ...)
#
# Plan ("middle ground"):
#   - Course methods are run on ONE completed dataset (imputation 1).
#   - Headline regression estimates are fitted on all m imputations and pooled
#     with Rubin's rules.
#   - Complete-case results (n = 4,037) are a sensitivity analysis.
#
# Only covariates are imputed. Metals, blood pressure and medication status are
# complete in this sample by construction.
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("mice", "dplyr")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(mice)
library(dplyr)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)


## ---- 1. Data ---------------------------------------------------------------------
pre <- readRDS("data/processed/analysis_preimpute_2021_2023.rds")
pre <- as.data.frame(pre)
pre$ln_cotinine <- log(pre$cotinine)   # cotinine is extremely skewed: impute it on the log scale
dim(pre)

covars <- c("age", "sex", "race", "educ", "pir", "bmi", "smoke",
            "cotinine", "alcohol", "diabetes", "egfr")
ln_metals <- c("ln_lead", "ln_cadmium", "ln_mercury", "ln_selenium", "ln_manganese")

### how much is missing?
miss.table <- data.frame(Variable = covars,
                         N.missing = colSums(is.na(pre[, covars])),
                         Pct.missing = round(100 * colMeans(is.na(pre[, covars])), 1))
miss.table
table(complete_case = pre$complete_case)
write.csv(miss.table, "output/tables/missingness_covariates.csv", row.names = FALSE)

### missing-data pattern
md.pattern(pre[, covars], rotate.names = TRUE)


## ---- 2. Imputation model -------------------------------------------------------
## Variables used in the imputation model:
##   - all covariates
##   - the exposures (log metals) and the outcomes (sbp_adj, dbp_adj, bp_med).
##     Including the outcome in the imputation model is standard practice;
##     leaving it out biases associations toward zero.
## Raw (unlogged) metals, uncorrected BP, and the derived hypertension
## indicators are carried along but not used as predictors (they duplicate
## variables already in the model).
imp.covars <- c(setdiff(covars, "cotinine"), "ln_cotinine")   # covariates as imputed
imp.vars <- c(imp.covars, ln_metals, "sbp_adj", "dbp_adj", "bp_med")
carry    <- setdiff(names(pre), imp.vars)

ini  <- mice(pre, maxit = 0)              # dry run to get default settings
meth <- ini$method
pred <- ini$predictorMatrix

meth[]    <- ""                            # impute nothing by default ...
meth[imp.covars] <- ini$method[imp.covars] # ... except the covariates
## defaults: pmm for numeric (pir, bmi, cotinine, egfr), polyreg for unordered
## factors with > 2 levels (educ, smoke, alcohol), logreg for binary
meth[imp.covars][!colSums(is.na(pre[, imp.covars]))] <- ""   # nothing to impute if complete
meth["cotinine"] <- "~ I(exp(ln_cotinine))"   # passive: cotinine follows ln_cotinine
meth

pred[, ] <- 0
pred[imp.covars, imp.vars] <- 1            # covariates are predicted from imp.vars
diag(pred) <- 0

m <- 10
## visit cotinine last, so its passive value uses the CURRENT ln_cotinine
vis <- c(setdiff(ini$visitSequence, "cotinine"), "cotinine")

imp <- mice(pre, m = m, maxit = 20, method = meth, predictorMatrix = pred,
            visitSequence = vis, seed = 20261102, printFlag = FALSE)
imp$loggedEvents                           # NULL = no problems


## ---- 3. Diagnostics ------------------------------------------------------------
### convergence: chains should mix and show no trend
png("output/figures/mice_convergence.png", width = 1400, height = 1400, res = 130)
print(plot(imp, c("pir", "egfr", "ln_cotinine", "bmi"), layout = c(2, 4)))
dev.off()

### imputed (red) vs observed (blue) distributions should be similar
png("output/figures/mice_density.png", width = 1400, height = 1000, res = 130)
print(densityplot(imp, ~ pir + egfr + ln_cotinine + bmi))
dev.off()

### categorical covariates: observed vs imputed proportions (imputation 1)
imp1 <- complete(imp, 1)
cat.compare <- function(v) {
  obs <- prop.table(table(pre[[v]]))
  was.missing <- is.na(pre[[v]])
  impd <- prop.table(table(imp1[[v]][was.missing]))
  data.frame(Variable = v, Level = names(obs),
             Observed.pct = round(100 * as.numeric(obs), 1),
             Imputed.pct  = round(100 * as.numeric(impd[names(obs)]), 1))
}
cat.table <- do.call(rbind, lapply(c("educ", "smoke", "alcohol"), cat.compare))
cat.table
write.csv(cat.table, "output/tables/mice_categorical_check.csv", row.names = FALSE)


## ---- 4. Save ------------------------------------------------------------------
saveRDS(imp,  "data/processed/imputed_mice.rds")
saveRDS(imp1, "data/processed/analysis_imputed1.rds")

dim(imp1)
colSums(is.na(imp1[, covars]))             # should all be 0
all.equal(imp1$cotinine, exp(imp1$ln_cotinine))   # should be TRUE
summary(imp1[, c("pir", "bmi", "cotinine", "egfr")])
