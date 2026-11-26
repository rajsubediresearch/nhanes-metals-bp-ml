# =============================================================================
# 08_mixtures.R
# The five blood metals as a mixture: what is their joint association with
# blood pressure, and which metals drive it?
#   1. Quantile g-computation (qgcomp): change in SBP (and odds of hypertension)
#      when all five metals increase together by one quartile; each metal's
#      contribution; women and men separately; pooled over the 10 imputations
#   (BKMR was attempted as a second mixture method but dropped: with n = 5,547
#    the MCMC took ~5.5 hours and its kernel variance parameter repeatedly
#    collapsed to 0. The attempt is kept locally in archive/, not in the repo.)
#
# Outcomes: sbp_adj, htn130.
# Data: imputation 1 (n = 5,547); qgcomp also pooled over the 10 imputations.
# Unweighted; the survey-weighted inference is in script 06.
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("dplyr", "mice", "qgcomp")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(dplyr)
library(mice)
library(qgcomp)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)

metals <- c("lead", "cadmium", "mercury", "selenium", "manganese")
metal.labs <- c(lead = "Lead", cadmium = "Cadmium", mercury = "Mercury",
                selenium = "Selenium", manganese = "Manganese")
metal.units <- c(lead = "ug/dL", cadmium = "ug/L", mercury = "ug/L",
                 selenium = "ug/L", manganese = "ug/L")

prep <- function(d) {
  d <- as.data.frame(d)
  for (m in metals) d[[paste0("ln_", m)]] <- log(d[[m]])
  d$female      <- as.integer(d$sex == "Female")
  d$age2        <- d$age^2
  d$ln_cotinine <- log(d$cotinine)
  d
}
dat <- prep(readRDS("data/processed/analysis_imputed1.rds"))
imp <- readRDS("data/processed/imputed_mice.rds")

## the same confounders as scripts 03-07
conf     <- c("age", "age2", "female", "race", "educ", "pir", "bmi", "smoke",
              "ln_cotinine", "alcohol", "diabetes", "egfr")
conf.sex <- setdiff(conf, "female")           # for the sex-stratified models
ln.metals <- paste0("ln_", metals)


##########################
## 1. Quantile g-computation
##########################
## Each metal is converted to quartiles (0-3). psi = change in the outcome when
## ALL five metals increase by one quartile at the same time (mmHg for SBP;
## log odds ratio for hypertension). Metals may act in opposite directions:
## qgcomp reports the sum of the positive and of the negative effects and each
## metal's share (weight) within its direction.
## Without bootstrap the mixture effect is assumed linear in the quartiles;
## section 1d relaxes this.

qg.formula <- function(outcome, covs)
  as.formula(paste(outcome, "~", paste(c(ln.metals, covs), collapse = " + ")))

qg.fit <- function(outcome, d, covs = conf, family = gaussian())
  qgcomp.noboot(qg.formula(outcome, covs), expnms = ln.metals, data = d,
                family = family, q = 4)

psi.row <- function(obj, label, outcome, n) {
  psi <- unname(obj$psi); se <- sqrt(unname(obj$var.psi))
  ci  <- psi + c(-1, 1) * qnorm(0.975) * se
  p   <- 2 * pnorm(-abs(psi / se))
  if (outcome == "htn130")
    data.frame(Outcome = "Hypertension (OR per quartile)", Sample = label, n = n,
               Estimate = sprintf("%.3f (%.3f, %.3f)", exp(psi), exp(ci[1]), exp(ci[2])),
               p.value = signif(p, 3))
  else
    data.frame(Outcome = "SBP (mmHg per quartile)", Sample = label, n = n,
               Estimate = sprintf("%.2f (%.2f, %.2f)", psi, ci[1], ci[2]),
               p.value = signif(p, 3))
}

### (a) whole sample
qg.sbp <- qg.fit("sbp_adj", dat)
qg.htn <- qg.fit("htn130", dat, family = binomial())
qg.sbp
qg.htn

### (b) women and men separately (lead x sex was found in scripts 03, 06, 07)
qg.sex <- lapply(c(Women = 1, Men = 0), function(f)
  qg.fit("sbp_adj", dat[dat$female == f, ], covs = conf.sex))

### (c) pooled over the 10 imputations (Rubin's rules)
pool.psi <- function(outcome, family) {
  fits <- lapply(seq_len(imp$m), function(i) qg.fit(outcome, prep(complete(imp, i)), family = family))
  est <- sapply(fits, function(f) unname(f$psi))
  W   <- mean(sapply(fits, function(f) unname(f$var.psi)))
  B   <- var(est)
  list(psi = mean(est), var.psi = W + (1 + 1 / imp$m) * B)
}
qg.pool.sbp <- pool.psi("sbp_adj", gaussian())
qg.pool.htn <- pool.psi("htn130", binomial())

qg.table <- rbind(
  psi.row(qg.sbp, "All (imputation 1)", "sbp_adj", nrow(dat)),
  psi.row(qg.pool.sbp, "All (pooled, 10 imputations)", "sbp_adj", nrow(dat)),
  psi.row(qg.sex$Women, "Women", "sbp_adj", sum(dat$female == 1)),
  psi.row(qg.sex$Men, "Men", "sbp_adj", sum(dat$female == 0)),
  psi.row(qg.htn, "All (imputation 1)", "htn130", nrow(dat)),
  psi.row(qg.pool.htn, "All (pooled, 10 imputations)", "htn130", nrow(dat)))
qg.table
write.csv(qg.table, "output/tables/mixture_qgcomp.csv", row.names = FALSE)

### each metal's contribution: coefficient per quartile and its weight
qg.weights <- function(obj, label) {
  b <- coef(obj$fit)[ln.metals]
  getw <- function(v, e) if (is.null(v) || is.na(v[e])) NA else unname(v[e])
  w <- sapply(ln.metals, function(e)
    if (b[e] >= 0) getw(obj$pos.weights, e) else getw(obj$neg.weights, e))
  data.frame(Sample = label, Metal = metal.labs[metals],
             Beta.per.quartile = round(b, 3),
             Direction = ifelse(b >= 0, "positive", "negative"),
             Weight.within.direction = round(w, 3),
             row.names = NULL)
}
w.table <- rbind(qg.weights(qg.sbp, "All"),
                 qg.weights(qg.sex$Women, "Women"),
                 qg.weights(qg.sex$Men, "Men"))
w.table
write.csv(w.table, "output/tables/mixture_qgcomp_weights.csv", row.names = FALSE)

png("output/figures/mixture_qgcomp_weights.png", width = 2100, height = 750, res = 150)
par(mfrow = c(1, 3), mar = c(4.5, 7, 3, 1))
for (s in c("All", "Women", "Men")) {
  x <- w.table[w.table$Sample == s, ]
  o <- order(x$Beta.per.quartile)
  psi <- switch(s, All = qg.sbp$psi, Women = qg.sex$Women$psi, Men = qg.sex$Men$psi)
  barplot(x$Beta.per.quartile[o], names.arg = x$Metal[o], horiz = TRUE, las = 1,
          col = ifelse(x$Beta.per.quartile[o] >= 0, "firebrick", "steelblue"), border = NA,
          xlim = range(c(0, w.table$Beta.per.quartile)) * 1.1,
          xlab = "SBP change per quartile (mmHg)",
          main = sprintf("%s: mixture psi = %.2f mmHg", s, psi))
  abline(v = 0)
}
dev.off()

### (d) is the joint effect linear in the quartiles? (bootstrap, quadratic psi)
set.seed(2026)
qg.sbp.q2 <- qgcomp.boot(qg.formula("sbp_adj", conf), expnms = ln.metals, data = dat,
                         family = gaussian(), q = 4, B = 200, degree = 2, seed = 2026)
qg.sbp.q2
png("output/figures/mixture_qgcomp_dose_response.png", width = 1100, height = 900, res = 150)
plot(qg.sbp.q2)
dev.off()

sessionInfo()
