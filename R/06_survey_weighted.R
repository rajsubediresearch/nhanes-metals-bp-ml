# =============================================================================
# 06_survey_weighted.R
# Survey-weighted sensitivity analysis (NHANES complex design).
#
# NHANES is not a simple random sample: some groups are oversampled, and
# participants are clustered within PSUs and strata. Results that generalize to
# US adults need the sampling weights and the design. Here the key models from
# scripts 03 and 05 are refitted with:
#   - weights: WTPH2YR (phlebotomy weight; the metals come from the blood sample)
#   - design:  SDMVPSU (PSU), SDMVSTRA (stratum)
#
# The design is built on ALL NHANES 2021-2023 participants and then subset to
# the analysis sample (domain analysis). Subsetting the data first would give
# wrong standard errors.
#
# Estimates are pooled over the 10 imputations with Rubin's rules.
#   1. Weighted descriptives: geometric mean metals, hypertension prevalence
#   2. Weighted linear model: SBP per IQR of each metal
#   3. Weighted logistic model: hypertension OR per IQR
#   4. Weighted lead x sex interaction
#   5. Weighted vs. unweighted comparison table
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("dplyr", "haven", "mice", "survey")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(dplyr)
library(haven)
library(mice)
library(survey)

options(survey.lonely.psu = "adjust")   # guard against strata with a single PSU

dir.create("output/tables", recursive = TRUE, showWarnings = FALSE)

metals <- c("lead", "cadmium", "mercury", "selenium", "manganese")
qm     <- paste0("q_", metals)

## same IQR scaling as scripts 03 and 05
ref.dat  <- readRDS("data/processed/analysis_imputed1.rds")
log.mean <- sapply(metals, function(m) mean(log(ref.dat[[m]])))
log.iqr  <- sapply(metals, function(m) IQR(log(ref.dat[[m]])))
prep <- function(d) {
  d <- as.data.frame(d)
  for (m in metals) d[[paste0("q_", m)]] <- (log(d[[m]]) - log.mean[m]) / log.iqr[m]
  d$ln_cotinine <- log(d$cotinine)
  d$female <- as.integer(d$sex == "Female")
  d
}

confounders <- "age + I(age^2) + female + race + educ + pir + bmi + smoke + ln_cotinine + alcohol + diabetes + egfr"
f.lin  <- as.formula(paste("sbp_adj ~", paste(qm, collapse = " + "), "+", confounders))
f.log  <- as.formula(paste("htn130 ~",  paste(qm, collapse = " + "), "+", confounders))
f.int  <- as.formula(paste("sbp_adj ~", paste(qm, collapse = " + "), "+ q_lead:female +", confounders))


##########################
## Full NHANES 2021-2023 frame for the survey design
##########################
## Everyone in DEMO_L gets the design variables; the phlebotomy weight comes
## from the metals file (0 or missing for people without a blood sample).
full <- read_xpt("data/raw/DEMO_L.xpt") %>%
  dplyr::select(SEQN, SDMVPSU, SDMVSTRA) %>%
  left_join(read_xpt("data/raw/PBCD_L.xpt") %>% dplyr::select(SEQN, WTPH2YR), by = "SEQN") %>%
  mutate(WTPH2YR = ifelse(is.na(WTPH2YR), 0, WTPH2YR)) %>%
  as.data.frame()

## attach one analysis dataset to the full frame and build the design
make.design <- function(d) {
  d <- prep(d)
  d <- d[, setdiff(names(d), c("SDMVPSU", "SDMVSTRA", "WTPH2YR", "WTMEC2YR"))]
  fr <- full %>% left_join(d %>% mutate(in.analysis = 1L), by = "SEQN")
  fr$in.analysis[is.na(fr$in.analysis)] <- 0L
  ## people with zero weight cannot be in a weighted design; they are never in
  ## the analysis sample anyway (no blood metals), so they are dropped here
  fr <- fr[fr$WTPH2YR > 0, ]
  des <- svydesign(id = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~WTPH2YR,
                   nest = TRUE, data = fr)
  subset(des, in.analysis == 1)
}

imp <- readRDS("data/processed/imputed_mice.rds")
designs <- lapply(1:imp$m, function(i) make.design(complete(imp, i)))
designs[[1]]
degf(designs[[1]])    # design degrees of freedom (number of PSUs - number of strata)

## Rubin's rules for a set of model fits.
## For weighted fits the df is capped at the design df (PSUs - strata);
## for unweighted fits (df.cap = Inf) the usual Rubin df is used.
rubin <- function(fits, terms, exp.it = FALSE, df.cap = degf(designs[[1]])) {
  est <- sapply(fits, function(f) coef(f)[terms])
  var <- sapply(fits, function(f) diag(vcov(f))[terms])
  m <- length(fits)
  qbar <- rowMeans(est); ubar <- rowMeans(var); b <- apply(est, 1, var)
  tot <- ubar + (1 + 1 / m) * b
  df.r <- (m - 1) * (1 + ubar / ((1 + 1 / m) * b))^2
  df <- pmin(df.r, df.cap)
  se <- sqrt(tot)
  lo <- qbar - qt(.975, df) * se; hi <- qbar + qt(.975, df) * se
  p  <- 2 * pt(-abs(qbar / se), df)
  if (exp.it) { qbar <- exp(qbar); lo <- exp(lo); hi <- exp(hi) }
  data.frame(term = terms, est = qbar, lo = lo, hi = hi, p = p, row.names = NULL)
}
fmt <- function(r, digits = 2) sprintf(paste0("%.", digits, "f (%.", digits, "f, %.", digits, "f)"),
                                       r$est, r$lo, r$hi)


##########################
## 1. Weighted descriptives (US adults aged 20+, imputation 1)
##########################
des1 <- designs[[1]]
gm <- sapply(metals, function(m) {
  s <- svymean(as.formula(paste0("~ log(", m, ")")), des1)
  exp(c(coef(s), confint(s)))
})
weighted.desc <- data.frame(
  Measure = c(paste("Geometric mean,", metals), "Hypertension (130/80), %",
              "Hypertension (140/90), %", "On BP medication, %", "Mean SBP (corrected)"),
  Estimate = c(sprintf("%.3f (%.3f, %.3f)", gm[1, ], gm[2, ], gm[3, ]),
               with(list(s = svymean(~htn130, des1)),
                    sprintf("%.1f (%.1f, %.1f)", 100 * coef(s), 100 * confint(s)[1], 100 * confint(s)[2])),
               with(list(s = svymean(~htn140, des1)),
                    sprintf("%.1f (%.1f, %.1f)", 100 * coef(s), 100 * confint(s)[1], 100 * confint(s)[2])),
               with(list(s = svymean(~bp_med, des1)),
                    sprintf("%.1f (%.1f, %.1f)", 100 * coef(s), 100 * confint(s)[1], 100 * confint(s)[2])),
               with(list(s = svymean(~sbp_adj, des1)),
                    sprintf("%.1f (%.1f, %.1f)", coef(s), confint(s)[1], confint(s)[2]))),
  Unweighted = c(sprintf("%.3f", sapply(metals, function(m) exp(mean(log(ref.dat[[m]]))))),
                 sprintf("%.1f", 100 * mean(ref.dat$htn130)),
                 sprintf("%.1f", 100 * mean(ref.dat$htn140)),
                 sprintf("%.1f", 100 * mean(ref.dat$bp_med)),
                 sprintf("%.1f", mean(ref.dat$sbp_adj))))
weighted.desc
write.csv(weighted.desc, "output/tables/weighted_descriptives.csv", row.names = FALSE)


##########################
## 2. Weighted linear model: SBP per IQR
##########################
fits.lin <- lapply(designs, function(d) svyglm(f.lin, design = d))
w.lin <- rubin(fits.lin, qm)
w.lin

##########################
## 3. Weighted logistic model: hypertension OR per IQR
##########################
## quasibinomial = same estimates as binomial, without warnings about
## non-integer weighted counts
fits.log <- lapply(designs, function(d) svyglm(f.log, design = d, family = quasibinomial))
w.log <- rubin(fits.log, qm, exp.it = TRUE)
w.log

##########################
## 4. Weighted lead x sex interaction
##########################
fits.int <- lapply(designs, function(d) svyglm(f.int, design = d))
w.int <- rubin(fits.int, c("q_lead", "q_lead:female"))
w.int
## lead effect in women = q_lead + q_lead:female (combined per imputation)
lead.women <- lapply(fits.int, function(f) {
  L <- setNames(rep(0, length(coef(f))), names(coef(f)))
  L[c("q_lead", "q_lead:female")] <- 1
  c(est = sum(L * coef(f)), var = as.numeric(t(L) %*% vcov(f) %*% L))
})
lw <- do.call(rbind, lead.women)
m <- nrow(lw); qb <- mean(lw[, "est"]); ub <- mean(lw[, "var"]); bb <- var(lw[, "est"])
se.w <- sqrt(ub + (1 + 1 / m) * bb); df.w <- degf(designs[[1]])
lead.by.sex <- data.frame(
  Group = c("Men", "Women", "Difference (women - men)"),
  SBP.per.IQR.lead = c(fmt(w.int[1, ]),
                       sprintf("%.2f (%.2f, %.2f)", qb, qb - qt(.975, df.w) * se.w,
                               qb + qt(.975, df.w) * se.w),
                       fmt(w.int[2, ])),
  p.value = signif(c(w.int$p[1], 2 * pt(-abs(qb / se.w), df.w), w.int$p[2]), 3))
lead.by.sex
write.csv(lead.by.sex, "output/tables/weighted_lead_by_sex.csv", row.names = FALSE)


##########################
## 5. Weighted vs. unweighted, side by side
##########################
## unweighted versions pooled the same way (plain lm / glm)
unw.lin <- rubin(lapply(1:imp$m, function(i) lm(f.lin, data = prep(complete(imp, i)))),
                 qm, df.cap = Inf)
unw.log <- rubin(lapply(1:imp$m, function(i) glm(f.log, data = prep(complete(imp, i)),
                                                 family = binomial)),
                 qm, exp.it = TRUE, df.cap = Inf)
compare <- data.frame(
  Metal = metals,
  SBP.unweighted  = fmt(unw.lin),
  SBP.weighted    = fmt(w.lin),
  p.weighted.SBP  = signif(w.lin$p, 3),
  OR.unweighted   = fmt(unw.log, 3),
  OR.weighted     = fmt(w.log, 3),
  p.weighted.OR   = signif(w.log$p, 3))
compare
write.csv(compare, "output/tables/weighted_vs_unweighted.csv", row.names = FALSE)
