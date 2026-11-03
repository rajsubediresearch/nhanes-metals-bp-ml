# =============================================================================
# 04_gam.R
# Non-linear metal-BP relationships with generalized additive models (mgcv):
#   1. Main GAM: a smooth curve for each metal (and age), other confounders linear
#   2. Is each metal linear? edf + AIC change when forced linear
#   3. Effect sizes: SBP difference, 75th vs 25th (IQR) and 90th vs 10th percentile
#   4. Do the curves differ by sex? (s(metal, by = sex))
#   5. Do the curves change with age? (ti(metal, age) interaction surfaces)
#   6. Robustness: the main GAM refitted on all 10 imputations
#
# Outcome: sbp_adj. Data: imputation 1 (n = 5,547).
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("dplyr", "mgcv", "mice")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(dplyr)
library(mgcv)
library(mice)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)

metals <- c("lead", "cadmium", "mercury", "selenium", "manganese")
l2     <- paste0("l2_", metals)
metal.labs <- c(lead = "Lead", cadmium = "Cadmium", mercury = "Mercury",
                selenium = "Selenium", manganese = "Manganese")

## log2 metals NOT centered here, so the plot axes are on the natural log2 scale
prep <- function(d) {
  d <- as.data.frame(d)
  for (m in metals) d[[paste0("l2_", m)]] <- log2(d[[m]])
  d$ln_cotinine <- log(d$cotinine)
  d
}
dat <- prep(readRDS("data/processed/analysis_imputed1.rds"))

## confounders other than age and sex enter linearly (as in script 03)
conf.lin <- "race + educ + pir + bmi + smoke + ln_cotinine + alcohol + diabetes + egfr"


##########################
## 1. Main GAM
##########################
## REML is the recommended way to choose the smoothness of each curve.
f.gam <- as.formula(paste("sbp_adj ~",
                          paste0("s(", l2, ")", collapse = " + "),
                          "+ s(age) + sex +", conf.lin))
gam.main <- gam(f.gam, data = dat, method = "REML")
summary(gam.main)
gam.check(gam.main)     # residual checks and k-index (basis size adequate if p > 0.05)

### partial effect of each metal (and age), with 95% bands and data rug
png("output/figures/gam_metal_curves.png", width = 2100, height = 1300, res = 150)
par(mfrow = c(2, 3), mar = c(4.5, 4.5, 2.5, 1))
for (i in 1:6) {
  plot(gam.main, select = i, shade = TRUE, shade.col = "lightblue", rug = TRUE,
       seWithMean = TRUE, scale = 0,
       xlab = if (i <= 5) paste0("log2 ", metal.labs[metals[i]]) else "Age (years)",
       ylab = "Partial effect on SBP (mmHg)",
       main = if (i <= 5) metal.labs[metals[i]] else "Age")
  abline(h = 0, lty = 2, col = "grey40")
}
dev.off()


##########################
## 2. Linear or non-linear? (same approach as Practice 6 (f))
##########################
## For each metal: refit with that metal entered linearly (others still smooth)
## and compare AIC. Positive change = the smooth curve fits better.
s.tab <- summary(gam.main)$s.table
lin.check <- data.frame(Metal = metals,
                        edf = round(s.tab[paste0("s(", l2, ")"), "edf"], 2),
                        p.value = signif(s.tab[paste0("s(", l2, ")"), "p-value"], 3),
                        AIC.change.if.linear = NA)
for (i in seq_along(metals)) {
  terms <- ifelse(seq_along(l2) == i, l2, paste0("s(", l2, ")"))
  f.i <- as.formula(paste("sbp_adj ~", paste(terms, collapse = " + "),
                          "+ s(age) + sex +", conf.lin))
  lin.check$AIC.change.if.linear[i] <- round(AIC(gam(f.i, data = dat, method = "REML")) -
                                               AIC(gam.main), 2)
}
lin.check
write.csv(lin.check, "output/tables/gam_linearity_check.csv", row.names = FALSE)


##########################
## 3. Effect sizes: 75th vs. 25th and 90th vs. 10th percentile of each metal
##########################
## Difference in predicted SBP when one metal moves between two percentiles,
## everything else held fixed. The IQR contrast (P25 -> P75) matches the scale
## of the linear and logistic results in scripts 03 and 05. The SE comes from the model's
## coefficient covariance (lpmatrix approach), so it reflects the curve shape.
ref <- dat[1, ]
for (v in names(dat)) {
  if (is.numeric(dat[[v]])) ref[[v]] <- median(dat[[v]])
  if (is.factor(dat[[v]]))  ref[[v]] <- factor(names(which.max(table(dat[[v]]))),
                                               levels = levels(dat[[v]]))
}
contrast <- function(model, var, lo, hi) {
  nd <- ref[c(1, 1), ]
  nd[[var]] <- c(lo, hi)
  Xp <- predict(model, newdata = nd, type = "lpmatrix")
  d  <- Xp[2, ] - Xp[1, ]
  est <- sum(d * coef(model))
  se  <- sqrt(as.numeric(t(d) %*% vcov(model) %*% d))
  c(est = est, lo = est - 1.96 * se, hi = est + 1.96 * se)
}
eff.between <- function(lo.p, hi.p) t(sapply(seq_along(metals), function(i) {
  q <- quantile(dat[[l2[i]]], c(lo.p, hi.p))
  contrast(gam.main, l2[i], q[1], q[2])
}))
eff.iqr <- eff.between(.25, .75)
eff.90  <- eff.between(.10, .90)
fmt <- function(e) sprintf("%.2f (%.2f, %.2f)", e[, "est"], e[, "lo"], e[, "hi"])
effect.table <- data.frame(
  Metal = metals,
  P25 = round(sapply(dat[, metals], quantile, .25), 3),
  P75 = round(sapply(dat[, metals], quantile, .75), 3),
  SBP.diff.P75.vs.P25 = fmt(eff.iqr),
  P10 = round(sapply(dat[, metals], quantile, .10), 3),
  P90 = round(sapply(dat[, metals], quantile, .90), 3),
  SBP.diff.P90.vs.P10 = fmt(eff.90))
effect.table
write.csv(effect.table, "output/tables/gam_effect_sizes.csv", row.names = FALSE)


##########################
## 4. Do the metal curves differ by sex?
##########################
## s(metal, by = sex) fits a separate curve for men and women.
## Compared with the main GAM by AIC (and an approximate F test).
by.sex <- data.frame(Metal = metals, AIC.main = NA, AIC.by.sex = NA, p.anova = NA)
gam.sex <- list()
for (i in seq_along(metals)) {
  terms <- ifelse(seq_along(l2) == i, paste0("s(", l2, ", by = sex)"), paste0("s(", l2, ")"))
  f.i <- as.formula(paste("sbp_adj ~", paste(terms, collapse = " + "),
                          "+ s(age) + sex +", conf.lin))
  gam.sex[[metals[i]]] <- gam(f.i, data = dat, method = "REML")
  by.sex$AIC.main[i]   <- round(AIC(gam.main), 2)
  by.sex$AIC.by.sex[i] <- round(AIC(gam.sex[[metals[i]]]), 2)
  by.sex$p.anova[i]    <- signif(anova(gam.main, gam.sex[[metals[i]]], test = "F")[2, "Pr(>F)"], 3)
}
by.sex$AIC.change <- by.sex$AIC.by.sex - by.sex$AIC.main   # negative = sex-specific curves fit better
by.sex
write.csv(by.sex, "output/tables/gam_by_sex.csv", row.names = FALSE)

### lead curves for men and women
png("output/figures/gam_lead_by_sex.png", width = 1600, height = 700, res = 150)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 2.5, 1))
plot(gam.sex$lead, select = 1, shade = TRUE, shade.col = "lightblue", seWithMean = TRUE,
     rug = TRUE, xlab = "log2 Lead", ylab = "Partial effect on SBP (mmHg)", main = "Lead: men")
abline(h = 0, lty = 2, col = "grey40")
plot(gam.sex$lead, select = 2, shade = TRUE, shade.col = "pink", seWithMean = TRUE,
     rug = TRUE, xlab = "log2 Lead", ylab = "Partial effect on SBP (mmHg)", main = "Lead: women")
abline(h = 0, lty = 2, col = "grey40")
dev.off()


##########################
## 5. Do the metal curves change with age?
##########################
## ti(metal, age) is the pure interaction surface, added on top of the main
## smooths s(metal) and s(age). A significant ti() term means the shape of the
## metal-BP relationship changes with age.
ti.tab <- data.frame(Metal = metals, edf = NA, p.value = NA, AIC.change = NA)
gam.ti <- list()
for (i in seq_along(metals)) {
  f.i <- as.formula(paste("sbp_adj ~", paste0("s(", l2, ")", collapse = " + "),
                          "+ s(age) + ti(", l2[i], ", age) + sex +", conf.lin))
  gam.ti[[metals[i]]] <- gam(f.i, data = dat, method = "REML")
  st <- summary(gam.ti[[metals[i]]])$s.table
  row <- grep("^ti\\(", rownames(st))
  ti.tab$edf[i]        <- round(st[row, "edf"], 2)
  ti.tab$p.value[i]    <- signif(st[row, "p-value"], 3)
  ti.tab$AIC.change[i] <- round(AIC(gam.ti[[metals[i]]]) - AIC(gam.main), 2)
}
ti.tab
write.csv(ti.tab, "output/tables/gam_metal_age_interactions.csv", row.names = FALSE)

### predicted SBP surface over lead and age (others at reference values)
png("output/figures/gam_lead_age_surface.png", width = 1400, height = 1100, res = 150)
vis.gam(gam.ti$lead, view = c("l2_lead", "age"), plot.type = "contour",
        color = "topo", too.far = 0.1,
        xlab = "log2 Lead", ylab = "Age (years)",
        main = "Predicted SBP (mmHg) by lead and age")
dev.off()

png("output/figures/gam_cadmium_age_surface.png", width = 1400, height = 1100, res = 150)
vis.gam(gam.ti$cadmium, view = c("l2_cadmium", "age"), plot.type = "contour",
        color = "topo", too.far = 0.1,
        xlab = "log2 Cadmium", ylab = "Age (years)",
        main = "Predicted SBP (mmHg) by cadmium and age")
dev.off()


##########################
## 6. Robustness across the 10 imputations
##########################
imp <- readRDS("data/processed/imputed_mice.rds")
rob <- lapply(1:imp$m, function(i) {
  g <- gam(f.gam, data = prep(complete(imp, i)), method = "REML")
  st <- summary(g)$s.table[paste0("s(", l2, ")"), ]
  data.frame(Metal = metals, edf = st[, "edf"], p = st[, "p-value"])
})
rob <- bind_rows(rob, .id = "imputation")
robust.table <- rob %>%
  group_by(Metal) %>%
  summarise(edf.min = round(min(edf), 2), edf.max = round(max(edf), 2),
            p.min = signif(min(p), 3), p.max = signif(max(p), 3), .groups = "drop") %>%
  arrange(match(Metal, metals))
robust.table
write.csv(robust.table, "output/tables/gam_robustness_10_imputations.csv", row.names = FALSE)
