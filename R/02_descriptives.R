# =============================================================================
# 02_descriptives.R
# Table 1, blood metal distributions, metal correlations, and first look at
# metals vs. blood pressure.
#
# Main data: data/processed/analysis_imputed1.rds  (n = 5,547; imputation 1)
# Unweighted descriptives of the analytic sample. Survey-weighted estimates
# come later, for the paper.
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("haven", "dplyr", "corrplot")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(haven)
library(dplyr)
library(corrplot)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)

dat <- readRDS("data/processed/analysis_imputed1.rds")
dim(dat)

metals     <- c("lead", "cadmium", "mercury", "selenium", "manganese")
ln_metals  <- paste0("ln_", metals)
metal.labs <- c(lead = "Lead (ug/dL)", cadmium = "Cadmium (ug/L)",
                mercury = "Mercury (ug/L)", selenium = "Selenium (ug/L)",
                manganese = "Manganese (ug/L)")

dat <- dat %>%
  mutate(age.group = cut(age, breaks = c(19, 39, 59, 80),
                         labels = c("20-39", "40-59", "60-80")),
         htn130.f  = factor(htn130, levels = 0:1,
                            labels = c("No hypertension", "Hypertension")),
         bp_med.f  = factor(bp_med, levels = 0:1, labels = c("No", "Yes")),
         diabetes.f = factor(diabetes, levels = 0:1, labels = c("No", "Yes")))


##########################
## 1. Table 1: characteristics overall and by hypertension status (130/80)
##########################
## continuous: mean (SD), or median [IQR] for skewed variables
## categorical: n (%)
## p-values: t-test / Wilcoxon / chi-square
fmt.mean <- function(x) sprintf("%.1f (%.1f)", mean(x), sd(x))
fmt.med  <- function(x) {
  q <- quantile(x, c(.5, .25, .75))
  sprintf("%.2f [%.2f, %.2f]", q[1], q[2], q[3])
}
fmt.p <- function(p) ifelse(p < 0.001, "<0.001", sprintf("%.3f", p))

table1 <- function(data, group, cont.normal, cont.skewed, categorical) {
  g <- data[[group]]
  lev <- levels(g)
  out <- data.frame(Variable = "N", Level = "",
                    Overall = as.character(nrow(data)), stringsAsFactors = FALSE)
  for (l in lev) out[[l]] <- as.character(sum(g == l))
  out$p.value <- ""

  for (v in cont.normal) {
    row <- data.frame(Variable = paste0(v, ", mean (SD)"), Level = "",
                      Overall = fmt.mean(data[[v]]))
    for (l in lev) row[[l]] <- fmt.mean(data[[v]][g == l])
    row$p.value <- fmt.p(t.test(data[[v]] ~ g)$p.value)
    out <- rbind(out, row)
  }
  for (v in cont.skewed) {
    row <- data.frame(Variable = paste0(v, ", median [IQR]"), Level = "",
                      Overall = fmt.med(data[[v]]))
    for (l in lev) row[[l]] <- fmt.med(data[[v]][g == l])
    row$p.value <- fmt.p(wilcox.test(data[[v]] ~ g)$p.value)
    out <- rbind(out, row)
  }
  for (v in categorical) {
    tab <- table(data[[v]], g)
    p <- fmt.p(chisq.test(tab)$p.value)
    for (i in seq_len(nrow(tab))) {
      row <- data.frame(Variable = if (i == 1) paste0(v, ", n (%)") else "",
                        Level = rownames(tab)[i],
                        Overall = sprintf("%d (%.1f)", sum(tab[i, ]),
                                          100 * sum(tab[i, ]) / sum(tab)))
      for (l in lev) row[[l]] <- sprintf("%d (%.1f)", tab[i, l],
                                         100 * tab[i, l] / sum(tab[, l]))
      row$p.value <- if (i == 1) p else ""
      out <- rbind(out, row)
    }
  }
  rownames(out) <- NULL
  out
}

tab1 <- table1(dat, group = "htn130.f",
               cont.normal = c("age", "bmi", "pir", "egfr", "sbp", "dbp", "sbp_adj"),
               cont.skewed = c(metals, "cotinine"),
               categorical = c("age.group", "sex", "race", "educ", "smoke",
                               "alcohol", "diabetes.f", "bp_med.f"))
tab1
write.csv(tab1, "output/tables/table1_by_hypertension.csv", row.names = FALSE)


##########################
## 2. Blood metal distributions
##########################
### % below the limit of detection (comment codes from the raw lab file)
lod <- read_xpt("data/raw/PBCD_L.xpt") %>%
  dplyr::select(SEQN, LBDBPBLC, LBDBCDLC, LBDTHGLC, LBDBSELC, LBDBMNLC) %>%
  right_join(dat %>% dplyr::select(SEQN), by = "SEQN")
pct.below.lod <- 100 * colMeans(lod[, -1] == 1, na.rm = TRUE)
names(pct.below.lod) <- metals

geo.mean <- function(x) exp(mean(log(x)))
metal.table <- data.frame(
  Metal       = metal.labs[metals],
  Geo.mean    = sapply(dat[, metals], geo.mean),
  P25         = sapply(dat[, metals], quantile, 0.25),
  Median      = sapply(dat[, metals], median),
  P75         = sapply(dat[, metals], quantile, 0.75),
  P95         = sapply(dat[, metals], quantile, 0.95),
  Max         = sapply(dat[, metals], max),
  Pct.below.LOD = pct.below.lod)
metal.table[, -1] <- round(metal.table[, -1], 3)
metal.table
write.csv(metal.table, "output/tables/metal_distributions.csv", row.names = FALSE)

### geometric means by age group and sex (age-specific angle of the project)
gm.by <- dat %>%
  group_by(age.group, sex) %>%
  summarise(n = n(), across(all_of(metals), geo.mean), .groups = "drop") %>%
  mutate(across(all_of(metals), ~ round(.x, 3)))
gm.by
write.csv(gm.by, "output/tables/metal_geomeans_by_age_sex.csv", row.names = FALSE)

### histograms: raw scale (top row) vs. log scale (bottom row)
png("output/figures/metal_histograms.png", width = 2000, height = 900, res = 150)
par(mfrow = c(2, 5), mar = c(4.5, 4, 2.5, 1))
for (m in metals) hist(dat[[m]], breaks = 50, col = "grey80", border = "white",
                       main = metal.labs[m], xlab = "Concentration")
for (m in metals) hist(dat[[paste0("ln_", m)]], breaks = 50, col = "steelblue",
                       border = "white", main = paste0("log ", metal.labs[m]),
                       xlab = "log concentration")
dev.off()


##########################
## 3. Correlations among log metals (Spearman)
##########################
cor.metals <- cor(dat[, ln_metals], method = "spearman")
dimnames(cor.metals) <- list(metals, metals)
round(cor.metals, 2)
write.csv(round(cor.metals, 3), "output/tables/metal_spearman_correlations.csv")

png("output/figures/metal_correlations.png", width = 1000, height = 1000, res = 150)
corrplot(cor.metals, method = "color", type = "upper", addCoef.col = "black",
         tl.col = "black", tl.srt = 45, diag = FALSE,
         title = "Spearman correlations, log blood metals", mar = c(0, 0, 2, 0))
dev.off()


##########################
## 4. First look: corrected systolic BP vs. each log metal
##########################
png("output/figures/sbp_vs_metals.png", width = 2000, height = 1100, res = 150)
par(mfrow = c(2, 3), mar = c(4.5, 4.5, 2.5, 1))
for (m in metals) {
  x <- dat[[paste0("ln_", m)]]
  plot(x, dat$sbp_adj, cex = .3, col = "darkgrey",
       xlab = paste0("log ", metal.labs[m]), ylab = "Systolic BP, corrected (mmHg)",
       main = sprintf("Spearman r = %.2f",
                      cor(x, dat$sbp_adj, method = "spearman")))
  lines(lowess(x, dat$sbp_adj), col = "red", lwd = 2)
}
### age, the strongest known BP predictor, for comparison
plot(dat$age, dat$sbp_adj, cex = .3, col = "darkgrey",
     xlab = "Age (years)", ylab = "Systolic BP, corrected (mmHg)",
     main = sprintf("Spearman r = %.2f", cor(dat$age, dat$sbp_adj, method = "spearman")))
lines(lowess(dat$age, dat$sbp_adj), col = "red", lwd = 2)
dev.off()

### metals are strongly related to age, which also drives BP: a reason the
### unadjusted associations above can mislead
round(sapply(dat[, ln_metals], function(x) cor(x, dat$age, method = "spearman")), 2)
