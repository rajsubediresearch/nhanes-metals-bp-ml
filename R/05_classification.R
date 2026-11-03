# =============================================================================
# 05_classification.R
# Hypertension (yes/no) with the classification methods from the course:
#   1. Adjusted odds ratios per IQR increase in each metal (logistic regression),
#      pooled over the 10 imputations
#   2. Classifiers: logistic regression, LDA, QDA, naive Bayes, KNN
#      trained on 80% of the data, evaluated on the held-out 20%
#   3. Do the metals improve classification beyond the confounders?
#   4. ROC curves
#
# Outcome: htn130 = SBP >= 130 or DBP >= 80 or on BP medication (2017 ACC/AHA).
# Sensitivity outcome: htn140 (140/90 or medication).
# Data: imputation 1 (n = 5,547).
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("dplyr", "mice", "MASS", "e1071", "class")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(dplyr)
library(mice)
library(MASS)     # lda(), qda()
library(e1071)    # naiveBayes()
library(class)    # knn()

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)

metals <- c("lead", "cadmium", "mercury", "selenium", "manganese")
qm     <- paste0("q_", metals)

## Exposures in IQR units of the log metal (same scale as script 03):
## an odds ratio = OR for moving from the metal's 25th to its 75th percentile.
ref.dat <- readRDS("data/processed/analysis_imputed1.rds")
log.mean <- sapply(metals, function(m) mean(log(ref.dat[[m]])))
log.iqr  <- sapply(metals, function(m) IQR(log(ref.dat[[m]])))

prep <- function(d) {
  d <- as.data.frame(d)
  for (m in metals) d[[paste0("q_", m)]] <- (log(d[[m]]) - log.mean[m]) / log.iqr[m]
  d$ln_cotinine <- log(d$cotinine)
  d$female <- as.integer(d$sex == "Female")
  d
}
dat <- prep(readRDS("data/processed/analysis_imputed1.rds"))
table(htn130 = dat$htn130)
table(htn140 = dat$htn140)

confounders <- "age + I(age^2) + female + race + educ + pir + bmi + smoke + ln_cotinine + alcohol + diabetes + egfr"
f.conf   <- paste(confounders)
f.metals <- paste(paste(qm, collapse = " + "), "+", confounders)


##########################
## 1. Adjusted odds ratios per IQR increase (logistic regression), pooled over imputations
##########################
imp <- readRDS("data/processed/imputed_mice.rds")
or.table <- function(outcome) {
  f <- as.formula(paste(outcome, "~", f.metals))
  fits <- as.mira(lapply(1:imp$m, function(i)
    glm(f, data = prep(complete(imp, i)), family = binomial)))
  p <- summary(pool(fits), conf.int = TRUE)
  names(p)[names(p) == "2.5 %"]  <- "lo"
  names(p)[names(p) == "97.5 %"] <- "hi"
  p <- p[p$term %in% qm, ]
  data.frame(Metal = metals,
             OR.per.IQR = sprintf("%.3f (%.3f, %.3f)", exp(p$estimate), exp(p$lo), exp(p$hi)),
             p.value = signif(p$p.value, 3))
}
or.130 <- or.table("htn130")
or.140 <- or.table("htn140")
or.130
or.140
write.csv(cbind(or.130, OR.htn140 = or.140$OR.per.IQR, p.htn140 = or.140$p.value),
          "output/tables/logistic_odds_ratios_pooled.csv", row.names = FALSE)


##########################
## 2. Classifiers: 80/20 train/test split
##########################
set.seed(2026)
train <- sample(nrow(dat), round(0.8 * nrow(dat)))
test  <- setdiff(seq_len(nrow(dat)), train)
y     <- factor(dat$htn130, levels = 0:1, labels = c("No", "Yes"))
y.tr  <- y[train]; y.te <- y[test]
mean(y.tr == "Yes"); mean(y.te == "Yes")   # similar prevalence in both sets

### numeric design matrices (dummy-coded factors) for LDA/QDA/NB/KNN
make.X <- function(rhs) model.matrix(as.formula(paste("~", rhs)), data = dat)[, -1]
X.conf   <- make.X(f.conf)
X.metals <- make.X(f.metals)

### AUC = probability that a random case gets a higher score than a random
### non-case (Mann-Whitney formulation; no extra package needed)
auc <- function(score, truth) {
  r <- rank(score)
  n1 <- sum(truth == "Yes"); n0 <- sum(truth == "No")
  (sum(r[truth == "Yes"]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
metrics <- function(prob, truth, cut = 0.5) {
  pred <- factor(ifelse(prob >= cut, "Yes", "No"), levels = c("No", "Yes"))
  tab  <- table(pred, truth)
  c(Accuracy    = mean(pred == truth),
    Sensitivity = tab["Yes", "Yes"] / sum(tab[, "Yes"]),
    Specificity = tab["No", "No"]   / sum(tab[, "No"]),
    AUC         = auc(prob, truth))
}

fit.all <- function(X, label) {
  Xtr <- X[train, ]; Xte <- X[test, ]
  d.tr <- data.frame(y = y.tr, Xtr, check.names = TRUE)
  d.te <- data.frame(Xte, check.names = TRUE)
  out <- list()

  ## logistic regression
  lg <- glm(y ~ ., data = d.tr, family = binomial)
  out$Logistic <- predict(lg, d.te, type = "response")

  ## LDA
  ld <- lda(y ~ ., data = d.tr)
  out$LDA <- predict(ld, d.te)$posterior[, "Yes"]

  ## QDA (separate covariance matrix per class)
  qd <- qda(y ~ ., data = d.tr)
  out$QDA <- predict(qd, d.te)$posterior[, "Yes"]

  ## naive Bayes (Gaussian for numeric columns)
  nb <- naiveBayes(y ~ ., data = d.tr)
  out$NaiveBayes <- predict(nb, d.te, type = "raw")[, "Yes"]

  ## KNN on standardized predictors (scaled with TRAINING means/SDs);
  ## k chosen by 10-fold CV on the training set
  mu <- colMeans(Xtr); sdv <- apply(Xtr, 2, sd)
  Ztr <- scale(Xtr, mu, sdv); Zte <- scale(Xte, mu, sdv)
  k.grid <- c(5, 11, 21, 31, 51, 75, 101, 151)
  set.seed(1)
  folds <- sample(rep(1:10, length.out = nrow(Ztr)))
  cv.err <- sapply(k.grid, function(k) mean(sapply(1:10, function(f) {
    p <- knn(Ztr[folds != f, ], Ztr[folds == f, ], y.tr[folds != f], k = k)
    mean(p != y.tr[folds == f])
  })))
  k.best <- k.grid[which.min(cv.err)]
  kn <- knn(Ztr, Zte, y.tr, k = k.best, prob = TRUE)
  out$KNN <- ifelse(kn == "Yes", attr(kn, "prob"), 1 - attr(kn, "prob"))

  res <- t(sapply(out, metrics, truth = y.te))
  data.frame(Predictors = label, Method = rownames(res),
             round(res, 3), row.names = NULL,
             k = ifelse(rownames(res) == "KNN", k.best, NA)) -> tab
  list(table = tab, probs = out, knn.cv = data.frame(k = k.grid, cv.error = cv.err))
}

res.conf   <- fit.all(X.conf,   "Confounders only")
res.metals <- fit.all(X.metals, "Confounders + 5 metals")

class.table <- rbind(res.conf$table, res.metals$table)
class.table
write.csv(class.table, "output/tables/classification_comparison.csv", row.names = FALSE)

### KNN: CV error by k (with metals)
res.metals$knn.cv
png("output/figures/knn_cv_error.png", width = 1000, height = 700, res = 150)
plot(res.metals$knn.cv$k, res.metals$knn.cv$cv.error, type = "b", pch = 19,
     xlab = "k (number of neighbours)", ylab = "10-fold CV error rate",
     main = "KNN: choosing k (confounders + metals)")
dev.off()


##########################
## 3. Do the metals add anything? (change in test AUC)
##########################
auc.compare <- data.frame(
  Method = res.conf$table$Method,
  AUC.confounders = res.conf$table$AUC,
  AUC.with.metals = res.metals$table$AUC)
auc.compare$Change <- round(auc.compare$AUC.with.metals - auc.compare$AUC.confounders, 3)
auc.compare


##########################
## 4. ROC curves (with metals)
##########################
roc.points <- function(prob, truth) {
  cuts <- sort(unique(c(0, prob, 1)), decreasing = TRUE)
  t(sapply(cuts, function(c) c(FPR = mean(prob[truth == "No"]  >= c),
                               TPR = mean(prob[truth == "Yes"] >= c))))
}
png("output/figures/roc_curves.png", width = 1100, height = 1100, res = 150)
cols <- c(Logistic = "black", LDA = "blue", QDA = "red", NaiveBayes = "darkgreen", KNN = "orange")
plot(0:1, 0:1, type = "n", xlab = "False positive rate (1 - specificity)",
     ylab = "True positive rate (sensitivity)", main = "ROC curves, hypertension (130/80), test set")
abline(0, 1, lty = 2, col = "grey")
for (m in names(cols)) {
  r <- roc.points(res.metals$probs[[m]], y.te)
  lines(r[, "FPR"], r[, "TPR"], col = cols[m], lwd = 2)
}
legend("bottomright", lwd = 2, col = cols,
       legend = sprintf("%s (AUC %.3f)", names(cols),
                        res.metals$table$AUC[match(names(cols), res.metals$table$Method)]))
dev.off()
