# =============================================================================
# 01_download_merge.R
# Download NHANES August 2021-August 2023 files, merge them, derive the
# analysis variables, and save the analysis dataset.
#
# Project: Blood metals and blood pressure (statistical learning course project)
# Run from the project folder (open NHANES_metals_BP_ML.Rproj first).
# =============================================================================

## ---- Packages ----------------------------------------------------------------
pkgs <- c("haven", "dplyr")
new  <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(new)) install.packages(new)
library(haven)
library(dplyr)

dir.create("data/raw",       recursive = TRUE, showWarnings = FALSE)
dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)


## ---- 1. Download the raw files (skipped if already downloaded) ---------------
## All files are from the August 2021-August 2023 cycle (suffix _L).
files <- c(
  DEMO_L   = "Demographics and survey design",
  PBCD_L   = "Blood lead, cadmium, total mercury, selenium, manganese",
  BPXO_L   = "Blood pressure, oscillometric measurements",
  BPQ_L    = "Blood pressure questionnaire (diagnosis, medication)",
  BMX_L    = "Body measures (BMI)",
  SMQ_L    = "Smoking, cigarette use",
  ALQ_L    = "Alcohol use",
  COT_L    = "Serum cotinine",
  DIQ_L    = "Diabetes questionnaire",
  BIOPRO_L = "Standard biochemistry profile (serum creatinine)"
)

base_url <- "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/"
options(timeout = 600)   # some files are large

for (f in names(files)) {
  dest <- file.path("data/raw", paste0(f, ".xpt"))
  if (!file.exists(dest)) {
    message("Downloading ", f, " (", files[[f]], ")")
    download.file(paste0(base_url, f, ".xpt"), dest, mode = "wb", quiet = TRUE)
  } else {
    message(f, " already downloaded")
  }
}

raw <- lapply(names(files), function(f) read_xpt(file.path("data/raw", paste0(f, ".xpt"))))
names(raw) <- names(files)
sapply(raw, nrow)


## ---- 2. Keep the variables we need --------------------------------------------
demo <- raw$DEMO_L %>%
  dplyr::select(SEQN, RIAGENDR, RIDAGEYR, RIDRETH3, DMDEDUC2, INDFMPIR, RIDEXPRG,
         SDMVPSU, SDMVSTRA, WTMEC2YR)

metals <- raw$PBCD_L %>%
  dplyr::select(SEQN, WTPH2YR,
         LBXBPB, LBXBCD, LBXTHG, LBXBSE, LBXBMN,             # concentrations
         LBDBPBLC, LBDBCDLC, LBDTHGLC, LBDBSELC, LBDBMNLC)   # below-LOD flags

bpx <- raw$BPXO_L %>%
  dplyr::select(SEQN, BPXOSY1, BPXOSY2, BPXOSY3, BPXODI1, BPXODI2, BPXODI3)

bpq <- raw$BPQ_L    %>% dplyr::select(SEQN, BPQ020, BPQ150)
bmx <- raw$BMX_L    %>% dplyr::select(SEQN, BMXBMI)
smq <- raw$SMQ_L    %>% dplyr::select(SEQN, SMQ020, SMQ040)
alq <- raw$ALQ_L    %>% dplyr::select(SEQN, ALQ111, ALQ121, ALQ130)
cot <- raw$COT_L    %>% dplyr::select(SEQN, LBXCOT)
diq <- raw$DIQ_L    %>% dplyr::select(SEQN, DIQ010, DIQ050, DIQ070)
bio <- raw$BIOPRO_L %>% dplyr::select(SEQN, LBXSCR)


## ---- 3. Merge everything onto the demographics file (one row per person) -----
dat <- demo %>%
  left_join(metals, by = "SEQN") %>%
  left_join(bpx,    by = "SEQN") %>%
  left_join(bpq,    by = "SEQN") %>%
  left_join(bmx,    by = "SEQN") %>%
  left_join(smq,    by = "SEQN") %>%
  left_join(alq,    by = "SEQN") %>%
  left_join(cot,    by = "SEQN") %>%
  left_join(diq,    by = "SEQN") %>%
  left_join(bio,    by = "SEQN")

stopifnot(!any(duplicated(dat$SEQN)))
nrow(dat)


## ---- 4. Derive analysis variables ---------------------------------------------
na_codes <- function(x, codes) ifelse(x %in% codes, NA, x)   # refused / don't know -> NA

dat <- dat %>%
  mutate(
    ## Demographics
    age  = RIDAGEYR,                                   # top-coded at 80
    sex  = factor(RIAGENDR, levels = 1:2, labels = c("Male", "Female")),
    race = factor(RIDRETH3, levels = c(3, 4, 1, 2, 6, 7),
                  labels = c("NH White", "NH Black", "Mexican American",
                             "Other Hispanic", "NH Asian", "Other/Multiracial")),
    educ = factor(case_when(DMDEDUC2 %in% 1:2 ~ "Less than high school",
                            DMDEDUC2 == 3     ~ "High school/GED",
                            DMDEDUC2 == 4     ~ "Some college",
                            DMDEDUC2 == 5     ~ "College graduate+"),
                  levels = c("Less than high school", "High school/GED",
                             "Some college", "College graduate+")),
    pir      = INDFMPIR,                               # income-to-poverty ratio
    pregnant = !is.na(RIDEXPRG) & RIDEXPRG == 1,

    ## Blood pressure: mean of the available oscillometric readings
    n_sbp = rowSums(!is.na(cbind(BPXOSY1, BPXOSY2, BPXOSY3))),
    sbp   = rowMeans(cbind(BPXOSY1, BPXOSY2, BPXOSY3), na.rm = TRUE),
    dbp   = rowMeans(cbind(BPXODI1, BPXODI2, BPXODI3), na.rm = TRUE),
    sbp   = ifelse(is.nan(sbp), NA, sbp),
    dbp   = ifelse(is.nan(dbp), NA, dbp),

    ## Antihypertensive medication. BPQ150 is only asked if BPQ020 = Yes,
    ## so anyone never told they have hypertension is not on medication.
    bp_med = case_when(BPQ020 == 2              ~ 0,
                       BPQ020 == 1 & BPQ150 == 1 ~ 1,
                       BPQ020 == 1 & BPQ150 == 2 ~ 0,
                       TRUE                      ~ NA_real_),

    ## Treated-value correction (Tobin et al. 2005): +10 SBP, +5 DBP if on medication
    sbp_adj = sbp + 10 * bp_med,
    dbp_adj = dbp + 5  * bp_med,

    ## Hypertension (binary outcomes): measured BP over the cut-off OR on medication
    htn130 = as.integer(sbp >= 130 | dbp >= 80 | bp_med == 1),   # 2017 ACC/AHA
    htn140 = as.integer(sbp >= 140 | dbp >= 90 | bp_med == 1),   # JNC7, sensitivity

    ## Metals (concentrations below the LOD are already LOD/sqrt(2) in the file)
    lead      = LBXBPB,    # ug/dL
    cadmium   = LBXBCD,    # ug/L
    mercury   = LBXTHG,    # ug/L
    selenium  = LBXBSE,    # ug/L
    manganese = LBXBMN,    # ug/L
    ln_lead      = log(lead),
    ln_cadmium   = log(cadmium),
    ln_mercury   = log(mercury),
    ln_selenium  = log(selenium),
    ln_manganese = log(manganese),

    ## Body mass index
    bmi = BMXBMI,

    ## Smoking: never / former / current, plus serum cotinine
    SMQ020 = na_codes(SMQ020, c(7, 9)),
    SMQ040 = na_codes(SMQ040, c(7, 9)),
    smoke = factor(case_when(SMQ020 == 2                 ~ "Never",
                             SMQ020 == 1 & SMQ040 == 3   ~ "Former",
                             SMQ020 == 1 & SMQ040 %in% 1:2 ~ "Current"),
                   levels = c("Never", "Former", "Current")),
    cotinine = LBXCOT,

    ## Alcohol: never / not in past year / current drinker
    ALQ111 = na_codes(ALQ111, c(7, 9)),
    ALQ121 = na_codes(ALQ121, c(77, 99)),
    alcohol = factor(case_when(ALQ111 == 2                  ~ "Never",
                               ALQ111 == 1 & ALQ121 == 0    ~ "Not in past year",
                               ALQ111 == 1 & ALQ121 %in% 1:10 ~ "Current"),
                     levels = c("Never", "Not in past year", "Current")),

    ## Diabetes: told by a doctor, or taking insulin / diabetes pills
    diabetes = case_when(DIQ010 == 1 | DIQ050 == 1 | DIQ070 == 1 ~ 1,
                         DIQ010 %in% 2:3                         ~ 0,
                         TRUE                                    ~ NA_real_),

    ## Kidney function: eGFR, CKD-EPI 2021 equation (race-free)
    kappa = ifelse(sex == "Female", 0.7, 0.9),
    alpha = ifelse(sex == "Female", -0.241, -0.302),
    egfr  = 142 * pmin(LBXSCR / kappa, 1)^alpha * pmax(LBXSCR / kappa, 1)^(-1.200) *
            0.9938^age * ifelse(sex == "Female", 1.012, 1)
  )


## ---- 5. Analysis sample, with a participant flow table ------------------------
metal_vars <- c("lead", "cadmium", "mercury", "selenium", "manganese")
covars     <- c("age", "sex", "race", "educ", "pir", "bmi", "smoke",
                "cotinine", "alcohol", "diabetes", "egfr")

steps <- list(
  "All participants, 2021-2023"           = rep(TRUE, nrow(dat)),
  "Aged 20 years or older"                = dat$age >= 20,
  "Not pregnant"                          = !dat$pregnant,
  "All 5 blood metals measured"           = complete.cases(dat[, metal_vars]),
  "Systolic BP and medication status"     = !is.na(dat$sbp) & !is.na(dat$bp_med),
  "Complete covariates"                   = complete.cases(dat[, covars])
)

keep <- rep(TRUE, nrow(dat))
flow <- data.frame(Step = names(steps), N = NA_integer_, Excluded = NA_integer_)
for (i in seq_along(steps)) {
  n_before <- sum(keep)
  keep <- keep & steps[[i]]
  if (i == 5) keep5 <- keep          # sample before the complete-covariate step
  flow$N[i] <- sum(keep)
  flow$Excluded[i] <- if (i == 1) NA else n_before - sum(keep)
}
flow

keep_vars <- c("SEQN", "SDMVPSU", "SDMVSTRA", "WTPH2YR", "WTMEC2YR",
               "sbp", "dbp", "sbp_adj", "dbp_adj", "bp_med", "htn130", "htn140", "n_sbp",
               metal_vars, paste0("ln_", metal_vars), covars)

## Complete-case sample (used for the complete-case sensitivity analysis)
analysis <- dat[keep, keep_vars]

## Sample BEFORE the complete-covariate step: input for multiple imputation (01b)
analysis_preimpute <- dat[keep5, keep_vars] %>%
  mutate(complete_case = as.integer(complete.cases(across(all_of(covars)))))
nrow(analysis_preimpute)
colSums(is.na(analysis_preimpute[, covars]))


## ---- 6. Save -------------------------------------------------------------------
saveRDS(analysis, "data/processed/analysis_nhanes_2021_2023.rds")
saveRDS(analysis_preimpute, "data/processed/analysis_preimpute_2021_2023.rds")
write.csv(analysis, "data/processed/analysis_nhanes_2021_2023.csv", row.names = FALSE)
write.csv(flow, "output/tables/participant_flow.csv", row.names = FALSE)


## ---- 7. Quick look ------------------------------------------------------------
dim(analysis)
summary(analysis[, c("sbp", "sbp_adj", metal_vars, "age", "bmi", "egfr")])
table(bp_med = analysis$bp_med)
table(htn130 = analysis$htn130)
table(htn140 = analysis$htn140)
