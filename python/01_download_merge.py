"""01_download_merge.py
Download the NHANES August 2021-August 2023 files, merge them, derive the
analysis variables, and save the analysis datasets (Python twin of R/01).

Outputs: data/processed/analysis_preimpute.pkl   sample before the complete-covariate step
         data/processed/analysis_complete_case.pkl
         output/tables/participant_flow.csv
"""
import urllib.request

import numpy as np
import pandas as pd

from common import RAW, PROC, TAB, METALS, COVARS, LEVELS

FILES = {
    "DEMO_L": "Demographics and survey design",
    "PBCD_L": "Blood lead, cadmium, total mercury, selenium, manganese",
    "BPXO_L": "Blood pressure, oscillometric measurements",
    "BPQ_L": "Blood pressure questionnaire (diagnosis, medication)",
    "BMX_L": "Body measures (BMI)",
    "SMQ_L": "Smoking, cigarette use",
    "ALQ_L": "Alcohol use",
    "COT_L": "Serum cotinine",
    "DIQ_L": "Diabetes questionnaire",
    "BIOPRO_L": "Standard biochemistry profile (serum creatinine)",
}
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/"

# ---- 1. Download (skipped if already downloaded) --------------------------------
for f, desc in FILES.items():
    dest = RAW / f"{f}.xpt"
    if dest.exists():
        print(f"{f} already downloaded")
    else:
        print(f"Downloading {f} ({desc})")
        urllib.request.urlretrieve(BASE_URL + f + ".xpt", dest)

def read_xpt(path):
    """Read a SAS transport file. SAS stores 0 as a tiny float (~5.4e-79) that
    pandas does not round, so codes like ALQ121 = 0 would be missed: round them."""
    x = pd.read_sas(path, format="xport", encoding="infer")
    num = x.select_dtypes("number").columns
    x[num] = x[num].mask(x[num].abs() < 1e-10, 0.0)
    return x


raw = {f: read_xpt(RAW / f"{f}.xpt") for f in FILES}
print({f: len(d) for f, d in raw.items()})

# ---- 2. Keep the variables we need ----------------------------------------------
keep = {
    "DEMO_L": ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "DMDEDUC2", "INDFMPIR", "RIDEXPRG",
               "SDMVPSU", "SDMVSTRA", "WTMEC2YR"],
    "PBCD_L": ["SEQN", "WTPH2YR", "LBXBPB", "LBXBCD", "LBXTHG", "LBXBSE", "LBXBMN",
               "LBDBPBLC", "LBDBCDLC", "LBDTHGLC", "LBDBSELC", "LBDBMNLC"],
    "BPXO_L": ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"],
    "BPQ_L": ["SEQN", "BPQ020", "BPQ150"],
    "BMX_L": ["SEQN", "BMXBMI"],
    "SMQ_L": ["SEQN", "SMQ020", "SMQ040"],
    "ALQ_L": ["SEQN", "ALQ111", "ALQ121", "ALQ130"],
    "COT_L": ["SEQN", "LBXCOT"],
    "DIQ_L": ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
    "BIOPRO_L": ["SEQN", "LBXSCR"],
}

# ---- 3. Merge onto the demographics file (one row per person) -------------------
dat = raw["DEMO_L"][keep["DEMO_L"]]
for f in list(FILES)[1:]:
    dat = dat.merge(raw[f][keep[f]], on="SEQN", how="left")
assert dat["SEQN"].is_unique
print("participants:", len(dat))

# ---- 4. Derive analysis variables -----------------------------------------------
def na_codes(x, codes):
    return x.where(~x.isin(codes))


d = pd.DataFrame({"SEQN": dat["SEQN"].astype(int)})
d["SDMVPSU"], d["SDMVSTRA"] = dat["SDMVPSU"], dat["SDMVSTRA"]
d["WTPH2YR"], d["WTMEC2YR"] = dat["WTPH2YR"], dat["WTMEC2YR"]

d["age"] = dat["RIDAGEYR"]                                   # top-coded at 80
d["sex"] = dat["RIAGENDR"].map({1: "Male", 2: "Female"})
d["race"] = dat["RIDRETH3"].map({3: "NH White", 4: "NH Black", 1: "Mexican American",
                                 2: "Other Hispanic", 6: "NH Asian", 7: "Other/Multiracial"})
d["educ"] = dat["DMDEDUC2"].map({1: "Less than high school", 2: "Less than high school",
                                 3: "High school/GED", 4: "Some college",
                                 5: "College graduate+"})
d["pir"] = dat["INDFMPIR"]
pregnant = dat["RIDEXPRG"].eq(1)

# blood pressure: mean of the available oscillometric readings
sy = dat[["BPXOSY1", "BPXOSY2", "BPXOSY3"]]
di = dat[["BPXODI1", "BPXODI2", "BPXODI3"]]
d["n_sbp"] = sy.notna().sum(axis=1)
d["sbp"], d["dbp"] = sy.mean(axis=1), di.mean(axis=1)

# antihypertensive medication (BPQ150 only asked if BPQ020 = yes)
d["bp_med"] = np.select([dat["BPQ020"].eq(2),
                         dat["BPQ020"].eq(1) & dat["BPQ150"].eq(1),
                         dat["BPQ020"].eq(1) & dat["BPQ150"].eq(2)],
                        [0.0, 1.0, 0.0], default=np.nan)

# treated-value correction (Tobin et al. 2005): +10 SBP, +5 DBP if on medication
d["sbp_adj"] = d["sbp"] + 10 * d["bp_med"]
d["dbp_adj"] = d["dbp"] + 5 * d["bp_med"]


def htn(cut_s, cut_d):
    # R: as.integer(sbp >= c | dbp >= d | bp_med == 1) with NA propagation
    a, b, c = d["sbp"] >= cut_s, d["dbp"] >= cut_d, d["bp_med"] == 1
    out = (a | b | c).astype(float)
    unknown = (d["sbp"].isna() | d["dbp"].isna() | d["bp_med"].isna()) & ~(
        (a & d["sbp"].notna()) | (b & d["dbp"].notna()) | (c & d["bp_med"].notna()))
    return out.mask(unknown)


d["htn130"], d["htn140"] = htn(130, 80), htn(140, 90)

# metals (values below the LOD are already LOD/sqrt(2) in the file)
for m, v in zip(METALS, ["LBXBPB", "LBXBCD", "LBXTHG", "LBXBSE", "LBXBMN"]):
    d[m] = dat[v]
    d[f"ln_{m}"] = np.log(dat[v])

d["bmi"] = dat["BMXBMI"]

# smoking: never / former / current; serum cotinine
smq020, smq040 = na_codes(dat["SMQ020"], [7, 9]), na_codes(dat["SMQ040"], [7, 9])
d["smoke"] = np.select([smq020.eq(2), smq020.eq(1) & smq040.eq(3),
                        smq020.eq(1) & smq040.isin([1, 2])],
                       ["Never", "Former", "Current"], default=None)
d["cotinine"] = dat["LBXCOT"]

# alcohol: never / not in past year / current
alq111, alq121 = na_codes(dat["ALQ111"], [7, 9]), na_codes(dat["ALQ121"], [77, 99])
d["alcohol"] = np.select([alq111.eq(2), alq111.eq(1) & alq121.eq(0),
                          alq111.eq(1) & alq121.between(1, 10)],
                         ["Never", "Not in past year", "Current"], default=None)

# diabetes: told by a doctor, or taking insulin / diabetes pills
dm_yes = dat["DIQ010"].eq(1) | dat["DIQ050"].eq(1) | dat["DIQ070"].eq(1)
d["diabetes"] = np.select([dm_yes, dat["DIQ010"].isin([2, 3])], [1.0, 0.0], default=np.nan)

# eGFR, CKD-EPI 2021 (race-free)
fem = d["sex"].eq("Female")
kappa = np.where(fem, 0.7, 0.9)
alpha = np.where(fem, -0.241, -0.302)
scr = dat["LBXSCR"]
d["egfr"] = (142 * np.minimum(scr / kappa, 1) ** alpha * np.maximum(scr / kappa, 1) ** -1.200
             * 0.9938 ** d["age"] * np.where(fem, 1.012, 1))

for v, lev in LEVELS.items():
    d[v] = pd.Categorical(d[v], categories=lev)

# ---- 5. Analysis sample, with participant flow ----------------------------------
steps = {
    "All participants, 2021-2023": pd.Series(True, index=d.index),
    "Aged 20 years or older": d["age"] >= 20,
    "Not pregnant": ~pregnant,
    "All 5 blood metals measured": d[METALS].notna().all(axis=1),
    "Systolic BP and medication status": d["sbp"].notna() & d["bp_med"].notna(),
    "Complete covariates": d[COVARS].notna().all(axis=1),
}
keep_mask = pd.Series(True, index=d.index)
rows = []
for i, (name, cond) in enumerate(steps.items()):
    n_before = keep_mask.sum()
    keep_mask &= cond
    if i == 4:
        keep5 = keep_mask.copy()
    rows.append({"Step": name, "N": int(keep_mask.sum()),
                 "Excluded": None if i == 0 else int(n_before - keep_mask.sum())})
flow = pd.DataFrame(rows)
print(flow.to_string(index=False))

keep_vars = (["SEQN", "SDMVPSU", "SDMVSTRA", "WTPH2YR", "WTMEC2YR",
              "sbp", "dbp", "sbp_adj", "dbp_adj", "bp_med", "htn130", "htn140", "n_sbp"]
             + METALS + [f"ln_{m}" for m in METALS] + COVARS)
complete_case = d.loc[keep_mask, keep_vars].reset_index(drop=True)
pre = d.loc[keep5, keep_vars].reset_index(drop=True)
pre["complete_case"] = pre[COVARS].notna().all(axis=1).astype(int)
print("pre-imputation sample:", len(pre))
print(pre[COVARS].isna().sum())

# ---- 6. Save ----------------------------------------------------------------------
complete_case.to_pickle(PROC / "analysis_complete_case.pkl")
pre.to_pickle(PROC / "analysis_preimpute.pkl")
complete_case.to_csv(PROC / "analysis_complete_case.csv", index=False)
flow.to_csv(TAB / "participant_flow.csv", index=False)
print(complete_case[["sbp", "sbp_adj"] + METALS + ["age", "bmi", "egfr"]].describe().round(2))
