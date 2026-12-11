# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Predicting 30-Day Hospital Readmission of Diabetic Patients
# **CSE 464 term project: an end-to-end data science workflow**
#
# **Research question:** *Can we predict 30-day readmission at discharge time, and which factors drive the risk?*
#
# **Why it matters.** Unplanned readmissions within 30 days are costly and often avoidable. In the US they are
# a quality indicator, and hospitals with excess readmissions are financially penalised. A model that flags high-risk
# patients **at discharge** lets care teams target follow-up calls, medication reconciliation and early clinic visits
# at the patients who need them most.
#
# **Dataset.** UCI *Diabetes 130-US Hospitals for Years 1999–2008* (UCI id 296): about 100k inpatient encounters of
# diabetic patients, with demographics, diagnoses, lab tests, medications and prior utilisation.
#
# **Notebook structure**
# 1. Setup & data loading
# 2. Data overview
# 3. Cleaning (every step logged)
# 4. Feature engineering
# 5. EDA & feature analysis
# 6. Modeling & hyperparameter tuning
# 7. Evaluation, interpretation & production value
#
# > The notebook is self-contained: **Runtime → Run all** on a fresh Colab runtime reproduces every number, table and figure.

# %% [markdown]
# ## 1. Setup
# Install the two packages that are not always present on Colab, import libraries, fix random seeds and set
# a consistent plotting style. `random_state=42` is used everywhere so that every run gives the same results.

# %%
import importlib.util
import subprocess
import sys

# Install only what is missing (ucimlrepo is not preinstalled on Colab; lightgbm usually is).
REQUIRED_PACKAGES = {"ucimlrepo": "ucimlrepo", "lightgbm": "lightgbm"}  # import name -> pip name
missing = [pip for mod, pip in REQUIRED_PACKAGES.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("All required packages already installed.")

# %%
import random
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Output folders. On Colab the working directory is /content; locally the notebook lives in notebooks/.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG_DIR, RES_DIR, DATA_DIR = ROOT / "figures", ROOT / "results", ROOT / "data"
for d in (FIG_DIR, RES_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 160)

NOTEBOOK_START = time.time()
print(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__}")
print("Project root:", ROOT)

# %%
# Plot style: one consistent, colour-blind-safe categorical palette (fixed order), quiet grid and axes.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "text.color": INK,
    "legend.frameon": False,
})


def save_fig(fig, name):
    """Save a figure to figures/<name>.png at 200 dpi and show it inline."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved {path.relative_to(ROOT)}")


def md_table(df, floatfmt="{:,.2f}"):
    """Render a DataFrame as a Markdown table (no extra dependency needed)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * df.shape[1]) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


# %% [markdown]
# ## 2. Data loading
# We load the data with the official `ucimlrepo` client and fall back to the official UCI zip file if the client fails
# (for example a network or API change). Both paths download from UCI, so the notebook does not need any local files.
#
# **Why we normalise the two sources.** `ucimlrepo` parses the CSV with pandas' default settings. These silently turn
# the dataset's missing-value marker `"?"` into NaN, and they also turn the literal string `"None"` in `max_glu_serum`
# and `A1Cresult` into NaN. That second conversion is a mistake: in this dataset `"None"` means *the test was not
# performed*, which is a real category and not a missing value. Both loaders therefore return the file **exactly as UCI
# publishes it** (`"?"` = missing, `"None"` = not measured), so every cleaning decision below is explicit and visible.

# %%
UCI_ID = 296
UCI_ZIP_URL = ("https://archive.ics.uci.edu/static/public/296/"
               "diabetes+130-us+hospitals+for+years+1999-2008.zip")
LAB_COLS = ["max_glu_serum", "A1Cresult"]
EXPECTED_SHAPE = (101_766, 50)


def load_from_ucimlrepo():
    """Fetch via the ucimlrepo API and restore the raw-file encoding."""
    from ucimlrepo import fetch_ucirepo
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # mixed-type warning on payer_code inside ucimlrepo
        repo = fetch_ucirepo(id=UCI_ID)
    df = pd.concat([repo.data.ids, repo.data.features, repo.data.targets], axis=1)
    df[LAB_COLS] = df[LAB_COLS].fillna("None")             # "None" = test not performed
    for col in df.columns:                                  # remaining NaN were "?" in the raw file
        if df[col].isna().any() and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna("?")
    return df


def load_from_uci_zip():
    """Download the official UCI zip and read diabetic_data.csv without any NA conversion."""
    zip_path = DATA_DIR / "diabetes_130_us_hospitals.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf, zf.open("diabetic_data.csv") as f:
        return pd.read_csv(f, keep_default_na=False)


t0 = time.time()
try:
    raw = load_from_ucimlrepo()
    DATA_SOURCE = "ucimlrepo"
except Exception as exc:  # any failure of the API client -> use the zip file
    print(f"ucimlrepo failed ({type(exc).__name__}: {exc}). Falling back to the UCI zip.")
    raw = load_from_uci_zip()
    DATA_SOURCE = "UCI zip"

assert raw.shape == EXPECTED_SHAPE, f"Unexpected shape {raw.shape}"
assert raw.isna().sum().sum() == 0, "Raw frame should encode missing values as '?'"
print(f"Loaded {raw.shape[0]:,} rows x {raw.shape[1]} columns from {DATA_SOURCE} in {time.time() - t0:.1f}s")

# %% [markdown]
# ## 3. Data overview
# One row is one **hospital encounter** (`encounter_id`) of a patient (`patient_nbr`). One patient can have several
# encounters. The original target `readmitted` has three classes: `<30` (readmitted within 30 days), `>30` and `NO`.

# %%
display(raw.head())

dtype_summary = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "n_unique": raw.nunique(),
    "example": raw.iloc[0],
})
print(f"Shape: {raw.shape}")
print(dtype_summary["dtype"].value_counts().to_string())
display(dtype_summary)

# %% [markdown]
# ### Missing values
# We treat `"?"` as missing. `"None"` in the two lab columns is reported separately because it means "not measured",
# not "unknown".

# %%
raw_na = raw.replace("?", np.nan)
missing_table = (
    pd.DataFrame({"n_missing": raw_na.isna().sum(), "pct_missing": raw_na.isna().mean() * 100})
    .query("n_missing > 0")
    .sort_values("pct_missing", ascending=False)
)
display(missing_table.style.format({"n_missing": "{:,}", "pct_missing": "{:.1f}%"}))

not_measured = pd.DataFrame({
    "n_not_measured": (raw[LAB_COLS] == "None").sum(),
    "pct_not_measured": (raw[LAB_COLS] == "None").mean() * 100,
})
display(not_measured.style.format({"n_not_measured": "{:,}", "pct_not_measured": "{:.1f}%"}))

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
plot_df = missing_table.sort_values("pct_missing")
bars = ax.barh(plot_df.index, plot_df["pct_missing"], color=PALETTE[0], height=0.6)
ax.bar_label(bars, labels=[f"{v:.1f}%" if v >= 0.1 else "<0.1%" for v in plot_df["pct_missing"]],
             padding=4, color=INK_SECONDARY, fontsize=9)
ax.set_xlim(0, 110)
ax.set_xlabel("Share of encounters with missing value (%)")
ax.set_title("Missing values per column (raw data, '?' treated as missing)")
ax.grid(axis="y", visible=False)
save_fig(fig, "01_missing_values")

# %% [markdown]
# **Finding:** `weight` is almost completely missing (97%). `medical_specialty` (49%) and `payer_code` (40%) miss
# about half of their values, and race and the diagnosis codes miss only a few. Columns differ so much that each needs its
# own decision. One rule for all columns would not work.

# %% [markdown]
# ### Target distribution
# Our binary target is `readmitted_30 = (readmitted == "<30")`. We merge `>30` with `NO` because the clinical and policy
# focus is the 30-day window, where readmissions are most likely to be linked to the quality of the discharge.

# %%
target_raw = (
    raw["readmitted"].value_counts()
    .rename_axis("readmitted").reset_index(name="n")
    .assign(pct=lambda d: d["n"] / d["n"].sum() * 100)
)
display(target_raw.style.format({"n": "{:,}", "pct": "{:.1f}%"}))
print(f"Raw positive rate (readmitted <30 days): {(raw['readmitted'] == '<30').mean():.2%}")

# %% [markdown]
# **Finding:** only about 11% of raw encounters are 30-day readmissions. The positive class is rare, so accuracy will be
# misleading, and we need imbalance-aware metrics and class weights (see the EDA and modeling sections).

# %% [markdown]
# ## 4. Cleaning
# Every step is logged with the row and column counts so that the whole pipeline can be audited
# (`results/cleaning_log.csv`).
#
# **Leakage note.** The cleaning steps here only **remove invalid rows or columns** or **recode values row by row**.
# None of them learns anything from the data distribution that could carry test information into training. The one
# exception is the rare-category collapse of `medical_specialty`. It uses only category *counts* and never the target, and
# the pipeline's `OneHotEncoder(min_frequency=...)` repeats the same idea fold by fold later. Imputation and scaling, which
# do learn from the data, happen **inside sklearn Pipelines** (Section 6) and are fitted on training folds only.

# %%
cleaning_log = []


def log_step(df, step, description):
    """Append one cleaning step to the log, with deltas versus the previous step."""
    prev = cleaning_log[-1] if cleaning_log else {"rows": df.shape[0], "cols": df.shape[1]}
    cleaning_log.append({
        "step": step,
        "description": description,
        "rows": df.shape[0],
        "cols": df.shape[1],
        "rows_delta": df.shape[0] - prev["rows"],
        "cols_delta": df.shape[1] - prev["cols"],
    })
    print(f"[{step}] rows={df.shape[0]:,} cols={df.shape[1]} | {description}")


df = raw.copy()
log_step(df, "0_raw", f"Raw data loaded from {DATA_SOURCE}")

# %% [markdown]
# **Step 1: replace `"?"` with NaN.** This gives the missing values a proper representation, so pandas and sklearn can
# detect, count and impute them.

# %%
n_q = int((df == "?").sum().sum())
df = df.replace("?", np.nan)
log_step(df, "1_question_marks", f"Replaced {n_q:,} '?' cells with NaN")

# %% [markdown]
# **Step 2: drop `weight`.** About 97% of its values are missing. Imputing 97% of a column would invent data, and a
# "weight recorded yes/no" flag would mostly reflect hospital documentation habits, not the patient. The column carries
# almost no reliable information.

# %%
pct_weight = df["weight"].isna().mean()
df = df.drop(columns="weight")
log_step(df, "2_drop_weight", f"Dropped 'weight' ({pct_weight:.1%} missing)")

# %% [markdown]
# **Step 3: drop rows with gender `"Unknown/Invalid"`.** There are only 3 such rows. They are invalid entries, and keeping
# them would create an almost empty one-hot column.

# %%
n_bad_gender = int((df["gender"] == "Unknown/Invalid").sum())
df = df[df["gender"] != "Unknown/Invalid"]
log_step(df, "3_invalid_gender", f"Removed {n_bad_gender} rows with gender 'Unknown/Invalid'")

# %% [markdown]
# **Step 4: keep only the FIRST encounter of each patient.** This step matters a lot for valid evaluation:
# - Encounters of the same patient are **not independent**, because they share age, chronic conditions, medications and
#   insurance. If one encounter lands in the training set and another in the test set, the model is partly tested on a
#   patient it has already seen. That is **leakage**, and it makes test scores too optimistic.
# - A later encounter can itself *be* the readmission of an earlier one, so the target and the features would overlap.
#
# `encounter_id` increases over time, so we sort by it and keep the first row per `patient_nbr`.

# %%
n_patients = df["patient_nbr"].nunique()
df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")
assert df["patient_nbr"].is_unique
log_step(df, "4_first_encounter", f"Kept first encounter per patient ({n_patients:,} unique patients)")

# %% [markdown]
# **Step 5: remove encounters where the patient died or went to hospice.** `discharge_disposition_id` 11, 19, 20 and 21
# mean *expired*; 13 and 14 mean *hospice*. These patients cannot be readmitted, or readmission is not the goal of care,
# so keeping them would add "easy negatives" that do not exist in the real decision problem.

# %%
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]
n_exp = int(df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE).sum())
df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
log_step(df, "5_expired_hospice", f"Removed {n_exp:,} expired/hospice encounters (ids {EXPIRED_OR_HOSPICE})")

# %% [markdown]
# **Step 6: create the binary target and drop the original 3-class column.** We must drop `readmitted` because it *is*
# the label. Leaving it among the features would be direct target leakage.

# %%
df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)
df = df.drop(columns="readmitted")
log_step(df, "6_target", f"Created readmitted_30 (positive rate {df['readmitted_30'].mean():.2%}); dropped 'readmitted'")

# %% [markdown]
# **Step 7: recode `payer_code` and `medical_specialty`.**
# - Missing values become an explicit **"Unknown"** category instead of being imputed with the most frequent value.
#   Missingness here is probably **informative**: a missing payer or admitting specialty may reflect the admission
#   pathway (for example emergency admissions) or hospital documentation practice. An "Unknown" level lets the model
#   learn from that.
# - `medical_specialty` has about 70 levels, many with only a handful of patients. Levels below 1% of encounters become
#   **"Other"**. This reduces noise and dimensionality, and it makes the EDA readable.

# %%
MIN_SPECIALTY_SHARE = 0.01
df[["payer_code", "medical_specialty"]] = df[["payer_code", "medical_specialty"]].fillna("Unknown")
spec_share = df["medical_specialty"].value_counts(normalize=True)
keep_specs = spec_share[spec_share >= MIN_SPECIALTY_SHARE].index
n_levels_before = df["medical_specialty"].nunique()
df["medical_specialty"] = df["medical_specialty"].where(df["medical_specialty"].isin(keep_specs), "Other")
log_step(df, "7_payer_specialty",
         f"NaN -> 'Unknown' in payer_code/medical_specialty; specialty levels {n_levels_before} -> "
         f"{df['medical_specialty'].nunique()} (rare <{MIN_SPECIALTY_SHARE:.0%} -> 'Other')")
display(df["medical_specialty"].value_counts().to_frame("n_encounters").T)

# %% [markdown]
# **Step 8: drop constant columns.** A column with a single value (for example `examide`, `citoglipton`: no patient
# received them) cannot help any model.

# %%
constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
df = df.drop(columns=constant_cols)
log_step(df, "8_constant_cols", f"Dropped constant columns: {constant_cols}")

# %% [markdown]
# **Step 9: drop the ID columns.** `encounter_id` and `patient_nbr` are identifiers. Once deduplication is done they carry
# no clinical meaning, and a model could only memorise them, for example through the time trend inside `encounter_id`.

# %%
df = df.drop(columns=["encounter_id", "patient_nbr"]).reset_index(drop=True)
log_step(df, "9_drop_ids", "Dropped encounter_id and patient_nbr")

# %% [markdown]
# ## 5. Feature engineering
# The goal is to turn raw codes into features that are **clinically meaningful** and have **low cardinality**. Every
# feature is computed row by row from information that is available **at discharge**, so this step does not leak.

# %% [markdown]
# **5.1 ICD-9 diagnosis codes → disease groups.** `diag_1/2/3` contain about 700–800 distinct ICD-9 codes each. That is
# far too many sparse levels for about 70k rows. We group them into the standard ICD-9 chapters used in the original study
# of this dataset (Strack et al., 2014). `diag_1` is the primary diagnosis and `diag_2/3` are secondary diagnoses.
# Missing codes become a separate "Missing" level.

# %%
def icd9_group(code):
    """Map one ICD-9 code (string) to a disease group."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):            # supplementary / external-cause codes
        return "Other"
    if code.startswith("250"):                  # 250.xx = diabetes mellitus
        return "Diabetes"
    num = float(code)
    if 390 <= num < 460 or int(num) == 785:
        return "Circulatory"
    if 460 <= num < 520 or int(num) == 786:
        return "Respiratory"
    if 520 <= num < 580 or int(num) == 787:
        return "Digestive"
    if 800 <= num < 1000:
        return "Injury"
    if 710 <= num < 740:
        return "Musculoskeletal"
    if 580 <= num < 630 or int(num) == 788:
        return "Genitourinary"
    if 140 <= num < 240:
        return "Neoplasms"
    return "Other"


for col in ["diag_1", "diag_2", "diag_3"]:
    df[f"{col}_group"] = df[col].map(icd9_group)
df = df.drop(columns=["diag_1", "diag_2", "diag_3"])
log_step(df, "10_icd9_groups", "Mapped diag_1/2/3 ICD-9 codes to 9 disease groups (+Missing); dropped raw codes")
display(df["diag_1_group"].value_counts().to_frame("n (primary diagnosis)").T)

# %% [markdown]
# **5.2 Age bracket → ordinal midpoint.** `age` is stored as 10-year brackets (`[70-80)`). Replacing each bracket with its
# midpoint (75) keeps the **order** of the brackets. Linear models can then use one coefficient for age instead of 10 dummies.

# %%
age_bounds = df["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(int)
df["age_mid"] = (age_bounds[0] + age_bounds[1]) / 2
df = df.drop(columns="age")
log_step(df, "11_age_midpoint", "Replaced age bracket with numeric midpoint 'age_mid'")

# %% [markdown]
# **5.3 Prior utilisation.** Earlier contact with the health system is a known readmission risk factor. `total_prior_visits`
# adds outpatient, emergency and inpatient visits in the previous year into one "healthcare intensity" signal. We keep the
# three components too, because inpatient visits are expected to matter most.

# %%
df["total_prior_visits"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
log_step(df, "12_total_prior_visits", "Added total_prior_visits = outpatient + emergency + inpatient")

# %% [markdown]
# **5.4 Medication summary features.** The dataset has 23 diabetes-medication columns, each `No` / `Steady` / `Up` / `Down`.
# - `n_med_changes`: number of medications whose dose was changed (`Up` or `Down`) during the stay. Frequent changes can
#   point to unstable glucose control.
# - `n_meds_active`: number of diabetes medications the patient is on (anything other than `No`). This is a proxy for
#   treatment complexity.
#
# The 23 individual columns are kept (minus the constant ones dropped in step 8). The one-hot encoder later merges their
# rare levels.

# %%
MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
            "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
            "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
            "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
assert len(MED_COLS) == 23
med_present = [c for c in MED_COLS if c in df.columns]  # constant ones were removed, but they would count 0 anyway
df["n_med_changes"] = df[med_present].isin(["Up", "Down"]).sum(axis=1)
df["n_meds_active"] = (df[med_present] != "No").sum(axis=1)
log_step(df, "13_med_counts", f"Added n_med_changes and n_meds_active (from {len(med_present)} non-constant med columns)")

# %% [markdown]
# **5.5 Admission / discharge / source IDs → meaningful groups.** The three `*_id` columns are **codes, not quantities**.
# Discharge code 6 is not "twice" code 3, so treating them as numbers would impose a false order. We map them to a few
# clinically meaningful groups (using `IDS_mapping.csv` from UCI) and treat the groups as **categorical**. We keep
# *Left AMA* (left against medical advice) as its own group because it is a well-known readmission risk factor.

# %%
ADMISSION_TYPE_GROUPS = {1: "Emergency", 7: "Emergency", 2: "Urgent", 3: "Elective",
                         4: "Unknown/Other", 5: "Unknown/Other", 6: "Unknown/Other", 8: "Unknown/Other"}
DISCHARGE_GROUPS = {
    1: "Home",
    6: "Home with health service", 8: "Home with health service",
    3: "SNF/ICF/long-term care", 4: "SNF/ICF/long-term care", 15: "SNF/ICF/long-term care",
    23: "SNF/ICF/long-term care", 24: "SNF/ICF/long-term care",
    2: "Transfer/rehab/other inpatient", 5: "Transfer/rehab/other inpatient", 9: "Transfer/rehab/other inpatient",
    10: "Transfer/rehab/other inpatient", 22: "Transfer/rehab/other inpatient", 27: "Transfer/rehab/other inpatient",
    28: "Transfer/rehab/other inpatient", 29: "Transfer/rehab/other inpatient", 30: "Transfer/rehab/other inpatient",
    7: "Left AMA",
    12: "Unknown/Other", 16: "Unknown/Other", 17: "Unknown/Other", 18: "Unknown/Other",
    25: "Unknown/Other", 26: "Unknown/Other",
}
ADMISSION_SOURCE_GROUPS = {
    7: "Emergency room",
    1: "Referral", 2: "Referral", 3: "Referral",
    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer", 18: "Transfer", 22: "Transfer", 25: "Transfer",
    26: "Transfer",
}  # everything else (not available / NULL / not mapped / births / court) -> "Unknown/Other"

df["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPE_GROUPS).fillna("Unknown/Other")
df["discharge_group"] = df["discharge_disposition_id"].map(DISCHARGE_GROUPS).fillna("Unknown/Other")
df["admission_source"] = df["admission_source_id"].map(ADMISSION_SOURCE_GROUPS).fillna("Unknown/Other")
df = df.drop(columns=["admission_type_id", "discharge_disposition_id", "admission_source_id"])
log_step(df, "14_id_groups", "Mapped admission_type/discharge_disposition/admission_source IDs to categorical groups")

for col in ["admission_type", "discharge_group", "admission_source"]:
    display(df[col].value_counts().to_frame(f"n ({col})").T)

# %% [markdown]
# **5.6 Readable lab categories.** In `max_glu_serum` and `A1Cresult` we rename `"None"` to `"Not measured"` so that the
# meaning is clear. Whether a doctor ordered the test may itself be informative.

# %%
for col in LAB_COLS:
    df[col] = df[col].replace("None", "Not measured")
log_step(df, "15_lab_labels", "Renamed 'None' -> 'Not measured' in max_glu_serum and A1Cresult")

# %% [markdown]
# ### Cleaning & feature-engineering log

# %%
cleaning_log_df = pd.DataFrame(cleaning_log)
cleaning_log_df.to_csv(RES_DIR / "cleaning_log.csv", index=False)
display(Markdown(md_table(cleaning_log_df)))
print(f"Saved {(RES_DIR / 'cleaning_log.csv').relative_to(ROOT)}")

# %% [markdown]
# ### Final feature set
# Features are split by type. The modeling pipeline (Section 6) handles each type differently: numeric features are
# median-imputed and scaled, categorical features are imputed with the most frequent value and one-hot encoded. `race`
# still has a few NaN values on purpose (about 2%). They are imputed **inside** the pipeline, so the imputer only sees
# training folds.

# %%
TARGET = "readmitted_30"
NUM_FEATURES = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                "age_mid", "total_prior_visits", "n_med_changes", "n_meds_active"]
CAT_FEATURES = [c for c in df.columns if c not in NUM_FEATURES + [TARGET]]
assert set(NUM_FEATURES + CAT_FEATURES + [TARGET]) == set(df.columns)
for col in CAT_FEATURES:
    df[col] = df[col].astype("object")  # consistent dtype for sklearn across pandas versions

print(f"Clean dataset: {df.shape[0]:,} encounters x {df.shape[1]} columns")
print(f"Numeric features ({len(NUM_FEATURES)}): {NUM_FEATURES}")
print(f"Categorical features ({len(CAT_FEATURES)}): {CAT_FEATURES}")
print(f"\nRemaining missing values:\n{df.isna().sum()[df.isna().sum() > 0].to_string()}")
print(f"\nTarget readmitted_30: {df[TARGET].sum():,} positives / {len(df):,} = {df[TARGET].mean():.2%}")
