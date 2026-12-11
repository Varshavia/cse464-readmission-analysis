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
# 1. Setup
# 2. Data loading
# 3. Data overview
# 4. Cleaning (every step logged)
# 5. Feature engineering
# 6. Train/test split, EDA & feature analysis
# 7. Modeling & hyperparameter tuning
# 8. Evaluation, interpretation & production value
#
# > **Running time and reading without re-running.**
# > - The notebook is self-contained: **Runtime → Run all** on a fresh Colab runtime reproduces every number, table and
# >   figure.
# > - A full run takes **about 20 minutes on a free Colab CPU**. Almost all of that is the hyperparameter tuning in
# >   **Section 7**.
# > - **All outputs (tables, figures and printed results) are already saved in this notebook**, so you can read it top to
# >   bottom without running anything. The saved outputs were produced on a 12-core machine, so the printed timings are
# >   shorter (about 3.5 min in total). The results are identical, because everything is seeded and the library versions
# >   are pinned.

# %% [markdown]
# ## 1. Setup
# **Pinned versions.** We pin the exact versions of the libraries that determine model results, so the numbers in this
# notebook can be reproduced exactly on any machine:
# - `scikit-learn==1.7.2`: newer releases (1.8+) changed the `LogisticRegression` API (`penalty`/`C` were replaced by
#   `l1_ratio`/`alpha`). Pinning keeps the notebook working whatever version Colab ships.
# - `lightgbm==4.6.0` and `ucimlrepo==0.0.7`.
#
# The cell installs a package only when the installed version differs from the pin. On a fresh Colab runtime this
# takes about 30 s. *If you run it after scikit-learn has already been imported, restart the runtime once
# (Runtime → Restart session) and run all again.*
#
# We then import libraries, fix random seeds and set a consistent plotting style. `random_state=42` is used everywhere so
# that every run gives the same results.

# %%
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

PINNED = {"scikit-learn": "1.7.2", "lightgbm": "4.6.0", "ucimlrepo": "0.0.7"}


def installed_version(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


to_install = [f"{pkg}=={ver}" for pkg, ver in PINNED.items() if installed_version(pkg) != ver]
if to_install:
    print("Installing:", to_install)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])
print({pkg: installed_version(pkg) for pkg in PINNED})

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
# Harmless LightGBM 4.6 + scikit-learn quirk: it warns about feature names even when fitted on plain numpy arrays.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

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
import sklearn

print(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} | "
      f"scikit-learn {sklearn.__version__}")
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
# do learn from the data, happen **inside sklearn Pipelines** (Section 7) and are fitted on training folds only.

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
# Features are split by type. The modeling pipeline (Section 7) handles each type differently: numeric features are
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

# %% [markdown]
# ## 6. Train/test split, EDA & feature analysis
#
# ### 6.1 Stratified train/test split, done *before* EDA
# We split now, before exploring, and we explore **only the training set**. Looking at the test set is a subtle form of
# leakage: a pattern we notice there can shape our features or model choices, and then the test score no longer measures
# performance on unseen data. The test set stays locked until the final evaluation (Section 8).
#
# - **80/20**: about 14k test encounters (about 1,250 positives), enough for stable PR-AUC and ROC-AUC estimates.
# - **Stratified** on the target: both sets keep the same 9% positive rate. With a rare class, a random split could
#   otherwise give noticeably different prevalences.

# %%
from sklearn.model_selection import train_test_split

X = df.drop(columns=TARGET)
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)
train_df = X_train.assign(**{TARGET: y_train})  # training data only, used for all EDA below

split_summary = pd.DataFrame({
    "rows": [len(X_train), len(X_test)],
    "positives": [int(y_train.sum()), int(y_test.sum())],
    "positive_rate": [y_train.mean(), y_test.mean()],
}, index=["train", "test"])
display(split_summary.style.format({"rows": "{:,}", "positives": "{:,}", "positive_rate": "{:.2%}"}))
BASE_RATE = y_train.mean()

# %% [markdown]
# ### 6.2 Target imbalance

# %%
counts = y_train.value_counts().sort_index()
labels = ["Not readmitted\nwithin 30 days", "Readmitted\nwithin 30 days"]
fig, ax = plt.subplots(figsize=(6, 3.8))
bars = ax.bar(labels, counts.values, color=[PALETTE[0], PALETTE[1]], width=0.55)
ax.bar_label(bars, labels=[f"{n:,}\n({n / counts.sum():.1%})" for n in counts.values],
             padding=4, color=INK_SECONDARY, fontsize=10)
ax.set_ylim(0, counts.max() * 1.2)
ax.set_ylabel("Encounters (training set)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_title("Class balance of readmitted_30 (training set)")
ax.grid(axis="x", visible=False)
save_fig(fig, "02_target_imbalance")

# %% [markdown]
# **Finding:** only **9.0%** of training encounters (5,022 of 55,976) are 30-day readmissions. A trivial model that always
# predicts "not readmitted" would be **91% accurate** and still miss every readmission.
#
# **Why this drives metric choice.** Accuracy rewards the majority class, so we will not use it. We use
# **PR-AUC (average precision)** as the primary metric. It measures how well the model ranks the rare positives at the top,
# and its no-skill baseline equals the prevalence (about 0.09), which makes any improvement easy to see. **ROC-AUC** is the
# secondary metric. All models also use **class weighting** so that the rare class is not ignored during training.

# %% [markdown]
# ### 6.3 Readmission rate by key factors
# For each factor we plot the **30-day readmission rate per group** together with a 95% Wilson confidence interval.
# The Wilson interval stays valid for small groups and for rates near 0. The dashed line is the overall training-set
# rate. A group whose interval does not cross that line differs reliably from the average patient.

# %%
from scipy.stats import norm


def wilson_ci(k, n, conf=0.95):
    """Wilson score interval for a binomial proportion (vectorised)."""
    z = norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def rate_table(data, col, order=None):
    """Readmission rate, count and 95% CI per level of `col`."""
    t = data.groupby(col, observed=True)[TARGET].agg(n="size", positives="sum")
    t["rate"] = t["positives"] / t["n"]
    t["ci_low"], t["ci_high"] = wilson_ci(t["positives"], t["n"])
    return t.reindex(order) if order is not None else t.sort_values("rate")


def plot_rate_by(data, col, title, fig_name, order=None, horizontal=False, xlabel=None):
    """Bar chart of readmission rate per group, with CI whiskers and the overall-rate reference line."""
    t = rate_table(data, col, order)
    tick_labels = [f"{idx}\n(n={n:,})" if not horizontal else f"{idx}  (n={n:,})" for idx, n in zip(t.index, t["n"])]
    err = np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]]) * 100
    pos = np.arange(len(t))
    if horizontal:
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.4))
        ax.barh(pos, t["rate"] * 100, xerr=err, color=PALETTE[0], height=0.6,
                error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "capsize": 3})
        ax.axvline(BASE_RATE * 100, color=INK_SECONDARY, ls="--", lw=1)
        ax.set_ylim(-0.6, len(t) - 0.05)
        ax.text(BASE_RATE * 100, len(t) - 0.35, f" overall {BASE_RATE:.1%}", color=INK_SECONDARY, fontsize=9, va="center")
        ax.set_yticks(pos, tick_labels)
        ax.set_xlabel("30-day readmission rate (%)")
        ax.grid(axis="y", visible=False)
    else:
        fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(t) + 1.5), 4))
        ax.bar(pos, t["rate"] * 100, yerr=err, color=PALETTE[0], width=0.6,
               error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "capsize": 3})
        ax.axhline(BASE_RATE * 100, color=INK_SECONDARY, ls="--", lw=1)
        ax.text(-0.45, BASE_RATE * 100, f"overall {BASE_RATE:.1%}", color=INK_SECONDARY, fontsize=9, va="bottom")
        ax.set_xticks(pos, tick_labels, fontsize=9)
        ax.set_ylabel("30-day readmission rate (%)")
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.grid(axis="x", visible=False)
    ax.set_title(title)
    save_fig(fig, fig_name)
    display(t.style.format({"n": "{:,}", "positives": "{:,}", "rate": "{:.1%}", "ci_low": "{:.1%}", "ci_high": "{:.1%}"}))
    return t


# EDA-only helper columns (readable labels / capped counts); they are NOT model features.
eda = train_df.copy()
eda["age_bracket"] = eda["age_mid"].map(lambda m: f"{int(m - 5)}-{int(m + 5)}")
eda["inpatient_visits"] = eda["number_inpatient"].clip(upper=5).map(lambda v: "5+" if v == 5 else str(v))

# %%
age_order = sorted(eda["age_bracket"].unique(), key=lambda s: int(s.split("-")[0]))
rate_age = plot_rate_by(eda, "age_bracket", "30-day readmission rate by age", "03_rate_by_age",
                        order=age_order, xlabel="Age bracket (years)")

# %% [markdown]
# **Finding:** risk rises with age. Patients under 20 have low rates (2–5%, small groups with wide intervals), ages 20–60
# are flat at about 7%, and the rate climbs from 60 onwards to a peak of **10.9% at 80–90**. The pattern is roughly
# monotonic, which supports encoding age as an ordinal number (`age_mid`).

# %%
rate_inp = plot_rate_by(eda, "inpatient_visits", "30-day readmission rate by inpatient visits in the prior year",
                        "04_rate_by_number_inpatient", order=["0", "1", "2", "3", "4", "5+"],
                        xlabel="Inpatient admissions in the previous year")

# %% [markdown]
# **Finding:** this is the **strongest gradient in the EDA**. The rate goes from 8.1% for patients with no inpatient stay in
# the previous year to 13.2% after one, 17.4% after two, about 24% after three or four, and **34% after five or more**, so
# 4× the baseline. Prior admissions are a classic marker of chronic, unstable disease. Note that only 12% of patients have
# any prior admission, so the feature is highly informative but only for a minority.

# %%
rate_diag = plot_rate_by(eda, "diag_1_group", "30-day readmission rate by primary diagnosis group",
                         "05_rate_by_primary_diagnosis", horizontal=True)

# %% [markdown]
# **Finding:** primary-diagnosis groups differ only modestly: from 7.4% (Respiratory) to 10.5% (Injury), with Circulatory
# (the largest group, 31% of patients) at 9.8%. Most intervals overlap the overall rate, so the primary diagnosis *alone* is
# a weak signal. It may still help in combination with other features. The "Missing" level (n=7) is too small to interpret.

# %%
rate_a1c = plot_rate_by(eda, "A1Cresult", "30-day readmission rate by HbA1c test result", "06_rate_by_a1c",
                        order=["Not measured", "Norm", ">7", ">8"], xlabel="HbA1c result")

# %% [markdown]
# **Finding:** HbA1c was **not measured in 82%** of encounters. The readmission rate is almost flat across results
# (8.2–9.1%). Patients *with* a measurement are slightly *less* often readmitted than unmeasured patients, even when
# the result is high (>8: 8.2%). This agrees with Strack et al. (2014), who found that ordering the test was associated
# with lower readmission, possibly because a high result triggers a change in treatment. Overall it is a weak predictor.

# %%
rate_ins = plot_rate_by(eda, "insulin", "30-day readmission rate by insulin status during the stay",
                        "07_rate_by_insulin", order=["No", "Steady", "Down", "Up"], xlabel="Insulin")

# %% [markdown]
# **Finding:** patients whose insulin dose was **changed** during the stay (Down 10.5%, Up 10.0%) are readmitted more often
# than patients on a steady dose (9.2%) or without insulin (8.3%). A dose change suggests unstable glucose control. This is
# a real but modest effect of about 2 percentage points.

# %%
rate_dis = plot_rate_by(eda, "discharge_group", "30-day readmission rate by discharge destination",
                        "08_rate_by_discharge", horizontal=True)

# %% [markdown]
# **Finding:** discharge destination separates risk strongly. Patients sent **home** have the lowest rate (6.9%).
# Patients discharged to a **skilled nursing / long-term care facility** have 13.1%, and patients **transferred to another
# hospital, rehab or inpatient unit** have **20.1%** (about 3× home). Destination is a proxy for frailty and severity of
# illness at discharge. *Left AMA* (9.9%) has a wide interval (n=325), so this sample does not show a reliable difference
# for it.

# %% [markdown]
# ### 6.4 Correlation between numeric features
# We use **Spearman** (rank) correlation rather than Pearson. Most numeric features are skewed counts (many zeros, long
# right tails), and Spearman captures any monotonic relationship without being dominated by a few extreme values. The
# target is included as the last row, so we can also read each feature's correlation with readmission.

# %%
from matplotlib.colors import LinearSegmentedColormap

corr = train_df[NUM_FEATURES + [TARGET]].corr(method="spearman")
diverging = LinearSegmentedColormap.from_list("blue_gray_red", [PALETTE[0], "#efefef", PALETTE[7]])
fig, ax = plt.subplots(figsize=(9, 7.5))
corr_plot = corr.iloc[1:, :-1]  # drop the trivial diagonal (a feature with itself)
sns.heatmap(corr_plot, mask=np.triu(np.ones_like(corr_plot, dtype=bool), k=1), cmap=diverging, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
            annot_kws={"size": 8}, linewidths=1, linecolor="white", square=True,
            cbar_kws={"shrink": 0.7, "label": "Spearman correlation"}, ax=ax)
ax.set_title("Spearman correlation of numeric features (training set)")
ax.grid(False)
save_fig(fig, "09_correlation_heatmap")

strong_pairs = (
    corr.where(~np.tril(np.ones_like(corr, dtype=bool))).stack()
    .rename("rho").reset_index().rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
    .loc[lambda d: d["rho"].abs() >= 0.5].sort_values("rho", key=abs, ascending=False)
)
print("Feature pairs with |rho| >= 0.5:")
display(strong_pairs.style.format({"rho": "{:.2f}"}).hide(axis="index"))
print("Correlation with target:")
display(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).to_frame("rho_with_target").T.round(3))

# %% [markdown]
# **Finding:** the only strong correlations are by construction: `total_prior_visits` with its components (ρ=0.69 with
# outpatient, 0.62 with inpatient). `num_medications` and `time_in_hospital` correlate moderately (0.47): longer stays
# involve more drugs. Otherwise there is little redundancy, and the regularised logistic regression can handle the
# engineered sum. Every numeric feature correlates **only weakly with the target** (max ρ=0.085 for `number_inpatient`).
# No single variable predicts readmission well, so we should expect **moderate** performance from a model that combines
# many weak signals.

# %% [markdown]
# ### 6.5 Outlier detection (IQR rule)
# The IQR rule flags a value as an outlier if it lies outside **[Q1 − 1.5·IQR, Q3 + 1.5·IQR]**. We *detect* and report
# outliers but do **not** remove them blindly. An outlier only justifies removal if it is an error (impossible value,
# data-entry mistake), and a large count is not an error.

# %%
iqr_rows = []
for col in NUM_FEATURES:
    s = train_df[col]
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = (s < lo) | (s > hi)
    iqr_rows.append({
        "feature": col, "min": s.min(), "q1": q1, "median": s.median(), "q3": q3, "max": s.max(),
        "lower_fence": lo, "upper_fence": hi, "n_outliers": int(out.sum()), "pct_outliers": out.mean() * 100,
        "readmit_rate_outliers": train_df.loc[out, TARGET].mean() if out.any() else np.nan,
        "readmit_rate_others": train_df.loc[~out, TARGET].mean(),
    })
iqr_table = pd.DataFrame(iqr_rows).sort_values("pct_outliers", ascending=False)
iqr_table.to_csv(RES_DIR / "outliers_iqr.csv", index=False)
display(iqr_table.style.format(precision=1, thousands=",")
        .format({"readmit_rate_outliers": "{:.1%}", "readmit_rate_others": "{:.1%}", "pct_outliers": "{:.1f}%"})
        .hide(axis="index"))

# %%
fig, axes = plt.subplots(3, 4, figsize=(13, 8.5))
for ax, col in zip(axes.ravel(), NUM_FEATURES):
    ax.boxplot(train_df[col], widths=0.5, patch_artist=True,
               boxprops={"facecolor": "#cce3fd", "edgecolor": PALETTE[0]},
               medianprops={"color": PALETTE[0], "linewidth": 2},
               whiskerprops={"color": INK_SECONDARY}, capprops={"color": INK_SECONDARY},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": PALETTE[1],
                           "markeredgecolor": "none", "alpha": 0.4})
    n_out = int(iqr_table.set_index("feature").loc[col, "n_outliers"])
    ax.set_title(f"{col}\n{n_out:,} IQR outliers", fontsize=10, loc="center")
    ax.set_xticks([])
    ax.grid(axis="x", visible=False)
fig.suptitle("Numeric features: boxplots with IQR outliers (orange points), training set",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save_fig(fig, "10_outlier_boxplots")

# %% [markdown]
# **Finding and decision: keep all outliers.**
# - **The IQR rule does not suit zero-inflated counts.** For `number_inpatient`, `number_outpatient`, `number_emergency`
#   and `n_med_changes` the first and third quartiles are both 0, so IQR = 0 and *every* non-zero value counts as an
#   "outlier" (up to 25% of rows). These are ordinary patients who had a prior visit or a dose change.
# - **The values are clinically plausible.** Stays of 1–14 days (the dataset's own inclusion range), up to 81 medications or
#   132 lab tests in a long, complex stay, and up to 16 diagnoses are all realistic. None are recording errors such as
#   negative counts or impossible ages.
# - **The outliers carry signal.** Patients flagged as `number_inpatient` outliers are readmitted at **15.4% vs 8.1%** for
#   the rest. Removing them would delete exactly the high-risk patients the model must find.
# - **The models cope with them.** Tree models (Random Forest, LightGBM) split on ranks and do not care about extreme
#   values. For logistic regression the effect of a few large counts is limited by regularisation.

# %% [markdown]
# ### 6.6 Feature relevance: mutual information (training set only)
# **Mutual information (MI)** measures how much knowing a feature reduces uncertainty about the target. Unlike
# correlation, it captures **any** dependency, non-linear or categorical. It is computed on the **training set only**,
# because using the test set to rank features would be leakage.
#
# **Estimator choice.** Every feature here is discrete: either a category or an integer count. So we use the exact
# *discrete* (plug-in) estimator for all of them. We do **not** use sklearn's k-nearest-neighbour estimator for the
# numeric columns: it assumes continuous values and gives unstable, inflated scores for counts with many ties (for
# example, 88% of `number_inpatient` values are 0).
# The plug-in estimator has one known bias: features with **many levels** (for example `num_lab_procedures`, about 115
# values) get some MI purely by chance. We correct for it by subtracting a **chance level**, which is the average MI of
# the same feature against a *shuffled* target (20 shuffles). Shuffling destroys any real relationship, so what is left
# is pure noise. The **adjusted MI** is the signal above chance.
#
# MI is univariate: it ignores interactions and redundancy (for example `total_prior_visits` vs `number_inpatient`). So
# we use it as **insight** into which signals matter, not as a hard filter. The models get all features, and the tree
# models and regularisation handle the weak ones.

# %%
from matplotlib.patches import Patch
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder

t0 = time.time()
mi_X = X_train[NUM_FEATURES + CAT_FEATURES].copy()
mi_X[CAT_FEATURES] = OrdinalEncoder().fit_transform(mi_X[CAT_FEATURES].fillna("Missing"))
mi_raw = mutual_info_classif(mi_X, y_train, discrete_features=True)
rng = np.random.default_rng(SEED)
N_SHUFFLES = 20
mi_chance = np.mean([mutual_info_classif(mi_X, rng.permutation(y_train.to_numpy()), discrete_features=True)
                     for _ in range(N_SHUFFLES)], axis=0)
mi_table = (pd.DataFrame({
                "feature": mi_X.columns,
                "type": ["categorical" if c in CAT_FEATURES else "numeric" for c in mi_X.columns],
                "n_levels": mi_X.nunique().to_numpy(),
                "mi_raw": mi_raw, "mi_chance": mi_chance, "mi_adjusted": mi_raw - mi_chance})
            .sort_values("mi_adjusted", ascending=False).reset_index(drop=True))
mi_table.index += 1
mi_table.to_csv(RES_DIR / "mutual_information.csv", index_label="rank")
print(f"Mutual information (+{N_SHUFFLES} shuffles) computed in {time.time() - t0:.1f}s")
p_pos = y_train.mean()
target_entropy = -(p_pos * np.log(p_pos) + (1 - p_pos) * np.log(1 - p_pos))
print(f"Target entropy: {target_entropy:.3f} nats -> best single feature explains {mi_table['mi_adjusted'].iloc[0] / target_entropy:.1%} of it")

top = mi_table.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6.5))
colors = [PALETTE[0] if t == "numeric" else PALETTE[1] for t in top["type"]]
ax.barh(top["feature"], top["mi_adjusted"] * 1000, color=colors, height=0.65)
ax.set_xlabel(r"Adjusted mutual information with readmitted_30 ($\times 10^{-3}$ nats, chance removed)")
ax.set_title("Top 20 features by mutual information (training set)")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(color=PALETTE[0], label="numeric"), Patch(color=PALETTE[1], label="categorical")],
          loc="lower right")
save_fig(fig, "11_mutual_information")
display(mi_table.head(20).style.format({"mi_raw": "{:.5f}", "mi_chance": "{:.5f}", "mi_adjusted": "{:.5f}"}))

# %% [markdown]
# **Finding:** `discharge_group` carries the most information, followed by the **utilisation history**
# (`number_inpatient`, `total_prior_visits`), `time_in_hospital` and `age_mid`. These are the same factors the rate plots
# highlighted. Diagnosis groups, HbA1c and the individual diabetes drugs rank low. In absolute terms all MI values are
# tiny: even the best feature removes only about 2% of the target's uncertainty. This is typical for readmission
# prediction, and it confirms that the models have to **combine many weak signals**.

# %% [markdown]
# ### 6.7 EDA summary
# - **Imbalance (9% positives)** → we use PR-AUC as the primary metric, ROC-AUC as secondary, and class-weighted models.
#   Accuracy is not used.
# - **Strongest risk factors:** prior inpatient admissions (8% → 34%), discharge destination (home 7% vs transfer 20%),
#   length of stay and older age.
# - **Weak factors:** primary diagnosis group, HbA1c result, individual diabetes medications (insulin dose changes add about
#   2 percentage points).
# - **Data quality:** no multicollinearity beyond the engineered sum. Outliers are plausible and informative, so we keep them.
# - **Expectation:** every single feature is weakly related to the target, so good performance has to come from
#   **combining features**. Non-linear ensembles may capture interactions that logistic regression cannot.

# %% [markdown]
# ## 7. Modeling & hyperparameter tuning
#
# ### 7.1 Preprocessing inside a Pipeline (no leakage)
# Imputers, scalers and encoders **learn** from data: medians, means, standard deviations, category lists. If we fitted
# them on the whole training set *before* cross-validation, every validation fold would already have influenced the
# preprocessing, and the CV score would be slightly optimistic. Putting them **inside a `Pipeline`** means
# `RandomizedSearchCV` refits them on the training part of every fold, so each validation fold stays truly unseen.
#
# | Feature type | Steps | Why |
# |---|---|---|
# | Numeric (12) | median imputation → `StandardScaler` | The median is robust to the skewed counts. Scaling puts all features on one scale, which regularised logistic regression needs (the penalty treats all coefficients alike). Trees ignore scaling, and it does them no harm. |
# | Categorical (34) | most-frequent imputation → `OneHotEncoder(handle_unknown="ignore", min_frequency=0.005)` | One-hot encoding avoids imposing a false order. `handle_unknown="ignore"` gives a category never seen in training an all-zero row instead of an error. `min_frequency` merges levels with < 0.5% of training rows into one "infrequent" column, which removes about 30 noisy, nearly empty columns (for example rare dose changes of rare drugs). |
#
# We use the **same preprocessing for all models** so that the comparison is about the algorithms, not the feature
# engineering.

# %%
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

N_JOBS = -1  # use all CPU cores (2 on free Colab)
# Search budget per model (number of sampled configurations). Lower these if your runtime is slow.
N_ITER = {"Logistic Regression": 8, "Random Forest": 6, "LightGBM": 15}


def make_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005,
                                                     sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUM_FEATURES), ("cat", categorical, CAT_FEATURES)])


n_cols = make_preprocessor().fit(X_train, y_train).transform(X_train.head()).shape[1]
print(f"Preprocessed feature matrix: {n_cols} columns ({len(NUM_FEATURES)} numeric + {n_cols - len(NUM_FEATURES)} one-hot)")

# %% [markdown]
# ### 7.2 Cross-validation and search strategy
# - **`StratifiedKFold(5, shuffle=True, random_state=42)`**: every fold keeps the 9% positive rate. With a rare class,
#   unstratified folds could differ noticeably in prevalence and make the scores noisy. Five folds give a mean ± std, so
#   we can see whether differences between configurations are larger than the noise.
# - **`RandomizedSearchCV`** instead of a grid search: with a fixed budget, random sampling tries **more distinct values
#   of each hyperparameter**. Usually only a few hyperparameters really matter, and a grid wastes most of its budget
#   varying the unimportant ones (Bergstra & Bengio, 2012). Continuous parameters such as `C` or `learning_rate` are
#   sampled from **log-uniform** distributions because their effect scales multiplicatively.
# - **Scoring = `average_precision`** (PR-AUC), our primary metric (see Section 6.2). We also record ROC-AUC, but the
#   best configuration is chosen (`refit`) on PR-AUC only.
# - **Overfitting check**: after the search, the best configuration is refitted on the full training set and scored on
#   the same training data. A train PR-AUC far above the CV PR-AUC means the model memorises the training data.
#   (We skip `return_train_score=True`, which would score every single fit on its training folds and almost double the
#   tuning time.)
# - **`n_iter` per model** is sized to keep the notebook under about 20 min on a free Colab CPU (2 cores). Cheap models
#   get more iterations.
# - **Coarse-to-fine search ranges.** A wider pilot search (same 5-fold CV, training data only, so no test information
#   was used) showed regions that are consistently worse: LightGBM learning rates > 0.05, `min_child_samples` < 50, and
#   Random Forest leaves of size 1, where trees memorise the training set (train PR-AUC = 1.0) and CV drops to about
#   0.14–0.16. The final ranges below exclude those regions, so the limited budget is spent where it matters.
# - **Parallelism**: the search runs folds in parallel (`n_jobs=-1`) while each model uses 1 core, so the CPU is not
#   oversubscribed.

# %%
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}
NEG_POS_RATIO = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Negative/positive ratio in training set: {NEG_POS_RATIO:.1f}")

searches, search_summary = {}, []


def run_search(name, estimator, param_distributions, n_iter):
    """Randomized search over a preprocessing+model pipeline, with timing and saved results."""
    pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
    search = RandomizedSearchCV(pipe, param_distributions, n_iter=n_iter, scoring=SCORING,
                                refit="pr_auc", cv=CV, n_jobs=N_JOBS, random_state=SEED)
    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0
    searches[name] = search
    train_pr_auc = average_precision_score(y_train, search.predict_proba(X_train)[:, 1])  # refit best model

    res = pd.DataFrame(search.cv_results_)
    keep = ([c for c in res.columns if c.startswith("param_")] +
            ["mean_test_pr_auc", "std_test_pr_auc", "rank_test_pr_auc",
             "mean_test_roc_auc", "std_test_roc_auc", "mean_fit_time"])
    res = res[keep].sort_values("rank_test_pr_auc")
    res.columns = [c.replace("param_model__", "") for c in res.columns]
    res.to_csv(RES_DIR / f"cv_results_{name.lower().replace(' ', '_')}.csv", index=False)

    best = res.iloc[0]
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    search_summary.append({
        "model": name,
        "best_params": best_params,
        "cv_pr_auc_mean": best["mean_test_pr_auc"], "cv_pr_auc_std": best["std_test_pr_auc"],
        "cv_roc_auc_mean": best["mean_test_roc_auc"], "cv_roc_auc_std": best["std_test_roc_auc"],
        "train_pr_auc_refit": train_pr_auc,
        "n_iter": n_iter, "n_fits": n_iter * CV.get_n_splits(), "search_time_s": round(elapsed, 1),
    })
    print(f"[{name}] {n_iter} candidates x {CV.get_n_splits()} folds = {n_iter * CV.get_n_splits()} fits "
          f"in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  best CV PR-AUC = {best['mean_test_pr_auc']:.4f} ± {best['std_test_pr_auc']:.4f} | "
          f"ROC-AUC = {best['mean_test_roc_auc']:.4f} | train PR-AUC (refit) = {train_pr_auc:.4f}")
    print(f"  best params: {best_params}")
    return search


# %% [markdown]
# ### 7.3 Model 0: baseline (`DummyClassifier`)
# The dummy always predicts the training prevalence as the probability, so it has **no skill**. Its PR-AUC equals the
# positive rate (about 0.09). Any real model must clearly beat it. There is nothing to tune, so we only cross-validate it
# with the same folds.

# %%
t0 = time.time()
dummy_pipe = Pipeline([("prep", make_preprocessor()), ("model", DummyClassifier(strategy="prior"))])
dummy_cv = cross_validate(dummy_pipe, X_train, y_train, cv=CV, scoring=SCORING, n_jobs=N_JOBS)
dummy_pipe.fit(X_train, y_train)  # refit on the full training set (used in the final evaluation)
search_summary.append({
    "model": "Dummy", "best_params": {"strategy": "prior"},
    "cv_pr_auc_mean": dummy_cv["test_pr_auc"].mean(), "cv_pr_auc_std": dummy_cv["test_pr_auc"].std(),
    "cv_roc_auc_mean": dummy_cv["test_roc_auc"].mean(), "cv_roc_auc_std": dummy_cv["test_roc_auc"].std(),
    "train_pr_auc_refit": average_precision_score(y_train, dummy_pipe.predict_proba(X_train)[:, 1]),
    "n_iter": 0, "n_fits": CV.get_n_splits(), "search_time_s": round(time.time() - t0, 1),
})
print(f"[Dummy] CV PR-AUC = {dummy_cv['test_pr_auc'].mean():.4f} | ROC-AUC = {dummy_cv['test_roc_auc'].mean():.4f} "
      f"({time.time() - t0:.1f}s)")

# %% [markdown]
# ### 7.4 Model 1: Logistic Regression
# A **linear, interpretable baseline**. Each coefficient is the change in log-odds per unit of a feature, which
# clinicians can read directly.
# - `class_weight="balanced"` weights the rare positives about 10× more in the loss, so the model does not just learn
#   "always negative".
# - **`C`** is the inverse regularisation strength: smaller `C` means stronger shrinkage of the coefficients.
#   **`penalty`**: `l2` shrinks all coefficients smoothly, while `l1` can set some exactly to zero, which performs
#   feature selection.
# - Solver `liblinear` supports both penalties and is fast on this data size. `saga` gave the same scores about 5×
#   slower in our tests. `C` is searched in [10⁻³, 1]: above C≈0.1 the score is flat, and L1 fits become very slow.

# %%
lr_search = run_search(
    "Logistic Regression",
    LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=1000, random_state=SEED),
    {"model__C": loguniform(1e-3, 1e0), "model__penalty": ["l1", "l2"]},
    n_iter=N_ITER["Logistic Regression"],
)

# %% [markdown]
# ### 7.5 Model 2: Random Forest
# **Bagging of decision trees.** Each tree sees a bootstrap sample and a random subset of features at each split, and
# averaging many decorrelated trees reduces variance. It captures non-linearities and interactions (for example
# *age × prior admissions*) automatically.
# - `class_weight="balanced_subsample"` re-balances classes **within each bootstrap sample**.
# - **`n_estimators`**: more trees give a more stable average, with diminishing returns.
# - **`max_depth`, `min_samples_leaf`**: control tree complexity. Deep trees with tiny leaves memorise noise, which is
#   especially risky with a 9% minority class. (Leaf size 1 was excluded after the pilot search.)
# - **`max_features`**: features considered per split. Smaller values give more diverse trees.
# - `max_samples=0.5` (fixed): each tree is grown on a 50% bootstrap sample. This roughly **halves the training time**
#   with no loss of PR-AUC in our tests, and it adds diversity between trees.

# %%
rf_search = run_search(
    "Random Forest",
    RandomForestClassifier(class_weight="balanced_subsample", max_samples=0.5, n_jobs=1, random_state=SEED),
    {"model__n_estimators": randint(100, 201),
     "model__max_depth": [6, 8, 12, 16, None],
     "model__min_samples_leaf": [5, 10, 20, 50],
     "model__max_features": ["sqrt", 0.1, 0.2]},
    n_iter=N_ITER["Random Forest"],
)

# %% [markdown]
# ### 7.6 Model 3: LightGBM (gradient boosting)
# **Boosting** builds trees *sequentially*, and each new tree corrects the errors of the ensemble so far. It is usually
# the strongest family of models for tabular data. LightGBM grows trees leaf-wise with histogram binning, which makes it
# very fast.
# - **`n_estimators` × `learning_rate`**: the number of boosting rounds and the step size. Small steps with more rounds
#   generalise better.
# - **`num_leaves`, `min_child_samples`**: tree complexity, and the minimum number of samples per leaf (a regulariser).
# - **`subsample`, `colsample_bytree`**: row and column subsampling per tree (stochastic boosting), which reduces
#   overfitting. *Note:* LightGBM only applies `subsample` when `subsample_freq > 0`, so we set `subsample_freq=1`.
# - **`reg_lambda`**: L2 penalty on leaf values.
# - **`scale_pos_weight`** ∈ {1, √ratio, ratio≈10}: up-weights positives. For a *ranking* metric such as PR-AUC, heavy
#   re-weighting does not necessarily help, so we let cross-validation decide instead of fixing `is_unbalance=True`.

# %%
lgbm_search = run_search(
    "LightGBM",
    LGBMClassifier(subsample_freq=1, n_jobs=1, random_state=SEED, verbose=-1),
    {"model__n_estimators": randint(100, 401),
     "model__learning_rate": loguniform(0.01, 0.06),
     "model__num_leaves": randint(15, 96),
     "model__min_child_samples": randint(50, 301),
     "model__subsample": uniform(0.6, 0.4),          # U(0.6, 1.0)
     "model__colsample_bytree": uniform(0.3, 0.6),   # U(0.3, 0.9)
     "model__reg_lambda": loguniform(1e-3, 30),
     "model__scale_pos_weight": [1.0, float(np.sqrt(NEG_POS_RATIO)), float(NEG_POS_RATIO)]},
    n_iter=N_ITER["LightGBM"],
)

# %% [markdown]
# ### 7.7 Best configuration per model

# %%
MODEL_ORDER = ["Dummy", "Logistic Regression", "Random Forest", "LightGBM"]
MODEL_COLORS = {"Dummy": "#9c9c9c", "Logistic Regression": PALETTE[0], "Random Forest": PALETTE[1],
                "LightGBM": PALETTE[2]}


def fmt_param(v):
    return f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)


best_params_df = (pd.DataFrame(search_summary).set_index("model").loc[MODEL_ORDER].reset_index())
best_params_df["best_params"] = best_params_df["best_params"].map(
    lambda d: "; ".join(f"{k}={fmt_param(v)}" for k, v in sorted(d.items())))
best_params_df.to_csv(RES_DIR / "best_params.csv", index=False)

display(best_params_df[["model", "cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "train_pr_auc_refit",
                        "n_fits", "search_time_s"]]
        .style.format({"cv_pr_auc_mean": "{:.4f}", "cv_pr_auc_std": "{:.4f}", "cv_roc_auc_mean": "{:.4f}",
                       "train_pr_auc_refit": "{:.4f}", "search_time_s": "{:.1f}"}).hide(axis="index"))

long_params = pd.DataFrame([
    {"model": name, "hyperparameter": k.replace("model__", ""), "best value": fmt_param(v)}
    for name, s in searches.items() for k, v in sorted(s.best_params_.items())
])
display(Markdown(md_table(long_params)))
total_search = sum(r["search_time_s"] for r in search_summary)
print(f"Total tuning time: {total_search:.0f}s ({total_search / 60:.1f} min)")

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
rng_jit = np.random.default_rng(SEED)
for i, name in enumerate(["Logistic Regression", "Random Forest", "LightGBM"]):
    res = pd.read_csv(RES_DIR / f"cv_results_{name.lower().replace(' ', '_')}.csv")
    yj = i + rng_jit.uniform(-0.15, 0.15, len(res))
    ax.scatter(res["mean_test_pr_auc"], yj, s=28, color=MODEL_COLORS[name], alpha=0.45, edgecolor="none",
               label="all sampled configurations" if i == 0 else None)
    b = res.iloc[0]
    ax.errorbar(b["mean_test_pr_auc"], i, xerr=b["std_test_pr_auc"], fmt="D", ms=9, color=MODEL_COLORS[name],
                mec="white", mew=1.5, ecolor=INK_SECONDARY, capsize=4, label="best (mean ± std over 5 folds)" if i == 0 else None)
    ax.text(b["mean_test_pr_auc"], i + 0.3, f"{b['mean_test_pr_auc']:.3f}", ha="center", fontsize=9, color=INK)
dummy_ap = best_params_df.set_index("model").loc["Dummy", "cv_pr_auc_mean"]
ax.axvline(dummy_ap, color=INK_SECONDARY, ls="--", lw=1)
ax.text(dummy_ap, 2.55, f" no-skill baseline (Dummy) = {dummy_ap:.3f}", color=INK_SECONDARY, fontsize=9, va="center")
ax.set_yticks(range(3), ["Logistic Regression", "Random Forest", "LightGBM"])
ax.set_ylim(-0.5, 2.75)
ax.set_xlabel("Cross-validated PR-AUC (average precision), training set")
ax.set_title("Hyperparameter search: CV PR-AUC of every sampled configuration")
ax.grid(axis="y", visible=False)
ax.legend(loc="center", bbox_to_anchor=(0.42, 0.5), fontsize=9)
save_fig(fig, "12_cv_search_results")

# %% [markdown]
# **Findings from tuning (cross-validation on the training set):**
# - **All three models clearly beat the no-skill baseline.** CV PR-AUC is 0.162 for Logistic Regression, 0.172 for Random
#   Forest and 0.177 for LightGBM, against 0.090 for the Dummy, so roughly **2× the baseline**. CV ROC-AUC is 0.647, 0.655
#   and 0.660.
# - **LightGBM beats the linear model** by 0.016 PR-AUC, about 2.5 fold-standard-deviations, so non-linear effects and
#   interactions add real signal. Random Forest sits in between (+0.010 over LR). The gap between the two ensembles
#   (0.005) is **smaller than one standard deviation**, so it should not be over-interpreted. The test set will show
#   whether it holds.
# - **Sensitivity to tuning:** logistic regression is almost flat across `C` and `penalty` (0.158–0.162): with 56k rows
#   and 152 columns, regularisation barely matters. For Random Forest (0.164–0.172) the two weakest configurations have
#   the smallest leaves (5). For LightGBM (0.162–0.177) the weakest have the highest learning rates (> 0.05).
# - **Overfitting check** (train PR-AUC of the refitted best model vs CV): LR 0.165 vs 0.162 (no overfitting, high
#   bias); LightGBM 0.26 vs 0.177 (moderate); Random Forest 0.34 vs 0.172 (stronger, but averaging many trees keeps its
#   CV score competitive).
# - **LightGBM's best configuration is strongly regularised**: the smallest learning rate (0.010) with 376 trees, very
#   large leaves (`min_child_samples`=237) and 60% row subsampling. With a weak, noisy signal, slow and cautious learning
#   wins.
# - **`scale_pos_weight` barely matters.** The three best LightGBM configurations use 3.2, 1 and 10 and lie within 0.0004
#   PR-AUC of each other. Re-weighting the classes shifts the predicted scores, but it hardly changes the *ranking* of
#   patients, which is what PR-AUC measures. We set the decision cut-off separately with threshold tuning (Section 8).
# - **Absolute performance is modest.** This is typical for 30-day readmission from administrative data: commonly reported
#   ROC-AUCs on this dataset are around 0.65–0.70. Much of what drives readmission (social support, adherence, care after
#   discharge) is not in the data.

# %% [markdown]
# ## 8. Evaluation, interpretation & production value
#
# ### 8.1 Out-of-fold predictions on the training set
# Two decisions still need data: **(a)** showing why accuracy is the wrong metric and **(b)** choosing a decision
# threshold. Neither may use the test set. We use **out-of-fold (OOF) predictions** instead: `cross_val_predict` refits
# each best configuration on 4/5 of the training data and predicts the remaining 1/5, rotating through the same five
# folds. Every training patient then gets a prediction from a model that never saw them, which is a fair stand-in for
# unseen data.

# %%
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

final_models = {"Dummy": dummy_pipe, **{name: s.best_estimator_ for name, s in searches.items()}}
oof_scores = {}
t0 = time.time()
for name, model in final_models.items():
    oof_scores[name] = cross_val_predict(clone(model), X_train, y_train, cv=CV, method="predict_proba",
                                         n_jobs=N_JOBS)[:, 1]
print(f"OOF predictions for {len(final_models)} models in {time.time() - t0:.1f}s")

BEST_MODEL = best_params_df.iloc[1:].sort_values("cv_pr_auc_mean", ascending=False)["model"].iloc[0]
print(f"Best model (chosen by CV PR-AUC, not by test score): {BEST_MODEL}")

# %% [markdown]
# ### 8.2 Why PR-AUC, not accuracy
# The table compares each model's OOF **accuracy at the default 0.5 threshold** with its threshold-free ranking metrics.

# %%
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

metric_demo = pd.DataFrame([{
    "model": name,
    "accuracy @0.5": accuracy_score(y_train, s >= 0.5),
    "recall @0.5": recall_score(y_train, s >= 0.5, zero_division=0),
    "PR-AUC": average_precision_score(y_train, s),
    "ROC-AUC": roc_auc_score(y_train, s),
} for name, s in oof_scores.items()])
display(metric_demo.style.format(precision=3).hide(axis="index"))

# %% [markdown]
# **Finding: accuracy is misleading here.**
# - The **Dummy** reaches **91.0% accuracy** while catching **0%** of readmissions.
# - **LightGBM at the default 0.5 threshold** is *less* accurate than the Dummy (0.906) and catches only 5% of
#   readmissions, because its scores rarely exceed 0.5. Yet its PR-AUC (0.175) is **twice** the Dummy's: it ranks patients
#   much better, and accuracy cannot see that.
# - **Logistic regression** (class-weighted) has the *lowest* accuracy (0.657) but catches 54% of readmissions at 0.5.
#   Random Forest sits in between (0.803 accuracy, 33% recall). Accuracy rewards ignoring the minority class and punishes
#   the most useful behaviour.
#
# **Our metrics:**
# - **PR-AUC (primary)** focuses on the positive class, needs no threshold, and has an honest no-skill baseline equal to
#   the prevalence (0.09). It answers the operational question directly: *as we flag more patients, how pure is the
#   flagged list?*
# - **ROC-AUC (secondary)** is threshold-free and is the standard metric in readmission studies, so it allows comparison
#   with the literature. With 91% negatives, though, its false-positive rate barely moves even when there are many false
#   alarms, so it can look more optimistic than the model really is.
# - **Precision / recall / F1** are reported at an explicit operating threshold, because a deployed model must make yes/no
#   decisions.

# %% [markdown]
# ### 8.3 Threshold selection (on OOF predictions, never on test)
# A model outputs a **score**, and the decision "flag for follow-up" needs a **threshold**. The default of 0.5 is
# arbitrary. Each model's scores live on a different scale: class weighting (`balanced` in LR and RF,
# `scale_pos_weight` in LightGBM) inflates them by different amounts. So **every model gets its own threshold**, chosen
# on its OOF predictions with two policies:
# - **Max-F1** (primary): the threshold that maximises F1, the harmonic mean of precision and recall. It is a neutral
#   balance when the costs of false alarms and of missed readmissions are not known.
# - **Recall ≥ 0.60** (secondary): the highest threshold that still catches at least 60% of readmissions. This matches a
#   programme whose goal is "do not miss most readmissions", at the cost of more false alarms.
#
# Choosing the threshold on the test set would leak test information into the model and overstate performance.

# %%
RECALL_TARGET = 0.60


def choose_thresholds(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]  # the last PR point has no threshold
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    i_f1 = int(np.argmax(f1))
    ok = np.where(r >= RECALL_TARGET)[0]
    i_rec = int(ok[-1])  # thresholds increase with index -> the last index meeting the target = highest threshold
    return {"thr_f1": thresholds[i_f1], "oof_precision_f1": p[i_f1], "oof_recall_f1": r[i_f1], "oof_f1": f1[i_f1],
            "thr_recall": thresholds[i_rec], "oof_precision_recall": p[i_rec], "oof_recall_recall": r[i_rec]}


thresholds = {name: choose_thresholds(y_train, s) for name, s in oof_scores.items()}
display(pd.DataFrame(thresholds).T.style.format(precision=3))

# %% [markdown]
# ### 8.4 Final evaluation on the test set (used once)
# This is the **only** place where the test set is used to measure performance. Each model was fitted on the full
# training set during the search (`refit`), and its threshold comes from Section 8.3. We report:
# - **PR-AUC** (primary) and **ROC-AUC** (secondary), with **95% bootstrap confidence intervals** (1,000 resamples of
#   the test set) so we can tell real differences from noise;
# - precision, recall, F1 and the share of patients flagged, at the max-F1 threshold and at the recall-target threshold.

# %%
t0 = time.time()
test_scores = {name: model.predict_proba(X_test)[:, 1] for name, model in final_models.items()}
y_te = y_test.to_numpy()

N_BOOT = 1000
rng_boot = np.random.default_rng(SEED)
boot_idx = [rng_boot.integers(0, len(y_te), len(y_te)) for _ in range(N_BOOT)]
boot = {name: np.array([[average_precision_score(y_te[i], s[i]), roc_auc_score(y_te[i], s[i])] for i in boot_idx])
        for name, s in test_scores.items()}

rows = []
for name, s in test_scores.items():
    th = thresholds[name]
    pred_f1, pred_rec = s >= th["thr_f1"], s >= th["thr_recall"]
    rows.append({
        "model": name,
        "test_pr_auc": average_precision_score(y_te, s),
        "pr_auc_ci_low": np.percentile(boot[name][:, 0], 2.5), "pr_auc_ci_high": np.percentile(boot[name][:, 0], 97.5),
        "test_roc_auc": roc_auc_score(y_te, s),
        "roc_auc_ci_low": np.percentile(boot[name][:, 1], 2.5), "roc_auc_ci_high": np.percentile(boot[name][:, 1], 97.5),
        "cv_pr_auc": best_params_df.set_index("model").loc[name, "cv_pr_auc_mean"],
        "threshold_f1": th["thr_f1"],
        "precision_f1": precision_score(y_te, pred_f1, zero_division=0),
        "recall_f1": recall_score(y_te, pred_f1),
        "f1": f1_score(y_te, pred_f1),
        "flagged_share_f1": pred_f1.mean(),
        "threshold_recall60": th["thr_recall"],
        "precision_recall60": precision_score(y_te, pred_rec, zero_division=0),
        "recall_recall60": recall_score(y_te, pred_rec),
        "flagged_share_recall60": pred_rec.mean(),
        "accuracy_at_0.5": accuracy_score(y_te, s >= 0.5),
    })
model_comparison = pd.DataFrame(rows)
model_comparison.to_csv(RES_DIR / "model_comparison.csv", index=False)
print(f"Test evaluation (incl. {N_BOOT} bootstrap resamples) in {time.time() - t0:.1f}s")
display(model_comparison.set_index("model").T.style.format(precision=3))

# Paired bootstrap: is the best model really better than the others on the test set?
paired = pd.DataFrame([{
    "comparison": f"{BEST_MODEL} − {other}",
    "Δ PR-AUC": average_precision_score(y_te, test_scores[BEST_MODEL]) - average_precision_score(y_te, test_scores[other]),
    "95% CI low": np.percentile(boot[BEST_MODEL][:, 0] - boot[other][:, 0], 2.5),
    "95% CI high": np.percentile(boot[BEST_MODEL][:, 0] - boot[other][:, 0], 97.5),
    "P(best not better)": np.mean(boot[BEST_MODEL][:, 0] - boot[other][:, 0] <= 0),
} for other in final_models if other != BEST_MODEL])
display(paired.style.format(precision=4).hide(axis="index"))

# %% [markdown]
# **Findings on the test set:**
# - **Test agrees with CV for every model** (PR-AUC LR 0.160 vs 0.162, RF 0.173 vs 0.172, LightGBM 0.176 vs 0.177). The CV
#   estimates were reliable, and the tuning did not overfit the CV folds.
# - **Selected model (by CV): LightGBM**, with test **PR-AUC 0.176 (95% CI 0.161–0.195)**, about 2× the 0.090 baseline,
#   and **ROC-AUC 0.656 (0.640–0.673)**. It is also the best of the four on the test set.
# - **Paired bootstrap:** LightGBM is reliably better than logistic regression (+0.016 PR-AUC, CI 0.008–0.025) and than
#   the Dummy, but **not significantly better than Random Forest** (+0.003, CI −0.004 to +0.010; Random Forest is as good
#   or better in 20% of resamples). The two ensembles are practically tied. LightGBM leads on every metric and trains in
#   seconds, which makes it the sensible choice.
# - **At the max-F1 threshold** (0.311, chosen on OOF), LightGBM flags **15.5%** of patients with **precision 19.4%**
#   (2.2× the base rate), **recall 33.5%** and **F1 0.246** (RF 0.241, LR 0.231).
# - **The recall-target thresholds transfer well:** each model reaches test recall 0.60–0.61 as designed on OOF. But
#   catching 60% of readmissions means flagging **about 40% of all patients** at only about 13% precision. That is the
#   price of a weak signal.

# %% [markdown]
# ### 8.5 Precision–recall and ROC curves (test set)

# %%
base_rate_test = y_te.mean()
fig, ax = plt.subplots(figsize=(7, 5))
for name in ["Logistic Regression", "Random Forest", "LightGBM"]:
    p, r, _ = precision_recall_curve(y_te, test_scores[name])
    ap = model_comparison.set_index("model").loc[name, "test_pr_auc"]
    ax.plot(r, p, lw=2, color=MODEL_COLORS[name], label=f"{name} (PR-AUC {ap:.3f})")
ax.axhline(base_rate_test, color=INK_SECONDARY, ls="--", lw=1, label=f"No skill / Dummy = prevalence ({base_rate_test:.3f})")
th = thresholds[BEST_MODEL]["thr_f1"]
s_best = test_scores[BEST_MODEL]
ax.plot(recall_score(y_te, s_best >= th), precision_score(y_te, s_best >= th), "o", ms=9, color=MODEL_COLORS[BEST_MODEL],
        mec="white", mew=1.5, label=f"{BEST_MODEL} at max-F1 threshold")
ax.set_xlabel("Recall (share of readmissions caught)")
ax.set_ylabel("Precision (share of flagged patients readmitted)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.6)
ax.set_title("Precision–recall curves (test set)")
ax.legend(loc="upper right", fontsize=9)
save_fig(fig, "13_pr_curves")

# %%
fig, ax = plt.subplots(figsize=(6, 5.5))
for name in ["Logistic Regression", "Random Forest", "LightGBM"]:
    fpr, tpr, _ = roc_curve(y_te, test_scores[name])
    auc = model_comparison.set_index("model").loc[name, "test_roc_auc"]
    ax.plot(fpr, tpr, lw=2, color=MODEL_COLORS[name], label=f"{name} (ROC-AUC {auc:.3f})")
ax.plot([0, 1], [0, 1], color=INK_SECONDARY, ls="--", lw=1, label="No skill / Dummy (0.500)")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves (test set)")
ax.legend(loc="lower right", fontsize=9)
ax.set_aspect("equal")
save_fig(fig, "14_roc_curves")

# %% [markdown]
# **Finding:** the PR curve shows where the models differ. In the **high-risk region**, at 10% recall, precision is 29%
# for LightGBM, 27% for Random Forest and 23% for logistic regression (at 20% recall: 25%, 24% and 20%). Beyond recall ≈
# 0.5 all curves converge towards the base rate (about 14–15% precision): outside the top-risk group, the models know
# little more than the prevalence. In ROC space the three curves almost overlap (0.646–0.656) and this difference
# disappears, which is another reason PR-AUC is our primary metric.

# %% [markdown]
# ### 8.6 Confusion matrix of the best model (max-F1 threshold, test set)

# %%
from matplotlib.colors import LinearSegmentedColormap

thr_best = thresholds[BEST_MODEL]["thr_f1"]
cm = confusion_matrix(y_te, s_best >= thr_best)
cm_pct = cm / cm.sum(axis=1, keepdims=True)
blues = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#1757ac"])
fig, ax = plt.subplots(figsize=(5.8, 4.8))
ax.imshow(cm_pct, cmap=blues, vmin=0, vmax=1)
cell_names = [["True negatives", "False positives\n(false alarms)"], ["False negatives\n(missed)", "True positives"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cell_names[i][j]}\n{cm[i, j]:,}\n({cm_pct[i, j]:.0%} of row)", ha="center", va="center",
                fontsize=10, color="white" if cm_pct[i, j] > 0.55 else INK)
ax.set_xticks([0, 1], ["Not flagged", "Flagged high-risk"])
ax.set_yticks([0, 1], ["Not readmitted", "Readmitted <30d"])
ax.set_xlabel("Model decision")
ax.set_ylabel("Actual outcome")
ax.grid(False)
ax.set_title(f"{BEST_MODEL}: confusion matrix (threshold {thr_best:.3f})")
save_fig(fig, "15_confusion_matrix")

# %% [markdown]
# **Finding:** at the max-F1 threshold, LightGBM catches **420 of 1,255** readmissions (33%) and misses 835. It raises
# **1,744 false alarms**, so about **4 non-readmitted patients are flagged for every readmission caught**. 86% of patients
# who are not readmitted are correctly left unflagged. For a **low-cost** intervention (a follow-up phone call,
# medication reconciliation) this ratio is acceptable. For an expensive intervention (home visits), a hospital would pick a
# higher threshold, meaning a shorter and purer list (see the top-K analysis below).

# %% [markdown]
# ### 8.7 Interpretability: which factors drive the risk?
# **Permutation importance** (on the test set, best model): shuffle one input column at a time and measure how much
# test PR-AUC drops. A large drop means the model relies on that feature. It works for any model and on the **original
# 46 input features** (not the 150 one-hot columns), so it answers the research question directly. Two caveats:
# correlated features share importance (for example `number_inpatient` and `total_prior_visits`), and importance means
# *predictive reliance*, **not causation**.

# %%
from sklearn.inspection import permutation_importance

t0 = time.time()
perm = permutation_importance(final_models[BEST_MODEL], X_test, y_test, scoring="average_precision",
                              n_repeats=3, random_state=SEED, n_jobs=N_JOBS)
print(f"Permutation importance ({X_test.shape[1]} features x 3 repeats) in {time.time() - t0:.1f}s")
perm_df = (pd.DataFrame({"feature": X_test.columns, "importance_mean": perm.importances_mean,
                         "importance_std": perm.importances_std})
           .sort_values("importance_mean", ascending=False).reset_index(drop=True))
perm_df.to_csv(RES_DIR / "permutation_importance.csv", index=False)

top15 = perm_df.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top15["feature"], top15["importance_mean"], xerr=top15["importance_std"], color=MODEL_COLORS[BEST_MODEL],
        height=0.65, error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "capsize": 3})
ax.axvline(0, color=AXIS, lw=1)
ax.set_xlabel("Drop in test PR-AUC when the feature is shuffled (mean ± std, 3 repeats)")
ax.set_title(f"Top 15 features by permutation importance ({BEST_MODEL}, test set)")
ax.grid(axis="y", visible=False)
save_fig(fig, "16_permutation_importance")

# %% [markdown]
# **Finding:** **discharge destination dominates.** Shuffling it drops test PR-AUC by 0.055 (from 0.176 to about 0.12),
# which is roughly two-thirds of the model's gain over the no-skill baseline. **Prior inpatient admissions** come second
# (0.018), followed by payer, primary diagnosis, age, number of diagnoses, total prior visits and procedures. These are
# the same drivers the EDA and the mutual-information ranking found. Medications (insulin, number of active drugs, about
# 0.001) and HbA1c contribute almost nothing. `total_prior_visits` counts for much less than `number_inpatient` because
# the two carry overlapping information: correlated features share importance.

# %% [markdown]
# **Sanity check: logistic regression coefficients.** The linear model is fully transparent. If its strongest
# coefficients point in the same direction as the permutation importances, we can trust that the drivers are real and
# not an artefact of one model. Numeric features are standardised, so their coefficient is the change in log-odds per
# **1 standard deviation**. For one-hot columns, the coefficient compares that category with the average of the
# feature's other categories. With L1 regularisation, many coefficients are exactly 0.

# %%
lr_pipe = final_models["Logistic Regression"]
coef_names = [n.split("__", 1)[1] for n in lr_pipe.named_steps["prep"].get_feature_names_out()]
coefs = pd.Series(lr_pipe.named_steps["model"].coef_[0], index=coef_names)
print(f"Non-zero coefficients: {(coefs != 0).sum()} of {len(coefs)} (L1 set the rest to exactly 0)")
coef_top = pd.concat([coefs.nlargest(10), coefs.nsmallest(10)]).sort_values()
coefs.rename("coefficient").to_frame().assign(odds_ratio=np.exp(coefs)).sort_values("coefficient") \
    .to_csv(RES_DIR / "lr_coefficients.csv", index_label="feature")

fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(coef_top.index, coef_top.values, color=[PALETTE[7] if v > 0 else PALETTE[0] for v in coef_top.values],
        height=0.65)
ax.axvline(0, color=AXIS, lw=1)
ax.set_xlabel("Coefficient (log-odds; numeric features per 1 SD)")
ax.set_title("Logistic regression: strongest risk-raising (red) and risk-lowering (blue) terms")
ax.grid(axis="y", visible=False)
save_fig(fig, "17_lr_coefficients")

# %% [markdown]
# **Finding: the linear model agrees.**
# - **Risk-raising:** discharge to another hospital or rehab (largest coefficient, odds ratio ≈ 2.4) and to a nursing or
#   long-term care facility (≈ 1.4), more prior inpatient stays (≈ 1.2 per SD), a secondary cancer diagnosis, nephrology
#   (kidney disease) admissions and an unknown payer.
# - **Risk-lowering:** discharge home (≈ 0.76) and orthopedic reconstructive surgery (≈ 0.63, mostly planned joint
#   replacements in relatively healthy patients).
#
# Two very different model families point to the same drivers, so the findings are **robust**, not an artefact of one
# algorithm. They are **associations, not causes**: discharge to a facility *marks* frailty, it does not *cause*
# readmission.

# %% [markdown]
# ### 8.8 Production value: who should the care team call?
# A hospital cannot follow up intensively with every patient. The realistic question is: **"If we can only follow up
# with the top K% highest-risk patients at discharge, how many of the 30-day readmissions do we reach?"** We rank test
# patients by predicted risk and report:
# - **capture rate**: the share of all readmissions that fall inside the flagged group (recall at K);
# - **precision**: the share of flagged patients who are actually readmitted;
# - **lift**: precision ÷ base rate, i.e. how many times better than flagging patients at random;
# - **patients per readmission found**: 1 ÷ precision, the number of follow-ups needed to reach one readmission.

# %%
TOP_K = [0.05, 0.10, 0.20]
topk_rows = []
for name, s in test_scores.items():
    order = np.argsort(-s, kind="stable")
    for k in TOP_K:
        n_flag = int(np.ceil(k * len(s)))
        caught = int(y_te[order[:n_flag]].sum())
        prec = caught / n_flag
        topk_rows.append({"model": name, "top_k_pct": int(k * 100), "n_flagged": n_flag, "readmissions_caught": caught,
                          "total_readmissions": int(y_te.sum()), "capture_rate": caught / y_te.sum(),
                          "precision": prec, "lift": prec / base_rate_test, "patients_per_readmission_found": 1 / prec})
topk = pd.DataFrame(topk_rows)
topk.to_csv(RES_DIR / "topk_capture.csv", index=False)
display(topk.pivot(index="model", columns="top_k_pct", values=["capture_rate", "precision", "lift"])
        .loc[MODEL_ORDER].style.format(precision=3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
frac = np.arange(1, len(y_te) + 1) / len(y_te)
for name in ["Logistic Regression", "Random Forest", "LightGBM"]:
    order = np.argsort(-test_scores[name], kind="stable")
    gains = np.cumsum(y_te[order]) / y_te.sum()
    ax.plot(frac * 100, gains * 100, lw=2, color=MODEL_COLORS[name], label=name)
ax.plot([0, 100], [0, 100], color=INK_SECONDARY, ls="--", lw=1, label="Random targeting (Dummy)")
best_topk = topk[topk["model"] == BEST_MODEL]
for _, r in best_topk.iterrows():
    ax.plot(r["top_k_pct"], r["capture_rate"] * 100, "o", ms=8, color=MODEL_COLORS[BEST_MODEL], mec="white", mew=1.5)
    ax.annotate(f"top {r['top_k_pct']}% → {r['capture_rate']:.0%}", (r["top_k_pct"], r["capture_rate"] * 100),
                xytext=(8, -16), textcoords="offset points", fontsize=9, color=INK,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})
ax.set_xlabel("Patients flagged, highest risk first (%)")
ax.set_ylabel("30-day readmissions captured (%)")
ax.set_title("Cumulative gains (test set)")
ax.legend(loc="lower right", fontsize=9)

ax = axes[1]
order = np.argsort(-s_best, kind="stable")
deciles = np.array_split(y_te[order], 10)
lift_dec = [d.mean() / base_rate_test for d in deciles]
bars = ax.bar(range(1, 11), lift_dec, color=MODEL_COLORS[BEST_MODEL], width=0.65, zorder=2)
ax.axhline(1, color=INK_SECONDARY, ls="--", lw=1, zorder=1)
for t in ax.bar_label(bars, labels=[f"{v:.1f}×" for v in lift_dec], padding=3, fontsize=9, color=INK_SECONDARY):
    t.set_bbox({"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"})
ax.text(10.4, 1.03, "random = 1×", ha="right", va="bottom", fontsize=9, color=INK_SECONDARY)
ax.set_xticks(range(1, 11), [f"D{i}" for i in range(1, 11)])
ax.set_xlabel("Risk decile (D1 = highest 10% of predicted risk)")
ax.set_ylabel("Lift (readmission rate ÷ base rate)")
ax.set_title(f"Lift by risk decile ({BEST_MODEL}, test set)")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save_fig(fig, "18_gains_and_lift")

# %% [markdown]
# **Finding: the model's value is concentrated in the highest-risk group.**
#
# | Follow-up capacity | Readmissions reached (capture) | Precision | Lift vs random | Follow-ups per readmission found |
# |---|---|---|---|---|
# | Top 5% (700 patients) | 15.3% | 27.4% | 3.1× | 3.6 |
# | **Top 10% (1,400)** | **24.9%** | **22.3%** | **2.5×** | **4.5** (random: 10.9) |
# | Top 20% (2,799) | 39.8% | 17.9% | 2.0× | 5.6 |
#
# - **For decision-makers:** with the *same* follow-up capacity, say calling 10% of discharged patients, the model reaches
#   **2.5× as many future readmissions** as choosing patients at random. In the top decile 1 in 4.5 calls reaches a patient
#   who will be readmitted, against 1 in 11 without the model.
# - **Diminishing returns:** lift is 2.5× in the top decile and 1.5× in the second, about 1.0× in the third and fourth,
#   and below 1 after that. The model is most useful for programmes that target the **top 10–20%** of discharges.
# - Random Forest reaches slightly fewer readmissions (14.0% / 23.9% / 38.2%), and logistic regression fewer still at the
#   top (12.0% / 22.1% / 37.1%).
# - **What it is not:** about 75% of readmissions fall *outside* the top 10%. The model is a **prioritisation tool** for
#   scarce follow-up resources, not a replacement for good discharge care for everyone. Its real benefit also depends on
#   how well the follow-up intervention actually prevents readmissions, which this data cannot measure.

# %% [markdown]
# ### 8.9 Limitations
# - **Data age and setting.** The data come from 1999–2008, from 130 US hospitals. Clinical practice, diagnosis coding
#   (ICD-9 was replaced by ICD-10 in 2015) and readmission incentives (the US penalty programme started in 2012) have
#   changed since. The model must be **retrained and validated on current local data** before any use.
# - **Observational data, so associations are not causes.** The drivers we found (for example discharge to a facility)
#   *mark* high risk, but changing them would not necessarily change the outcome. The model tells *whom* to prioritise,
#   not *what* to do.
# - **Calibration is not guaranteed.** Class weights (LR, RF) inflate the scores, and LightGBM is not calibrated by design.
#   The scores are **rankings, not probabilities**. Before communicating "this patient has an x% risk", the model must be
#   calibrated (for example isotonic regression on held-out data) and checked with a reliability plot.
# - **Missing predictors limit performance.** There are no social factors (living alone, transport, health literacy), no
#   vital signs, almost no lab values and no information about care after discharge. These are a major reason why
#   ROC-AUC stays around 0.65, consistent with the literature on administrative readmission models.
# - **Label quality.** Readmissions to hospitals outside the data source may not be recorded, so some "negatives" may be
#   undetected positives.
# - **Scope.** Only the first encounter per patient is used, so the model is validated for index admissions. Patients'
#   later stays are not represented.
# - **Fairness not evaluated.** Performance across race, gender and payer groups should be checked before deployment.
#   `payer_code` is among the important features and may partly encode socioeconomic status.
# - **One random split, no external validation.** Bootstrap intervals measure sampling noise, but not shifts over time or
#   between hospitals. The data contain no dates or hospital IDs, so a temporal or hospital-level validation is
#   impossible here.

# %%
total_runtime = time.time() - NOTEBOOK_START
print(f"Total notebook runtime: {total_runtime:.0f}s ({total_runtime / 60:.1f} min)")
