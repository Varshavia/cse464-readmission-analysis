# Predicting 30-Day Hospital Readmission of Diabetic Patients

**CSE 464 Term Project: Report (draft)**
*All numbers are taken from `results/` and produced by `notebooks/readmission_analysis.ipynb` (random_state = 42).*

---

## 1. Introduction & motivation

Unplanned readmissions within 30 days of discharge are frequent, expensive and often preventable. In the United States
they are a nationally tracked quality indicator, and hospitals with excess readmissions are financially penalised.
Diabetic patients are a high-volume, high-risk group: diabetes complicates recovery from almost any acute illness.

Follow-up resources (phone calls, medication reconciliation, early clinic visits) are limited, so a hospital has to decide
**whom to prioritise at discharge**. This project asks:

> **Can we predict 30-day readmission at discharge time, and which factors drive the risk?**

We build an end-to-end, leakage-free workflow: cleaning, exploratory analysis, three tuned models plus a baseline, an
honest test evaluation and a decision-oriented analysis of how a hospital could use the model.

## 2. Dataset

We use the UCI *Diabetes 130-US Hospitals for Years 1999–2008* dataset (UCI id 296): **101,766 inpatient encounters**
of diabetic patients with **50 attributes**. These cover demographics (age bracket, gender, race), administrative data
(admission type and source, discharge disposition, payer, admitting specialty), the stay (length of stay, number of
lab tests, procedures, medications, diagnoses), up to three ICD-9 diagnosis codes, HbA1c and glucose test results, 23
diabetes medications with their dose changes, prior-year utilisation (outpatient, emergency and inpatient visits), and
the outcome `readmitted` (`<30`, `>30`, `NO`).

The dataset fits the question well: every feature is available **at discharge**, and it is large enough to train and
evaluate models on a rare outcome. The target is binary: `readmitted_30 = (readmitted == "<30")`.

## 3. Data preparation

Every step is logged in `results/cleaning_log.csv`. The main decisions:

| Step | Rows | Rationale |
|---|---|---|
| Raw data | 101,766 | Loaded via `ucimlrepo`, with a verified fallback to the official UCI zip. |
| `"?"` → NaN; drop `weight` | 101,766 | `weight` is 96.9% missing, so it cannot be imputed credibly. |
| Drop gender "Unknown/Invalid" | 101,763 | 3 invalid records. |
| **Keep first encounter per patient** | 71,515 | Repeat visits of one patient are not independent. If they were split across train and test, the model would be tested on patients it had already seen (**leakage**). |
| Remove expired/hospice discharges | **69,970** | These patients cannot be readmitted (dispositions 11, 13, 14, 19–21). |

Further decisions:
- `payer_code` and `medical_specialty` have missing values recoded as an explicit **"Unknown"** category, because the
  missingness may itself be informative. Specialties below 1% of encounters are grouped as "Other" (71 → 11 levels).
- Three constant medication columns and the two ID columns are dropped.
- A data-loading pitfall: pandas silently converts the dataset's `"None"` value (meaning "test not performed") in the
  HbA1c and glucose columns into NaN. We restore it as the category "Not measured".

**Feature engineering:**
- ICD-9 codes are grouped into 9 disease chapters (Circulatory, Respiratory, Digestive, Diabetes, Injury,
  Musculoskeletal, Genitourinary, Neoplasms, Other).
- Age brackets become ordinal midpoints.
- `total_prior_visits` sums the three prior-visit counts.
- `n_med_changes` counts dose changes and `n_meds_active` counts active diabetes drugs.
- The admission-type, admission-source and discharge-disposition codes are mapped to a few meaningful **categorical**
  groups, because they are codes, not quantities. "Left AMA" is kept as its own discharge group.

The final dataset has **69,970 patients × 46 features** (12 numeric, 34 categorical), and the **positive rate is 8.97%**.

The data are split **80/20, stratified** (55,976 training / 13,994 test patients) **before** any exploration. All EDA,
tuning and threshold selection use the training set only.

## 4. Exploratory data analysis (training set)

- **Imbalance:** only 9.0% of patients are readmitted within 30 days, so a model that always predicts "no" is 91%
  accurate. This shapes the metric choice (Section 5).
- **Prior inpatient admissions show the strongest gradient:** the readmission rate is 8.1% with none, 13.2% with one,
  17.4% with two and **34% with five or more** (`figures/04_rate_by_number_inpatient.png`).
- **Discharge destination:** home 6.9%, skilled nursing or long-term care 13.1%, **transfer to another hospital or rehab
  20.1%** (`figures/08_rate_by_discharge.png`). Destination is a marker of frailty and severity.
- **Age:** about 7% between 20 and 60, rising to 10.9% at 80–90.
- **Weak factors:** primary diagnosis group (7.4–10.5%), HbA1c (not measured in 82% of patients; rate almost flat) and
  insulin dose changes (+2 percentage points).
- **Correlations** (Spearman) are weak: the strongest correlation of any numeric feature with the target is 0.085. The
  only strong correlations between features come from the engineered sum `total_prior_visits`.
- **Outliers (IQR rule)** were detected but **kept**. For count features that are mostly zero, every non-zero value is
  flagged as an outlier. The values are clinically plausible, and the flagged patients are more often readmitted
  (15.4% vs 8.1% for prior inpatient stays).
- **Mutual information.** We used a discrete estimator with a shuffled-target chance correction, because sklearn's
  default estimator is unreliable for tied integer counts. The ranking is discharge group, prior inpatient visits, total
  prior visits, length of stay and age. Even the best single feature explains only about 2% of the target's uncertainty,
  so a model has to **combine many weak signals**.

## 5. Methods

**Preprocessing.** All preprocessing sits **inside an sklearn `Pipeline`**, so it is refitted on each training fold and
never sees validation or test data:
- numeric features: median imputation, then standardisation;
- categorical features: most-frequent imputation, then one-hot encoding with `handle_unknown="ignore"` and
  `min_frequency=0.005` (152 columns in total).

**Models:**
- *Dummy* (predicts the prevalence; no-skill baseline);
- *Logistic Regression* (`class_weight="balanced"`, liblinear; tuned `C`, `penalty`);
- *Random Forest* (`class_weight="balanced_subsample"`, `max_samples=0.5`; tuned `n_estimators`, `max_depth`,
  `min_samples_leaf`, `max_features`);
- *LightGBM* (tuned `n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`,
  `colsample_bytree`, `reg_lambda`, `scale_pos_weight`).

**Tuning.** We used `RandomizedSearchCV` with stratified 5-fold CV (shuffled, seed 42), scoring = average precision,
and 8 / 6 / 15 sampled configurations for LR / RF / LightGBM. The budget is sized for a 20-minute free-Colab run. Search
ranges were narrowed coarse-to-fine after a wider pilot search that also used training-set CV only. The library
versions (scikit-learn 1.7.2, LightGBM 4.6.0) are pinned for exact reproducibility.

**Metrics and their justification:**
- **PR-AUC (average precision) is the primary metric.** It focuses on the rare positive class, needs no threshold, and
  its no-skill baseline equals the prevalence (0.09). Accuracy is unusable here: the Dummy reaches 91.0% accuracy with
  0% recall, and LightGBM at the default 0.5 threshold is *less* accurate (90.6%) while ranking patients twice as well.
- **ROC-AUC is secondary.** It is the standard metric in the literature, but it can look optimistic when 91% of cases
  are negative.
- **Precision, recall and F1** are reported at an explicit decision threshold.

**Thresholds** were chosen on **out-of-fold predictions on the training set** (`cross_val_predict`), never on test.
The primary policy maximises F1; a secondary policy requires recall ≥ 0.60. The best model was chosen **by CV before
looking at the test set**.

## 6. Results

**Cross-validation (training set):**

| Model | CV PR-AUC | CV ROC-AUC | Best configuration |
|---|---|---|---|
| Dummy | 0.090 | 0.500 | prior |
| Logistic Regression | 0.162 ± 0.006 | 0.647 | C = 0.063, L1 |
| Random Forest | 0.172 ± 0.007 | 0.655 | 182 trees, unlimited depth, min_samples_leaf = 20, max_features = sqrt |
| **LightGBM** | **0.177 ± 0.006** | **0.660** | 376 trees, lr = 0.010, 47 leaves, min_child_samples = 237, subsample = 0.60, colsample = 0.86, λ = 0.023, scale_pos_weight = 3.2 |

**Test set (used once), `results/model_comparison.csv`:**

| Model | PR-AUC (95% CI) | ROC-AUC (95% CI) | Precision | Recall | F1 | Flagged |
|---|---|---|---|---|---|---|
| Dummy | 0.090 | 0.500 | 0.090 | 1.000 | 0.165 | 100% |
| Logistic Regression | 0.160 (0.147–0.177) | 0.646 (0.632–0.663) | 0.162 | 0.399 | 0.231 | 22.1% |
| Random Forest | 0.173 (0.158–0.192) | 0.652 (0.636–0.669) | 0.170 | 0.410 | 0.241 | 21.6% |
| **LightGBM** | **0.176 (0.161–0.195)** | **0.656 (0.640–0.673)** | 0.194 | 0.335 | **0.246** | 15.5% |

*Precision, recall and F1 are measured at each model's max-F1 threshold, chosen on out-of-fold predictions.*

- **Test scores match CV for every model,** so the tuning did not overfit.
- **LightGBM roughly doubles the no-skill PR-AUC** and is significantly better than logistic regression (paired
  bootstrap Δ = +0.016, 95% CI 0.008–0.025). It is **statistically tied with Random Forest** (Δ = +0.003, CI −0.004 to
  +0.010).
- **Most of the advantage over logistic regression appears among the highest-risk patients.** At 10% recall, precision
  is 29% for LightGBM vs 23% for LR (`figures/13_pr_curves.png`).
- **At its max-F1 threshold**, LightGBM catches 420 of 1,255 readmissions with about 4 false alarms per true positive
  (`figures/15_confusion_matrix.png`).
- **Requiring 60% recall instead** means flagging about 40% of all patients at 13% precision.

**Drivers of risk.** Permutation importance on the test set (`figures/16_permutation_importance.png`) is dominated by
**discharge destination**: shuffling it removes about two-thirds of the model's gain over the baseline. **Prior
inpatient admissions** come second, followed by payer, primary diagnosis, age and number of diagnoses. Medications and
HbA1c add almost nothing. The logistic regression coefficients confirm the same drivers:
- discharge to another hospital or rehab: odds ratio ≈ 2.4;
- discharge to a nursing or long-term care facility: ≈ 1.4;
- prior inpatient stays: ≈ 1.2 per SD;
- discharge home: ≈ 0.76.

## 7. Production value

A hospital cannot follow up intensively with everyone, so the useful question is how many readmissions it reaches with a
given capacity (`results/topk_capture.csv`, `figures/18_gains_and_lift.png`):

| Patients flagged (highest risk) | Readmissions reached | Precision | Lift vs random | Follow-ups per readmission found |
|---|---|---|---|---|
| Top 5% | 15.3% | 27.4% | 3.1× | 3.6 |
| **Top 10%** | **24.9%** | **22.3%** | **2.5×** | **4.5** (random: 10.9) |
| Top 20% | 39.8% | 17.9% | 2.0× | 5.6 |

With the same follow-up capacity, the model reaches **2.5× more future readmissions than random selection**. The value is
concentrated in the top deciles (decile lift 2.5×, 1.5×, then about 1×). The model therefore suits programmes that target
the top 10–20% of discharges. It is a **prioritisation tool**, not a replacement for good discharge care for every
patient: about 75% of readmissions fall outside the top 10%.

## 8. Limitations

- **Data age and setting.** The data come from 1999–2008, from 130 US hospitals. Coding (ICD-9 → ICD-10) and readmission
  policy have changed since, so the model must be retrained and validated on current local data.
- **Observational data.** The drivers are associations, not causes: discharge to a facility *marks* frailty, it does not
  cause readmission.
- **Calibration.** Class weighting distorts the scores, and none of the models is calibrated. The scores are rankings,
  not probabilities, until they are calibrated (for example with isotonic regression on held-out data).
- **Missing predictors.** There are no social factors, vital signs, detailed lab values or post-discharge data. This
  limits discrimination (ROC-AUC ≈ 0.66), consistent with the literature on administrative readmission models.
- **Labels.** Readmissions to other hospitals may be unrecorded.
- **Scope.** The model covers first encounters only.
- **Fairness.** Performance across race, gender and payer groups was not evaluated.
- **Validation.** We used a single random split, with no temporal or external validation (the data have no dates or
  hospital IDs).

## 9. Reproducibility

- **Notebook:** `notebooks/readmission_analysis.ipynb`, self-contained, with no local files required.
  It runs top to bottom with **Runtime → Run all** on a fresh free Colab runtime:
  [Open in Colab](https://colab.research.google.com/github/Varshavia/cse464-readmission-analysis/blob/main/notebooks/readmission_analysis.ipynb)
  *(the link works once the repository is pushed and public)*.
- **Determinism:** `random_state = 42` is used everywhere, and scikit-learn 1.7.2, LightGBM 4.6.0 and ucimlrepo 0.0.7
  are pinned by the first cell. Results were identical with 2 and 12 parallel workers.
- **Runtime:** a full run takes **about 20 minutes on a free Colab CPU** (measured), almost all of it in the
  hyperparameter tuning (Section 7). All outputs are saved in the notebook, so it can be read without re-running.
- **Outputs:** all figures (`figures/`, 200 dpi) and tables (`results/`) are regenerated by the notebook.
