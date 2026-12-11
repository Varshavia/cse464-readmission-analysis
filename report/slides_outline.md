# Slides Outline: 5-Minute Presentation (7 slides)

*Target timing: about 40 s per slide (about 100 spoken words), 4 min 40 s in total. All figures are in `figures/`
(200 dpi PNG).*

---

## Slide 1: Predicting 30-day readmission of diabetic patients

- **Question:** can we predict 30-day readmission *at discharge*, and what drives the risk?
- About 1 in 11 diabetic patients in our data is readmitted within 30 days. These readmissions are costly, often
  preventable and financially penalised in the US.
- Hospitals have **limited follow-up capacity**, so they must decide whom to call first.
- **Goal:** a risk ranking that tells care teams where to focus.

**Figure:** none. Use one large statistic as the visual: **"1 in 11 readmitted within 30 days"**.

**Speaker notes (~40 s):**
When a diabetic patient leaves the hospital, roughly one in eleven comes back within thirty days. These readmissions
are expensive, many are preventable, and in the US hospitals are penalised for them. But a hospital cannot give
intensive follow-up to every patient: there are only so many nurses and phone calls. So our question is practical. At
the moment of discharge, can we predict who will be readmitted, and which factors drive that risk? If we can rank
patients by risk, the care team knows where to spend its limited follow-up capacity.

---

## Slide 2: Dataset: why it fits the question

- UCI *Diabetes 130-US Hospitals 1999–2008*: **101,766 encounters**, 50 attributes.
- Demographics, admission and discharge information, diagnoses (ICD-9), lab tests, 23 diabetes drugs, prior-year visits.
- **Everything is known at discharge**, which matches the moment of the decision.
- Target: readmitted < 30 days, a **rare class (9%)**.

**Figure:** `02_target_imbalance.png`

**Speaker notes (~40 s):**
We used the UCI dataset of about a hundred thousand hospital stays of diabetic patients from 130 US hospitals. Each
record has demographics, how the patient was admitted and discharged, up to three diagnoses, lab tests, twenty-three
diabetes medications and how often the patient was in hospital the year before. Crucially, all of this is known at
discharge, exactly when the decision is made. The outcome is readmission within thirty days. As the chart shows, only
nine percent of patients are positive. This imbalance shapes everything that follows, especially how we measure
success.

---

## Slide 3: Data preparation: cleaning without leakage

- 101,766 → **69,970 patients**: one record per patient (**first stay only**); removed expired/hospice discharges.
- Dropped `weight` (97% missing). Missing payer/specialty become an informative **"Unknown"** category.
- Features: ICD-9 codes → 9 disease groups; discharge/admission codes → categorical groups; prior-visit and medication
  counts.
- 80/20 stratified split **before EDA**; all imputation, scaling and encoding inside sklearn **Pipelines**.

**Figure:** `01_missing_values.png` (optionally with the row funnel from `results/cleaning_log.csv`:
101,766 → 71,515 → 69,970)

**Speaker notes (~40 s):**
Cleaning was mostly about avoiding leakage. Many patients appear several times, so we kept only each patient's first
stay. Otherwise the same person could be in both training and test, and the model would be tested on someone it had
already seen. We removed patients who died or went to hospice, because they cannot be readmitted. Weight was ninety-seven
percent missing, so we dropped it, while missing payer and specialty became an explicit "unknown" category. We grouped
hundreds of diagnosis codes into nine disease groups. Finally, we split the data before exploring it, and every
preprocessing step lives inside a pipeline.

---

## Slide 4: EDA: what drives readmission?

- **Prior inpatient stays:** 8% readmitted with none, **34% with 5 or more**.
- **Discharge destination:** home 7%, nursing facility 13%, **transfer/rehab 20%**.
- Older age raises the risk; diagnosis group, HbA1c and medications are weak signals.
- Every single feature is weak (best one: about 2% of the uncertainty), so we must **combine many signals**.

**Figure:** `04_rate_by_number_inpatient.png` and `08_rate_by_discharge.png` side by side (alternative:
`11_mutual_information.png`)

**Speaker notes (~40 s):**
Exploring the training data, two factors stand out. First, history: patients with no inpatient stay in the previous year
are readmitted eight percent of the time, while those with five or more stays reach thirty-four percent. Second, where
the patient goes at discharge: home is lowest at seven percent, and patients transferred to another hospital or to rehab
reach twenty percent. Age matters moderately. Diagnosis group, the HbA1c test and medication changes matter surprisingly
little. Importantly, every single variable is only weakly related to the outcome, so a useful model has to combine many
weak signals.

---

## Slide 5: Models, tuning and metrics

- Baseline **Dummy** vs **Logistic Regression**, **Random Forest**, **LightGBM**.
- RandomizedSearchCV, **stratified 5-fold CV**, class weighting, coarse-to-fine search ranges.
- **Primary metric: PR-AUC.** The Dummy is 91% accurate yet catches **0** readmissions. ROC-AUC is secondary.
- Decision threshold tuned on **out-of-fold training predictions**; the test set is used once.

**Figure:** `12_cv_search_results.png`

**Speaker notes (~40 s):**
We compared three models against a no-skill baseline: an interpretable logistic regression, a random forest and the
gradient-boosting library LightGBM. Each was tuned with randomized search and stratified five-fold cross-validation.
Why not accuracy? A model that always says "no readmission" is ninety-one percent accurate and useless. So our main
metric is the area under the precision-recall curve, which focuses on the rare positive class and whose no-skill level
is the nine percent prevalence. The chart shows every configuration we tried. The ensembles beat logistic regression,
and LightGBM was best. Thresholds were chosen on training data only.

---

## Slide 6: Results & insights

- **LightGBM: test PR-AUC 0.176** (95% CI 0.161–0.195), **2× the baseline (0.090)**; ROC-AUC 0.656.
- Significantly better than logistic regression (+0.016), **tied with Random Forest**. Test scores match CV, so there is
  no overfitting.
- **Top drivers:** discharge destination, prior inpatient stays, then payer, diagnosis and age. Logistic regression
  agrees.
- Performance is modest but realistic: social factors and post-discharge care are not in the data.

**Figure:** `13_pr_curves.png` (main) and `16_permutation_importance.png` (small, right)

**Speaker notes (~40 s):**
On the untouched test set, LightGBM reaches a PR-AUC of 0.176, twice the no-skill level, and its test score matches
cross-validation, so the model generalises. It clearly beats logistic regression and is statistically tied with random
forest; the confidence intervals overlap. Permutation importance answers the "why": discharge destination alone carries
about two-thirds of the model's skill, followed by prior inpatient stays, then payer, diagnosis and age. The linear model
points to the same drivers, which makes the finding robust. Absolute performance is modest, as is typical for
readmission prediction, because social factors and care after discharge are not recorded.

---

## Slide 7: Production value for decision-makers

- Flag the **top 10%** highest-risk patients and you **reach 25% of all readmissions**: **2.5×** better than random.
- **4.5 follow-up calls per future readmission reached**, against 11 without the model.
- Best use: target the **top 10–20%** of discharges for calls and medication reconciliation.
- Next steps: retrain on current local data, calibrate the probabilities, check fairness, then pilot.

**Figure:** `18_gains_and_lift.png`

**Speaker notes (~40 s):**
What does this mean for a hospital? Suppose the care team can call ten percent of discharged patients. If they call the
ten percent the model ranks highest, they reach a quarter of all future readmissions, two and a half times more than
calling patients at random. Put differently: one in four and a half calls reaches a patient who will come back, instead
of one in eleven. The value is concentrated at the top of the ranking, so the model is a prioritisation tool for scarce
resources. Before real use, it must be retrained on current local data, calibrated and checked for fairness, and then
tested in a pilot.
