# Final Research Audit and Remaining Analysis — Rheumatoid Arthritis Classification Project

**Audit & Publication-Readiness Date**: 2026-12-03  
**Dataset**: Diagnosis of Rheumatic and Autoimmune Diseases Dataset (`N = 12,085` anonymized records from Iraq, `2019–2024`; Mahdi et al., *Data in Brief* 2025, `DOI: 10.1016/j.dib.2025.111623`; Harvard Dataverse `DOI: 10.7910/DVN/VM4OR3`)  
**Reporting Framework**: Aligned with **TRIPOD+AI** (*BMJ* 2024;385:e078378, `DOI: 10.1136/bmj-2023-078378`)

---

## 1. Existing Analyses Reviewed (Preserved Intact)

All original datasets, frozen partitions, baseline models, original prediction CSVs, and pre-audit reports were audited and preserved without modification or deletion:
- **Raw & Engineered Datasets**: `data/raw/Rheumatic and Autoimmune Disease Dataset.xlsx` (`12,085 × 15`), `data/processed/ra_engineered_dataset.csv` (`12,085 × 17`), and frozen stratified splits `data/splits/train.csv` (`9,668` records; `2,278` RA [`23.56%`]) and `data/splits/test.csv` (`2,417` records; `570` RA [`23.58%`], `1,847` Non-RA [`76.42%`]).
- **Four Original Baseline Models (`models/{ann,xgboost,logistic_regression,random_forest}/`)**: Verified zero overlap across Sub-Train (`7,734`), Validation (`1,934`), and Test (`2,417`) partitions; verified exclusion of `Disease` and `patient_row_id` from all input matrices `X`; verified reload reproducibility (`max |reloaded − stored| < 10^{-5}`).
- **Existing 16-Run Ablation, SHAP/Permutation Explainability, Clinical Thresholds, and Pre-Audit Reports**: Preserved intact in `experiments/{baseline,remove_rf_anti_ccp,remove_esr_crp,remove_all_four}/`, `explainability/`, `results/{csv,excel,figures}/`, and `reports/archive_pre_audit/` for full side-by-side comparison.

---

## 2. New Analyses Performed (Saved in Dedicated Directories)

1. **Single-Framework ANN Standardization Across All 4 Configurations** (`experiments/ann_standardized/`, `models/ann_standardized/`, `src/audit_phase1_ann_consistency.py`, `reports/audit_01_ann_framework_consistency.md`).
2. **Inferential Statistical Validation of All 12 Biomarker-Ablation Contrasts** (`statistical_validation/ablation_stats/`, `src/audit_phase2_ablation_statistics.py`, `reports/audit_02_ablation_statistical_validation.md`).
3. **Comprehensive Probability Calibration & Validation-Only Platt/Isotonic Recalibration** (`calibration/`, `src/audit_phase3_calibration.py`, `reports/audit_03_probability_calibration_report.md`).
4. **Exploratory Decision Curve Analysis (DCA)** (`decision_curve_analysis/`, `src/audit_phase4_decision_curve.py`, `reports/audit_04_decision_curve_analysis_report.md`).
5. **Subgroup & Differential Cohort 95% Uncertainty Intervals & Contrasts** (`statistical_validation/subgroup_uncertainty/`, `src/audit_phase5_subgroup_uncertainty.py`, `reports/audit_05_subgroup_uncertainty_report.md`).
6. **Terminology, Literature Novelty, Incorporation Bias, and Synchronized Master Outputs** (`reports/audit_06_terminology_audit_report.md`, `reports/audit_07_literature_and_novelty_review.md`, `reports/audit_08_incorporation_bias_and_limitations.md`, `results/updated_csv/`, `results/updated_excel/00_Updated_Master_Research_Tables.xlsx`, `results/updated_figures/`).

---

## 3. ANN Framework Consistency Audit Findings

- **Inconsistency Identified**: The original baseline ANN (`models/ann/`) was trained in TensorFlow `2.21.0` / Keras `3.15.0` (`Candidate A Compact: 32 -> Dropout(0.20) -> 16 -> 1`), whereas `tensorflow` is not installed in the current Python `3.13` environment (`torch 2.15.0+cpu` and `keras 3.15.1` are installed), causing the initial ablation ANNs (`Experiments B–D`) to be trained in PyTorch while `Experiment A` used TensorFlow predictions.
- **Standardization Executed**: All four ANN configurations (`Full Features`, `Without RF + Anti-CCP`, `Without ESR + CRP`, `Without All Four`) were trained from scratch under **one identical deterministic single-threaded PyTorch `2.15.0+cpu` implementation** using the exact `Candidate A Compact` (`32 -> Dropout(0.20) -> 16 -> 1`, unweighted) architecture, identical `SimpleImputer('median') + StandardScaler()` + `'Missing'/OneHotEncoder` preprocessing fitted strictly on `X_train_sub` (`7,734` rows), `Adam(lr=0.001)`, `batch_size=32`, `EarlyStopping(patience=15, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=5)`, and `seed=42`.
- **Quantitative Comparison on Full Features (`N = 2,417`)**:
  - **Preserved TensorFlow/Keras Baseline ANN**: Best Epoch `14`, `Acc = 0.9201`, `Prec = 0.8055`, `Rec = 0.8719`, `F1 = 0.8374`, `ROC-AUC = 0.9768`, `PR-AUC = 0.9252`, `Spec = 0.9350`.
  - **Standardized PyTorch Baseline ANN**: Best Epoch `14`, `Acc = 0.9235`, `Prec = 0.8192`, `Rec = 0.8667`, `F1 = 0.8423`, `ROC-AUC = 0.9778`, `PR-AUC = 0.9288`, `Spec = 0.9410`.
  - **Equivalence Tests**: Test probability `Pearson r = 0.9892`; paired DeLong `ΔROC-AUC = +0.00107` (`95% CI [-0.00048, +0.00262]`, `Z = 1.357`, `p = 0.1746`); paired McNemar (`37` vs. `29` discordant records, exact `p = 0.3891`).
  - **Standardized PyTorch ANN Across All 4 Ablation Configs (`t = 0.50`)**:
    - `Full Features` (Ep 14): `Acc = 0.9235`, `Rec = 0.8667`, `F1 = 0.8423`, `ROC-AUC = 0.9778`, `PR-AUC = 0.9288`, `Spec = 0.9410`
    - `Without ESR + CRP` (Ep 26): `Acc = 0.8833`, `Rec = 0.7632`, `F1 = 0.7552`, `ROC-AUC = 0.9505`, `PR-AUC = 0.8442`, `Spec = 0.9204`
    - `Without RF + Anti-CCP` (Ep 12): `Acc = 0.8051`, `Rec = 0.3632`, `F1 = 0.4678`, `ROC-AUC = 0.8391`, `PR-AUC = 0.5981`, `Spec = 0.9415`
    - `Without All Four` (Ep 17): `Acc = 0.7646`, `Rec = 0.0544`, `F1 = 0.0983`, `ROC-AUC = 0.6768`, `PR-AUC = 0.3851`, `Spec = 0.9838`
  - All updated cross-model and ablation analyses use the **Standardized PyTorch ANN** exclusively so zero framework mixing occurs, while preserving original TensorFlow results for audit transparency.

### Updated Four-Model Baseline Performance Summary (`N = 2,417` Internal Held-Out Test Split, `t = 0.50`)

| Model | Accuracy (95% CI) | Precision | Recall / Sens. | Specificity | F1-Score | ROC-AUC (95% CI) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **`0.9338`** `[0.9239, 0.9437]` | `0.8173` | `0.9263` | `0.9361` | **`0.8684`** | **`0.9850`** `[0.9814, 0.9882]` | **`0.9511`** |
| **Random Forest** | `0.9309` `[0.9206, 0.9411]` | `0.7994` | **`0.9439`** | `0.9269` | `0.8656` | `0.9841` `[0.9803, 0.9875]` | `0.9487` |
| **ANN (Std PyTorch)** | `0.9235` `[0.9127, 0.9342]` | **`0.8192`** | `0.8667` | **`0.9410`** | `0.8423` | `0.9778` `[0.9730, 0.9822]` | `0.9288` |
| *ANN (Orig TF/Keras, preserved)* | *`0.9201`* *`[0.9094, 0.9309]`* | *`0.8055`* | *`0.8719`* | *`0.9350`* | *`0.8374`* | *`0.9768`* *`[0.9718, 0.9814]`* | *`0.9252`* |
| **Logistic Regression** | `0.8982` `[0.8858, 0.9094]` | `0.7978` | `0.7614` | `0.9404` | `0.7792` | `0.9582` `[0.9507, 0.9653]` | `0.8621` |

*Pairwise Baseline Contrasts (Holm-Bonferroni across 6 pairs)*: XGBoost vs. Random Forest `ΔROC-AUC = +0.0009` (`p_Holm = 0.3066`, NS; McNemar `p_Holm = 0.3698`, NS); XGBoost & Random Forest > ANN (`p_Holm < 1e-6`); all nonlinear models > Logistic Regression (`p_Holm < 1e-12`).

---

## 4. Biomarker Ablation Statistical Test Results (`N = 2,417`, Primary Standard `0.50` Threshold)

Using `2,000` class-stratified record-level paired bootstrap resamples (`570` RA, `1,847` Non-RA per iteration), paired DeLong tests (normal-approximation p-values), paired McNemar exact binomial tests, and Holm-Bonferroni correction across all 12 contrasts:

| Model | Ablation vs. Full Baseline | Δ Accuracy (pp, 95% CI) | Δ Recall (pp, 95% CI) | Δ ROC-AUC (pp, 95% CI) | Δ PR-AUC (pp, 95% CI) | Paired DeLong `p_Holm` | McNemar `p_Holm` (`0.50`) | Statistically Supported? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ANN** | Without RF + Anti-CCP | `-11.83 [-13.28, -10.38]` | `-50.35 [-54.74, -45.79]` | `-13.87 [-15.36, -12.47]` | `-33.08 [-36.51, -29.44]` | `1.59e-74` | `4.25e-39` | **Yes** |
| **XGBoost** | Without RF + Anti-CCP | `-10.05 [-11.38, -8.69]` | `-51.93 [-55.96, -47.72]` | `-11.47 [-12.87, -10.09]` | `-24.54 [-27.33, -21.76]` | `1.85e-61` | `3.63e-29` | **Yes** |
| **Logistic Regression** | Without RF + Anti-CCP | `-13.74 [-15.31, -12.16]` | `-50.88 [-55.09, -46.32]` | `-14.87 [-16.52, -13.29]` | `-39.29 [-42.70, -35.48]` | `2.07e-79` | `1.60e-50` | **Yes** |
| **Random Forest** | Without RF + Anti-CCP | `-10.30 [-11.67, -8.94]` | `-52.63 [-56.84, -48.60]` | `-11.40 [-12.86, -10.06]` | `-25.85 [-28.91, -22.85]` | `5.75e-60` | `1.56e-27` | **Yes** |
| **ANN** | Without ESR + CRP | `-4.01 [-5.09, -2.98]` | `-10.35 [-13.68, -7.02]` | `-2.74 [-3.30, -2.17]` | `-8.46 [-10.21, -6.70]` | `1.12e-20` | `3.72e-11` | **Yes** |
| **XGBoost** | Without ESR + CRP | `-3.48 [-4.43, -2.52]` | `-9.82 [-12.81, -7.02]` | `-2.20 [-2.68, -1.75]` | `-7.55 [-9.22, -6.02]` | `5.53e-20` | `3.72e-11` | **Yes** |
| **Logistic Regression** | Without ESR + CRP | `-3.93 [-5.05, -2.81]` | `-15.44 [-18.95, -11.93]` | `-3.80 [-4.56, -3.12]` | `-11.04 [-13.24, -8.88]` | `1.73e-24` | `5.72e-11` | **Yes** |
| **Random Forest** | Without ESR + CRP | `-3.48 [-4.43, -2.52]` | `-11.75 [-14.74, -8.77]` | `-2.20 [-2.65, -1.76]` | `-7.11 [-8.60, -5.67]` | `1.41e-21` | `3.72e-11` | **Yes** |
| **ANN** | Without All Four | `-15.89 [-17.00, -14.77]` | `-81.23 [-84.56, -77.72]` | `-30.10 [-32.55, -27.77]` | `-54.38 [-57.37, -50.82]` | `5.15e-139` | `5.55e-58` | **Yes** |
| **XGBoost** | Without All Four | `-16.47 [-17.58, -15.35]` | `-86.49 [-89.47, -83.51]` | `-29.62 [-32.00, -27.32]` | `-55.00 [-58.06, -51.34]` | `1.61e-136` | `3.66e-59` | **Yes** |
| **Logistic Regression** | Without All Four | `-13.32 [-14.65, -12.04]` | `-71.23 [-75.09, -67.37]` | `-29.62 [-32.13, -27.28]` | `-49.56 [-52.95, -45.79]` | `3.17e-131` | `5.43e-45` | **Yes** |
| **Random Forest** | Without All Four | `-16.67 [-17.71, -15.64]` | `-94.39 [-96.14, -92.28]` | `-28.21 [-30.62, -25.97]` | `-54.85 [-57.81, -51.19]` | `4.97e-130` | `8.22e-57` | **Yes** |

---

## 5. Probability Calibration Results (`N = 2,417` Test Records; Post-Hoc Fitted Strictly on `N = 1,934` Validation Records)

| Model | Variant | Brier Score | Log Loss | ECE-10 (Uniform) | ECE-10 (Adaptive) | Cox CITL Intercept | Cox Calibration Slope |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | Uncalibrated | **`0.0408`** | `0.1228` | `0.0102` | `0.0071` | `+0.0186` | `1.2762` |
| **XGBoost** | Platt (Val-Fitted) | `0.0409` | **`0.1209`** | `0.0131` | `0.0027` | `-0.0104` | `1.0518` |
| **XGBoost** | Isotonic (Val-Fitted) | `0.0419` | `0.1636` | `0.0123` | `0.0046` | `+0.0029` | `0.5116` |
| **Random Forest** | Uncalibrated | `0.0437` | `0.1326` | `0.0175` | `0.0175` | `-0.0280` | `1.6943` |
| **Random Forest** | Platt (Val-Fitted) | **`0.0426`** | **`0.1257`** | **`0.0096`** | **`0.0023`** | **`+0.0031`** | **`1.0814`** |
| **Random Forest** | Isotonic (Val-Fitted) | `0.0431` | `0.1438` | `0.0085` | `0.0073` | `-0.0283` | `0.6663` |
| **ANN (Std PyTorch)** | Uncalibrated | `0.0512` | `0.1546` | **`0.0059`** | `0.0043` | `+0.0793` | `1.0504` |
| **ANN (Std PyTorch)** | Platt (Val-Fitted) | `0.0512` | `0.1544` | `0.0075` | `0.0035` | `+0.0649` | `1.0233` |
| **ANN (Orig TF/Keras)** | Uncalibrated | `0.0528` | `0.1590` | `0.0111` | `0.0073` | `-0.0455` | `0.9286` |
| **Logistic Regression** | Uncalibrated | `0.0704` | `0.2232` | `0.0175` | `0.0172` | `+0.0586` | **`1.0003`** |
| **Logistic Regression** | Platt (Val-Fitted) | `0.0704` | `0.2233` | `0.0188` | `0.0174` | `+0.0630` | `1.0107` |

- **Key Finding**: Validation-fitted **Platt scaling** genuinely improves **Random Forest** across all metrics (`Brier: 0.0437 -> 0.0426`, `Log Loss: 0.1326 -> 0.1257`, `ECE-10 Uniform: 0.0175 -> 0.0096`, `Slope: 1.6943 -> 1.0814`), correcting bagged-tree probability compression, while **isotonic regression** overfits step boundaries (`Log Loss` worsens across all models).

---

## 6. Exploratory Decision Curve Analysis Results (`N = 2,417`)

- Evaluated across $p_t \in [0.01, 0.85]$ with primary clinical triage focus on **$[0.05, 0.60]$**:
  - At $p_t = 0.10$ (`NB_Treat_All = 0.1509`): **XGBoost `0.2276`**, **Random Forest `0.2252`**, **ANN `0.2220`**, **Logistic Regression `0.2115`**.
  - At $p_t = 0.30$ (`NB_Treat_All = -0.0917`): **XGBoost `0.2050`**, **Random Forest `0.2010`**, **ANN `0.1935`**, **Logistic Regression `0.1750`**.
  - At $p_t = 0.50$ (`NB_Treat_All = -0.5283`): **XGBoost `0.1696`**, **Random Forest `0.1667`**, **ANN `0.1593`**, **Logistic Regression `0.1341`**.
- *Strict Boundary*: Positive retrospective net benefit reflects alignment with archive labels at `23.58%` specialty prevalence and **does not establish real-world clinical utility**.

---

## 7. Subgroup & Differential Cohort Confidence Intervals (`N = 2,417`, Threshold `0.50`)

- **Sex (`Female n=1,193` vs. `Male n=1,224`)**: Unpaired DeLong ROC-AUC contrasts show `p = 0.2775–0.9468` (e.g., XGBoost `0.9850 [0.9799, 0.9894]` vs. `0.9853 [0.9800, 0.9895]`); no statistically supported sex-based ROC-AUC difference detected within available sample sizes, without claiming broader demographic fairness.
- **Age (`20–39 n=794`, `40–59 n=816`, `60–80 n=807`)**: Unpaired `60–80 vs. 40–59` DeLong contrasts yield `p = 0.0877–0.3805`, though specificity in `60–80` is slightly lower (`XGBoost: 0.908 [0.883, 0.928]` vs. `0.949 [0.928, 0.963]` in `40–59`).
- **Missingness (`Low 0–1 n=472`, `Moderate 2–3 n=1,253`, `High 4+ n=692`)**: High missingness yields borderline ROC-AUC attenuation (`ΔAUC = -0.0103` to `-0.0227`, `p = 0.0537–0.0615`) and a non-overlapping Wilson 95% CI sensitivity collapse in Logistic Regression (`0.886 [0.811, 0.933]` down to `0.649 [0.575, 0.717]`), whereas XGBoost (`0.933 -> 0.906`) and Random Forest (`0.981 -> 0.906`) retain >90% sensitivity.
- **Non-RA Cohorts (95% Wilson Specificity CIs)**: Normal (`n=310`: `0.9968–1.0000`), SLE (`n=270`: `0.9926–1.0000`), Sjögren's (`n=384`: `0.9870–1.0000`), Psoriatic (`n=350`: `0.9543–1.0000`), Reactive Arthritis (`n=101`: `0.8515–0.9109`), and **Ankylosing Spondylitis (`n=432`: `0.7269 [0.6830, 0.7667]` RF to `0.8241 [0.7854, 0.8571]` LR)**.

---

## 8. Literature and Research Novelty Comparison

- **Mahdi et al. (2025a, *Data in Brief*, `10.1016/j.dib.2025.111623`)**: Released the `12,085`-record Iraqi dataset (`1` hospital + `3` labs, `2019–2024`).
- **Mahdi et al. (2025b, *PeerJ Comput. Sci.*, `10.7717/peerj-cs.3096`)**: 7-class multiclass benchmark (12 models, mean/mode imputation, class balancing, FDOSM fuzzy ranking, LIME/SHAP; Gradient Boosting `86.89%`).
- **Elmesiry et al. (2025/2026, *BMC Rheumatology*, `10.1186/s41927-025-00607-7`)**: 7-class multiclass diagnostic-assignment study on the same `12,085` records (`2,417` test split; RF, LightGBM, XGBoost `85.48%`, CatBoost, TabNet; MICE + 4 engineered features; SHAP + Brier/ECE calibration; noted AS-as-RA errors).
- **Genuine Distinction of Present Study**: Does *not* claim dataset, ML, or SHAP novelty; specifically contributes **(a)** a focused binary RA-vs-Non-RA **16-run retrained biomarker-removal ablation study** (`No RF+Anti-CCP`, `No ESR+CRP`, `No All 4`), **(b)** paired DeLong/McNemar/Holm-Bonferroni inferential testing of both baseline and ablation effects, and **(c)** within-split missingness-preserving preprocessing, Cox calibration slope/intercept + validation-fitted Platt/isotonic recalibration, exploratory DCA, and TRIPOD+AI (`10.1136/bmj-2023-078378`) reporting.

---

## 9. Methodological & Terminology Corrections Applied

1. **ANN Framework Unification**: Eliminated TensorFlow-vs-PyTorch mixing in all updated baseline and ablation analyses while preserving original TensorFlow artifacts intact.
2. **`record-level` vs. `patient-level`**: Replaced *"patient-level paired bootstrap"* with **"record-level stratified paired bootstrap"** because `patient_row_id` is positional and lacks hospital MRNs to verify unique patients.
3. **Paired DeLong Terminology**: Replaced *"exact DeLong test"* with **"paired DeLong test (asymptotic normal-approximation two-sided p-value)"**.
4. **Split Terminology**: Standardized *"internal held-out stratified test split (`N = 2,417` records)"* rather than *"independent test cohort"*.
5. **Incorporation Bias Explicit Framing**: Added dedicated incorporation/circularity bias analysis acknowledging that `RF`, `Anti-CCP`, `ESR`, and `CRP` likely guided clinicians' original recorded diagnoses.

---

## 10. Remaining Unresolved Limitations (Impossible Without External Clinical Data)

1. **Incorporation / Circularity Bias**: Cannot be eliminated without an external cohort adjudicated via synovial biopsy/imaging/longitudinal follow-up independent of baseline serology.
2. **Absence of Indian or Multi-Center External Validation**: Dataset originates solely from Iraq (`2019–2024`); cross-population performance in Indian or international clinics cannot be verified without external clinical data.
3. **Potential Repeat Encounters**: Anonymized workbook lacks patient MRNs; longitudinal repeat visits cannot be audited or cluster-deduplicated.
4. **Missing Clinical Modalities & Selective Missingness**: `96.26%` incomplete full-panel rate; physical joint counts (`28/68-joint`), symptom duration, and joint imaging (ultrasound/X-ray) are absent.
5. **Scope Restriction**: Supports retrospective diagnostic-pattern research only; **cannot** predict prospective pre-clinical RA onset or serve as an autonomous diagnostic tool.

---

## 11. Updated Manuscript, Report, Table, and Figure Inventory

- **Updated TRIPOD+AI Manuscript**: `RA_Project/reports/RA_Classification_Research_Paper.md` (pre-audit version preserved at `RA_Project/reports/archive_pre_audit/RA_Classification_Research_Paper.md`)
- **Audit Phase Reports (`01–08`)**:
  - `RA_Project/reports/audit_01_ann_framework_consistency.md`
  - `RA_Project/reports/audit_02_ablation_statistical_validation.md`
  - `RA_Project/reports/audit_03_probability_calibration_report.md`
  - `RA_Project/reports/audit_04_decision_curve_analysis_report.md`
  - `RA_Project/reports/audit_05_subgroup_uncertainty_report.md`
  - `RA_Project/reports/audit_06_terminology_audit_report.md`
  - `RA_Project/reports/audit_07_literature_and_novelty_review.md`
  - `RA_Project/reports/audit_08_incorporation_bias_and_limitations.md`
- **Updated Master Tables & Figures**:
  - `RA_Project/results/updated_excel/00_Updated_Master_Research_Tables.xlsx` (11-sheet consolidated workbook)
  - `RA_Project/results/updated_csv/` (`04_updated_baseline_model_comparison.csv`, `05_updated_blood_marker_ablation_16runs.csv`, `06_updated_ablation_degradation_pp.csv`, `ablation_statistical_comparison_summary.csv`, `probability_calibration_metrics.csv`, `decision_curve_analysis.csv`, `subgroup_metrics_with_95ci.csv`, `non_ra_cohort_specificity_with_95ci.csv`)
  - `RA_Project/results/updated_figures/` (`ablation_statistical_forest_plot.png`, `reliability_diagrams_4models.png`, `decision_curve_analysis.png`, `subgroup_uncertainty_95ci.png`, `09_updated_ablation_degradation_heatmap.png`, `15_updated_record_level_bootstrap_95ci.png`)

---

## 12. Checklist of Completed vs. Pending (External-Data-Dependent) Tasks

- [x] **Phase 1**: Audited TensorFlow vs. PyTorch ANN discrepancy; standardized all 4 ANN configs in deterministic PyTorch `2.15.0+cpu` while preserving original TensorFlow artifacts intact.
- [x] **Phase 2**: Executed `2,000`-iteration class-stratified record-level paired bootstrap 95% CIs, paired DeLong tests, paired McNemar tests (`0.50` primary, validation-tuned secondary), and Holm-Bonferroni corrections across all 12 biomarker-ablation contrasts.
- [x] **Phase 3**: Computed Brier, Log Loss, Uniform & Adaptive ECE-10, Cox CITL intercept, and Cox calibration slope; evaluated validation-fitted Platt scaling and isotonic regression on the untouched test split.
- [x] **Phase 4**: Executed exploratory Decision Curve Analysis (`p_t ∈ [0.01, 0.85]`, primary window `[0.05, 0.60]`) with cautious retrospective interpretation.
- [x] **Phase 5**: Computed 95% Wilson and stratified bootstrap CIs across Sex, Age, Missingness strata, and all six Non-RA cohorts, plus unpaired two-sample DeLong subgroup contrasts.
- [x] **Phase 6**: Audited and corrected `record-level` bootstrap, `patient_row_id` provenance, `paired DeLong test (normal-approximation p-value)`, and `internal held-out test split` terminology.
- [x] **Phase 7**: Integrated verified citations (`10.1016/j.dib.2025.111623`, `10.7717/peerj-cs.3096`, `10.1186/s41927-025-00607-7`, `10.1136/bmj-2023-078378`) and honest novelty comparison.
- [x] **Phase 8**: Documented incorporation/circularity bias, Iraqi dataset geography, absence of Indian external validation, repeat-encounter uncertainty, and task boundaries.
- [x] **Phase 9**: Updated TRIPOD+AI manuscript and synchronized tables/figures strictly from verified outputs while archiving pre-audit files.
- [x] **Phase 10**: Compiled final audit report, updated `README.md`, and verified numerical cross-consistency across artifacts and text.
- [ ] **Future External Clinical Work (Cannot Be Performed Without New Clinical Cohorts)**: Multi-center external validation on Indian/international patient-deduplicated EHR cohorts incorporating physical joint counts (`28/68-joint`), symptom duration, joint imaging, and longitudinal follow-up.
