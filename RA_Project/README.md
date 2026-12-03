# Machine Learning-Based Retrospective Classification of Rheumatoid Arthritis (RA) vs. Non-RA Using Clinical and Demographic Biomarkers

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dataset DOI](https://img.shields.io/badge/Harvard%20Dataverse-10.7910%2FDVN%2FVM4OR3-firebrick.svg)](https://doi.org/10.7910/DVN/VM4OR3)
[![Data Paper](https://img.shields.io/badge/Data%20in%20Brief-10.1016%2Fj.dib.2025.111623-informational.svg)](https://doi.org/10.1016/j.dib.2025.111623)
[![Reporting](https://img.shields.io/badge/Reporting-TRIPOD%2BAI%20Aligned-success.svg)](https://doi.org/10.1136/bmj-2023-078378)

A reproducible, explainable, calibrated, and statistically validated machine learning research repository investigating retrospective binary classification of recorded **Rheumatoid Arthritis (`Target_RA = 1`)** versus **Non-Rheumatoid Arthritis (`Target_RA = 0`)** diagnoses across `12,085` clinical laboratory records from Iraq (`2019–2024`).

---

## 1. Final Research Status & Completed Scope

- **Four Baseline Models**: **XGBoost**, **Random Forest**, **Artificial Neural Network (ANN — standardized in deterministic PyTorch `2.15.0+cpu` alongside preserved original TensorFlow `2.21.0` baseline artifacts)**, and **L2-Regularized Logistic Regression**.
- **16-Run Blood Marker Ablation Study**: Retrained from scratch across `Full Features (14)`, `Without RF + Anti-CCP (12)`, `Without ESR + CRP (12)`, and `Without All Four (10)`, validated via `2,000` class-stratified **record-level paired bootstrap** 95% CIs, **paired DeLong tests** (asymptotic normal-approximation p-values), and **paired McNemar exact binomial tests** with **Holm-Bonferroni** adjustment.
- **Probability Calibration & Validation-Only Recalibration**: Brier score, Log Loss, 10-bin Uniform & Adaptive ECE, Cox Calibration-in-the-Large (`CITL`) intercept & slope, plus validation-fitted (`N = 1,934`) Platt sigmoid scaling and isotonic regression evaluated on the untouched internal held-out test split (`N = 2,417`).
- **Exploratory Decision Curve Analysis (DCA)**: Net benefit and net unnecessary workups avoided across $p_t \in [0.01, 0.85]$ (primary triage window `[0.05, 0.60]`).
- **Explainability & Subgroup Uncertainty**: Global/local SHAP (`TreeSHAP`, `LinearSHAP`, `KernelSHAP`), 15-repeat permutation importance, RF Gini importance, and 95% Wilson/bootstrap subgroup uncertainty intervals across Sex, Age, Missingness burden, and all six Non-RA cohorts.
- **Interactive Research Dashboard (`dashboard/`)**: 7-section **Streamlit + Plotly** research dashboard featuring model comparisons (`0.50` and validation-selected thresholds), 16-run biomarker ablation statistics, SHAP/permutation explainability, reliability diagrams, persisted validation-fitted Platt-calibrated Random Forest probabilities, exploratory DCA, subgroup 95% CIs, and a stateless 14-feature prediction demonstration.
- **TRIPOD+AI Manuscript & Complete Audit Package**: `reports/RA_Classification_Research_Paper.md` and `FINAL_RESEARCH_AUDIT_AND_REMAINING_ANALYSIS.md`.

---

## 2. Dataset Provenance, Record-Level Split Separation & Key Caveats

<<<<<<< HEAD
- **Source**: `12,085` anonymized records collected from one hospital and three laboratories in Iraq (`2019–2024`; Mahdi et al., *Data in Brief* 2025, `DOI: 10.1016/j.dib.2025.111623`; Harvard Dataverse `DOI: 10.7910/DVN/VM4OR3`).
- **Target (`Target_RA`)**: `2,848` RA (`23.57%`) vs. `9,237` Non-RA (`76.43%`: Ankylosing Spondylitis `2,127`, Sjögren's `1,852`, Psoriatic Arthritis `1,783`, Normal `1,604`, SLE `1,355`, Reactive Arthritis `516`).
- **Record-Level Split Separation & Training-Only Preprocessing (`seed = 42`)**: Record-level separation between `train.csv` (`9,668` records: `7,734` Sub-Train / `1,934` Validation) and `test.csv` (`2,417` internal held-out test records: `570` RA, `1,847` Non-RA) was verified, and all preprocessing and post-hoc calibration transformations were fitted using training/validation data only. However, unique patient-level independence cannot be verified because genuine hospital patient identifiers (MRNs) are unavailable, and repeated encounters cannot be ruled out.
- **Strict Exclusions**: `Disease`, `Target_RA`, and positional surrogate key `patient_row_id` (not a hospital MRN) are strictly excluded from `X`.
=======
Four separate machine learning models will be developed in dedicated notebooks by assigned owners, ingesting the **exact same pre-split features and test cohort**:

| Notebook | Model Architecture | Assigned Owner | Target Artifact Path | Target Format |
| :--- | :--- | :--- | :--- | :--- |
| [`05_logistic_regression.ipynb`](file:///d:/PRJ%201%20Sem%205/RA_Project/notebooks/05_logistic_regression.ipynb) | Regularized Logistic Regression (L1/L2/ElasticNet) | **Teammate 1 (Ali Zamaan)** | `models/logistic_regression/` | `.joblib` |
| [`06_random_forest.ipynb`](file:///d:/PRJ%201%20Sem%205/RA_Project/notebooks/06_random_forest.ipynb) | Random Forest Ensemble | **Teammate 2 (Nakshtr Gupta)** | `models/random_forest/` | `.joblib` |
| [`07_xgboost.ipynb`](file:///d:/PRJ%201%20Sem%205/RA_Project/notebooks/07_xgboost.ipynb) | Extreme Gradient Boosting (XGBoost) | **Anjani Kumar** | `models/xgboost/` | `.joblib` / JSON |
| [`08_ann.ipynb`](file:///d:/PRJ%201%20Sem%205/RA_Project/notebooks/08_ann.ipynb) | Artificial Neural Network (MLP / Deep Feedforward) | **Anjani Kumar
** | `models/ann/` | `.keras` + `.joblib` |
| [`evaluation/model_comparison.ipynb`](file:///d:/PRJ%201%20Sem%205/RA_Project/evaluation/model_comparison.ipynb) | Multi-Model Benchmark & Evaluation | **All Team Members** | `evaluation/results/` | `.csv` / plots |
>>>>>>> 334e04c18a75e9c700f6357d38d6497556164e53

---

## 3. Summary of Verified Held-Out Test Performance (`N = 2,417`, Standard `0.50` Threshold)

| Model | Accuracy (95% CI) | Recall / Sens. (95% CI) | Specificity (95% CI) | F1-Score (95% CI) | ROC-AUC (95% CI) | PR-AUC | Uncal. Brier (Platt Brier) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | `0.9338 [0.9239, 0.9437]` | `0.9263 [0.9035, 0.9474]` | `0.9361 [0.9247, 0.9475]` | `0.8684 [0.8502, 0.8870]` | `0.9850 [0.9814, 0.9882]` | `0.9511` | `0.0408` (`0.0409`) |
| **Random Forest** | `0.9309 [0.9206, 0.9411]` | `0.9439 [0.9228, 0.9614]` | `0.9269 [0.9150, 0.9388]` | `0.8656 [0.8475, 0.8841]` | `0.9841 [0.9803, 0.9875]` | `0.9487` | `0.0437` (**`0.0426`**) |
| **ANN (Std PyTorch)** | `0.9235 [0.9127, 0.9342]` | `0.8667 [0.8368, 0.8930]` | `0.9410 [0.9302, 0.9518]` | `0.8423 [0.8209, 0.8638]` | `0.9778 [0.9730, 0.9822]` | `0.9288` | `0.0512` (`0.0512`) |
| **Logistic Regression** | `0.8982 [0.8858, 0.9094]` | `0.7614 [0.7263, 0.7965]` | `0.9404 [0.9291, 0.9513]` | `0.7792 [0.7514, 0.8043]` | `0.9582 [0.9507, 0.9653]` | `0.8621` | `0.0704` (`0.0704`) |
| *ANN (Preserved TF Ref.)* | `0.9201 [0.9090, 0.9309]` | `0.8719 [0.8444, 0.8990]` | `0.9350 [0.9235, 0.9460]` | `0.8374 [0.8149, 0.8599]` | `0.9768 [0.9721, 0.9812]` | `0.9252` | `0.0528` (`0.0527`) |

---

## 4. Directory Structure (Original + Post-Audit Deliverables)

```text
RA_Project/
├── FINAL_RESEARCH_AUDIT_AND_REMAINING_ANALYSIS.md   # Master final audit & completion report
├── data/                                            # Immutable raw Excel, engineered CSV & frozen splits
├── models/
│   ├── {ann,xgboost,logistic_regression,random_forest}/  # Preserved original baseline models & predictions
│   ├── baseline/ & ablation/                        # Initial Phase 1 model copies
│   └── ann_standardized/                            # Single-framework PyTorch Candidate A ANN across all 4 configs
├── experiments/
│   ├── {baseline,remove_rf_anti_ccp,remove_esr_crp,remove_all_four}/  # Preserved initial ablation runs
│   └── ann_standardized/                            # Framework-consistent ANN runs & 16-row standardized table
├── calibration/                                     # Brier, Log Loss, ECE-10, Cox CITL/slope, Platt/Isotonic & diagrams
├── decision_curve_analysis/                         # Exploratory DCA net benefit CSVs, Excel & curves
├── explainability/                                  # Global/local SHAP & 15-repeat permutation importance
├── statistical_validation/
│   ├── ablation_stats/                              # 12-pair stratified paired bootstrap, DeLong & McNemar ablation tests
│   ├── subgroup_uncertainty/                        # Sex, Age, Missingness & Non-RA cohort 95% CIs + contrasts
│   └── robustness_checks/                           # Reload reproducibility & train-val-test generalization gaps
├── results/
│   ├── {csv,excel,figures}/                         # Preserved pre-audit tables (01..10) & 300 DPI figures (01..15)
│   └── {updated_csv,updated_excel,updated_figures}/ # Framework-consistent & newly added tables/figures
├── reports/
│   ├── RA_Classification_Research_Paper.md          # Updated TRIPOD+AI research manuscript
│   ├── audit_01..audit_08_*.md                      # Dedicated scientific audit & analysis reports
│   └── archive_pre_audit/                           # Archived pre-audit reports & manuscript for comparison
├── dashboard/                                       # Interactive 7-section Streamlit + Plotly research dashboard
│   ├── app.py & requirements-dashboard.txt          # Main dashboard app & pinned compatible dependency versions
│   ├── utils/                                       # Read-only data, model, prediction & Plotly chart utilities
│   └── assets/screenshots/                          # Verified screenshots of all 7 dashboard sections
├── notebooks/ & evaluation/ & docs/                 # Interactive notebooks & developer documentation
└── src/                                             # Reproducible training, ablation, audit & verification scripts
```

---

## 5. Launching the Interactive Research Dashboard

Install the pinned dashboard dependencies (preserving the root `requirements.txt` intact) and launch from `RA_Project/`:

```powershell
cd d:\rheumatoid-arthritis-classification\RA_Project
pip install -r dashboard/requirements-dashboard.txt
streamlit run dashboard/app.py
```

Run the automated dashboard verification suite at any time via:

```powershell
python dashboard/test_dashboard_suite.py
```

See `dashboard/README.md` and `dashboard/dashboard_testing_report.md` for full architecture, pinned package versions, and verification details.

---

## 6. Critical Clinical & Methodological Limitations

1. **Incorporation (Circularity) Bias**: Input biomarkers (`RF`, `Anti-CCP`, `ESR`, `CRP`) likely influenced clinicians' original diagnostic assignments; models characterize recorded diagnostic patterns rather than an independent biological gold standard.
2. **Task Scope**: Supports **retrospective classification of recorded diagnoses only** — *not* prospective early-onset prediction or autonomous clinical diagnosis.
3. **Geography & Lack of External Validation**: Originated in Iraq (`2019–2024`); **no Indian or international external EHR validation** has been performed.
4. **No Verified Patient MRNs**: `patient_row_id` is positional; repeated encounters from the same individual cannot be ruled out.
5. **Missing Modalities**: `96.26%` incomplete full panels; physical joint examination (`28/68-joint`) and imaging are absent.
