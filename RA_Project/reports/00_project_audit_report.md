# Phase 0: Comprehensive Repository & Baseline Integrity Audit Report

**Project Title**: Machine Learning-Based Classification of Rheumatoid Arthritis (RA) and Non-Rheumatoid Arthritis (Non-RA) Using Clinical and Demographic Features  
**Dataset Source**: Harvard Dataverse — Rheumatic and Autoimmune Diseases Dataset (`DOI: 10.7910/DVN/VM4OR3`)  
**Audit Date**: 2026-12-03  
**Audit Status**: **PASSED — Baseline Integrity Verified; Ready for Phases 1–10**

---

## 1. Current Repository Structure (Pre-Expansion Baseline)

```text
RA_Project/
├── data/
│   ├── raw/
│   │   └── Rheumatic and Autoimmune Disease Dataset.xlsx       # Immutable source workbook (12,085 rows, 15 cols)
│   ├── processed/
│   │   └── ra_engineered_dataset.csv                           # Engineered dataset with patient_row_id & Target_RA (12,085 rows, 17 cols)
│   ├── splits/
│   │   ├── train.csv                                           # Frozen 80% stratified train split (9,668 rows; 2,278 RA [23.56%])
│   │   ├── test.csv                                            # Frozen 20% stratified test split (2,417 rows; 570 RA [23.58%])
│   │   └── split_metadata.json                                 # Split provenance, seed=42, zero-overlap verification
│   └── reports/
│       ├── dataset_audit_report.json
│       ├── dataset_audit_summary.md
│       └── data_quality_report.json
│
├── src/
│   ├── __init__.py
│   ├── data_audit.py                                           # Contiguous block & missingness forensic checks
│   ├── feature_engineering.py                                  # Target_RA construction & schema validation
│   ├── data_loader.py                                          # Canonical 14-feature loader (excludes Disease & patient_row_id)
│   ├── train_logistic_regression.py                            # Baseline Logistic Regression training & evaluation script
│   ├── train_random_forest.py                                  # Baseline Random Forest training & evaluation script
│   └── evaluate_comparison.py                                  # Four-model baseline comparison & plot generator
│
├── models/
│   ├── ann/                                                    # 11 verified artifacts (.keras, preprocessor.joblib, metrics, plots)
│   ├── xgboost/                                                # 12 verified artifacts (.json, pipeline.joblib, metrics, plots)
│   ├── logistic_regression/                                    # 12 verified artifacts (pipeline.joblib, preprocessor.joblib, metrics, plots)
│   └── random_forest/                                          # 13 verified artifacts (pipeline.joblib, preprocessor.joblib, metrics, plots)
│
├── evaluation/
│   ├── model_comparison.ipynb                                  # Executed four-model baseline comparison notebook
│   └── results/                                                # Baseline comparative CSVs and 300 DPI plots
│
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_data_quality.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_final_validation.ipynb
│   ├── 05_logistic_regression.ipynb
│   ├── 06_random_forest.ipynb
│   ├── 07_xgboost.ipynb
│   └── 08_ann.ipynb
│
├── docs/
│   ├── data_dictionary.md
│   ├── feature_engineering_report.md
│   └── model_handoff.md
│
├── requirements.txt
└── README.md
```

---

## 2. Dataset, Target Definition, and Anti-Leakage Verification

1. **Cohort Composition (`N = 12,085`)**:
   - **RA (`Target_RA = 1`)**: `2,848` records (`23.57%`) — Rheumatoid Arthritis.
   - **Non-RA (`Target_RA = 0`)**: `9,237` records (`76.43%`) — Comprising Ankylosing Spondylitis (`2,127`), Sjögren's Syndrome (`1,852`), Psoriatic Arthritis (`1,783`), Normal Controls (`1,604`), Systemic Lupus Erythematosus (`1,355`), and Reactive Arthritis (`516`).
   - *Methodological Scope*: Differential retrospective classification of recorded diagnoses across autoimmune/rheumatic conditions and controls (not a simple healthy-vs-sick task, and not prospective disease-onset prediction).
2. **Partition Integrity (`seed = 42`, Stratified)**:
   - **Training Partition (`train.csv`)**: `9,668` records (`2,278` RA, `7,390` Non-RA).
     - **Internal Sub-Train Split (80%)**: `7,734` records (`1,822` RA [`23.56%`], `5,912` Non-RA [`76.44%`]).
     - **Internal Validation Split (20%)**: `1,934` records (`456` RA [`23.58%`], `1,478` Non-RA [`76.42%`]).
   - **Held-Out Test Partition (`test.csv`)**: `2,417` records (`570` RA [`23.58%`], `1,847` Non-RA [`76.42%`]).
   - **Disjointness**: Exact zero `patient_row_id` overlap across Sub-Train, Validation, and Test sets.
3. **Input Features & Leakage Exclusions**:
   - **14 Input Features**:
     - *Numeric (7)*: `Age`, `ESR`, `CRP`, `RF`, `Anti-CCP`, `C3`, `C4`.
     - *Categorical (7)*: `Gender`, `HLA-B27`, `ANA`, `Anti-Ro`, `Anti-La`, `Anti-dsDNA`, `Anti-Sm`.
   - **Processed Feature Count**: `27` features (`7` numeric + `2` `Gender` one-hot + `6 × 3 = 18` serological one-hot columns including explicit `'Missing'` indicators).
   - **Excluded Columns**: `Disease`, `patient_row_id`, and `Target_RA` are programmatically excluded from `X` in `src/data_loader.py` and verified absent from all four saved preprocessors and models.

---

## 3. Audit of Existing Four Baseline Models (Experiment A — Full 14 Features)

All four baseline models were trained strictly on the `7,734`-record sub-training split, tuned on the `1,934`-record validation split, and evaluated once on the identical `2,417`-record held-out test set:

### 3.1. Saved Artifacts & Configurations

| Model | Saved Artifacts Directory | Preprocessing Strategy (`14 -> 27` cols) | Selected Configuration | Validation Threshold (`Recall ≥ 90%`) |
| :--- | :--- | :--- | :--- | :---: |
| **ANN** | `models/ann/` (`ann_model.keras`, `preprocessor.joblib`) | Numeric: Median + `StandardScaler`<br>Cat: `'Missing'` + OHE | Compact MLP: `Dense(32, ReLU) -> Dropout(0.2) -> Dense(16, ReLU) -> Dense(1, Sigmoid)`, Adam `lr=1e-3`, EarlyStopping (Epoch 14) | `0.39` |
| **XGBoost** | `models/xgboost/` (`xgboost_model.json`, `xgboost_pipeline.joblib`) | Numeric: Native `NaN` passthrough<br>Cat: `'Missing'` + OHE | `max_depth=3`, `lr=0.05`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=5.0`, `best_iteration=300` | `0.46` |
| **Logistic Regression** | `models/logistic_regression/` (`logistic_regression_pipeline.joblib`) | Numeric: Median + `StandardScaler`<br>Cat: `'Missing'` + OHE | `L2` (`l1_ratio=0.0`), `C=1.0`, `solver='lbfgs'`, `class_weight=None` | `0.26` |
| **Random Forest** | `models/random_forest/` (`random_forest_pipeline.joblib`) | Numeric: Median (unscaled)<br>Cat: `'Missing'` + OHE | `n_estimators=300`, `max_depth=8`, `min_samples_split=10`, `min_samples_leaf=4`, `max_features=0.5`, `class_weight=None` | `0.47` |

### 3.2. Verified Baseline Test Metrics (`N = 2,417` Identical Test Patients)

#### Standard `0.50` Decision Threshold
| Model | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC | PR-AUC | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ANN** | `0.9201` | `0.8055` | `0.8719` | `0.9350` | `0.8374` | `0.9768` | `0.9252` | 497 | 120 | 1727 | 73 |
| **XGBoost** | `0.9338` | `0.8173` | `0.9263` | `0.9361` | `0.8684` | `0.9850` | `0.9511` | 528 | 118 | 1729 | 42 |
| **Logistic Regression** | `0.8982` | `0.7978` | `0.7614` | `0.9404` | `0.7792` | `0.9582` | `0.8621` | 434 | 110 | 1737 | 136 |
| **Random Forest** | `0.9309` | `0.7994` | `0.9439` | `0.9269` | `0.8656` | `0.9841` | `0.9487` | 538 | 135 | 1712 | 32 |

#### Validation-Selected Clinical Thresholds (`Recall ≥ 90%` Validation Rule)
| Model | Threshold | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC | PR-AUC | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ANN** | `0.39` | `0.9164` | `0.7730` | `0.9140` | `0.9172` | `0.8376` | `0.9768` | `0.9252` | 521 | 153 | 1694 | 49 |
| **XGBoost** | `0.46` | `0.9346` | `0.8065` | `0.9509` | `0.9296` | `0.8728` | `0.9850` | `0.9511` | 542 | 130 | 1717 | 28 |
| **Logistic Regression** | `0.26` | `0.8883` | `0.7072` | `0.8982` | `0.8852` | `0.7913` | `0.9582` | `0.8621` | 512 | 212 | 1635 | 58 |
| **Random Forest** | `0.47` | `0.9330` | `0.7974` | `0.9596` | `0.9247` | `0.8710` | `0.9841` | `0.9487` | 547 | 139 | 1708 | 23 |

---

## 4. Missing Deliverables Identified (Scope of Phases 1–10)

| Phase | Deliverable Group | Current Status | Planned Implementation Path |
| :---: | :--- | :---: | :--- |
| **Phase 1** | **Blood Marker Ablation Study** (`Exp A`: Full 14; `Exp B`: No `RF`+`Anti-CCP` [12 cols]; `Exp C`: No `ESR`+`CRP` [12 cols]; `Exp D`: No `RF`+`Anti-CCP`+`ESR`+`CRP` [10 cols]) across all 4 models (16 total model-experiment runs) | **Missing** (Only `Exp A` exists) | Retrain ANN, XGBoost, Logistic Regression, and Random Forest from scratch for `Exp B`, `Exp C`, and `Exp D`; copy/reference frozen `Exp A` baseline into `experiments/baseline/` & `models/baseline/`; save all 16 configurations, models, preprocessors, predictions, and CSV+Excel tables. |
| **Phase 2** | **Ablation Analysis & Interpretation** (Delta percentage points, robustness ranking, 7 comparison & degradation figures, research interpretation) | **Missing** | Compute exact $\Delta$ metrics vs `Exp A`, generate all 7 ablation plots at 300 DPI, and write detailed biomarker ablation report. |
| **Phase 3** | **Model Explainability** (Global SHAP summary & bar charts for all 4 models, Local SHAP case waterfall plots for TP/FN/TN/FP without patient IDs, Permutation Importance across all 4 models) | **Missing** | Compute exact/model-appropriate SHAP attributions across all 4 models + 14-variable & 27-feature permutation importance; save to `explainability/shap/` and `explainability/permutation_importance/`. |
| **Phase 4** | **Statistical Validation** (Paired 2,000-iteration patient bootstrap 95% CIs, Paired DeLong ROC-AUC tests, Paired McNemar tests, Holm-Bonferroni correction) | **Missing** | Implement exact Sun & Xu (2014) fast DeLong covariance test, exact/chi-square McNemar test, 2,000-iteration stratified/paired patient bootstrap, and Holm-Bonferroni family-wise error correction in `statistical_validation/`. |
| **Phase 5** | **Clinical Performance Analysis** (Sensitivity, Specificity, FNR, FPR, PPV, NPV, F1 across `0.50` vs validation-tuned thresholds `0.39, 0.46, 0.26, 0.47`) | **Partial** (FNR, FPR, NPV & trade-off report missing) | Verify all saved predictions independently and generate full clinical decision-support analysis & sensitivity-specificity trade-off plots. |
| **Phase 6** | **Robustness & Reliability Checks** (Test-patient identity, reload reproducibility, leakage audit, missingness-stratum evaluation, Age/Gender/Non-RA-disease subgroup performance, train-val-test generalization gap) | **Missing** | Execute comprehensive programmatic audit script and save quantitative subgroup & missingness tables + report. |
| **Phase 7** | **Final 15 Publication-Quality Figures (300 DPI)** | **Partial** (4 of 15 exist) | Generate all 15 standardized 300 DPI figures in `results/figures/` strictly from computed experiment outputs. |
| **Phase 8** | **Final 10 Research Tables (CSV + Excel `.xlsx`)** | **Partial** (1 of 10 exists in CSV only) | Export all 10 tables to `results/csv/` and multi-sheet + individual `.xlsx` files in `results/excel/`. |
| **Phase 9** | **Complete Research Paper Documentation** (Abstract, Introduction, Verifiable Related Work, Dataset & Methodology, Results & Discussion, Limitations, Conclusion & Future Work) | **Missing** | Author full, rigorous academic manuscript in `reports/RA_Classification_Research_Paper.md` (and section files) grounded strictly in verified experimental numbers and genuine peer-reviewed literature. |
| **Phase 10** | **Final Directory Organization, Master README & Completion Verification** | **Pending** | Populate complete non-destructive directory tree, update `README.md`, and verify 100% of files on disk. |
