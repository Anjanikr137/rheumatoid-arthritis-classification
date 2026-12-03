# RA Research Dashboard — Testing & Verification Report

**Project**: Machine Learning-Based Retrospective Classification of Rheumatoid Arthritis (RA) vs. Non-RA  
**Application Path**: `RA_Project/dashboard/app.py`  
**Verification Suites**: `RA_Project/dashboard/test_dashboard_suite.py`, `RA_Project/dashboard/capture_dashboard_screenshots.py`, `RA_Project/src/export_rf_platt_calibrator.py`, and `RA_Project/src/verify_final_audit_consistency.py`  
**Verification Date**: 2026-12-03

---

## 1. Pre-Dashboard Corrections Verified (Part 1)

| Requirement | Implementation & Verification | Status |
| :--- | :--- | :---: |
| **1. Correct Standardized ANN Threshold (`0.37` → `0.32`)** | Verified against `experiments/ann_standardized/baseline/ann_standardized_metadata.json` (`"selected": 0.32`) and `experiments/ann_standardized/ann_standardized_4configs_summary.csv` (`Val_Selected_Threshold = 0.32`). Updated `RA_Project/reports/RA_Classification_Research_Paper.md` while noting original TensorFlow ANN threshold = `0.39`. | **PASS** |
| **2. Replace Unqualified `"Strict Zero-Leakage"` Wording** | Updated `RA_Classification_Research_Paper.md`, `README.md`, and `audit_03_probability_calibration_report.md` to state explicitly: record-level split separation (`Sub-Train 7,734 ∩ Val 1,934 ∩ Test 2,417 = ∅`) was verified and preprocessing/calibrators were fitted on training/validation data only, whereas unique patient-level independence cannot be verified without hospital MRNs and repeated encounters cannot be ruled out. Confirmed by automated regex scan in `verify_final_audit_consistency.py`. | **PASS** |
| **3. Persist Validation-Fitted Random Forest Platt Estimator** | Exported via `src/export_rf_platt_calibrator.py` to `calibration/random_forest_platt_calibrator.joblib` (`LogisticRegression(C=1e6, solver='lbfgs', random_state=42)` on `safe_logit(p, eps=1e-6)` fitted strictly on `N = 1,934` internal validation rows; `coef = 1.56745465`, `intercept = -0.22799857`). Reloaded test reproduction error vs. saved Audit Phase 3 calibrated probabilities = `4.44 × 10⁻¹⁶`. | **PASS** |
| **4. Pinned Compatible Dependency File** | Created `dashboard/requirements-dashboard.txt` pinning exact verified versions (`streamlit==1.67.0`, `plotly==7.1.0`, `pandas==2.3.0`, `numpy==2.3.0`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `torch==2.15.0+cpu`, `joblib==1.6.0`, `scipy==1.16.1`, `pillow==11.2.1`, `pyarrow==26.0.1`, `xlsxwriter==3.3.4`) while preserving root `requirements.txt` unmodified. | **PASS** |

---

## 2. Ten-Point Functional & Methodological Verification Matrix (Part 5)

| # | Test Specification | Quantitative Result | Status |
| :---: | :--- | :--- | :---: |
| **1** | **All four models load cleanly with metadata thresholds** | Loaded `xgboost_pipeline.joblib` (`t = 0.46`), `random_forest_pipeline.joblib` (`t = 0.47`) + `random_forest_platt_calibrator.joblib`, `logistic_regression_pipeline.joblib` (`t = 0.26`), and native PyTorch `ann_pytorch_weights.pt` + `preprocessor.joblib` (`t = 0.32`). | **PASS** |
| **2** | **Prediction on valid complete 14-feature inputs** | Tested complete 14-feature profile (`0` missing values): finite probabilities in `[0, 1]` across all models (`XGB = 0.9935`, `RF_raw = 0.9977`, `RF_platt = 0.9999`, `ANN = 0.9977`, `LR = 0.9711`) with exact `0.50` and validation-threshold class assignments. | **PASS** |
| **3** | **Prediction with missing laboratory measurements** | Tested partial sparse profile (`10/14` features `None`/`NaN`) and all-labs-blank profile (`12/14` features `None`/`NaN`): `NaN` values routed cleanly through training-fitted median imputers, `'Missing'` categorical indicators, and XGBoost native `NaN` splits with zero errors. | **PASS** |
| **4** | **ANN `.pt` checkpoint reproduces saved test probabilities (`< 1e-5`)** | Across all `N = 2,417` held-out test records: `max |Δ_ANN| = 1.28 × 10⁻⁷` (78× tighter than `1e-5`), `max |Δ_XGB| = 2.98 × 10⁻⁸`, `max |Δ_RF| = 3.33 × 10⁻¹⁶`, `max |Δ_LR| = 1.11 × 10⁻¹⁶`. | **PASS** |
| **5** | **RF Platt calibrator reproduces saved calibration outputs** | Reloading `calibration/random_forest_platt_calibrator.joblib` and transforming `2,417` test probabilities reproduced `calibrated_test_probabilities.csv['random_forest_platt']` to `max |Δ| = 4.44 × 10⁻¹⁶` without touching test labels. | **PASS** |
| **6** | **All metrics read strictly from post-audit updated CSVs** | Confirmed `data_loader.py` reads exclusively from `results/updated_csv/`, `statistical_validation/`, `calibration/`, `decision_curve_analysis/`, and `explainability/`. | **PASS** |
| **7** | **Dashboard never trains or modifies any research model** | Static code audit confirmed zero `.fit()`, `joblib.dump()`, `torch.save()`, `.to_csv()`, or `.to_excel()` calls across `dashboard/app.py` and `dashboard/utils/*.py`; zero user inputs stored. | **PASS** |
| **8** | **Zero overwrite of raw dataset, splits, or baseline models** | Cryptographic `SHA-256` checksums verified identical before and after full test execution across `Rheumatic and Autoimmune Disease Dataset.xlsx`, `train.csv`, `test.csv`, and all `models/{ann,xgboost,random_forest,logistic_regression}/` artifacts. | **PASS** |
| **9** | **Every dashboard section (1–7) renders without errors** | Executed `streamlit.testing.v1.AppTest` across all 7 sections plus interactive form submission in Section 7 (`0` uncaught exceptions); verified required probability phrasing and medical disclaimer banner. | **PASS** |
| **10** | **Live `streamlit run dashboard/app.py` launch & browser capture** | Launched live server via `streamlit run dashboard/app.py`, verified `/_stcore/health == "ok"` (`HTTP 200`), rendered all 7 sections in headless Chrome via DevTools Protocol, and saved full-section screenshots in `dashboard/assets/screenshots/`. | **PASS** |

---

## 3. Captured Live Dashboard Screenshots (`dashboard/assets/screenshots/`)

1. `01_research_overview.png` — Section 1: Research Overview, KPI cards, split verification, cohort & missingness charts, and limitations.
2. `02_model_performance_comparison.png` — Section 2: 4-model comparison, ROC & PR curves, 2×2 confusion matrices, and paired DeLong/McNemar tables.
3. `03_biomarker_ablation_study.png` — Section 3: 16-run biomarker ablation chart, `2,000`-resample paired bootstrap 95% CI forest plot, and Holm-adjusted inferential results.
4. `04_explainable_ai.png` — Section 4: Global SHAP share, 15-repeat permutation importance (`ΔPR-AUC ± SD`), SHAP beeswarm, and local case explanations.
5. `05_calibration_and_dca.png` — Section 5: Reliability diagram, Random Forest Uncalibrated vs. Validation-Fitted Platt probability mapping, calibration metrics, and exploratory DCA.
6. `06_subgroup_analysis.png` — Section 6: Demographic/missingness 95% CI subgroup chart and six Non-RA cohort specificity 95% Wilson CI chart.
7. `07_interactive_prediction_demo.png` — Section 7: Prominent non-diagnostic disclaimer, 14-feature input form with blank/missing support, and 4-model + Platt-RF output comparison.
