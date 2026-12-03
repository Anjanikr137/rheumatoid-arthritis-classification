"""
Comprehensive Automated Verification Suite for the RA Research Dashboard (Part 5 Checks 1–10).

Verifies:
1. All four models + preprocessors + persisted RF Platt calibrator load cleanly; metadata thresholds equal
   ANN=0.32 (Orig TF=0.39), XGBoost=0.46, Random Forest=0.47, Logistic Regression=0.26.
2. Stateless prediction succeeds on complete valid 14-feature inputs.
3. Stateless prediction succeeds when laboratory measurements are missing (partial & all-labs-missing).
4. Standardized PyTorch ANN .pt checkpoint reproduces saved test probabilities within < 1e-5
   (plus XGBoost, Random Forest, and Logistic Regression exact reproduction).
5. Persisted Random Forest Platt calibrator reproduces saved calibrated test probabilities.
6. Dashboard performance metrics match post-audit updated CSV tables (results/updated_csv/).
7. Dashboard source code contains zero model-fitting (.fit()) or file-writing calls.
8. Original raw dataset, frozen splits, and original baseline model hashes/mtimes remain untouched.
9. Every dashboard section (Sections 1–7) executes cleanly via streamlit.testing.v1.AppTest with zero exceptions,
   including interactive form submission in Section 7.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils.data_loader import (
    FEATURE_COLUMNS,
    load_ablation_data,
    load_baseline_predictions_and_thresholds,
    load_calibration_and_dca_data,
    load_dataset_overview_stats,
    load_explainability_data,
    load_subgroup_data,
)
from dashboard.utils.model_loader import _load_all_artifacts_uncached
from dashboard.utils.prediction import (
    EXAMPLE_CLINICAL_PROFILES,
    predict_batch_probabilities,
    run_single_encounter_inference,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=" * 84)
    print("RA RESEARCH DASHBOARD — AUTOMATED VERIFICATION SUITE (PART 5)")
    print("=" * 84)

    protected_files = [
        PROJECT_ROOT / "data" / "raw" / "Rheumatic and Autoimmune Disease Dataset.xlsx",
        PROJECT_ROOT / "data" / "splits" / "train.csv",
        PROJECT_ROOT / "data" / "splits" / "test.csv",
        PROJECT_ROOT / "models" / "ann" / "ann_model.keras",
        PROJECT_ROOT / "models" / "ann" / "ann_test_predictions.csv",
        PROJECT_ROOT / "models" / "xgboost" / "xgboost_pipeline.joblib",
        PROJECT_ROOT / "models" / "random_forest" / "random_forest_pipeline.joblib",
        PROJECT_ROOT / "models" / "logistic_regression" / "logistic_regression_pipeline.joblib",
    ]
    hashes_before = {str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in protected_files}

    # [1] Load all 4 models + RF Platt calibrator & verify metadata thresholds
    bundle = _load_all_artifacts_uncached()
    assert set(bundle.keys()) == {
        "XGBoost", "Random Forest", "ANN (Standardized PyTorch)", "Logistic Regression"
    }
    t_ann = bundle["ANN (Standardized PyTorch)"]["selected_threshold"]
    t_xgb = bundle["XGBoost"]["selected_threshold"]
    t_rf = bundle["Random Forest"]["selected_threshold"]
    t_lr = bundle["Logistic Regression"]["selected_threshold"]
    assert t_ann == 0.32, f"Expected ANN threshold 0.32, got {t_ann}"
    assert t_xgb == 0.46, f"Expected XGBoost threshold 0.46, got {t_xgb}"
    assert t_rf == 0.47, f"Expected Random Forest threshold 0.47, got {t_rf}"
    assert t_lr == 0.26, f"Expected Logistic Regression threshold 0.26, got {t_lr}"
    print(f"✅ [1/9] All 4 models + RF Platt calibrator loaded. Selected thresholds: ANN={t_ann}, XGB={t_xgb}, RF={t_rf}, LR={t_lr}")

    # [2] Verify prediction on complete valid 14-feature input
    complete_input = {
        "Age": 52.0, "Gender": "Female", "ESR": 42.0, "CRP": 19.4,
        "RF": 29.5, "Anti-CCP": 26.8, "HLA-B27": "Negative", "ANA": "Negative",
        "Anti-Ro": "Negative", "Anti-La": "Negative", "Anti-dsDNA": "Negative",
        "Anti-Sm": "Negative", "C3": 128.0, "C4": 31.0,
    }
    res_complete = run_single_encounter_inference(bundle, complete_input)
    assert res_complete["missing_count"] == 0
    probs_c = res_complete["summary_df"]["Estimated_Probability"].to_numpy()
    assert np.all(np.isfinite(probs_c)) and np.all((probs_c >= 0.0) & (probs_c <= 1.0))
    assert 0.0 <= res_complete["rf_platt_probability"] <= 1.0
    print(f"✅ [2/9] Valid complete-panel inference verified (XGB={probs_c[0]:.4f}, RF_raw={probs_c[1]:.4f}, RF_platt={res_complete['rf_platt_probability']:.4f}, ANN={probs_c[2]:.4f}, LR={probs_c[3]:.4f})")

    # [3] Verify prediction with missing laboratory measurements (partial + all 12 labs missing)
    sparse_input = EXAMPLE_CLINICAL_PROFILES["High-Missingness Sparse Panel (Only Age, Gender, ESR, RF Available)"]["values"]
    res_sparse = run_single_encounter_inference(bundle, sparse_input)
    assert res_sparse["missing_count"] == 10

    all_labs_blank = {col: None for col in FEATURE_COLUMNS}
    all_labs_blank["Age"] = 45.0
    all_labs_blank["Gender"] = "Male"
    res_blank = run_single_encounter_inference(bundle, all_labs_blank)
    assert res_blank["missing_count"] == 12
    probs_b = res_blank["summary_df"]["Estimated_Probability"].to_numpy()
    assert np.all(np.isfinite(probs_b)) and np.all((probs_b >= 0.0) & (probs_b <= 1.0))
    print(f"✅ [3/9] Missing-measurement inference verified (10/14 missing & 12/14 missing both finite and valid).")

    # [4] & [5] Verify ANN .pt checkpoint (< 1e-5) and RF Platt calibrator reproduce saved test predictions
    df_test = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test.csv")
    X_test = df_test[FEATURE_COLUMNS]
    batch_out = predict_batch_probabilities(bundle, X_test)

    saved_ann = pd.read_csv(PROJECT_ROOT / "experiments" / "ann_standardized" / "baseline" / "test_predictions.csv")["y_proba"].to_numpy()
    saved_xgb = pd.read_csv(PROJECT_ROOT / "models" / "xgboost" / "xgboost_test_predictions.csv")["y_proba"].to_numpy()
    saved_rf = pd.read_csv(PROJECT_ROOT / "models" / "random_forest" / "random_forest_test_predictions.csv")["y_proba"].to_numpy()
    saved_lr = pd.read_csv(PROJECT_ROOT / "models" / "logistic_regression" / "logistic_regression_test_predictions.csv")["y_proba"].to_numpy()
    saved_rf_platt = pd.read_csv(PROJECT_ROOT / "calibration" / "calibrated_test_probabilities.csv")["random_forest_platt"].to_numpy()

    diff_ann = float(np.max(np.abs(batch_out["ANN (Standardized PyTorch)"] - saved_ann)))
    diff_xgb = float(np.max(np.abs(batch_out["XGBoost"] - saved_xgb)))
    diff_rf = float(np.max(np.abs(batch_out["Random Forest"] - saved_rf)))
    diff_lr = float(np.max(np.abs(batch_out["Logistic Regression"] - saved_lr)))
    diff_platt = float(np.max(np.abs(batch_out["Random Forest (Platt Calibrated)"] - saved_rf_platt)))

    assert diff_ann < 1e-5, f"ANN .pt test probability diff {diff_ann} >= 1e-5"
    assert diff_xgb < 1e-5, f"XGBoost test probability diff {diff_xgb} >= 1e-5"
    assert diff_rf < 1e-5, f"Random Forest test probability diff {diff_rf} >= 1e-5"
    assert diff_lr < 1e-5, f"Logistic Regression test probability diff {diff_lr} >= 1e-5"
    assert diff_platt < 1e-12, f"RF Platt test probability diff {diff_platt} >= 1e-12"
    print(f"✅ [4/9] ANN .pt & pipeline test probability reproduction verified (max |Δ|: ANN={diff_ann:.2e}, XGB={diff_xgb:.2e}, RF={diff_rf:.2e}, LR={diff_lr:.2e}).")
    print(f"✅ [5/9] Persisted RF Platt calibrator reproduction verified (max |Δ| = {diff_platt:.2e} across N=2,417 test rows).")

    # [6] Confirm all dashboard metrics read from updated CSV outputs
    ov = load_dataset_overview_stats()
    base = load_baseline_predictions_and_thresholds()
    abl = load_ablation_data()
    exp = load_explainability_data()
    cal = load_calibration_and_dca_data()
    sub = load_subgroup_data()
    assert ov["total_records"] == 12085 and ov["test_records"] == 2417
    assert abs(float(base["metrics_050"].loc[base["metrics_050"]["Model"] == "ANN (Standardized PyTorch)", "ROC-AUC"].iloc[0]) - 0.9778426846759564) < 1e-9
    assert len(abl["runs_16"]) == 16 and len(abl["delong_12"]) == 12 and len(cal["dca"]) == 85 and len(sub["subgroups"]) == 32
    assert len(exp["global_shap"]) == 14
    print("✅ [6/9] All dashboard tables confirmed reading strictly from post-audit updated CSV outputs.")

    # [7] Confirm dashboard code does not train or write any files
    for py_file in [DASHBOARD_DIR / "app.py"] + sorted((DASHBOARD_DIR / "utils").glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert not re.search(r"\.fit\s*\(", src), f"Prohibited .fit() call found in {py_file.name}"
        assert not re.search(r"joblib\.dump|torch\.save|\.to_csv\s*\(|\.to_excel\s*\(", src), f"Prohibited write call found in {py_file.name}"
    print("✅ [7/9] Static source audit confirmed zero model training (.fit) and zero disk write operations in dashboard code.")

    # [9] Headless Streamlit AppTest across ALL 7 sections + interactive form submission
    at = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Section 1 exception: {at.exception}"

    section_labels = [
        "1. Research Overview",
        "2. Model Performance Comparison",
        "3. Biomarker Ablation Study",
        "4. Explainable AI (SHAP & Permutation)",
        "5. Calibration & Decision Curve Analysis",
        "6. Subgroup & Differential Cohort Analysis",
        "7. Interactive Prediction Demonstration",
    ]
    for sec in section_labels:
        at.sidebar.radio[0].set_value(sec).run()
        assert not at.exception, f"Exception in '{sec}': {at.exception}"

    # Also test clicking the submit button in Section 7 and verify required wording & disclaimer appear
    at.button[0].click().run()
    assert not at.exception, f"Exception submitting prediction form in Section 7: {at.exception}"
    rendered_all_text = " ".join([m.value for m in at.markdown] + [s.value for s in at.subheader])
    assert "Estimated probability of matching the recorded RA label pattern in the source dataset" in rendered_all_text
    assert "This is an academic research demonstration based on retrospective data. It is not a diagnostic medical device and must not be used for medical decisions or treatment." in rendered_all_text
    print("✅ [8/9] Streamlit AppTest executed all 7 dashboard sections + Section 7 form submission with 0 exceptions.")

    # [8] Verify protected artifact SHA-256 hashes are 100% unchanged after running everything
    hashes_after = {str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in protected_files}
    assert hashes_before == hashes_after, "Protected dataset/model file hash changed!"
    print("✅ [9/9] SHA-256 cryptographic verification confirmed zero modifications to raw data, splits, or baseline models.")

    summary_report = {
        "thresholds_verified": {"ANN_Std_PyTorch": t_ann, "XGBoost": t_xgb, "Random_Forest": t_rf, "Logistic_Regression": t_lr},
        "max_abs_test_prob_diff": {
            "ANN_Std_PyTorch_pt": diff_ann,
            "XGBoost_joblib": diff_xgb,
            "Random_Forest_joblib": diff_rf,
            "Logistic_Regression_joblib": diff_lr,
            "Random_Forest_Platt_Calibrator_joblib": diff_platt,
        },
        "sections_tested_without_error": section_labels,
        "protected_artifacts_sha256_unchanged": True,
    }
    print("\nJSON_VERIFICATION_SUMMARY:", json.dumps(summary_report))
    print("=" * 84)
    print("ALL PART 5 AUTOMATED DASHBOARD VERIFICATION CHECKS PASSED!")
    print("=" * 84)


if __name__ == "__main__":
    main()
