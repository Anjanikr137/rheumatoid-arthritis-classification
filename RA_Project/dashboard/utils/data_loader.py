"""
Read-only data loader for the Rheumatoid Arthritis Research Dashboard.

Reads strictly from verified post-audit CSV outputs, statistical validation reports,
calibration tables, explainability exports, and frozen split predictions.
Never modifies or overwrites any dataset, model, or research output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import streamlit as st

FEATURE_COLUMNS = [
    "Age", "Gender", "ESR", "CRP", "RF", "Anti-CCP",
    "HLA-B27", "ANA", "Anti-Ro", "Anti-La", "Anti-dsDNA", "Anti-Sm",
    "C3", "C4",
]

NUMERIC_FEATURES = ["Age", "ESR", "CRP", "RF", "Anti-CCP", "C3", "C4"]
CATEGORICAL_FEATURES = ["Gender", "HLA-B27", "ANA", "Anti-Ro", "Anti-La", "Anti-dsDNA", "Anti-Sm"]

FEATURE_UNITS_AND_INFO: Dict[str, Dict[str, Any]] = {
    "Age": {"group": "Demographic", "type": "numeric", "unit": "years", "range": (20.0, 80.0), "step": 1.0, "desc": "Age at laboratory encounter"},
    "Gender": {"group": "Demographic", "type": "categorical", "options": ["Female", "Male"], "desc": "Recorded biological sex"},
    "ESR": {"group": "Inflammatory Marker", "type": "numeric", "unit": "mm/hr", "range": (0.0, 120.0), "step": 0.5, "desc": "Erythrocyte Sedimentation Rate"},
    "CRP": {"group": "Inflammatory Marker", "type": "numeric", "unit": "mg/L", "range": (0.0, 100.0), "step": 0.1, "desc": "C-Reactive Protein"},
    "RF": {"group": "RA Autoantibody", "type": "numeric", "unit": "IU/mL", "range": (0.0, 200.0), "step": 0.5, "desc": "Rheumatoid Factor titer"},
    "Anti-CCP": {"group": "RA Autoantibody", "type": "numeric", "unit": "U/mL", "range": (0.0, 200.0), "step": 0.5, "desc": "Anti-Cyclic Citrullinated Peptide titer"},
    "HLA-B27": {"group": "Differential Serology", "type": "categorical", "options": ["Negative", "Positive"], "desc": "HLA-B27 antigen (spondyloarthritis marker)"},
    "ANA": {"group": "Differential Serology", "type": "categorical", "options": ["Negative", "Positive"], "desc": "Antinuclear Antibodies screen"},
    "Anti-Ro": {"group": "Differential Serology", "type": "categorical", "options": ["Negative", "Positive"], "desc": "Anti-Ro/SSA autoantibodies"},
    "Anti-La": {"group": "Differential Serology", "type": "categorical", "options": ["Negative", "Positive"], "desc": "Anti-La/SSB autoantibodies"},
    "Anti-dsDNA": {"group": "Differential Serology", "type": "categorical", "options": ["Negative", "Positive"], "desc": "Anti-dsDNA autoantibodies (SLE marker)"},
    "Anti-Sm": {"group": "Differential Serology", "type": "categorical", "options": ["Negative", "Positive"], "desc": "Anti-Smith autoantibodies (SLE marker)"},
    "C3": {"group": "Complement Protein", "type": "numeric", "unit": "mg/dL", "range": (10.0, 250.0), "step": 1.0, "desc": "Complement component C3"},
    "C4": {"group": "Complement Protein", "type": "numeric", "unit": "mg/dL", "range": (1.0, 100.0), "step": 0.5, "desc": "Complement component C4"},
}

PRIMARY_MODELS = ["XGBoost", "Random Forest", "ANN (Standardized PyTorch)", "Logistic Regression"]
MODEL_SHORT_LABELS = {
    "XGBoost": "XGBoost",
    "Random Forest": "Random Forest",
    "ANN (Standardized PyTorch)": "ANN (Std. PyTorch)",
    "Logistic Regression": "Logistic Regression",
}


def get_project_root() -> Path:
    """Resolve RA_Project root directory reliably regardless of launch CWD."""
    here = Path(__file__).resolve()
    # dashboard/utils/data_loader.py -> parents[2] == RA_Project
    candidate = here.parents[2]
    if (candidate / "data").exists() and (candidate / "models").exists():
        return candidate
    cwd = Path.cwd().resolve()
    for p in [cwd] + list(cwd.parents):
        if (p / "data").exists() and (p / "models").exists():
            return p
        if (p / "RA_Project" / "data").exists():
            return p / "RA_Project"
    raise FileNotFoundError("Could not locate RA_Project root directory.")


@st.cache_data(show_spinner=False)
def load_dataset_overview_stats() -> Dict[str, Any]:
    """Load verified dataset cohort counts, split counts, and feature missingness."""
    root = get_project_root()
    df_all = pd.read_csv(root / "data" / "processed" / "ra_engineered_dataset.csv")
    df_tr = pd.read_csv(root / "data" / "splits" / "train.csv")
    df_te = pd.read_csv(root / "data" / "splits" / "test.csv")

    disease_counts = (
        df_all.groupby(["Disease", "Target_RA"], as_index=False)
        .size()
        .rename(columns={"size": "Records"})
        .sort_values(["Target_RA", "Records"], ascending=[False, False])
    )
    disease_counts["Share_Pct"] = 100.0 * disease_counts["Records"] / len(df_all)

    miss_rows = []
    for col in FEATURE_COLUMNS:
        n_miss = int(df_all[col].isna().sum())
        info = FEATURE_UNITS_AND_INFO[col]
        miss_rows.append({
            "Feature": col,
            "Clinical_Group": info["group"],
            "Data_Type": info["type"].capitalize(),
            "Unit_or_Encoding": info.get("unit", "Positive / Negative / Missing"),
            "Missing_Records": n_miss,
            "Missing_Pct": 100.0 * n_miss / len(df_all),
            "Description": info["desc"],
        })
    missing_df = pd.DataFrame(miss_rows)

    incomplete_any = int(df_all[FEATURE_COLUMNS].isna().any(axis=1).sum())
    return {
        "total_records": int(len(df_all)),
        "ra_records": int((df_all["Target_RA"] == 1).sum()),
        "non_ra_records": int((df_all["Target_RA"] == 0).sum()),
        "train_records": int(len(df_tr)),
        "subtrain_records": 7734,
        "val_records": 1934,
        "test_records": int(len(df_te)),
        "test_ra_records": int((df_te["Target_RA"] == 1).sum()),
        "test_non_ra_records": int((df_te["Target_RA"] == 0).sum()),
        "incomplete_records": incomplete_any,
        "incomplete_pct": 100.0 * incomplete_any / len(df_all),
        "disease_counts": disease_counts,
        "feature_summary": missing_df,
    }


@st.cache_data(show_spinner=False)
def load_baseline_predictions_and_thresholds() -> Dict[str, Any]:
    """Load saved held-out test predictions and metadata-selected thresholds for all 4 models."""
    root = get_project_root()

    ann_meta = json.loads((root / "experiments" / "ann_standardized" / "baseline" / "ann_standardized_metadata.json").read_text(encoding="utf-8"))
    ann_orig_meta = json.loads((root / "models" / "ann" / "ann_metadata.json").read_text(encoding="utf-8"))
    xgb_meta = json.loads((root / "models" / "xgboost" / "xgboost_metadata.json").read_text(encoding="utf-8"))
    rf_meta = json.loads((root / "models" / "random_forest" / "random_forest_metadata.json").read_text(encoding="utf-8"))
    lr_meta = json.loads((root / "models" / "logistic_regression" / "logistic_regression_metadata.json").read_text(encoding="utf-8"))

    thresholds = {
        "XGBoost": float(xgb_meta["decision_threshold"]["selected"]),
        "Random Forest": float(rf_meta["decision_threshold"]["selected"]),
        "ANN (Standardized PyTorch)": float(ann_meta["validation_threshold_selection"]["selected"]),
        "Logistic Regression": float(lr_meta["decision_threshold"]["selected"]),
        "ANN (Original TF/Keras Reference)": float(ann_orig_meta["decision_threshold"]["selected"]),
    }

    ann_df = pd.read_csv(root / "experiments" / "ann_standardized" / "baseline" / "test_predictions.csv")
    xgb_df = pd.read_csv(root / "models" / "xgboost" / "xgboost_test_predictions.csv")
    rf_df = pd.read_csv(root / "models" / "random_forest" / "random_forest_test_predictions.csv")
    lr_df = pd.read_csv(root / "models" / "logistic_regression" / "logistic_regression_test_predictions.csv")
    cal_df = pd.read_csv(root / "calibration" / "calibrated_test_probabilities.csv")

    y_true = xgb_df["y_true"].to_numpy()
    probs = {
        "XGBoost": xgb_df["y_proba"].to_numpy(),
        "Random Forest": rf_df["y_proba"].to_numpy(),
        "ANN (Standardized PyTorch)": ann_df["y_proba"].to_numpy(),
        "Logistic Regression": lr_df["y_proba"].to_numpy(),
        "Random Forest (Platt Calibrated)": cal_df["random_forest_platt"].to_numpy(),
    }

    # Build exact performance comparison tables for BOTH 0.50 and Validation-Selected thresholds
    updated_050 = pd.read_csv(root / "results" / "updated_csv" / "04_updated_baseline_model_comparison.csv")

    rows_tuned = []
    curves = {}
    for m_name in PRIMARY_MODELS:
        p = probs[m_name]
        t_sel = thresholds[m_name]
        pred_sel = (p >= t_sel).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred_sel).ravel()
        spec = float(tn / (tn + fp))
        rows_tuned.append({
            "Model": m_name,
            "Threshold": t_sel,
            "Accuracy": float(accuracy_score(y_true, pred_sel)),
            "Precision": float(precision_score(y_true, pred_sel, zero_division=0)),
            "Recall": float(recall_score(y_true, pred_sel, zero_division=0)),
            "F1-Score": float(f1_score(y_true, pred_sel, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_true, p)),
            "PR-AUC": float(average_precision_score(y_true, p)),
            "Specificity": spec,
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
        })

        fpr, tpr, roc_t = roc_curve(y_true, p)
        prec_c, rec_c, _ = precision_recall_curve(y_true, p)
        curves[m_name] = {
            "fpr": fpr,
            "tpr": tpr,
            "roc_thresholds": roc_t,
            "pr_precision": prec_c,
            "pr_recall": rec_c,
        }

    tuned_df = pd.DataFrame(rows_tuned)
    boot_ci = pd.read_csv(root / "results" / "updated_csv" / "09a_updated_baseline_stratified_bootstrap_95ci.csv")
    delong_df = pd.read_csv(root / "results" / "updated_csv" / "09b_updated_baseline_paired_delong.csv")
    mcnemar_df = pd.read_csv(root / "results" / "updated_csv" / "09c_updated_baseline_paired_mcnemar_0.50.csv")

    return {
        "y_true": y_true,
        "probs": probs,
        "thresholds": thresholds,
        "metrics_050": updated_050,
        "metrics_tuned": tuned_df,
        "bootstrap_95ci": boot_ci,
        "paired_delong": delong_df,
        "paired_mcnemar": mcnemar_df,
        "curves": curves,
    }


@st.cache_data(show_spinner=False)
def load_ablation_data() -> Dict[str, pd.DataFrame]:
    """Load updated 16-run biomarker ablation results and inferential test tables."""
    root = get_project_root()
    return {
        "runs_16": pd.read_csv(root / "results" / "updated_csv" / "05_updated_blood_marker_ablation_16runs.csv"),
        "degradation_pp": pd.read_csv(root / "results" / "updated_csv" / "06_updated_ablation_degradation_pp.csv"),
        "stats_summary": pd.read_csv(root / "results" / "updated_csv" / "ablation_statistical_comparison_summary.csv"),
        "delong_12": pd.read_csv(root / "statistical_validation" / "ablation_stats" / "ablation_paired_delong_tests.csv"),
        "mcnemar_24": pd.read_csv(root / "statistical_validation" / "ablation_stats" / "ablation_paired_mcnemar_tests.csv"),
        "bootstrap_168": pd.read_csv(root / "statistical_validation" / "ablation_stats" / "ablation_paired_bootstrap_ci_differences.csv"),
    }


@st.cache_data(show_spinner=False)
def load_explainability_data() -> Dict[str, Any]:
    """Load verified global SHAP, permutation importance, local case tables, and figure paths."""
    root = get_project_root()
    shap_dir = root / "explainability" / "shap"
    perm_dir = root / "explainability" / "permutation_importance"
    return {
        "global_shap": pd.read_csv(shap_dir / "global_shap_feature_importance_14.csv"),
        "permutation": pd.read_csv(perm_dir / "permutation_importance_all_models.csv"),
        "local_cases": pd.read_csv(shap_dir / "local_case_explanations_deidentified.csv"),
        "figures": {
            "beeswarm": shap_dir / "shap_summary_beeswarm_all_models.png",
            "shap_bar": shap_dir / "shap_feature_importance_comparison.png",
            "perm_bar": perm_dir / "permutation_importance_comparison.png",
            "TP": shap_dir / "local_shap_case_TP_RA.png",
            "FN": shap_dir / "local_shap_case_FN_RA.png",
            "TN": shap_dir / "local_shap_case_TN_NonRA.png",
            "FP": shap_dir / "local_shap_case_FP_NonRA.png",
        },
    }


def _compute_reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    z = 1.959964
    rows = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if b < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(y_prob[mask].mean())
        pos_k = int(y_true[mask].sum())
        obs = float(pos_k / cnt)
        denom = 1.0 + z**2 / cnt
        center = (obs + z**2 / (2 * cnt)) / denom
        half = (z * np.sqrt((obs * (1.0 - obs) + z**2 / (4 * cnt)) / cnt)) / denom
        rows.append({
            "Bin_Index": b + 1,
            "Bin_Range": f"[{lo:.1f}, {hi:.1f}{')' if b < n_bins - 1 else ']'}",
            "Count": cnt,
            "Mean_Predicted": mp,
            "Observed_Fraction": obs,
            "Wilson_Low": max(0.0, center - half),
            "Wilson_High": min(1.0, center + half),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_calibration_and_dca_data() -> Dict[str, Any]:
    """Load verified calibration metrics, calibrated test probabilities, bin tables, and DCA curves."""
    root = get_project_root()
    cal_dir = root / "calibration"
    cal_metrics = pd.read_csv(root / "results" / "updated_csv" / "probability_calibration_metrics.csv")
    cal_probs = pd.read_csv(cal_dir / "calibrated_test_probabilities.csv")
    dca_df = pd.read_csv(root / "results" / "updated_csv" / "decision_curve_analysis.csv")
    rf_platt_meta = json.loads((cal_dir / "random_forest_platt_calibrator_metadata.json").read_text(encoding="utf-8"))

    y_true = cal_probs["y_true"].to_numpy()
    slug_map = {
        "XGBoost": "xgboost",
        "Random Forest": "random_forest",
        "ANN (Standardized PyTorch)": "ann_standardized_pytorch",
        "Logistic Regression": "logistic_regression",
    }
    reliability_bins: Dict[str, Dict[str, pd.DataFrame]] = {}
    for m_name, slug in slug_map.items():
        reliability_bins[m_name] = {
            "Uncalibrated": _compute_reliability_bins(y_true, cal_probs[f"{slug}_uncal"].to_numpy()),
            "Platt (Val-Fitted)": _compute_reliability_bins(y_true, cal_probs[f"{slug}_platt"].to_numpy()),
            "Isotonic (Val-Fitted)": _compute_reliability_bins(y_true, cal_probs[f"{slug}_isotonic"].to_numpy()),
        }

    return {
        "metrics": cal_metrics,
        "calibrated_probs": cal_probs,
        "reliability_bins": reliability_bins,
        "dca": dca_df,
        "rf_platt_metadata": rf_platt_meta,
    }


@st.cache_data(show_spinner=False)
def load_subgroup_data() -> Dict[str, pd.DataFrame]:
    """Load verified subgroup 95% CI tables, Non-RA cohort specificity 95% CIs, and DeLong contrasts."""
    root = get_project_root()
    sub_dir = root / "statistical_validation" / "subgroup_uncertainty"
    return {
        "subgroups": pd.read_csv(root / "results" / "updated_csv" / "subgroup_metrics_with_95ci.csv"),
        "non_ra_cohorts": pd.read_csv(root / "results" / "updated_csv" / "non_ra_cohort_specificity_with_95ci.csv"),
        "contrasts": pd.read_csv(sub_dir / "between_subgroup_delong_contrasts.csv"),
    }
