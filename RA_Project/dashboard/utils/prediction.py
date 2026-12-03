"""
Stateless, in-memory inference utilities for the Interactive Prediction Demonstration.

Guarantees:
- Uses exact original feature names, category encodings, and saved preprocessing pipelines.
- Converts blank/missing inputs cleanly to np.nan so training-fitted imputers and native
  missingness routing operate identically to model evaluation.
- Applies ONLY the persisted validation-fitted Platt calibrator for calibrated Random Forest
  probabilities (never touches saved test labels or test predictions).
- Stores zero user inputs, patient details, or prediction histories on disk or externally.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import torch

from dashboard.utils.data_loader import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PRIMARY_MODELS,
)
from dashboard.utils.model_loader import safe_logit

EXAMPLE_CLINICAL_PROFILES: Dict[str, Dict[str, Any]] = {
    "Custom / Blank Template (Enter Your Own Values)": {
        "description": "Starts with typical middle-aged encounter defaults and optional blank laboratory fields.",
        "values": {
            "Age": 48.0, "Gender": "Female", "ESR": 28.0, "CRP": 11.5,
            "RF": 22.0, "Anti-CCP": 21.0, "HLA-B27": "Negative", "ANA": None,
            "Anti-Ro": "Negative", "Anti-La": "Negative", "Anti-dsDNA": None,
            "Anti-Sm": None, "C3": 124.0, "C4": 34.0,
        },
    },
    "Seropositive RA Pattern (De-identified Archetype A — TP)": {
        "description": "Elevated RF (27.3 IU/mL), Anti-CCP (24.5 U/mL), ESR (49 mm/hr), CRP (21.5 mg/L), negative HLA-B27/SLE/Sjögren serology, with 3 unrecorded tests.",
        "values": {
            "Age": 67.0, "Gender": "Female", "ESR": 49.0, "CRP": 21.5,
            "RF": 27.3, "Anti-CCP": 24.5, "HLA-B27": "Negative", "ANA": None,
            "Anti-Ro": "Negative", "Anti-La": "Negative", "Anti-dsDNA": "Negative",
            "Anti-Sm": None, "C3": None, "C4": 46.0,
        },
    },
    "Non-Autoimmune / Low-Inflammatory Pattern (De-identified Archetype C — TN)": {
        "description": "Low ESR (14 mm/hr) and CRP (0.9 mg/L), non-elevated titers, positive HLA-B27/ANA, and 4 unrecorded tests.",
        "values": {
            "Age": 58.0, "Gender": "Female", "ESR": 14.0, "CRP": 0.9,
            "RF": 17.2, "Anti-CCP": 18.2, "HLA-B27": "Positive", "ANA": "Positive",
            "Anti-Ro": None, "Anti-La": "Positive", "Anti-dsDNA": None,
            "Anti-Sm": None, "C3": 149.0, "C4": 40.0,
        },
    },
    "Borderline Incomplete-Panel Encounter (De-identified Archetype B — Missing Anti-CCP)": {
        "description": "Moderate RF (21.5 IU/mL) and elevated CRP (26.8 mg/L), but Anti-CCP, ANA, and Anti-Sm are missing and HLA-B27/Anti-dsDNA are positive.",
        "values": {
            "Age": 32.0, "Gender": "Female", "ESR": 32.0, "CRP": 26.8,
            "RF": 21.5, "Anti-CCP": None, "HLA-B27": "Positive", "ANA": None,
            "Anti-Ro": "Negative", "Anti-La": "Positive", "Anti-dsDNA": "Positive",
            "Anti-Sm": None, "C3": 119.0, "C4": 60.0,
        },
    },
    "High-Missingness Sparse Panel (Only Age, Gender, ESR, RF Available)": {
        "description": "Demonstrates pipeline behavior when 10 of 14 clinical measurements are blank/missing.",
        "values": {
            "Age": 54.0, "Gender": "Male", "ESR": 39.0, "CRP": None,
            "RF": 31.0, "Anti-CCP": None, "HLA-B27": None, "ANA": None,
            "Anti-Ro": None, "Anti-La": None, "Anti-dsDNA": None,
            "Anti-Sm": None, "C3": None, "C4": None,
        },
    },
}


def build_feature_dataframe(raw_inputs: Dict[str, Optional[Any]]) -> pd.DataFrame:
    """
    Construct a 1-row DataFrame matching the exact 14-column schema expected by
    all saved preprocessing pipelines. Blank strings or None become np.nan.
    """
    row: Dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        val = raw_inputs.get(col, None)
        if val is None or (isinstance(val, str) and val.strip() in ("", "Missing / Not Tested", "Blank (Missing)")):
            row[col] = np.nan
        elif col in NUMERIC_FEATURES:
            row[col] = float(val)
        elif col in CATEGORICAL_FEATURES:
            sval = str(val).strip()
            if sval not in ("Male", "Female", "Positive", "Negative"):
                raise ValueError(f"Unsupported category '{sval}' for feature '{col}'.")
            row[col] = sval
        else:
            row[col] = val

    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    for ncol in NUMERIC_FEATURES:
        df[ncol] = pd.to_numeric(df[ncol], errors="coerce").astype(float)
    for ccol in CATEGORICAL_FEATURES:
        df[ccol] = df[ccol].astype(object)
    return df


def predict_batch_probabilities(models_bundle: Dict[str, Any], X_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute batch probability vectors across all models (used for test-set verification & single-row inference)."""
    X_aligned = X_df[FEATURE_COLUMNS].copy()

    # XGBoost
    p_xgb = models_bundle["XGBoost"]["pipeline"].predict_proba(X_aligned)[:, 1]

    # Random Forest (Raw + Persisted Validation-Fitted Platt)
    rf_bundle = models_bundle["Random Forest"]
    p_rf_raw = rf_bundle["pipeline"].predict_proba(X_aligned)[:, 1]
    eps = float(rf_bundle["platt_metadata"].get("safe_logit_eps", 1e-6))
    p_rf_platt = rf_bundle["platt_calibrator"].predict_proba(safe_logit(p_rf_raw, eps=eps).reshape(-1, 1))[:, 1]

    # Standardized PyTorch ANN
    ann_bundle = models_bundle["ANN (Standardized PyTorch)"]
    X_ann_proc = ann_bundle["preprocessor"].transform(X_aligned).astype(np.float32)
    ann_model = ann_bundle["model"]
    ann_model.eval()
    with torch.no_grad():
        logits = ann_model(torch.tensor(X_ann_proc, dtype=torch.float32))
        p_ann = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
    p_ann = np.atleast_1d(p_ann).astype(np.float64)

    # Logistic Regression
    p_lr = models_bundle["Logistic Regression"]["pipeline"].predict_proba(X_aligned)[:, 1]

    return {
        "XGBoost": np.asarray(p_xgb, dtype=np.float64),
        "Random Forest": np.asarray(p_rf_raw, dtype=np.float64),
        "Random Forest (Platt Calibrated)": np.asarray(p_rf_platt, dtype=np.float64),
        "ANN (Standardized PyTorch)": p_ann,
        "Logistic Regression": np.asarray(p_lr, dtype=np.float64),
    }


def format_class_label(pred_int: int) -> str:
    return "RA Pattern (1)" if int(pred_int) == 1 else "Non-RA Pattern (0)"


def run_single_encounter_inference(
    models_bundle: Dict[str, Any],
    raw_inputs: Dict[str, Optional[Any]],
) -> Dict[str, Any]:
    """Run stateless inference across all 4 models (plus Platt-calibrated RF) for a 14-feature input."""
    X_one = build_feature_dataframe(raw_inputs)
    missing_cols: List[str] = [c for c in FEATURE_COLUMNS if pd.isna(X_one.iloc[0][c])]
    batch_probs = predict_batch_probabilities(models_bundle, X_one)

    records = []
    for model_name in PRIMARY_MODELS:
        m_info = models_bundle[model_name]
        p_val = float(batch_probs[model_name][0])
        t_def = float(m_info["default_threshold"])
        t_sel = float(m_info["selected_threshold"])
        pred_def = int(p_val >= t_def)
        pred_sel = int(p_val >= t_sel)

        rf_platt_val = float(batch_probs["Random Forest (Platt Calibrated)"][0]) if model_name == "Random Forest" else None
        records.append({
            "Model": model_name,
            "Estimated_Probability": p_val,
            "RF_Platt_Calibrated_Probability": rf_platt_val,
            "Default_Threshold": t_def,
            "Class_at_0.50": format_class_label(pred_def),
            "Pred_Int_0.50": pred_def,
            "Validation_Selected_Threshold": t_sel,
            "Class_at_Selected_Threshold": format_class_label(pred_sel),
            "Pred_Int_Selected": pred_sel,
        })

    rf_sel_t = float(models_bundle["Random Forest"]["selected_threshold"])
    rf_platt_p = float(batch_probs["Random Forest (Platt Calibrated)"][0])

    return {
        "input_df": X_one,
        "missing_features": missing_cols,
        "missing_count": len(missing_cols),
        "summary_df": pd.DataFrame(records),
        "rf_raw_probability": float(batch_probs["Random Forest"][0]),
        "rf_platt_probability": rf_platt_p,
        "rf_platt_class_050": format_class_label(int(rf_platt_p >= 0.50)),
        "rf_platt_class_selected": format_class_label(int(rf_platt_p >= rf_sel_t)),
        "rf_selected_threshold": rf_sel_t,
    }
