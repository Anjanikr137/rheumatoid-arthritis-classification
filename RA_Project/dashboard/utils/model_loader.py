"""
Model & Preprocessor Loader for the Rheumatoid Arthritis Research Dashboard.

Loads strictly existing, audited artifacts in read-only evaluation mode:
- XGBoost pipeline: models/xgboost/xgboost_pipeline.joblib (selected threshold 0.46)
- Random Forest pipeline: models/random_forest/random_forest_pipeline.joblib (selected threshold 0.47)
- Persisted Validation-Fitted Random Forest Platt Calibrator: calibration/random_forest_platt_calibrator.joblib
- Logistic Regression pipeline: models/logistic_regression/logistic_regression_pipeline.joblib (selected threshold 0.26)
- Standardized PyTorch ANN: models/ann_standardized/baseline/ann_pytorch_weights.pt + preprocessor.joblib (selected threshold 0.32)

Never trains or modifies any model, preprocessor, or calibration artifact.
"""

from __future__ import annotations

import json
from typing import Any, Dict
import warnings
import joblib
import numpy as np
import streamlit as st
import torch

warnings.filterwarnings("ignore", category=UserWarning)

from dashboard.utils.data_loader import get_project_root


class CandidateACompactANN(torch.nn.Module):
    """Exact Candidate A (Compact) architecture defined in src/audit_phase1_ann_consistency.py."""

    def __init__(self, input_dim: int = 27):
        super().__init__()
        self.arch_key = "Candidate_A_Compact"
        self.fc1 = torch.nn.Linear(input_dim, 32)
        self.drop1 = torch.nn.Dropout(0.20)
        self.fc2 = torch.nn.Linear(32, 16)
        self.out = torch.nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = self.drop1(x)
        x = torch.relu(self.fc2(x))
        return self.out(x)


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact logit transformation used in src/audit_phase3_calibration.py."""
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _load_all_artifacts_uncached() -> Dict[str, Any]:
    root = get_project_root()

    # 1. XGBoost
    xgb_pipe = joblib.load(root / "models" / "xgboost" / "xgboost_pipeline.joblib")
    xgb_meta = json.loads((root / "models" / "xgboost" / "xgboost_metadata.json").read_text(encoding="utf-8"))

    # 2. Random Forest + Persisted Validation-Fitted Platt Calibrator
    rf_pipe = joblib.load(root / "models" / "random_forest" / "random_forest_pipeline.joblib")
    rf_meta = json.loads((root / "models" / "random_forest" / "random_forest_metadata.json").read_text(encoding="utf-8"))
    rf_platt = joblib.load(root / "calibration" / "random_forest_platt_calibrator.joblib")
    rf_platt_meta = json.loads((root / "calibration" / "random_forest_platt_calibrator_metadata.json").read_text(encoding="utf-8"))

    # 3. Logistic Regression
    lr_pipe = joblib.load(root / "models" / "logistic_regression" / "logistic_regression_pipeline.joblib")
    lr_meta = json.loads((root / "models" / "logistic_regression" / "logistic_regression_metadata.json").read_text(encoding="utf-8"))

    # 4. Standardized PyTorch ANN (.pt native weights + fitted preprocessor)
    ann_meta = json.loads((root / "experiments" / "ann_standardized" / "baseline" / "ann_standardized_metadata.json").read_text(encoding="utf-8"))
    ann_prep = joblib.load(root / "models" / "ann_standardized" / "baseline" / "preprocessor.joblib")
    input_dim = int(ann_meta["preprocessing"]["input_dim"])
    ann_model = CandidateACompactANN(input_dim=input_dim)
    state_dict = torch.load(
        root / "models" / "ann_standardized" / "baseline" / "ann_pytorch_weights.pt",
        map_location="cpu",
        weights_only=True,
    )
    ann_model.load_state_dict(state_dict)
    ann_model.eval()

    return {
        "XGBoost": {
            "type": "sklearn_pipeline",
            "pipeline": xgb_pipe,
            "metadata": xgb_meta,
            "default_threshold": float(xgb_meta["decision_threshold"]["default"]),
            "selected_threshold": float(xgb_meta["decision_threshold"]["selected"]),
            "rationale": xgb_meta["decision_threshold"]["rationale"],
        },
        "Random Forest": {
            "type": "sklearn_pipeline_with_platt",
            "pipeline": rf_pipe,
            "platt_calibrator": rf_platt,
            "platt_metadata": rf_platt_meta,
            "metadata": rf_meta,
            "default_threshold": float(rf_meta["decision_threshold"]["default"]),
            "selected_threshold": float(rf_meta["decision_threshold"]["selected"]),
            "rationale": rf_meta["decision_threshold"]["rationale"],
        },
        "ANN (Standardized PyTorch)": {
            "type": "pytorch_with_preprocessor",
            "model": ann_model,
            "preprocessor": ann_prep,
            "metadata": ann_meta,
            "default_threshold": float(ann_meta["validation_threshold_selection"]["default"]),
            "selected_threshold": float(ann_meta["validation_threshold_selection"]["selected"]),
            "rationale": ann_meta["validation_threshold_selection"]["rationale"],
        },
        "Logistic Regression": {
            "type": "sklearn_pipeline",
            "pipeline": lr_pipe,
            "metadata": lr_meta,
            "default_threshold": float(lr_meta["decision_threshold"]["default"]),
            "selected_threshold": float(lr_meta["decision_threshold"]["selected"]),
            "rationale": lr_meta["decision_threshold"]["rationale"],
        },
    }


@st.cache_resource(show_spinner=False)
def load_all_models() -> Dict[str, Any]:
    """Cached Streamlit resource loader for all four models and the persisted RF Platt calibrator."""
    return _load_all_artifacts_uncached()
