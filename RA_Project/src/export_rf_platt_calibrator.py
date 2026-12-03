"""
Export & Verify the Validation-Fitted Random Forest Platt Calibration Estimator.

Requirements enforced:
1. Fits STRICTLY on internal validation predictions and labels (N = 1,934 from train.csv, seed=42).
2. Uses the exact safe_logit(eps=1e-6) transformation and LogisticRegression(C=1e6, solver='lbfgs', random_state=42)
   configuration from src/audit_phase3_calibration.py.
3. Saves the fitted LogisticRegression estimator via joblib to calibration/random_forest_platt_calibrator.joblib.
4. Never uses test labels or test predictions during fitting.
5. Verifies that reloading the saved estimator and applying it to saved Random Forest test probabilities
   reproduces calibration/calibrated_test_probabilities.csv['random_forest_platt'] to machine precision.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_train_data

RANDOM_STATE = 42
SAFE_LOGIT_EPS = 1e-6


def safe_logit(p: np.ndarray, eps: float = SAFE_LOGIT_EPS) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def main():
    print("=" * 80)
    print("EXPORTING VALIDATION-FITTED RANDOM FOREST PLATT CALIBRATION ESTIMATOR")
    print("=" * 80)

    # 1. Reconstruct exact internal validation split strictly from train.csv (9,668 -> 7,734 sub-train / 1,934 val)
    X_train_full, y_train_full = load_train_data(return_X_y=True)
    _, X_val, _, y_val_s = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )
    y_val = y_val_s.to_numpy()
    assert len(X_val) == 1934, f"Expected 1,934 validation records, got {len(X_val)}"

    # 2. Compute out-of-sample validation probabilities using the preserved Random Forest pipeline
    rf_pipe_path = PROJECT_ROOT / "models" / "random_forest" / "random_forest_pipeline.joblib"
    rf_pipe = joblib.load(rf_pipe_path)
    val_prob_rf = rf_pipe.predict_proba(X_val)[:, 1]

    # 3. Fit Platt sigmoid scaling estimator strictly on validation logits and validation labels
    platt_estimator = LogisticRegression(C=1e6, solver="lbfgs", random_state=RANDOM_STATE)
    platt_estimator.fit(safe_logit(val_prob_rf, eps=SAFE_LOGIT_EPS).reshape(-1, 1), y_val)

    # 4. Persist estimator and metadata
    cal_dir = PROJECT_ROOT / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    out_joblib = cal_dir / "random_forest_platt_calibrator.joblib"
    out_meta = cal_dir / "random_forest_platt_calibrator_metadata.json"

    joblib.dump(platt_estimator, out_joblib)

    # 5. Reload and verify exact reproduction against saved calibrated test probabilities
    reloaded_platt = joblib.load(out_joblib)
    raw_test_df = pd.read_csv(PROJECT_ROOT / "models" / "random_forest" / "random_forest_test_predictions.csv")
    saved_cal_df = pd.read_csv(cal_dir / "calibrated_test_probabilities.csv")

    raw_test_prob = raw_test_df["y_proba"].to_numpy()
    reproduced_platt_prob = reloaded_platt.predict_proba(
        safe_logit(raw_test_prob, eps=SAFE_LOGIT_EPS).reshape(-1, 1)
    )[:, 1]
    expected_platt_prob = saved_cal_df["random_forest_platt"].to_numpy()

    max_abs_diff = float(np.max(np.abs(reproduced_platt_prob - expected_platt_prob)))
    print(f"Validation records used for fitting : {len(y_val)} (RA={int(y_val.sum())}, Non-RA={int((y_val == 0).sum())})")
    print(f"Fitted Platt slope (coef_[0][0])    : {float(reloaded_platt.coef_[0][0]):.8f}")
    print(f"Fitted Platt intercept_[0]          : {float(reloaded_platt.intercept_[0]):.8f}")
    print(f"Max |reproduced - saved test platt| : {max_abs_diff:.3e}")

    assert max_abs_diff < 1e-12, f"Mismatch between reproduced and saved calibrated probabilities: {max_abs_diff}"

    metadata = {
        "artifact_file": "calibration/random_forest_platt_calibrator.joblib",
        "estimator_class": "sklearn.linear_model.LogisticRegression",
        "hyperparameters": {"C": 1e6, "solver": "lbfgs", "random_state": RANDOM_STATE},
        "input_transformation": "safe_logit(p, eps=1e-6) = log(clip(p, 1e-6, 1 - 1e-6) / (1 - clip(p, 1e-6, 1 - 1e-6)))",
        "safe_logit_eps": SAFE_LOGIT_EPS,
        "fitted_strictly_on": "Internal validation split of train.csv (N = 1,934; RA = 456, Non-RA = 1,478; random_state = 42)",
        "test_set_used_in_fitting": False,
        "fitted_coef": float(reloaded_platt.coef_[0][0]),
        "fitted_intercept": float(reloaded_platt.intercept_[0]),
        "verification_test_records": int(len(raw_test_prob)),
        "verification_max_abs_diff_vs_audit_phase3": max_abs_diff,
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "numpy_version": np.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    out_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved persisted estimator to        : {out_joblib}")
    print(f"Saved estimator metadata to         : {out_meta}")
    print("✅ Random Forest Platt calibrator exported and verified successfully!")


if __name__ == "__main__":
    main()
