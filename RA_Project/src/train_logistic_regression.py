"""
Logistic Regression Pipeline for Rheumatoid Arthritis (RA) vs Non-RA Classification.

Follows the exact shared experimental protocol used by ANN (08_ann.ipynb) and
XGBoost (07_xgboost.ipynb):
- Standardized 14 clinical input features loaded via src.data_loader
  (Disease, Target_RA, and patient_row_id strictly excluded from X).
- Shared stratified 80:20 train/test split (9,668 train / 2,417 test, seed=42).
- Internal stratified 80:20 train/validation split from train.csv
  (7,734 sub-train / 1,934 validation, seed=42).
- Leakage-free ColumnTransformer fitted strictly on X_train_sub:
  * Numeric (7): SimpleImputer(strategy='median') + StandardScaler()
  * Categorical (7): SimpleImputer(strategy='constant', fill_value='Missing')
                     + OneHotEncoder(handle_unknown='ignore', sparse_output=False)
  Expands 14 raw features into the exact 27 processed features used by ANN/XGBoost.
- Controlled validation tuning over regularization family (L2, L1, ElasticNet),
  inverse regularization strength C, solver, and class_weight (None vs 'balanced'),
  plus 5-fold Stratified CV on X_train_sub for stability verification.
- Optional validation-only threshold selection maximizing validation F1 subject to
  Recall >= 0.90 (reported separately alongside standard 0.50 threshold).
- Single unbiased evaluation on the held-out test set (2,417 records).
"""

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TRACE_COLUMN,
    get_feature_names,
    load_test_data,
    load_train_data,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 150,
})


def create_lr_preprocessor() -> ColumnTransformer:
    """Create leakage-free preprocessor expanding 14 clinical features into 27 scaled/encoded features."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.50) -> dict:
    """Compute comprehensive binary clinical classification metrics at a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "Threshold": round(float(threshold), 2),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall_Sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": specificity,
        "F1_Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_proba)),
        "PR_AUC": float(average_precision_score(y_true, y_proba)),
        "Log_Loss": float(log_loss(y_true, y_proba)),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Support_RA": int((y_true == 1).sum()),
        "Support_Non_RA": int((y_true == 0).sum()),
    }


def main():
    print("=" * 72)
    print("05. LOGISTIC REGRESSION — RHEUMATOID ARTHRITIS CLASSIFICATION")
    print("=" * 72)

    # 1. Load shared stratified splits
    X_train_full, y_train_full = load_train_data(return_X_y=True)
    X_test, y_test = load_test_data(return_X_y=True)
    df_train_full = load_train_data(return_X_y=False)
    df_test_full = load_test_data(return_X_y=False)
    feature_names = get_feature_names()

    # Defensive data contract & anti-leakage checks
    assert X_train_full.shape == (9668, 14), f"Expected (9668, 14), got {X_train_full.shape}"
    assert X_test.shape == (2417, 14), f"Expected (2417, 14), got {X_test.shape}"
    assert list(X_train_full.columns) == feature_names
    assert list(X_test.columns) == feature_names
    for forbidden in [TRACE_COLUMN, TARGET_COLUMN, ID_COLUMN]:
        assert forbidden not in X_train_full.columns, f"Leakage column {forbidden} in X_train_full"
        assert forbidden not in X_test.columns, f"Leakage column {forbidden} in X_test"
    assert len(set(df_train_full[ID_COLUMN]).intersection(set(df_test_full[ID_COLUMN]))) == 0

    # 2. Internal sub-train / validation split (identical to ANN and XGBoost)
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )
    assert X_train_sub.shape == (7734, 14)
    assert X_val.shape == (1934, 14)

    print(f"Sub-train:  {X_train_sub.shape} | Positive RA: {int(y_train_sub.sum())} ({y_train_sub.mean():.2%})")
    print(f"Validation: {X_val.shape} | Positive RA: {int(y_val.sum())} ({y_val.mean():.2%})")
    print(f"Test:       {X_test.shape} | Positive RA: {int(y_test.sum())} ({y_test.mean():.2%})")

    # 3. Fit preprocessing strictly on X_train_sub
    preprocessor = create_lr_preprocessor()
    X_tr_proc = preprocessor.fit_transform(X_train_sub)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)
    transformed_feature_names = preprocessor.get_feature_names_out().tolist()

    assert X_tr_proc.shape == (7734, 27), f"Expected 27 features, got {X_tr_proc.shape}"
    assert np.isfinite(X_tr_proc).all() and np.isfinite(X_val_proc).all() and np.isfinite(X_test_proc).all()
    print(f"Processed feature count: {len(transformed_feature_names)} (exact match with ANN/XGBoost)")

    # 4. Controlled Hyperparameter & Regularization Tuning on Validation Set
    # Note: In scikit-learn 1.8+, l1_ratio=0.0 is L2, l1_ratio=1.0 is L1, and 0 < l1_ratio < 1 is ElasticNet.
    candidate_grid = []
    for cw_label, cw_val in [("unweighted", None), ("balanced", "balanced")]:
        # L2 regularization with lbfgs across C values
        for c_val in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0]:
            candidate_grid.append({
                "Candidate": f"L2_C{c_val}_{cw_label}",
                "reg_type": "L2",
                "C": c_val,
                "l1_ratio": 0.0,
                "solver": "lbfgs",
                "class_weight": cw_val,
            })
        # L1 regularization with saga across C values
        for c_val in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:
            candidate_grid.append({
                "Candidate": f"L1_C{c_val}_{cw_label}",
                "reg_type": "L1",
                "C": c_val,
                "l1_ratio": 1.0,
                "solver": "saga",
                "class_weight": cw_val,
            })
        # ElasticNet (l1_ratio = 0.5) with saga across C values
        for c_val in [0.05, 0.1, 0.5, 1.0, 5.0]:
            candidate_grid.append({
                "Candidate": f"ElasticNet0.5_C{c_val}_{cw_label}",
                "reg_type": "ElasticNet",
                "C": c_val,
                "l1_ratio": 0.5,
                "solver": "saga",
                "class_weight": cw_val,
            })

    val_records = []
    trained_candidates = {}

    print(f"\nEvaluating {len(candidate_grid)} Logistic Regression configurations on validation split...")
    t_start = time.time()
    for cfg in candidate_grid:
        clf = LogisticRegression(
            C=cfg["C"],
            l1_ratio=cfg["l1_ratio"],
            solver=cfg["solver"],
            class_weight=cfg["class_weight"],
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
        t0 = time.time()
        clf.fit(X_tr_proc, y_train_sub)
        elapsed = time.time() - t0

        tr_proba = clf.predict_proba(X_tr_proc)[:, 1]
        val_proba = clf.predict_proba(X_val_proc)[:, 1]
        val_m = evaluate_predictions(y_val.values, val_proba, threshold=0.50)
        tr_prauc = float(average_precision_score(y_train_sub, tr_proba))
        tr_rocauc = float(roc_auc_score(y_train_sub, tr_proba))

        nonzero_coefs = int(np.sum(np.abs(clf.coef_.ravel()) > 1e-6))

        rec = {
            "Candidate": cfg["Candidate"],
            "reg_type": cfg["reg_type"],
            "C": cfg["C"],
            "l1_ratio": cfg["l1_ratio"],
            "solver": cfg["solver"],
            "class_weight": str(cfg["class_weight"]),
            "NonZero_Coefs": nonzero_coefs,
            "Train_PR_AUC": round(tr_prauc, 6),
            "Val_PR_AUC": round(val_m["PR_AUC"], 6),
            "Val_ROC_AUC": round(val_m["ROC_AUC"], 6),
            "Val_Log_Loss": round(val_m["Log_Loss"], 6),
            "Val_F1_0.5": round(val_m["F1_Score"], 6),
            "Val_Recall_0.5": round(val_m["Recall_Sensitivity"], 6),
            "Val_Precision_0.5": round(val_m["Precision"], 6),
            "Val_Specificity_0.5": round(val_m["Specificity"], 6),
            "Val_Accuracy_0.5": round(val_m["Accuracy"], 6),
            "Time_s": round(elapsed, 3),
        }
        val_records.append(rec)
        trained_candidates[cfg["Candidate"]] = (cfg, clf)

    print(f"Completed {len(candidate_grid)} candidates in {time.time() - t_start:.2f}s.")

    results_df = pd.DataFrame(val_records).sort_values(
        by=["Val_PR_AUC", "Val_ROC_AUC", "Val_F1_0.5"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    print("\nTop 10 Validation Candidates (sorted by Val_PR_AUC):")
    print(results_df.head(10)[[
        "Candidate", "Val_PR_AUC", "Val_ROC_AUC", "Val_Log_Loss",
        "Val_F1_0.5", "Val_Recall_0.5", "Val_Precision_0.5", "Val_Specificity_0.5"
    ]].to_string(index=False))

    # Also compare best unweighted vs best balanced explicitly
    best_unweighted = results_df[results_df["class_weight"] == "None"].iloc[0]
    best_balanced = results_df[results_df["class_weight"] == "balanced"].iloc[0]
    print("\nClass Weight Comparison on Validation Set:")
    print(f"  Best Unweighted ({best_unweighted['Candidate']}): "
          f"PR-AUC={best_unweighted['Val_PR_AUC']:.4f}, ROC-AUC={best_unweighted['Val_ROC_AUC']:.4f}, "
          f"F1@0.5={best_unweighted['Val_F1_0.5']:.4f}, Recall@0.5={best_unweighted['Val_Recall_0.5']:.4f}, "
          f"Spec@0.5={best_unweighted['Val_Specificity_0.5']:.4f}")
    print(f"  Best Balanced   ({best_balanced['Candidate']}): "
          f"PR-AUC={best_balanced['Val_PR_AUC']:.4f}, ROC-AUC={best_balanced['Val_ROC_AUC']:.4f}, "
          f"F1@0.5={best_balanced['Val_F1_0.5']:.4f}, Recall@0.5={best_balanced['Val_Recall_0.5']:.4f}, "
          f"Spec@0.5={best_balanced['Val_Specificity_0.5']:.4f}")

    # Select overall winner by primary criterion Val_PR_AUC (consistent with ANN and XGBoost)
    winner_row = results_df.iloc[0]
    winner_name = winner_row["Candidate"]
    selected_cfg, selected_model = trained_candidates[winner_name]

    # Perform 5-fold Stratified CV on X_train_sub for the selected model configuration
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_pipe = Pipeline([
        ("preprocessor", create_lr_preprocessor()),
        ("classifier", LogisticRegression(
            C=selected_cfg["C"],
            l1_ratio=selected_cfg["l1_ratio"],
            solver=selected_cfg["solver"],
            class_weight=selected_cfg["class_weight"],
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])
    cv_roc = cross_val_score(cv_pipe, X_train_sub, y_train_sub, cv=skf, scoring="roc_auc")
    cv_pr = cross_val_score(cv_pipe, X_train_sub, y_train_sub, cv=skf, scoring="average_precision")
    print(f"\nSelected Winner: {winner_name}")
    print(f"  5-Fold CV on Sub-Train -> ROC-AUC: {cv_roc.mean():.4f} ± {cv_roc.std():.4f} | "
          f"PR-AUC: {cv_pr.mean():.4f} ± {cv_pr.std():.4f}")

    # 5. Validation-Only Threshold Optimization (matching ANN/XGBoost Recall >= 0.90 rule)
    val_proba_winner = selected_model.predict_proba(X_val_proc)[:, 1]
    thresholds = np.round(np.arange(0.10, 0.901, 0.01), 2)
    thresh_rows = [evaluate_predictions(y_val.values, val_proba_winner, t) for t in thresholds]
    thresh_df = pd.DataFrame(thresh_rows)

    eligible_df = thresh_df[thresh_df["Recall_Sensitivity"] >= 0.90]
    if not eligible_df.empty:
        best_t_idx = eligible_df["F1_Score"].idxmax()
        selected_threshold = float(eligible_df.loc[best_t_idx, "Threshold"])
        threshold_rationale = "Maximized validation F1-score among thresholds achieving RA Recall >= 90%"
    else:
        best_t_idx = thresh_df["F1_Score"].idxmax()
        selected_threshold = float(thresh_df.loc[best_t_idx, "Threshold"])
        threshold_rationale = "Fallback: Maximized validation F1-score (no threshold met Recall >= 90%)"

    val_metrics_default = evaluate_predictions(y_val.values, val_proba_winner, 0.50)
    val_metrics_selected = evaluate_predictions(y_val.values, val_proba_winner, selected_threshold)

    print(f"\nValidation Performance at Default Threshold (0.50):")
    print(f"  Acc={val_metrics_default['Accuracy']:.4f} | Prec={val_metrics_default['Precision']:.4f} | "
          f"Rec={val_metrics_default['Recall_Sensitivity']:.4f} | Spec={val_metrics_default['Specificity']:.4f} | "
          f"F1={val_metrics_default['F1_Score']:.4f}")
    print(f"Validation Performance at Selected Threshold ({selected_threshold:.2f}):")
    print(f"  Acc={val_metrics_selected['Accuracy']:.4f} | Prec={val_metrics_selected['Precision']:.4f} | "
          f"Rec={val_metrics_selected['Recall_Sensitivity']:.4f} | Spec={val_metrics_selected['Specificity']:.4f} | "
          f"F1={val_metrics_selected['F1_Score']:.4f}")

    # 6. Single Unbiased Held-Out Test Evaluation
    test_proba = selected_model.predict_proba(X_test_proc)[:, 1]
    test_preds_default = (test_proba >= 0.50).astype(int)
    test_preds_selected = (test_proba >= selected_threshold).astype(int)

    test_metrics_default = evaluate_predictions(y_test.values, test_proba, 0.50)
    test_metrics_selected = evaluate_predictions(y_test.values, test_proba, selected_threshold)

    print("\n" + "=" * 72)
    print("HELD-OUT TEST SET RESULTS — LOGISTIC REGRESSION (N = 2,417)")
    print("=" * 72)
    for label, m in [
        ("Standard Threshold (0.50)", test_metrics_default),
        (f"Validation-Tuned Threshold ({selected_threshold:.2f})", test_metrics_selected),
    ]:
        print(f"\n[{label}]")
        print(f"  Accuracy:           {m['Accuracy']:.4f} ({m['Accuracy']*100:.2f}%)")
        print(f"  Precision:          {m['Precision']:.4f} ({m['Precision']*100:.2f}%)")
        print(f"  Recall/Sensitivity: {m['Recall_Sensitivity']:.4f} ({m['Recall_Sensitivity']*100:.2f}%)")
        print(f"  Specificity:        {m['Specificity']:.4f} ({m['Specificity']*100:.2f}%)")
        print(f"  F1-Score:           {m['F1_Score']:.4f}")
        print(f"  ROC-AUC:            {m['ROC_AUC']:.4f}")
        print(f"  PR-AUC:             {m['PR_AUC']:.4f}")
        print(f"  Confusion Matrix:   TP={m['TP']}, FP={m['FP']}, TN={m['TN']}, FN={m['FN']}")

    print("\nClassification Report (Standard Threshold = 0.50):")
    print(classification_report(y_test, test_preds_default, target_names=["Non-RA (0)", "RA (1)"], digits=4))

    # 7. Extract Coefficients and Odds Ratios
    coefs = selected_model.coef_.ravel()
    coef_df = pd.DataFrame({
        "Feature": transformed_feature_names,
        "Coefficient": coefs,
        "Abs_Coefficient": np.abs(coefs),
        "Odds_Ratio": np.exp(coefs),
    }).sort_values("Abs_Coefficient", ascending=False).reset_index(drop=True)

    # 8. Save Artifacts & Publication Visualizations
    model_dir = PROJECT_ROOT / "models" / "logistic_regression"
    model_dir.mkdir(parents=True, exist_ok=True)

    # End-to-end inference pipeline (raw 14 features -> predictions)
    inference_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", selected_model),
    ])
    joblib.dump(inference_pipeline, model_dir / "logistic_regression_pipeline.joblib")
    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    joblib.dump(selected_model, model_dir / "logistic_regression_model.joblib")

    # Save CSVs & JSONs
    results_df.to_csv(model_dir / "logistic_regression_validation_results.csv", index=False)
    coef_df.to_csv(model_dir / "logistic_regression_coefficients.csv", index=False)

    test_metrics_csv_df = pd.DataFrame([
        {"Operating_Point": "Default_0.50", **test_metrics_default},
        {"Operating_Point": f"Validation_Tuned_{selected_threshold:.2f}", **test_metrics_selected},
    ])
    test_metrics_csv_df.to_csv(model_dir / "logistic_regression_test_metrics.csv", index=False)

    test_metrics_json = {
        "at_default_threshold": test_metrics_default,
        "at_selected_threshold": test_metrics_selected,
        "classification_report_default_0_50": classification_report(
            y_test, test_preds_default, target_names=["Non-RA", "RA"], output_dict=True
        ),
        "classification_report_selected_threshold": classification_report(
            y_test, test_preds_selected, target_names=["Non-RA", "RA"], output_dict=True
        ),
    }
    with open(model_dir / "logistic_regression_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics_json, f, indent=2)

    test_preds_df = pd.DataFrame({
        "patient_row_id": df_test_full[ID_COLUMN].values,
        "y_true": y_test.values,
        "y_proba": test_proba,
        "y_pred_default_0.50": test_preds_default,
        f"y_pred_threshold_{selected_threshold:.2f}": test_preds_selected,
    })
    test_preds_df.to_csv(model_dir / "logistic_regression_test_predictions.csv", index=False)

    metadata = {
        "model_name": "Logistic Regression Classifier",
        "selected_candidate": winner_name,
        "random_seed": RANDOM_STATE,
        "input_features_count": 14,
        "input_features": feature_names,
        "transformed_features_count": len(transformed_feature_names),
        "transformed_feature_names": transformed_feature_names,
        "preprocessing": {
            "numeric_features": NUMERIC_FEATURES,
            "numeric_strategy": "SimpleImputer(strategy='median') + StandardScaler()",
            "categorical_features": CATEGORICAL_FEATURES,
            "categorical_strategy": "SimpleImputer(strategy='constant', fill_value='Missing') + OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
        },
        "hyperparameters": {
            "regularization_type": selected_cfg["reg_type"],
            "C": selected_cfg["C"],
            "l1_ratio": selected_cfg["l1_ratio"],
            "solver": selected_cfg["solver"],
            "class_weight": selected_cfg["class_weight"],
            "max_iter": 2000,
            "random_state": RANDOM_STATE,
        },
        "cross_validation_5fold_subtrain": {
            "roc_auc_mean": float(cv_roc.mean()),
            "roc_auc_std": float(cv_roc.std()),
            "pr_auc_mean": float(cv_pr.mean()),
            "pr_auc_std": float(cv_pr.std()),
        },
        "training_configuration": {
            "internal_train_size": int(X_train_sub.shape[0]),
            "validation_size": int(X_val.shape[0]),
            "test_size": int(X_test.shape[0]),
        },
        "decision_threshold": {
            "default": 0.50,
            "selected": selected_threshold,
            "rationale": threshold_rationale,
        },
        "validation_metrics": {
            "at_default_threshold": val_metrics_default,
            "at_selected_threshold": val_metrics_selected,
        },
        "test_metrics": {
            "at_default_threshold": test_metrics_default,
            "at_selected_threshold": test_metrics_selected,
        },
        "dependencies": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(model_dir / "logistic_regression_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # --- Plot 1: Confusion Matrix (Dual panel: Standard 0.50 & Validation-Tuned Threshold) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, preds, title_str in [
        (axes[0], test_preds_default, "Standard Threshold (0.50)"),
        (axes[1], test_preds_selected, f"Validation-Tuned Threshold ({selected_threshold:.2f})"),
    ]:
        cm = confusion_matrix(y_test, preds)
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array([
            [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ])
        sns.heatmap(
            cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Non-RA (0)", "RA (1)"],
            yticklabels=["Non-RA (0)", "RA (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"Logistic Regression — {title_str}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
    plt.suptitle("Logistic Regression Held-Out Test Confusion Matrices (N = 2,417)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(model_dir / "logistic_regression_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot 2: ROC Curve ---
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(fpr, tpr, color="#1565C0", lw=2.5, label=f"Logistic Regression (ROC-AUC = {test_metrics_default['ROC_AUC']:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random Classifier (AUC = 0.5000)")
    ax.scatter(
        [1.0 - test_metrics_default["Specificity"]],
        [test_metrics_default["Recall_Sensitivity"]],
        color="#FF6F00", s=90, zorder=5,
        label=f"Default Threshold 0.50 (Sens={test_metrics_default['Recall_Sensitivity']:.3f}, Spec={test_metrics_default['Specificity']:.3f})",
    )
    ax.scatter(
        [1.0 - test_metrics_selected["Specificity"]],
        [test_metrics_selected["Recall_Sensitivity"]],
        color="#D32F2F", marker="D", s=80, zorder=6,
        label=f"Tuned Threshold {selected_threshold:.2f} (Sens={test_metrics_selected['Recall_Sensitivity']:.3f}, Spec={test_metrics_selected['Specificity']:.3f})",
    )
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
    ax.set_title("Logistic Regression Receiver Operating Characteristic (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(model_dir / "logistic_regression_roc_curve.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot 3: Precision-Recall Curve ---
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_proba)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(rec_curve, prec_curve, color="#1565C0", lw=2.5, label=f"Logistic Regression (PR-AUC = {test_metrics_default['PR_AUC']:.4f})")
    ax.axhline(y=y_test.mean(), color="gray", linestyle="--", lw=1.2, label=f"Baseline Prevalence ({y_test.mean():.3f})")
    ax.scatter(
        [test_metrics_default["Recall_Sensitivity"]],
        [test_metrics_default["Precision"]],
        color="#FF6F00", s=90, zorder=5,
        label=f"Default Threshold 0.50 (P={test_metrics_default['Precision']:.3f}, R={test_metrics_default['Recall_Sensitivity']:.3f})",
    )
    ax.scatter(
        [test_metrics_selected["Recall_Sensitivity"]],
        [test_metrics_selected["Precision"]],
        color="#D32F2F", marker="D", s=80, zorder=6,
        label=f"Tuned Threshold {selected_threshold:.2f} (P={test_metrics_selected['Precision']:.3f}, R={test_metrics_selected['Recall_Sensitivity']:.3f})",
    )
    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=12)
    ax.set_title("Logistic Regression Precision-Recall Curve (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)
    ax.set_xlim([0.0, 1.03])
    ax.set_ylim([0.0, 1.03])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(model_dir / "logistic_regression_precision_recall_curve.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot 4: Standardized Coefficients Plot (Clinical Interpretability) ---
    top_coef = coef_df.sort_values("Coefficient", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    bar_colors = ["#D32F2F" if c > 0 else "#1976D2" for c in top_coef["Coefficient"]]
    ax.barh(top_coef["Feature"], top_coef["Coefficient"], color=bar_colors, edgecolor="#222", alpha=0.88)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_xlabel("Standardized Log-Odds Coefficient", fontsize=12)
    ax.set_title("Logistic Regression Feature Coefficients (Positive = Pro-RA Association)", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(model_dir / "logistic_regression_coefficients.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 9. Reload Verification
    reloaded_pipe = joblib.load(model_dir / "logistic_regression_pipeline.joblib")
    reloaded_proba = reloaded_pipe.predict_proba(X_test)[:, 1]
    assert np.allclose(reloaded_proba, test_proba, atol=1e-7), "Reloaded pipeline probabilities mismatch!"
    print("\n✅ All Logistic Regression artifacts saved and reload-verified in:", model_dir)


if __name__ == "__main__":
    main()
