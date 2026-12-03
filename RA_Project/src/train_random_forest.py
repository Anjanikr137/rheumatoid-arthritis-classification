"""
Random Forest Classifier Pipeline for Rheumatoid Arthritis (RA) vs Non-RA Classification.

Follows the exact shared experimental protocol used by ANN (08_ann.ipynb),
XGBoost (07_xgboost.ipynb), and Logistic Regression:
- Standardized 14 clinical input features loaded via src.data_loader
  (Disease, Target_RA, and patient_row_id strictly excluded from X).
- Shared stratified 80:20 train/test split (9,668 train / 2,417 test, seed=42).
- Internal stratified 80:20 train/validation split from train.csv
  (7,734 sub-train / 1,934 validation, seed=42).
- Leakage-free ColumnTransformer fitted strictly on X_train_sub:
  * Numeric (7): SimpleImputer(strategy='median') — NO feature scaling required for trees
  * Categorical (7): SimpleImputer(strategy='constant', fill_value='Missing')
                     + OneHotEncoder(handle_unknown='ignore', sparse_output=False)
  Expands 14 raw features into the exact 27 processed features.
- Systematic validation tuning across n_estimators, max_depth, min_samples_split,
  min_samples_leaf, max_features, and class_weight (None, 'balanced', 'balanced_subsample').
- Validation-only threshold selection (Recall >= 90% rule) reported separately alongside
  the standard 0.50 threshold.
- Single unbiased evaluation on the held-out test set (2,417 records) and feature
  importance extraction.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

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


def create_rf_preprocessor() -> ColumnTransformer:
    """Create leakage-free preprocessor expanding 14 clinical features into 27 unscaled encoded features."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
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
        "Log_Loss": float(log_loss(y_true, np.clip(y_proba, 1e-7, 1 - 1e-7))),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Support_RA": int((y_true == 1).sum()),
        "Support_Non_RA": int((y_true == 0).sum()),
    }


def main():
    print("=" * 72)
    print("06. RANDOM FOREST CLASSIFIER — RHEUMATOID ARTHRITIS CLASSIFICATION")
    print("=" * 72)

    # 1. Load shared stratified splits
    X_train_full, y_train_full = load_train_data(return_X_y=True)
    X_test, y_test = load_test_data(return_X_y=True)
    df_train_full = load_train_data(return_X_y=False)
    df_test_full = load_test_data(return_X_y=False)
    feature_names = get_feature_names()

    # Defensive assertions
    assert X_train_full.shape == (9668, 14)
    assert X_test.shape == (2417, 14)
    assert list(X_train_full.columns) == feature_names
    assert list(X_test.columns) == feature_names
    for forbidden in [TRACE_COLUMN, TARGET_COLUMN, ID_COLUMN]:
        assert forbidden not in X_train_full.columns
        assert forbidden not in X_test.columns
    assert len(set(df_train_full[ID_COLUMN]).intersection(set(df_test_full[ID_COLUMN]))) == 0

    # 2. Internal sub-train / validation split (identical to ANN, XGBoost, Logistic Regression)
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

    # 3. Fit preprocessing strictly on X_train_sub (no scaling for Random Forest)
    preprocessor = create_rf_preprocessor()
    X_tr_proc = preprocessor.fit_transform(X_train_sub)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)
    transformed_feature_names = preprocessor.get_feature_names_out().tolist()

    assert X_tr_proc.shape == (7734, 27), f"Expected 27 features, got {X_tr_proc.shape}"
    assert np.isfinite(X_tr_proc).all() and np.isfinite(X_val_proc).all() and np.isfinite(X_test_proc).all()
    print(f"Processed feature count: {len(transformed_feature_names)} (unscaled, exact 27 features)")

    # 4. Structured Validation Hyperparameter Experiments
    # Exploring: class_weight, n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features
    candidate_configs = [
        # --- Group A: Class Weight Comparison on Baseline ---
        {"Candidate": "Baseline_unweighted", "n_estimators": 200, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Baseline_balanced", "n_estimators": 200, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced"},
        {"Candidate": "Baseline_balanced_sub", "n_estimators": 200, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced_subsample"},

        # --- Group B: n_estimators Sweep (with regularized leaves to avoid pure memorization) ---
        {"Candidate": "Est_100_d12_l2", "n_estimators": 100, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Est_200_d12_l2", "n_estimators": 200, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Est_300_d12_l2", "n_estimators": 300, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Est_500_d12_l2", "n_estimators": 500, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},

        # --- Group C: max_depth Sweep ---
        {"Candidate": "Depth_6_est300", "n_estimators": 300, "max_depth": 6, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_8_est300", "n_estimators": 300, "max_depth": 8, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_10_est300", "n_estimators": 300, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_14_est300", "n_estimators": 300, "max_depth": 14, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_18_est300", "n_estimators": 300, "max_depth": 18, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Depth_None_est300", "n_estimators": 300, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},

        # --- Group D: min_samples_split & min_samples_leaf Sweep ---
        {"Candidate": "Split2_Leaf1_d12", "n_estimators": 300, "max_depth": 12, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Split10_Leaf2_d12", "n_estimators": 300, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Split10_Leaf4_d12", "n_estimators": 300, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Split20_Leaf4_d12", "n_estimators": 300, "max_depth": 12, "min_samples_split": 20, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": None},
        {"Candidate": "Split20_Leaf8_d12", "n_estimators": 300, "max_depth": 12, "min_samples_split": 20, "min_samples_leaf": 8, "max_features": "sqrt", "class_weight": None},

        # --- Group E: max_features Sweep ('sqrt', 'log2', 0.5, 0.7) ---
        {"Candidate": "Feat_log2_d12_l2", "n_estimators": 300, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "log2", "class_weight": None},
        {"Candidate": "Feat_0.5_d10_l4", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.5_d12_l2", "n_estimators": 300, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.5_d12_l4", "n_estimators": 300, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.5_d14_l4", "n_estimators": 300, "max_depth": 14, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.5_d8_l4", "n_estimators": 300, "max_depth": 8, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Feat_0.7_d10_l4", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.7, "class_weight": None},

        # --- Group F: Balanced Class Weight Counterparts across Tuned Regimes ---
        {"Candidate": "Bal_d10_s10_l4_sqrt", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": "balanced"},
        {"Candidate": "Bal_d12_s5_l2_sqrt", "n_estimators": 300, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"},
        {"Candidate": "Bal_d12_s10_l4_f0.5", "n_estimators": 300, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": "balanced"},
        {"Candidate": "Bal_d10_s10_l4_f0.5", "n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": "balanced"},
        {"Candidate": "BalSub_d12_s10_l4_f0.5", "n_estimators": 300, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": "balanced_subsample"},
        {"Candidate": "Est500_d10_s10_l4_f0.5", "n_estimators": 500, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
        {"Candidate": "Est500_d12_s10_l4_f0.5", "n_estimators": 500, "max_depth": 12, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.5, "class_weight": None},
    ]

    val_records = []
    trained_candidates = {}

    print(f"\nEvaluating {len(candidate_configs)} Random Forest configurations on validation split...")
    t_start = time.time()
    for cfg in candidate_configs:
        rf = RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_split=cfg["min_samples_split"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
            class_weight=cfg["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        t0 = time.time()
        rf.fit(X_tr_proc, y_train_sub)
        elapsed = time.time() - t0

        tr_proba = rf.predict_proba(X_tr_proc)[:, 1]
        val_proba = rf.predict_proba(X_val_proc)[:, 1]
        val_m = evaluate_predictions(y_val.values, val_proba, threshold=0.50)
        tr_prauc = float(average_precision_score(y_train_sub, tr_proba))
        tr_rocauc = float(roc_auc_score(y_train_sub, tr_proba))

        rec = {
            "Candidate": cfg["Candidate"],
            "n_estimators": cfg["n_estimators"],
            "max_depth": str(cfg["max_depth"]),
            "min_samples_split": cfg["min_samples_split"],
            "min_samples_leaf": cfg["min_samples_leaf"],
            "max_features": str(cfg["max_features"]),
            "class_weight": str(cfg["class_weight"]),
            "Train_PR_AUC": round(tr_prauc, 6),
            "Val_PR_AUC": round(val_m["PR_AUC"], 6),
            "Overfit_Gap_PR_AUC": round(tr_prauc - val_m["PR_AUC"], 6),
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
        trained_candidates[cfg["Candidate"]] = (cfg, rf)

    print(f"Completed {len(candidate_configs)} candidates in {time.time() - t_start:.2f}s.")

    results_df = pd.DataFrame(val_records).sort_values(
        by=["Val_PR_AUC", "Val_ROC_AUC", "Val_F1_0.5"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    print("\nTop 10 Validation Candidates (sorted by Val_PR_AUC):")
    print(results_df.head(10)[[
        "Candidate", "Val_PR_AUC", "Val_ROC_AUC", "Overfit_Gap_PR_AUC",
        "Val_F1_0.5", "Val_Recall_0.5", "Val_Precision_0.5", "Val_Specificity_0.5"
    ]].to_string(index=False))

    # Select winner by primary metric Val_PR_AUC (consistent with ANN and XGBoost)
    winner_row = results_df.iloc[0]
    winner_name = winner_row["Candidate"]
    selected_cfg, selected_model = trained_candidates[winner_name]

    # 5-fold Stratified CV on X_train_sub for corroborating stability check
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_pipe = Pipeline([
        ("preprocessor", create_rf_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=selected_cfg["n_estimators"],
            max_depth=selected_cfg["max_depth"],
            min_samples_split=selected_cfg["min_samples_split"],
            min_samples_leaf=selected_cfg["min_samples_leaf"],
            max_features=selected_cfg["max_features"],
            class_weight=selected_cfg["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    cv_roc = cross_val_score(cv_pipe, X_train_sub, y_train_sub, cv=skf, scoring="roc_auc")
    cv_pr = cross_val_score(cv_pipe, X_train_sub, y_train_sub, cv=skf, scoring="average_precision")
    print(f"\nSelected Winner: {winner_name}")
    print(f"  Hyperparameters: {selected_cfg}")
    print(f"  5-Fold CV on Sub-Train -> ROC-AUC: {cv_roc.mean():.4f} ± {cv_roc.std():.4f} | "
          f"PR-AUC: {cv_pr.mean():.4f} ± {cv_pr.std():.4f}")

    # 5. Validation-Only Threshold Optimization (matching ANN/XGBoost Recall >= 90% rule)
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
    print("HELD-OUT TEST SET RESULTS — RANDOM FOREST (N = 2,417)")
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

    # 7. Extract Feature Importance Scores (27 Processed Features + Aggregated 14 Raw Features)
    importances = selected_model.feature_importances_
    feat_imp_df = pd.DataFrame({
        "Feature": transformed_feature_names,
        "Gini_Importance": importances,
    }).sort_values("Gini_Importance", ascending=False).reset_index(drop=True)

    def map_parent_feature(col_name: str) -> str:
        if col_name.startswith("num__"):
            return col_name.replace("num__", "")
        if col_name.startswith("cat__"):
            rest = col_name.replace("cat__", "")
            for cat_col in CATEGORICAL_FEATURES:
                if rest.startswith(cat_col + "_"):
                    return cat_col
        return col_name

    feat_imp_df["Clinical_Variable"] = feat_imp_df["Feature"].apply(map_parent_feature)
    agg_imp_df = (
        feat_imp_df.groupby("Clinical_Variable", as_index=False)["Gini_Importance"]
        .sum()
        .sort_values("Gini_Importance", ascending=False)
        .reset_index(drop=True)
    )

    print("\nTop 10 Processed Feature Importances (Gini):")
    print(feat_imp_df.head(10).to_string(index=False))

    # 8. Save Artifacts & Publication Visualizations
    model_dir = PROJECT_ROOT / "models" / "random_forest"
    model_dir.mkdir(parents=True, exist_ok=True)

    inference_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", selected_model),
    ])
    joblib.dump(inference_pipeline, model_dir / "random_forest_pipeline.joblib")
    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    joblib.dump(selected_model, model_dir / "random_forest_model.joblib")

    results_df.to_csv(model_dir / "random_forest_validation_results.csv", index=False)
    feat_imp_df.to_csv(model_dir / "random_forest_feature_importance.csv", index=False)
    agg_imp_df.to_csv(model_dir / "random_forest_clinical_feature_importance.csv", index=False)

    test_metrics_csv_df = pd.DataFrame([
        {"Operating_Point": "Default_0.50", **test_metrics_default},
        {"Operating_Point": f"Validation_Tuned_{selected_threshold:.2f}", **test_metrics_selected},
    ])
    test_metrics_csv_df.to_csv(model_dir / "random_forest_test_metrics.csv", index=False)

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
    with open(model_dir / "random_forest_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics_json, f, indent=2)

    test_preds_df = pd.DataFrame({
        "patient_row_id": df_test_full[ID_COLUMN].values,
        "y_true": y_test.values,
        "y_proba": test_proba,
        "y_pred_default_0.50": test_preds_default,
        f"y_pred_threshold_{selected_threshold:.2f}": test_preds_selected,
    })
    test_preds_df.to_csv(model_dir / "random_forest_test_predictions.csv", index=False)

    metadata = {
        "model_name": "Random Forest Classifier",
        "selected_candidate": winner_name,
        "random_seed": RANDOM_STATE,
        "input_features_count": 14,
        "input_features": feature_names,
        "transformed_features_count": len(transformed_feature_names),
        "transformed_feature_names": transformed_feature_names,
        "preprocessing": {
            "numeric_features": NUMERIC_FEATURES,
            "numeric_strategy": "SimpleImputer(strategy='median') — unscaled",
            "categorical_features": CATEGORICAL_FEATURES,
            "categorical_strategy": "SimpleImputer(strategy='constant', fill_value='Missing') + OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
        },
        "hyperparameters": {
            "n_estimators": selected_cfg["n_estimators"],
            "max_depth": selected_cfg["max_depth"],
            "min_samples_split": selected_cfg["min_samples_split"],
            "min_samples_leaf": selected_cfg["min_samples_leaf"],
            "max_features": selected_cfg["max_features"],
            "class_weight": selected_cfg["class_weight"],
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
    with open(model_dir / "random_forest_metadata.json", "w", encoding="utf-8") as f:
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
            cm, annot=annot, fmt="", cmap="Greens", cbar=False, ax=ax,
            xticklabels=["Non-RA (0)", "RA (1)"],
            yticklabels=["Non-RA (0)", "RA (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"Random Forest — {title_str}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
    plt.suptitle("Random Forest Held-Out Test Confusion Matrices (N = 2,417)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(model_dir / "random_forest_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot 2: ROC Curve ---
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(fpr, tpr, color="#2E7D32", lw=2.5, label=f"Random Forest (ROC-AUC = {test_metrics_default['ROC_AUC']:.4f})")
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
    ax.set_title("Random Forest Receiver Operating Characteristic (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(model_dir / "random_forest_roc_curve.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot 3: Precision-Recall Curve ---
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_proba)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(rec_curve, prec_curve, color="#2E7D32", lw=2.5, label=f"Random Forest (PR-AUC = {test_metrics_default['PR_AUC']:.4f})")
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
    ax.set_title("Random Forest Precision-Recall Curve (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)
    ax.set_xlim([0.0, 1.03])
    ax.set_ylim([0.0, 1.03])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(model_dir / "random_forest_precision_recall_curve.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot 4: Publication-Quality Feature Importance Graph (Dual Panel: 27 Processed & 14 Clinical) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    sorted_27 = feat_imp_df.sort_values("Gini_Importance", ascending=True)
    ax1.barh(sorted_27["Feature"], sorted_27["Gini_Importance"], color="#2E7D32", edgecolor="#1B5E20", alpha=0.9)
    ax1.set_xlabel("Mean Decrease in Impurity (Gini Importance)", fontsize=11)
    ax1.set_title("All 27 Processed Features", fontsize=12, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.3)
    for i, val in enumerate(sorted_27["Gini_Importance"]):
        if val >= 0.01:
            ax1.text(val + 0.003, i, f"{val:.3f}", va="center", fontsize=8.5)
    ax1.set_xlim([0, sorted_27["Gini_Importance"].max() * 1.15])

    sorted_14 = agg_imp_df.sort_values("Gini_Importance", ascending=True)
    ax2.barh(sorted_14["Clinical_Variable"], sorted_14["Gini_Importance"], color="#00695C", edgecolor="#004D40", alpha=0.9)
    ax2.set_xlabel("Aggregated Gini Importance (Summed Across Encoded Levels)", fontsize=11)
    ax2.set_title("Aggregated by 14 Clinical Input Features", fontsize=12, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.3)
    for i, val in enumerate(sorted_14["Gini_Importance"]):
        ax2.text(val + 0.003, i, f"{val:.3f}", va="center", fontsize=9)
    ax2.set_xlim([0, sorted_14["Gini_Importance"].max() * 1.15])

    plt.suptitle(
        "Random Forest Feature Importance — Rheumatoid Arthritis Classification\n(Reflects predictive association within the model, not causal clinical effect)",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(model_dir / "random_forest_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 9. Reload Verification
    reloaded_pipe = joblib.load(model_dir / "random_forest_pipeline.joblib")
    reloaded_proba = reloaded_pipe.predict_proba(X_test)[:, 1]
    assert np.allclose(reloaded_proba, test_proba, atol=1e-7), "Reloaded pipeline probabilities mismatch!"
    print("\n✅ All Random Forest artifacts saved and reload-verified in:", model_dir)


if __name__ == "__main__":
    main()
