"""
Cross-Model Benchmark and Publication Visualization Suite for RA vs Non-RA Classification.

Compares all four models on the identical 2,417-record held-out test split:
1. Artificial Neural Network (ANN) — loaded from saved models/ann/ artifacts
2. XGBoost Classifier              — loaded from saved models/xgboost/ artifacts
3. Logistic Regression             — loaded from saved models/logistic_regression/ artifacts
4. Random Forest Classifier        — loaded from saved models/random_forest/ artifacts

Strict Audit Guarantees:
- Never modifies or alters existing ANN or XGBoost artifacts or metrics.
- Verifies exact row-by-row identity of patient_row_id and y_true across all 4 models.
- Reports comparison tables separately at the standard 0.50 decision threshold and
  at each model's validation-selected clinical threshold (Recall >= 90% criterion).
- Generates publication-quality ROC curves, Precision-Recall curves, grouped metric
  bar charts, confusion matrices, and feature importance copies in evaluation/results/.
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import ID_COLUMN, load_test_data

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


def main():
    print("=" * 76)
    print("FOUR-MODEL BENCHMARK & COMPARATIVE EVALUATION (N = 2,417 HELD-OUT TEST SET)")
    print("=" * 76)

    # 1. Load canonical test split for ground-truth verification
    X_test, y_test = load_test_data(return_X_y=True)
    df_test_full = load_test_data(return_X_y=False)
    canonical_ids = df_test_full[ID_COLUMN].values
    canonical_y = y_test.values

    # 2. Load saved metrics JSONs and test prediction CSVs for all 4 models
    models_root = PROJECT_ROOT / "models"

    ann_metrics = json.loads((models_root / "ann" / "ann_test_metrics.json").read_text(encoding="utf-8"))
    xgb_metrics = json.loads((models_root / "xgboost" / "xgboost_test_metrics.json").read_text(encoding="utf-8"))
    lr_metrics = json.loads((models_root / "logistic_regression" / "logistic_regression_test_metrics.json").read_text(encoding="utf-8"))
    rf_metrics = json.loads((models_root / "random_forest" / "random_forest_test_metrics.json").read_text(encoding="utf-8"))

    ann_preds = pd.read_csv(models_root / "ann" / "ann_test_predictions.csv")
    xgb_preds = pd.read_csv(models_root / "xgboost" / "xgboost_test_predictions.csv")
    lr_preds = pd.read_csv(models_root / "logistic_regression" / "logistic_regression_test_predictions.csv")
    rf_preds = pd.read_csv(models_root / "random_forest" / "random_forest_test_predictions.csv")

    # 3. Strict Cross-Model Test Cohort Identity Verification
    for name, df_p, y_col in [
        ("ANN", ann_preds, "true_label"),
        ("XGBoost", xgb_preds, "y_true"),
        ("Logistic Regression", lr_preds, "y_true"),
        ("Random Forest", rf_preds, "y_true"),
    ]:
        assert len(df_p) == 2417, f"{name} prediction count != 2417"
        assert np.array_equal(df_p["patient_row_id"].values, canonical_ids), f"{name} patient_row_id mismatch!"
        assert np.array_equal(df_p[y_col].values, canonical_y), f"{name} y_true mismatch!"
    print("✅ Verified: All 4 models evaluated on the exact same 2,417 patient_row_id test records in identical order.")

    # Extract standardized metric records
    # A) Standard 0.50 Threshold
    ann_def = ann_metrics["default_threshold_0_50"]
    xgb_def = xgb_metrics["at_default_threshold"]
    lr_def = lr_metrics["at_default_threshold"]
    rf_def = rf_metrics["at_default_threshold"]

    # Compute XGBoost default 0.50 confusion matrix counts from its exact saved probabilities
    xgb_pred_050 = (xgb_preds["y_proba"].values >= 0.50).astype(int)
    xgb_tn05, xgb_fp05, xgb_fn05, xgb_tp05 = confusion_matrix(canonical_y, xgb_pred_050).ravel()
    assert abs(accuracy_score(canonical_y, xgb_pred_050) - xgb_def["Accuracy"]) < 1e-7

    default_rows = [
        {
            "Model": "ANN",
            "Threshold": 0.50,
            "Accuracy": ann_def["Accuracy"],
            "Precision": ann_def["Precision"],
            "Recall": ann_def["Recall_Sensitivity"],
            "F1-Score": ann_def["F1_Score"],
            "ROC-AUC": ann_def["ROC_AUC"],
            "Specificity": ann_def["Specificity"],
            "PR-AUC": ann_def["PR_AUC"],
            "TP": ann_def["TP"],
            "FP": ann_def["FP"],
            "TN": ann_def["TN"],
            "FN": ann_def["FN"],
        },
        {
            "Model": "XGBoost",
            "Threshold": 0.50,
            "Accuracy": xgb_def["Accuracy"],
            "Precision": xgb_def["Precision"],
            "Recall": xgb_def["Recall_Sensitivity"],
            "F1-Score": xgb_def["F1_Score"],
            "ROC-AUC": xgb_def["ROC_AUC"],
            "Specificity": xgb_def["Specificity"],
            "PR-AUC": xgb_def["PR_AUC"],
            "TP": int(xgb_tp05),
            "FP": int(xgb_fp05),
            "TN": int(xgb_tn05),
            "FN": int(xgb_fn05),
        },
        {
            "Model": "Logistic Regression",
            "Threshold": 0.50,
            "Accuracy": lr_def["Accuracy"],
            "Precision": lr_def["Precision"],
            "Recall": lr_def["Recall_Sensitivity"],
            "F1-Score": lr_def["F1_Score"],
            "ROC-AUC": lr_def["ROC_AUC"],
            "Specificity": lr_def["Specificity"],
            "PR-AUC": lr_def["PR_AUC"],
            "TP": lr_def["TP"],
            "FP": lr_def["FP"],
            "TN": lr_def["TN"],
            "FN": lr_def["FN"],
        },
        {
            "Model": "Random Forest",
            "Threshold": 0.50,
            "Accuracy": rf_def["Accuracy"],
            "Precision": rf_def["Precision"],
            "Recall": rf_def["Recall_Sensitivity"],
            "F1-Score": rf_def["F1_Score"],
            "ROC-AUC": rf_def["ROC_AUC"],
            "Specificity": rf_def["Specificity"],
            "PR-AUC": rf_def["PR_AUC"],
            "TP": rf_def["TP"],
            "FP": rf_def["FP"],
            "TN": rf_def["TN"],
            "FN": rf_def["FN"],
        },
    ]
    df_default = pd.DataFrame(default_rows)

    # B) Validation-Tuned Thresholds (Recall >= 90% criterion selected strictly on validation split)
    ann_sel = ann_metrics["selected_threshold_0_39"]
    xgb_sel = xgb_metrics["at_selected_threshold"]
    lr_sel = lr_metrics["at_selected_threshold"]
    rf_sel = rf_metrics["at_selected_threshold"]

    tuned_rows = [
        {
            "Model": "ANN",
            "Threshold": ann_sel["Threshold"],
            "Accuracy": ann_sel["Accuracy"],
            "Precision": ann_sel["Precision"],
            "Recall": ann_sel["Recall_Sensitivity"],
            "F1-Score": ann_sel["F1_Score"],
            "ROC-AUC": ann_sel["ROC_AUC"],
            "Specificity": ann_sel["Specificity"],
            "PR-AUC": ann_sel["PR_AUC"],
            "TP": ann_sel["TP"],
            "FP": ann_sel["FP"],
            "TN": ann_sel["TN"],
            "FN": ann_sel["FN"],
        },
        {
            "Model": "XGBoost",
            "Threshold": xgb_sel["Threshold"],
            "Accuracy": xgb_sel["Accuracy"],
            "Precision": xgb_sel["Precision"],
            "Recall": xgb_sel["Recall_Sensitivity"],
            "F1-Score": xgb_sel["F1_Score"],
            "ROC-AUC": xgb_sel["ROC_AUC"],
            "Specificity": xgb_sel["Specificity"],
            "PR-AUC": xgb_sel["PR_AUC"],
            "TP": xgb_sel["TP"],
            "FP": xgb_sel["FP"],
            "TN": xgb_sel["TN"],
            "FN": xgb_sel["FN"],
        },
        {
            "Model": "Logistic Regression",
            "Threshold": lr_sel["Threshold"],
            "Accuracy": lr_sel["Accuracy"],
            "Precision": lr_sel["Precision"],
            "Recall": lr_sel["Recall_Sensitivity"],
            "F1-Score": lr_sel["F1_Score"],
            "ROC-AUC": lr_sel["ROC_AUC"],
            "Specificity": lr_sel["Specificity"],
            "PR-AUC": lr_sel["PR_AUC"],
            "TP": lr_sel["TP"],
            "FP": lr_sel["FP"],
            "TN": lr_sel["TN"],
            "FN": lr_sel["FN"],
        },
        {
            "Model": "Random Forest",
            "Threshold": rf_sel["Threshold"],
            "Accuracy": rf_sel["Accuracy"],
            "Precision": rf_sel["Precision"],
            "Recall": rf_sel["Recall_Sensitivity"],
            "F1-Score": rf_sel["F1_Score"],
            "ROC-AUC": rf_sel["ROC_AUC"],
            "Specificity": rf_sel["Specificity"],
            "PR-AUC": rf_sel["PR_AUC"],
            "TP": rf_sel["TP"],
            "FP": rf_sel["FP"],
            "TN": rf_sel["TN"],
            "FN": rf_sel["FN"],
        },
    ]
    df_tuned = pd.DataFrame(tuned_rows)

    print("\n--- TABLE 1: FOUR-MODEL COMPARISON AT STANDARD THRESHOLD (0.50) ---")
    core_cols = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Specificity"]
    print(df_default[core_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- TABLE 2: FOUR-MODEL COMPARISON AT VALIDATION-TUNED THRESHOLDS (Recall >= 90% Rule) ---")
    tuned_cols = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Specificity", "PR-AUC"]
    print(df_tuned[tuned_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 4. Save Comparison CSVs in evaluation/results/
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Primary comparison table at standard 0.50 threshold (exact schema requested)
    df_default[core_cols].to_csv(results_dir / "model_comparison_metrics.csv", index=False)
    df_default.to_csv(results_dir / "model_comparison_default_0.50_detailed.csv", index=False)
    df_tuned.to_csv(results_dir / "model_comparison_tuned_threshold_detailed.csv", index=False)

    df_combined = pd.concat([
        df_default.assign(Threshold_Regime="Standard (0.50)"),
        df_tuned.assign(Threshold_Regime="Validation-Tuned (Recall>=90%)"),
    ], ignore_index=True)
    df_combined.to_csv(results_dir / "model_comparison_all_regimes.csv", index=False)

    # Copy individual model confusion matrices & RF feature importance into evaluation/results/ as well
    shutil.copy2(
        models_root / "logistic_regression" / "logistic_regression_confusion_matrix.png",
        results_dir / "logistic_regression_confusion_matrix.png",
    )
    shutil.copy2(
        models_root / "random_forest" / "random_forest_confusion_matrix.png",
        results_dir / "random_forest_confusion_matrix.png",
    )
    shutil.copy2(
        models_root / "random_forest" / "random_forest_feature_importance.png",
        results_dir / "random_forest_feature_importance.png",
    )

    # 5. Publication-Quality Comparative Visualizations
    model_curves = [
        ("XGBoost", xgb_preds["y_proba"].values, xgb_def["ROC_AUC"], xgb_def["PR_AUC"], "#D84315", "-"),
        ("Random Forest", rf_preds["y_proba"].values, rf_def["ROC_AUC"], rf_def["PR_AUC"], "#2E7D32", "-."),
        ("ANN", ann_preds["predicted_probability"].values, ann_def["ROC_AUC"], ann_def["PR_AUC"], "#6A1B9A", "--"),
        ("Logistic Regression", lr_preds["y_proba"].values, lr_def["ROC_AUC"], lr_def["PR_AUC"], "#1565C0", ":"),
    ]

    # --- Plot A: Combined ROC Curves (All 4 Models) ---
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    for name, proba, r_auc, _, color, ls in model_curves:
        fpr, tpr, _ = roc_curve(canonical_y, proba)
        ax.plot(fpr, tpr, color=color, linestyle=ls, lw=2.4, label=f"{name} (ROC-AUC = {r_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#757575", linestyle="--", lw=1.2, label="Chance Baseline (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
    ax.set_title("Receiver Operating Characteristic (ROC) Comparison — Held-Out Test Set (N = 2,417)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=10.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.grid(True, alpha=0.3)

    # Zoomed inset on top-left corner [0, 0.25] x [0.75, 1.0] for crisp visual separation
    inset = ax.inset_axes([0.40, 0.28, 0.52, 0.45])
    for name, proba, _, _, color, ls in model_curves:
        fpr, tpr, _ = roc_curve(canonical_y, proba)
        inset.plot(fpr, tpr, color=color, linestyle=ls, lw=2.0)
    inset.set_xlim([0.0, 0.22])
    inset.set_ylim([0.75, 1.0])
    inset.set_title("High-Sensitivity Region Zoom", fontsize=9.5, fontweight="bold")
    inset.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "roc_curves_all_models.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot B: Combined Precision-Recall Curves (All 4 Models) ---
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    for name, proba, _, p_auc, color, ls in model_curves:
        prec, rec, _ = precision_recall_curve(canonical_y, proba)
        ax.plot(rec, prec, color=color, linestyle=ls, lw=2.4, label=f"{name} (PR-AUC = {p_auc:.4f})")
    ax.axhline(y=canonical_y.mean(), color="#757575", linestyle="--", lw=1.2, label=f"Baseline RA Prevalence ({canonical_y.mean():.3f})")
    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=12)
    ax.set_title("Precision-Recall Curve Comparison — Held-Out Test Set (N = 2,417)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=10.5)
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.03])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "pr_curves_all_models.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Plot C: Grouped Bar Chart Comparing Accuracy, Precision, Recall, and F1-Score (Standard 0.50 Threshold) ---
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score"]
    palette = ["#6A1B9A", "#D84315", "#1565C0", "#2E7D32"]  # ANN, XGBoost, LR, RF

    for df_source, suffix, title_tag in [
        (df_default, "metrics_comparison_bar_chart.png", "Standard Decision Threshold (0.50)"),
        (df_tuned, "metrics_comparison_bar_chart_tuned.png", "Validation-Tuned Thresholds (Recall ≥ 90% Criterion)"),
    ]:
        fig, ax = plt.subplots(figsize=(11.5, 6.5))
        x = np.arange(len(metrics_to_plot))
        width = 0.19

        for idx, (_, row) in enumerate(df_source.iterrows()):
            vals = [row[m] for m in metrics_to_plot]
            offset = (idx - 1.5) * width
            lbl = row["Model"] if "Standard" in title_tag else f"{row['Model']} (t={row['Threshold']:.2f})"
            bars = ax.bar(x + offset, vals, width, label=lbl, color=palette[idx], edgecolor="#222", alpha=0.92)
            for b in bars:
                h = b.get_height()
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    h + 0.008,
                    f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", rotation=0,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(["Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score"], fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Score", fontsize=12)
        ax.set_ylim([0.65, 1.03])
        ax.set_title(f"Four-Model Performance Comparison — {title_tag}\n(Held-Out Test Cohort, N = 2,417)", fontsize=13.5, fontweight="bold")
        ax.legend(loc="lower right", frameon=True, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(results_dir / suffix, dpi=300, bbox_inches="tight")
        plt.close()

    # --- Plot D: 2x2 Confusion Matrix Grid for All Four Models (Standard 0.50 Threshold) ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))
    cmaps = ["Purples", "Oranges", "Blues", "Greens"]
    for idx, (_, row) in enumerate(df_default.iterrows()):
        ax = axes[idx // 2, idx % 2]
        cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array([
            [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ])
        sns.heatmap(
            cm, annot=annot, fmt="", cmap=cmaps[idx], cbar=False, ax=ax,
            xticklabels=["Non-RA (0)", "RA (1)"],
            yticklabels=["Non-RA (0)", "RA (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(
            f"{row['Model']} (Threshold = 0.50)\nAcc={row['Accuracy']:.2%} | Sens={row['Recall']:.2%} | Spec={row['Specificity']:.2%} | F1={row['F1-Score']:.4f}",
            fontsize=11, fontweight="bold",
        )
        ax.set_xlabel("Predicted Label", fontsize=10.5)
        ax.set_ylabel("True Label", fontsize=10.5)
    plt.suptitle("Held-Out Test Confusion Matrices Across All Four Models (Threshold = 0.50, N = 2,417)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(results_dir / "all_models_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\n✅ Saved all comparison tables and publication visualizations to:", results_dir)


if __name__ == "__main__":
    main()
