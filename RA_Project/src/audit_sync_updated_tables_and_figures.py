"""
Synchronizes all updated downstream tables and publication figures into
results/updated_csv/, results/updated_excel/, and results/updated_figures/
using the single-framework Standardized PyTorch ANN (Candidate A Compact, unweighted)
across all 4 configurations, while preserving 100% of original files in results/{csv,excel,figures}/
so pre-audit and post-audit results can be compared side-by-side.

Also enforces Phase 6 statistical & data terminology across all updated figure titles,
axis labels, and table headers:
- "Record-level paired bootstrap" (never claiming verified unique hospital patient IDs)
- "Paired DeLong test (normal-approximation p-value)" (never "exact DeLong test")
- "Held-out internal test split (N = 2,417 records)" (never "independent external cohort")
"""

import json
import shutil
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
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
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import ID_COLUMN, load_test_data

RANDOM_STATE = 42
N_BOOT = 2500

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def fast_metrics(y_b: np.ndarray, prob_b: np.ndarray, threshold: float = 0.50) -> np.ndarray:
    pred = (prob_b >= threshold).astype(np.int32)
    tp = np.sum((y_b == 1) & (pred == 1))
    tn = np.sum((y_b == 0) & (pred == 0))
    fp = np.sum((y_b == 0) & (pred == 1))
    fn = np.sum((y_b == 1) & (pred == 0))
    acc = (tp + tn) / len(y_b)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    roc = roc_auc_score(y_b, prob_b)
    pr = average_precision_score(y_b, prob_b)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return np.array([acc, prec, rec, f1, roc, pr, spec], dtype=np.float64)


def paired_delong_norm(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    xa, ya = pa[y_true == 1], pa[y_true == 0]
    xb, yb = pb[y_true == 1], pb[y_true == 0]
    m, n = len(xa), len(ya)
    psi_a = np.where(xa[:, None] > ya[None, :], 1.0, np.where(xa[:, None] == ya[None, :], 0.5, 0.0))
    psi_b = np.where(xb[:, None] > yb[None, :], 1.0, np.where(xb[:, None] == yb[None, :], 0.5, 0.0))
    s10 = np.cov(np.vstack([psi_a.mean(axis=1), psi_b.mean(axis=1)]), ddof=1)
    s01 = np.cov(np.vstack([psi_a.mean(axis=0), psi_b.mean(axis=0)]), ddof=1)
    s = s10 / m + s01 / n
    diff = float(psi_a.mean() - psi_b.mean())
    se = float(np.sqrt(max(s[0, 0] + s[1, 1] - 2 * s[0, 1], 1e-18)))
    z = diff / se
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "AUC_Model_A": float(psi_a.mean()), "AUC_Model_B": float(psi_b.mean()),
        "AUC_Diff_A_minus_B": diff, "CI95_Low": diff - 1.959964 * se, "CI95_High": diff + 1.959964 * se,
        "DeLong_Z": z, "p_value_normal_approx": p,
    }


def main():
    print("=" * 80)
    print("SYNCHRONIZING UPDATED FRAMEWORK-CONSISTENT TABLES & FIGURES")
    print("=" * 80)

    # Archive pre-audit markdown reports non-destructively if not yet archived
    reports_dir = PROJECT_ROOT / "reports"
    arch_dir = reports_dir / "archive_pre_audit"
    arch_dir.mkdir(parents=True, exist_ok=True)
    for fn in [
        "00_project_audit_report.md",
        "02_ablation_analysis_report.md",
        "03_explainability_report.md",
        "04_statistical_validation_report.md",
        "05_clinical_performance_report.md",
        "06_robustness_and_reliability_report.md",
        "RA_Classification_Research_Paper.md",
    ]:
        src_f = reports_dir / fn
        dst_f = arch_dir / fn
        if src_f.exists() and not dst_f.exists():
            shutil.copy2(src_f, dst_f)

    _, y_test_s = load_test_data(return_X_y=True)
    df_test_full = load_test_data(return_X_y=False)
    y_true = y_test_s.values
    N = len(y_true)

    upd_csv = PROJECT_ROOT / "results" / "updated_csv"
    upd_xlsx = PROJECT_ROOT / "results" / "updated_excel"
    upd_fig = PROJECT_ROOT / "results" / "updated_figures"
    for d in (upd_csv, upd_xlsx, upd_fig):
        d.mkdir(parents=True, exist_ok=True)

    models_dir = PROJECT_ROOT / "models"
    std_ann_base = PROJECT_ROOT / "experiments" / "ann_standardized" / "baseline"
    ann_std_meta = json.loads((std_ann_base / "ann_standardized_metadata.json").read_text(encoding="utf-8"))

    probs_base = {
        "ANN": pd.read_csv(std_ann_base / "test_predictions.csv")["y_proba"].values,
        "XGBoost": pd.read_csv(models_dir / "xgboost" / "xgboost_test_predictions.csv")["y_proba"].values,
        "Logistic Regression": pd.read_csv(models_dir / "logistic_regression" / "logistic_regression_test_predictions.csv")["y_proba"].values,
        "Random Forest": pd.read_csv(models_dir / "random_forest" / "random_forest_test_predictions.csv")["y_proba"].values,
    }
    tuned_base = {
        "ANN": float(ann_std_meta["validation_threshold_selection"]["selected"]),
        "XGBoost": 0.46,
        "Logistic Regression": 0.26,
        "Random Forest": 0.47,
    }
    model_order = ["ANN", "XGBoost", "Logistic Regression", "Random Forest"]
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "Specificity"]

    # 1. Updated Baseline Four-Model Comparison (Standardized PyTorch ANN + Reference Row for Original TF/Keras ANN)
    base_rows = []
    for m in model_order:
        v = fast_metrics(y_true, probs_base[m], 0.50)
        tn, fp, fn, tp = confusion_matrix(y_true, (probs_base[m] >= 0.50).astype(int)).ravel()
        base_rows.append({
            "Model": f"{m} (Standardized PyTorch)" if m == "ANN" else m,
            "Threshold": 0.50,
            "Accuracy": v[0], "Precision": v[1], "Recall": v[2], "F1-Score": v[3],
            "ROC-AUC": v[4], "PR-AUC": v[5], "Specificity": v[6],
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        })
    # Also include Preserved Original TF/Keras ANN reference row
    tf_p = pd.read_csv(models_dir / "ann" / "ann_test_predictions.csv")["predicted_probability"].values
    v_tf = fast_metrics(y_true, tf_p, 0.50)
    tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_true, (tf_p >= 0.50).astype(int)).ravel()
    base_rows.append({
        "Model": "ANN (Preserved Original TF/Keras Reference)",
        "Threshold": 0.50,
        "Accuracy": v_tf[0], "Precision": v_tf[1], "Recall": v_tf[2], "F1-Score": v_tf[3],
        "ROC-AUC": v_tf[4], "PR-AUC": v_tf[5], "Specificity": v_tf[6],
        "TP": int(tp_t), "FP": int(fp_t), "TN": int(tn_t), "FN": int(fn_t),
    })
    df_upd_base = pd.DataFrame(base_rows)
    df_upd_base.to_csv(upd_csv / "04_updated_baseline_model_comparison.csv", index=False)

    # 2. Updated 16-Row Standardized Ablation Table & Degradation Table
    df_upd_abl = pd.read_csv(PROJECT_ROOT / "experiments" / "ann_standardized" / "ablation_16runs_standardized_ann_0.50.csv")
    df_upd_abl.to_csv(upd_csv / "05_updated_blood_marker_ablation_16runs.csv", index=False)

    base_ab_map = df_upd_abl[df_upd_abl["Experiment"] == "Full Features"].set_index("Model")
    deg_rows = []
    ab_mets = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Specificity"]
    for exp_n in ["Without RF + Anti-CCP", "Without ESR + CRP", "Without All Four"]:
        sub = df_upd_abl[df_upd_abl["Experiment"] == exp_n].set_index("Model")
        for m in model_order:
            r = {"Experiment": exp_n, "Model": m}
            for met in ab_mets:
                diff = float(sub.loc[m, met] - base_ab_map.loc[m, met])
                r[f"Delta_{met}_pp"] = diff * 100.0
            deg_rows.append(r)
    df_upd_deg = pd.DataFrame(deg_rows)
    df_upd_deg.to_csv(upd_csv / "06_updated_ablation_degradation_pp.csv", index=False)

    # 3. Updated Baseline Record-Level Stratified Paired Bootstrap + Paired DeLong + McNemar
    pos_i = np.where(y_true == 1)[0]
    neg_i = np.where(y_true == 0)[0]
    rng = np.random.default_rng(RANDOM_STATE)
    yb_fix = np.concatenate([np.ones(len(pos_i), dtype=np.int32), np.zeros(len(neg_i), dtype=np.int32)])

    boot_base = {m: np.zeros((N_BOOT, len(metric_names)), dtype=np.float64) for m in model_order}
    for b in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos_i, size=len(pos_i), replace=True), rng.choice(neg_i, size=len(neg_i), replace=True)])
        for m in model_order:
            boot_base[m][b] = fast_metrics(yb_fix, probs_base[m][idx], 0.50)

    ci_base_rows = []
    for m in model_order:
        pt_v = fast_metrics(y_true, probs_base[m], 0.50)
        for j, met in enumerate(metric_names):
            lo, hi = np.percentile(boot_base[m][:, j], [2.5, 97.5])
            ci_base_rows.append({
                "Model": m, "Metric": met, "Point_Estimate": float(pt_v[j]),
                "CI95_Low": float(lo), "CI95_High": float(hi),
                "Formatted": f"{pt_v[j]:.4f} [{lo:.4f}, {hi:.4f}]",
            })
    df_upd_ci = pd.DataFrame(ci_base_rows)
    df_upd_ci.to_csv(upd_csv / "09a_updated_baseline_stratified_bootstrap_95ci.csv", index=False)

    pairs = [
        ("XGBoost", "Random Forest"),
        ("XGBoost", "ANN"),
        ("Random Forest", "ANN"),
        ("XGBoost", "Logistic Regression"),
        ("Random Forest", "Logistic Regression"),
        ("ANN", "Logistic Regression"),
    ]
    dl_base_rows = []
    mc_base_rows = []
    for ma, mb in pairs:
        dl = paired_delong_norm(y_true, probs_base[ma], probs_base[mb])
        dl_base_rows.append({"Model_A": ma, "Model_B": mb, **dl})

        pa = (probs_base[ma] >= 0.50).astype(int) == y_true
        pb = (probs_base[mb] >= 0.50).astype(int) == y_true
        b_c = int(np.sum(pa & (~pb)))
        c_c = int(np.sum((~pa) & pb))
        disc = b_c + c_c
        chi2 = float((abs(b_c - c_c) - 1.0) ** 2 / disc) if disc > 0 else 0.0
        p_m = float(stats.binomtest(min(b_c, c_c), n=disc, p=0.5).pvalue) if disc > 0 else 1.0
        mc_base_rows.append({
            "Model_A": ma, "Model_B": mb,
            "A_Only_Correct": b_c, "B_Only_Correct": c_c,
            "McNemar_Chi2_CC": chi2, "p_value": p_m,
        })

    df_upd_dl = pd.DataFrame(dl_base_rows)
    rej_d, ph_d, _, _ = multipletests(df_upd_dl["p_value_normal_approx"].values, alpha=0.05, method="holm")
    df_upd_dl["p_value_Holm"] = ph_d
    df_upd_dl["Significant_0.05"] = rej_d
    df_upd_dl.to_csv(upd_csv / "09b_updated_baseline_paired_delong.csv", index=False)

    df_upd_mc = pd.DataFrame(mc_base_rows)
    rej_m, ph_m, _, _ = multipletests(df_upd_mc["p_value"].values, alpha=0.05, method="holm")
    df_upd_mc["p_value_Holm"] = ph_m
    df_upd_mc["Significant_0.05"] = rej_m
    df_upd_mc.to_csv(upd_csv / "09c_updated_baseline_paired_mcnemar_0.50.csv", index=False)

    # 4. Updated Degradation Heatmap (using Standardized PyTorch ANN)
    heat_df = df_upd_deg.copy()
    heat_df["Scenario_Model"] = heat_df["Experiment"] + " | " + heat_df["Model"]
    heat_mat = heat_df.set_index("Scenario_Model")[[f"Delta_{m}_pp" for m in ab_mets]]
    heat_mat.columns = [f"Δ {m} (pp)" for m in ab_mets]

    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    sns.heatmap(
        heat_mat, annot=True, fmt="+.2f", cmap="RdYlGn", center=0.0,
        vmin=min(-25.0, float(heat_mat.values.min())), vmax=max(5.0, float(heat_mat.values.max())),
        linewidths=0.6, linecolor="white", ax=ax, annot_kws={"size": 10, "weight": "bold"},
        cbar_kws={"label": "Change vs. Full-Feature Baseline (Percentage Points, pp)"},
    )
    ax.set_title(
        "Framework-Standardized Blood Marker Ablation Degradation Heatmap (pp vs. Baseline)\n(Held-Out Internal Test Split, N = 2,417 Records, Standard 0.50 Threshold)",
        fontsize=12.8, fontweight="bold", pad=14,
    )
    ax.set_ylabel("Ablation Scenario | Classifier", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Evaluation Metric Change (pp)", fontsize=11.5, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontweight="bold")
    plt.tight_layout()
    plt.savefig(upd_fig / "09_updated_ablation_degradation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 5. Updated Record-Level Stratified Paired Bootstrap Forest Plot
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))
    plot_mets = ["ROC-AUC", "PR-AUC", "Accuracy", "Recall", "Specificity", "F1-Score"]
    colors = {"ANN": "#6A1B9A", "XGBoost": "#D84315", "Logistic Regression": "#1565C0", "Random Forest": "#2E7D32"}
    for idx, met in enumerate(plot_mets):
        ax = axes[idx // 3, idx % 3]
        sub = df_upd_ci[df_upd_ci["Metric"] == met].set_index("Model").reindex(model_order)
        y_pos = np.arange(len(model_order))
        for yi, m in enumerate(model_order):
            pt, lo, hi = sub.loc[m, "Point_Estimate"], sub.loc[m, "CI95_Low"], sub.loc[m, "CI95_High"]
            ax.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt="o", color=colors[m], ecolor=colors[m], elinewidth=2.5, capsize=5, markersize=8)
            ax.text(hi + 0.003, yi, f"{pt:.4f} [{lo:.4f}, {hi:.4f}]", va="center", fontsize=8.8, fontweight="bold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(model_order if idx % 3 == 0 else ["", "", "", ""], fontsize=10.5, fontweight="bold")
        xmin_v = float(sub["CI95_Low"].min()) - 0.015
        xmax_v = float(sub["CI95_High"].max()) + (float(sub["CI95_High"].max() - sub["CI95_Low"].min()) * 0.72 + 0.03)
        ax.set_xlim([xmin_v, min(1.06, xmax_v)])
        ax.set_title(f"{met} (95% Stratified Paired Bootstrap CI)", fontsize=11.8, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
    plt.suptitle(
        f"Record-Level Stratified Paired Bootstrap 95% Confidence Intervals ({N_BOOT:,} Resamples, N = 2,417 Test Records, Threshold = 0.50)",
        fontsize=13.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(upd_fig / "15_updated_record_level_bootstrap_95ci.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Compile Master Updated Excel Workbook combining all new & updated analyses
    df_ab_stat = pd.read_csv(upd_csv / "ablation_statistical_comparison_summary.csv")
    df_cal = pd.read_csv(upd_csv / "probability_calibration_metrics.csv")
    df_dca = pd.read_csv(PROJECT_ROOT / "decision_curve_analysis" / "decision_curve_key_thresholds.csv")
    df_sub = pd.read_csv(upd_csv / "subgroup_metrics_with_95ci.csv")
    df_coh = pd.read_csv(upd_csv / "non_ra_cohort_specificity_with_95ci.csv")

    with pd.ExcelWriter(upd_xlsx / "00_Updated_Master_Research_Tables.xlsx", engine="xlsxwriter") as writer:
        df_upd_base.to_excel(writer, sheet_name="01_Baseline_Comparison", index=False)
        df_upd_abl.to_excel(writer, sheet_name="02_Standardized_Ablation_16", index=False)
        df_upd_deg.to_excel(writer, sheet_name="03_Ablation_Deltas_pp", index=False)
        df_ab_stat.to_excel(writer, sheet_name="04_Ablation_Stats_Summary", index=False)
        df_upd_dl.to_excel(writer, sheet_name="05_Baseline_Paired_DeLong", index=False)
        df_upd_mc.to_excel(writer, sheet_name="06_Baseline_Paired_McNemar", index=False)
        df_upd_ci.to_excel(writer, sheet_name="07_RecordLevel_Bootstrap_CI", index=False)
        df_cal.to_excel(writer, sheet_name="08_Probability_Calibration", index=False)
        df_dca.to_excel(writer, sheet_name="09_Decision_Curve_Summary", index=False)
        df_sub.to_excel(writer, sheet_name="10_Subgroup_95CIs", index=False)
        df_coh.to_excel(writer, sheet_name="11_NonRA_Cohort_Spec_95CIs", index=False)

    print("\n--- UPDATED BASELINE PAIRED DELONG TESTS (STANDARDIZED PYTORCH ANN) ---")
    print(df_upd_dl[["Model_A", "Model_B", "AUC_Diff_A_minus_B", "DeLong_Z", "p_value_normal_approx", "p_value_Holm", "Significant_0.05"]].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n--- UPDATED BASELINE PAIRED MCNEMAR TESTS @ 0.50 (STANDARDIZED PYTORCH ANN) ---")
    print(df_upd_mc.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n✅ All updated tables and figures synchronized cleanly!")


if __name__ == "__main__":
    main()
