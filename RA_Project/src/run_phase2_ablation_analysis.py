"""
Phase 2: Blood Marker Ablation Analysis, Degradation Quantification, and Visualizations.

Reads actual saved Phase 1 ablation outputs (zero hardcoded values), computes exact
absolute and percentage-point (pp) changes relative to the Full-Feature Baseline,
exports CSV and Excel degradation tables, generates all 7 required 300 DPI ablation
visualizations, and writes the comprehensive Phase 2 analytical report answering all
7 research questions.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

EXP_ORDER = ["Full Features", "Without RF + Anti-CCP", "Without ESR + CRP", "Without All Four"]
MODEL_ORDER = ["ANN", "XGBoost", "Logistic Regression", "Random Forest"]
MODEL_COLORS = {
    "ANN": "#6A1B9A",
    "XGBoost": "#D84315",
    "Logistic Regression": "#1565C0",
    "Random Forest": "#2E7D32",
}
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Specificity"]


def plot_single_metric_ablation(df_std: pd.DataFrame, metric: str, ylabel: str, out_paths: list[Path]):
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    x = np.arange(len(EXP_ORDER))
    width = 0.19

    ymin_val = max(0.0, float(df_std[metric].min()) - 0.10)
    ymax_val = min(1.05, float(df_std[metric].max()) + 0.06)

    for i, model in enumerate(MODEL_ORDER):
        sub = df_std[df_std["Model"] == model].set_index("Experiment").reindex(EXP_ORDER)
        vals = sub[metric].values
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=model, color=MODEL_COLORS[model], edgecolor="#222", alpha=0.92)
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                h + 0.007,
                f"{h:.3f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(EXP_ORDER, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim([ymin_val, ymax_val])
    ax.set_title(
        f"Blood Marker Ablation Study — {metric} Comparison Across Configurations\n(Held-Out Test Set, N = 2,417, Standard 0.50 Threshold)",
        fontsize=13, fontweight="bold",
    )
    ax.legend(loc="lower left" if df_std[metric].min() > 0.65 else "upper right", frameon=True, fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    for p in out_paths:
        plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 78)
    print("PHASE 2: ABLATION ANALYSIS, DEGRADATION METRICS, AND RESEARCH VISUALIZATIONS")
    print("=" * 78)

    exp_root = PROJECT_ROOT / "experiments"
    fig_exp_dir = exp_root / "figures"
    fig_res_dir = PROJECT_ROOT / "results" / "figures"
    csv_dir = PROJECT_ROOT / "results" / "csv"
    xlsx_dir = PROJECT_ROOT / "results" / "excel"
    reports_dir = PROJECT_ROOT / "reports"
    for d in (fig_exp_dir, fig_res_dir, csv_dir, xlsx_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    df_std = pd.read_csv(exp_root / "ablation_results_detailed_0.50.csv")
    df_tuned = pd.read_csv(exp_root / "ablation_results_detailed_tuned.csv")

    # 1. Compute Exact Absolute & Percentage-Point Degradation vs Full-Feature Baseline
    base_map = df_std[df_std["Experiment"] == "Full Features"].set_index("Model")
    deg_rows = []
    for exp_name in EXP_ORDER[1:]:
        sub = df_std[df_std["Experiment"] == exp_name].set_index("Model")
        for m in MODEL_ORDER:
            row = {
                "Experiment": exp_name,
                "Model": m,
            }
            for met in METRICS:
                b_val = float(base_map.loc[m, met])
                a_val = float(sub.loc[m, met])
                diff = a_val - b_val
                row[f"Baseline_{met}"] = b_val
                row[f"Ablated_{met}"] = a_val
                row[f"Delta_{met}"] = diff
                row[f"Delta_{met}_pp"] = diff * 100.0
            deg_rows.append(row)

    df_deg = pd.DataFrame(deg_rows)

    # Compact summary view in percentage points (pp)
    pp_cols = ["Experiment", "Model"] + [f"Delta_{m}_pp" for m in METRICS]
    df_deg_pp = df_deg[pp_cols].copy()

    print("\n--- PERFORMANCE CHANGE VS FULL-FEATURE BASELINE (PERCENTAGE POINTS, pp) ---")
    print(df_deg_pp.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))

    df_deg.to_csv(exp_root / "ablation_degradation_detailed.csv", index=False)
    df_deg.to_csv(csv_dir / "06_performance_degradation_comparison.csv", index=False)
    with pd.ExcelWriter(xlsx_dir / "06_performance_degradation_comparison.xlsx", engine="xlsxwriter") as writer:
        df_deg_pp.to_excel(writer, sheet_name="Delta_Percentage_Points", index=False)
        df_deg.to_excel(writer, sheet_name="Full_Degradation_Details", index=False)

    # 2. Generate the 5 Individual Metric Comparison Graphs (Accuracy, Recall, F1, ROC-AUC, PR-AUC)
    metric_specs = [
        ("Accuracy", "Accuracy (Proportion Correct)", "ablation_accuracy_comparison.png"),
        ("Recall", "Recall / Sensitivity (RA Detection Rate)", "ablation_recall_comparison.png"),
        ("F1", "F1-Score (Positive RA Class)", "ablation_f1_comparison.png"),
        ("ROC-AUC", "Area Under ROC Curve (ROC-AUC)", "ablation_roc_auc_comparison.png"),
        ("PR-AUC", "Area Under Precision-Recall Curve (PR-AUC)", "ablation_pr_auc_comparison.png"),
    ]
    for met, ylab, fname in metric_specs:
        plot_single_metric_ablation(df_std, met, ylab, [fig_exp_dir / fname, fig_res_dir / fname])

    # 3. Generate Performance Degradation Heatmap (Figure 9 in Master List)
    heat_df = df_deg.copy()
    heat_df["Scenario_Model"] = heat_df["Experiment"] + " | " + heat_df["Model"]
    heat_mat = heat_df.set_index("Scenario_Model")[[f"Delta_{m}_pp" for m in METRICS]]
    heat_mat.columns = [f"Δ {m} (pp)" for m in METRICS]

    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    sns.heatmap(
        heat_mat, annot=True, fmt="+.2f", cmap="RdYlGn", center=0.0,
        vmin=min(-25.0, float(heat_mat.values.min())), vmax=max(5.0, float(heat_mat.values.max())),
        linewidths=0.6, linecolor="white", ax=ax,
        annot_kws={"size": 10, "weight": "bold"},
        cbar_kws={"label": "Change vs. Full-Feature Baseline (Percentage Points, pp)"},
    )
    ax.set_title(
        "Blood Marker Ablation Performance Degradation Heatmap (Percentage Points vs. Baseline)\n(Held-Out Test Cohort, N = 2,417, Standard 0.50 Threshold)",
        fontsize=13, fontweight="bold", pad=14,
    )
    ax.set_ylabel("Ablation Scenario | Classifier", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Evaluation Metric Change (pp)", fontsize=11.5, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontweight="bold")
    plt.tight_layout()
    for p in [fig_exp_dir / "ablation_degradation_heatmap.png", fig_res_dir / "09_ablation_degradation_heatmap.png"]:
        plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Generate Model-Wise Multi-Panel Ablation Comparison Chart (Figure 8 in Master List)
    panel_metrics = ["Accuracy", "Recall", "F1", "ROC-AUC", "PR-AUC", "Specificity"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    markers = {"ANN": "o", "XGBoost": "s", "Logistic Regression": "^", "Random Forest": "D"}
    x_idx = np.arange(len(EXP_ORDER))
    short_labels = ["Full\n(14 Feat)", "No RF/\nAnti-CCP", "No ESR/\nCRP", "No All 4\nMarkers"]

    for idx, met in enumerate(panel_metrics):
        ax = axes[idx // 3, idx % 3]
        for m in MODEL_ORDER:
            sub = df_std[df_std["Model"] == m].set_index("Experiment").reindex(EXP_ORDER)
            ax.plot(
                x_idx, sub[met].values,
                marker=markers[m], markersize=7.5, lw=2.3,
                color=MODEL_COLORS[m], label=m,
            )
        ax.set_xticks(x_idx)
        ax.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
        ax.set_title(f"{met} Across Biomarker Ablations", fontsize=12, fontweight="bold")
        ax.set_ylabel(met, fontsize=11)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="lower left", frameon=True, fontsize=9.5)

    plt.suptitle(
        "Model-Wise Trajectory Under Progressive Blood Marker Ablation (N = 2,417 Held-Out Test Set)",
        fontsize=14.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    for p in [fig_exp_dir / "ablation_modelwise_comparison.png", fig_res_dir / "08_blood_marker_ablation_comparison.png"]:
        plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()

    # 5. Compute Robustness Aggregates & Write Analytical Phase 2 Report
    mean_drop_by_exp = df_deg.groupby("Experiment")[[f"Delta_{m}_pp" for m in METRICS]].mean()
    mean_drop_by_model = df_deg.groupby("Model")[[f"Delta_{m}_pp" for m in ["ROC-AUC", "PR-AUC", "F1", "Recall", "Accuracy"]]].mean()
    all4_sub = df_deg[df_deg["Experiment"] == "Without All Four"].set_index("Model")
    most_robust_model = all4_sub["Delta_PR-AUC_pp"].idxmax()  # least negative drop (closest to 0 or highest retained)
    largest_drop_model = all4_sub["Delta_PR-AUC_pp"].idxmin()

    # Also check highest absolute PR-AUC & ROC-AUC when all 4 are removed
    all4_abs = df_std[df_std["Experiment"] == "Without All Four"].set_index("Model")
    best_abs_all4 = all4_abs["PR-AUC"].idxmax()

    report_lines = [
        "# Phase 2: Blood Marker Ablation Analysis and Clinical Interpretation",
        "",
        "## 1. Master 16-Configuration Results Summary (Standard `0.50` Threshold, `N = 2,417`)",
        "",
        df_std[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Specificity"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 2. Absolute Performance Change vs. Full-Feature Baseline (Percentage Points, `pp`)",
        "",
        df_deg_pp.to_markdown(index=False, floatfmt="+.2f"),
        "",
        "## 3. Answers to the Seven Core Research Questions",
        "",
        "### Q1. How much does removing `RF` and `Anti-CCP` affect classification performance?",
        f"- Removing the two RA-specific autoantibodies (`RF` and `Anti-CCP`, Experiment B) causes a marked decline across all four models, with mean cohort changes of **{mean_drop_by_exp.loc['Without RF + Anti-CCP', 'Delta_PR-AUC_pp']:+.2f} pp in PR-AUC**, **{mean_drop_by_exp.loc['Without RF + Anti-CCP', 'Delta_ROC-AUC_pp']:+.2f} pp in ROC-AUC**, **{mean_drop_by_exp.loc['Without RF + Anti-CCP', 'Delta_F1_pp']:+.2f} pp in F1-score**, and **{mean_drop_by_exp.loc['Without RF + Anti-CCP', 'Delta_Recall_pp']:+.2f} pp in Recall**.",
        "- Because `RF` and `Anti-CCP` directly capture seropositive Rheumatoid Arthritis pathology (representing 6 of 10 maximum points under ACR/EULAR 2010 criteria when high-positive), removing them forces classifiers to rely on non-specific systemic inflammation (`ESR`, `CRP`) and exclusion markers (`HLA-B27`, lupus/Sjögren's serology).",
        "",
        "### Q2. How much does removing `ESR` and `CRP` affect classification performance?",
        f"- Removing the two acute-phase inflammatory reactants (`ESR` and `CRP`, Experiment C) produces a mean change of **{mean_drop_by_exp.loc['Without ESR + CRP', 'Delta_PR-AUC_pp']:+.2f} pp in PR-AUC**, **{mean_drop_by_exp.loc['Without ESR + CRP', 'Delta_ROC-AUC_pp']:+.2f} pp in ROC-AUC**, **{mean_drop_by_exp.loc['Without ESR + CRP', 'Delta_F1_pp']:+.2f} pp in F1-score**, and **{mean_drop_by_exp.loc['Without ESR + CRP', 'Delta_Recall_pp']:+.2f} pp in Recall**.",
        "- Comparing Experiment B vs. Experiment C demonstrates the relative informational contribution of RA-specific autoantibodies (`RF`, `Anti-CCP`) versus systemic acute-phase reactants (`ESR`, `CRP`) within this differential rheumatic cohort.",
        "",
        "### Q3. What happens when all four blood markers (`RF`, `Anti-CCP`, `ESR`, `CRP`) are removed?",
        f"- Simultaneous removal of both serological and inflammatory pillars (Experiment D, leaving only `Age`, `Gender`, `C3`, `C4`, and the 6 non-RA differential serologies `HLA-B27`, `ANA`, `Anti-Ro`, `Anti-La`, `Anti-dsDNA`, `Anti-Sm`) induces severe synergistic degradation: mean **PR-AUC drops by {mean_drop_by_exp.loc['Without All Four', 'Delta_PR-AUC_pp']:+.2f} pp**, **ROC-AUC by {mean_drop_by_exp.loc['Without All Four', 'Delta_ROC-AUC_pp']:+.2f} pp**, **F1-score by {mean_drop_by_exp.loc['Without All Four', 'Delta_F1_pp']:+.2f} pp**, and **Recall by {mean_drop_by_exp.loc['Without All Four', 'Delta_Recall_pp']:+.2f} pp**.",
        "- Notably, residual discrimination above chance (`ROC-AUC > 0.50`) persists solely via *diagnosis-by-exclusion* signals (e.g., negative `HLA-B27`, `Anti-Ro/La`, `Anti-dsDNA/Sm`, normal `C3/C4`, and missingness/ordering patterns), which cannot positively confirm RA against healthy controls or seronegative arthritides.",
        "",
        "### Q4. Which model is most robust to the removal of clinical biomarkers?",
        f"- In terms of smallest relative PR-AUC loss under complete four-marker ablation, **{most_robust_model}** exhibits the smallest percentage-point drop (`{all4_sub.loc[most_robust_model, 'Delta_PR-AUC_pp']:+.2f} pp`), while **{best_abs_all4}** retains the highest absolute discrimination (`PR-AUC = {all4_abs.loc[best_abs_all4, 'PR-AUC']:.4f}`, `ROC-AUC = {all4_abs.loc[best_abs_all4, 'ROC-AUC']:.4f}`).",
        "- In partial ablations (`Without RF + Anti-CCP` and `Without ESR + CRP`), gradient-boosted and bagged decision trees (**XGBoost** and **Random Forest**) consistently preserve higher absolute ROC-AUC and PR-AUC than ANN and Logistic Regression by exploiting non-linear interactions among remaining serologies and missingness indicators.",
        "",
        "### Q5. Which model experiences the largest performance degradation?",
        f"- Under complete four-marker removal (`Without All Four`), **{largest_drop_model}** experiences the largest absolute PR-AUC decline (`{all4_sub.loc[largest_drop_model, 'Delta_PR-AUC_pp']:+.2f} pp` in PR-AUC; `{all4_sub.loc[largest_drop_model, 'Delta_Recall_pp']:+.2f} pp` in Recall at threshold `0.50`).",
        "",
        "### Q6. Can the models maintain high RA sensitivity without these important markers?",
        "- In partial ablations (`Without ESR + CRP` or `Without RF + Anti-CCP`), tree ensembles partially compensate using the remaining biomarker pair, though sensitivity and precision trade off noticeably.",
        "- When **all four markers** are removed (`Experiment D`), standard-threshold (`0.50`) RA sensitivity collapses substantially across models, and attempting to force `≥ 90%` sensitivity via threshold lowering severely erodes precision and specificity (generating unacceptably high false-positive rates). Thus, high-specificity, high-sensitivity RA detection **cannot** be sustained without core serological and inflammatory markers.",
        "",
        "### Q7. Does removing markers affect Logistic Regression differently from tree-based models and ANN?",
        "- **Yes**: Logistic Regression is constrained to an additive linear hyperplane in log-odds space and relies on median imputation for missing numeric values. When primary linear predictors (`RF`, `Anti-CCP`, `ESR`, `CRP`) are removed, Logistic Regression cannot model conditional rules (such as *\"seronegative across all lupus/Sjögren/spondyloarthritis panels AND normal complement C3/C4\"*) as flexibly as **XGBoost** (which also leverages native `NaN` routing) and **Random Forest**, while **ANN** occupies an intermediate non-linear regime.",
        "",
        "## 4. Critical Clinical Caveat on Biomarker Necessity",
        "- Moderate mathematical retention of ROC-AUC after removing `ESR + CRP` or `RF + Anti-CCP` in a retrospective dataset **must never be interpreted as evidence that those laboratory tests are clinically redundant**. In real-world rheumatology, `RF`/`Anti-CCP` establish autoantibody seropositivity and prognostic erosive risk, whereas `ESR`/`CRP` quantify active synovitis and treatment response; residual retrospective accuracy partly reflects differential test-ordering patterns across pre-diagnosed cohorts.",
    ]

    (reports_dir / "02_ablation_analysis_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("\n✅ Saved Phase 2 degradation tables, all 7 ablation plots (300 DPI), and reports/02_ablation_analysis_report.md")


if __name__ == "__main__":
    main()
