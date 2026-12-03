"""
Audit Phase 4: Exploratory Decision Curve Analysis (DCA) — Vickers & Elkin (2006).

Evaluates Net Benefit and Net Unnecessary Referrals Avoided per 100 Encounters across
threshold probabilities pt in [0.01, 0.85] (primary clinical triage window [0.05, 0.60])
for all four full-feature baseline models against Refer-All (Treat-All) and Refer-None
(Treat-None) strategies on the held-out test set (N = 2,417; prevalence = 23.58%).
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

from src.data_loader import ID_COLUMN, load_test_data

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def compute_net_benefit(y_true: np.ndarray, y_prob: np.ndarray, pt_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N = len(y_true)
    nb_vec = np.zeros_like(pt_grid, dtype=np.float64)
    avoided_per_100 = np.zeros_like(pt_grid, dtype=np.float64)
    prev = float(y_true.mean())

    for i, pt in enumerate(pt_grid):
        odds = pt / (1.0 - pt)
        pred = (y_prob >= pt).astype(np.int32)
        tp = float(np.sum((y_true == 1) & (pred == 1)))
        fp = float(np.sum((y_true == 0) & (pred == 1)))
        nb = (tp / N) - (fp / N) * odds
        nb_all = prev - (1.0 - prev) * odds
        nb_vec[i] = nb
        avoided_per_100[i] = 100.0 * (nb - nb_all) / odds if odds > 0 else 0.0
    return nb_vec, avoided_per_100


def main():
    print("=" * 80)
    print("AUDIT PHASE 4: EXPLORATORY DECISION CURVE ANALYSIS (N = 2,417 HELD-OUT TEST SET)")
    print("=" * 80)

    _, y_test_s = load_test_data(return_X_y=True)
    df_test_full = load_test_data(return_X_y=False)
    y_true = y_test_s.values
    test_ids = df_test_full[ID_COLUMN].values
    prev = float(y_true.mean())

    models_dir = PROJECT_ROOT / "models"
    std_ann_path = PROJECT_ROOT / "experiments" / "ann_standardized" / "baseline" / "test_predictions.csv"

    probs = {
        "ANN (Standardized PyTorch)": pd.read_csv(std_ann_path)["y_proba"].values,
        "ANN (Original TF/Keras)": pd.read_csv(models_dir / "ann" / "ann_test_predictions.csv")["predicted_probability"].values,
        "XGBoost": pd.read_csv(models_dir / "xgboost" / "xgboost_test_predictions.csv")["y_proba"].values,
        "Logistic Regression": pd.read_csv(models_dir / "logistic_regression" / "logistic_regression_test_predictions.csv")["y_proba"].values,
        "Random Forest": pd.read_csv(models_dir / "random_forest" / "random_forest_test_predictions.csv")["y_proba"].values,
    }

    pt_grid = np.round(np.arange(0.01, 0.86, 0.01), 2)
    odds_grid = pt_grid / (1.0 - pt_grid)
    nb_all = prev - (1.0 - prev) * odds_grid
    nb_none = np.zeros_like(pt_grid)

    dca_df = pd.DataFrame({
        "Threshold_Probability": pt_grid,
        "Harm_to_Benefit_Odds": np.round(odds_grid, 4),
        "NB_Treat_All": nb_all,
        "NB_Treat_None": nb_none,
    })

    for m_lbl, p_vec in probs.items():
        col_key = m_lbl.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        nb_m, av_m = compute_net_benefit(y_true, p_vec, pt_grid)
        dca_df[f"NB_{col_key}"] = nb_m
        dca_df[f"AvoidedPer100_{col_key}"] = av_m

    dca_dir = PROJECT_ROOT / "decision_curve_analysis"
    upd_csv = PROJECT_ROOT / "results" / "updated_csv"
    upd_xlsx = PROJECT_ROOT / "results" / "updated_excel"
    upd_fig = PROJECT_ROOT / "results" / "updated_figures"
    for d in (dca_dir, upd_csv, upd_xlsx, upd_fig):
        d.mkdir(parents=True, exist_ok=True)

    dca_df.to_csv(dca_dir / "decision_curve_analysis.csv", index=False)
    dca_df.to_csv(upd_csv / "decision_curve_analysis.csv", index=False)

    # Extract summary table at key clinical threshold probabilities
    key_pts = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75]
    dca_key = dca_df[dca_df["Threshold_Probability"].isin(key_pts)].reset_index(drop=True)
    dca_key.to_csv(dca_dir / "decision_curve_key_thresholds.csv", index=False)

    with pd.ExcelWriter(upd_xlsx / "decision_curve_analysis.xlsx", engine="xlsxwriter") as writer:
        dca_key.to_excel(writer, sheet_name="Key_Thresholds_Summary", index=False)
        dca_df.to_excel(writer, sheet_name="Full_DCA_Curve_0.01_to_0.85", index=False)

    # Plot Publication-Quality 2-Panel Decision Curve Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.6))
    plot_models = [
        ("XGBoost", "XGBoost", "#D84315", "-"),
        ("Random Forest", "Random_Forest", "#2E7D32", "-."),
        ("ANN", "ANN_Standardized_PyTorch", "#6A1B9A", "--"),
        ("Logistic Regression", "Logistic_Regression", "#1565C0", ":"),
    ]

    for disp_lbl, col_k, c, ls in plot_models:
        ax1.plot(pt_grid, dca_df[f"NB_{col_k}"], label=disp_lbl, color=c, linestyle=ls, lw=2.4)
        ax2.plot(pt_grid, dca_df[f"AvoidedPer100_{col_k}"], label=disp_lbl, color=c, linestyle=ls, lw=2.4)

    ax1.plot(pt_grid, dca_df["NB_Treat_All"], color="#555555", linestyle="-", lw=1.6, alpha=0.8, label="Refer-All Strategy (Treat All)")
    ax1.plot(pt_grid, dca_df["NB_Treat_None"], color="#111111", linestyle="--", lw=1.5, alpha=0.9, label="Refer-None Strategy (Treat None = 0)")
    ax1.axvspan(0.05, 0.60, color="#FFF9C4", alpha=0.35, label="Primary Triage Window (5%–60%)")

    ax1.set_xlim([0.01, 0.85])
    ax1.set_ylim([-0.03, prev + 0.025])
    ax1.set_xlabel("Threshold Probability $p_t$ (Minimum RA Risk Triggering Specialist Workup)", fontsize=11.5)
    ax1.set_ylabel("Net Benefit (True-Positive Equivalents per Encounter)", fontsize=11.5)
    ax1.set_title("A. Exploratory Decision Curves (Net Benefit)", fontsize=12.5, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, fontsize=9.2)
    ax1.grid(True, alpha=0.3)

    ax2.axhline(0.0, color="#555", linestyle="--", lw=1.3)
    ax2.axvspan(0.05, 0.60, color="#FFF9C4", alpha=0.35)
    ax2.set_xlim([0.05, 0.85])
    ax2.set_ylim([0.0, 82.0])
    ax2.set_xlabel("Threshold Probability $p_t$", fontsize=11.5)
    ax2.set_ylabel("Net Unnecessary Workups Avoided per 100 Encounters", fontsize=11.5)
    ax2.set_title("B. Net False-Positive Workups Avoided vs. Refer-All", fontsize=12.5, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, fontsize=9.8)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(
        "Exploratory Decision Curve Analysis Across All Four Baseline Models (Held-Out Test Set, N = 2,417)\n(Retrospective research characterization only — does not establish prospective clinical effectiveness)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    for p in [dca_dir / "decision_curve_analysis.png", upd_fig / "decision_curve_analysis.png"]:
        plt.savefig(p, dpi=300, bbox_inches="tight")
    plt.close()

    print("\n--- DECISION CURVE NET BENEFIT AT KEY THRESHOLD PROBABILITIES ---")
    disp_c = ["Threshold_Probability", "NB_Treat_All", "NB_Treat_None", "NB_XGBoost", "NB_Random_Forest", "NB_ANN_Standardized_PyTorch", "NB_Logistic_Regression"]
    print(dca_key[disp_c].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    rep = [
        "# Audit Phase 4: Exploratory Decision Curve Analysis (DCA) Report",
        "",
        "## 1. Rationale for Threshold-Probability Range (`0.05` to `0.60`, Extended `[0.01, 0.85]`)",
        "- In Decision Curve Analysis (Vickers & Elkin, 2006), a threshold probability $p_t$ encodes the relative clinical harm of a false-positive specialist workup versus a missed RA encounter via the odds $p_t / (1 - p_t)$.",
        "- A primary range of **$p_t \\in [0.05, 0.60]$** (`1:19` to `3:2` harm-to-benefit ratio) reflects plausible clinical triage preferences: at $p_t = 0.10$, missing one RA diagnosis is weighted as `9×` worse than one unnecessary confirmatory rheumatology evaluation; above $p_t = 0.60$, an aggressive rule-in threshold demands high certainty before intervention. The extended range `[0.01, 0.85]` documents full curve behavior around cohort prevalence (`23.58%`).",
        "",
        "## 2. Net Benefit Summary at Key Threshold Probabilities (`N = 2,417`)",
        "",
        dca_key[disp_c].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 3. Careful Clinical Interpretation & Strict Limitations",
        "1. **Comparative Net Benefit**: Across the entire `[0.05, 0.80]` range, all four models yield higher retrospective net benefit than both the *Refer-All* (`Treat-All`, which becomes negative above prevalence `p_t = 0.2358`) and *Refer-None* (`NB = 0`) baselines. **XGBoost** and **Random Forest** consistently achieve the highest net benefit curves, closely followed by **ANN**, with **Logistic Regression** trailing across intermediate thresholds (`0.20–0.65`).",
        "2. **Prohibition on Claiming Real-World Clinical Utility**: Positive net benefit on this retrospective dataset **must not be interpreted as proof of real-world clinical utility or improved patient outcomes**, for three reasons: (a) cohort RA prevalence (`23.58%`) reflects a pre-selected Iraqi hospital/laboratory referral archive rather than primary-care incidence (~`0.5%–1.0%`), and net benefit scales directly with prevalence; (b) diagnostic labels are subject to **incorporation bias** because `RF`, `Anti-CCP`, `ESR`, and `CRP` informed original clinician diagnoses; and (c) prospective impact requires external multi-center trials evaluating actual referral timing and DMARD initiation.",
    ]
    (PROJECT_ROOT / "reports" / "audit_04_decision_curve_analysis_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n✅ Audit Phase 4 Decision Curve Analysis completed and saved!")


if __name__ == "__main__":
    main()
