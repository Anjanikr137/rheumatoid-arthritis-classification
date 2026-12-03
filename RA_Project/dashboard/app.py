"""
Rheumatoid Arthritis (RA) vs. Non-RA Retrospective Classification — Interactive Research Dashboard.

Built strictly atop verified post-audit models, statistical validation tables, calibration
artifacts, and explainability outputs in RA_Project/. Read-only with respect to all research
artifacts; stores zero user inputs or prediction histories.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.utils.charts import (
    plot_ablation_bootstrap_forest,
    plot_ablation_metric_comparison,
    plot_baseline_metrics_grouped,
    plot_cohort_distribution,
    plot_confusion_matrices_grid,
    plot_decision_curves,
    plot_global_shap_for_model,
    plot_missingness_profile,
    plot_non_ra_cohort_specificity,
    plot_permutation_importance,
    plot_pr_curves,
    plot_prediction_comparison,
    plot_reliability_diagram,
    plot_rf_probability_shift_scatter,
    plot_roc_curves,
    plot_subgroup_ci_chart,
)
from dashboard.utils.data_loader import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_UNITS_AND_INFO,
    NUMERIC_FEATURES,
    PRIMARY_MODELS,
    load_ablation_data,
    load_baseline_predictions_and_thresholds,
    load_calibration_and_dca_data,
    load_dataset_overview_stats,
    load_explainability_data,
    load_subgroup_data,
)
from dashboard.utils.model_loader import load_all_models
from dashboard.utils.prediction import (
    EXAMPLE_CLINICAL_PROFILES,
    run_single_encounter_inference,
)

st.set_page_config(
    page_title="RA vs. Non-RA Classification — Research Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

SECTIONS = [
    "1. Research Overview",
    "2. Model Performance Comparison",
    "3. Biomarker Ablation Study",
    "4. Explainable AI (SHAP & Permutation)",
    "5. Calibration & Decision Curve Analysis",
    "6. Subgroup & Differential Cohort Analysis",
    "7. Interactive Prediction Demonstration",
]


def inject_academic_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #F8FAFC;
            padding: 1.45rem 1.75rem;
            border-radius: 12px;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.10);
        }
        .hero-banner h1 {
            color: #FFFFFF !important;
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            margin: 0 0 0.35rem 0 !important;
            line-height: 1.3 !important;
        }
        .hero-banner p {
            color: #E2E8F0 !important;
            font-size: 0.95rem !important;
            margin: 0 !important;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1D4ED8;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            height: 100%;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        .disclaimer-box {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 5px solid #DC2626;
            color: #7F1D1D;
            padding: 0.95rem 1.15rem;
            border-radius: 8px;
            font-size: 0.92rem;
            margin-bottom: 1.1rem;
        }
        .method-box {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 5px solid #1D4ED8;
            color: #1E3A8A;
            padding: 0.9rem 1.15rem;
            border-radius: 8px;
            font-size: 0.91rem;
            margin-bottom: 1.0rem;
        }
        .caution-box {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 5px solid #D97706;
            color: #78350F;
            padding: 0.9rem 1.15rem;
            border-radius: 8px;
            font-size: 0.91rem;
            margin-bottom: 1.0rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_1_overview() -> None:
    ov = load_dataset_overview_stats()
    base = load_baseline_predictions_and_thresholds()
    t_map = base["thresholds"]

    st.markdown(
        """
        <div class="hero-banner">
            <h1>Machine Learning-Based Retrospective Classification of Rheumatoid Arthritis (RA) vs. Non-RA</h1>
            <p>A Biomarker-Ablated, Calibrated, and Explainable Clinical Laboratory Study Aligned with TRIPOD+AI &nbsp;|&nbsp; Harvard Dataverse DOI: 10.7910/DVN/VM4OR3</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Source Cohort Size", f"{ov['total_records']:,} Records", f"RA: {ov['ra_records']:,} (23.57%) | Non-RA: {ov['non_ra_records']:,} (76.43%)")
    with c2:
        render_kpi_card("Clinical Input Space", "14 Features → 27 Encoded", "7 Numeric + 7 Categorical (Disease & ID excluded)")
    with c3:
        render_kpi_card("Experimental Matrix", "4 Models × 4 Configs", "16 Retrained Model–Ablation Combinations")
    with c4:
        render_kpi_card("Frozen Split Protocol", "9,668 Train / 2,417 Test", "7,734 Sub-Train + 1,934 Validation (seed = 42)")

    st.write("")
    col_obj, col_split = st.columns([1.15, 1.0])
    with col_obj:
        st.subheader("Research Objective & Study Scope")
        st.markdown(
            """
            - **Primary Objective**: Evaluate and compare **XGBoost**, **Random Forest**, **Artificial Neural Network (ANN — standardized in deterministic PyTorch `2.15.0+cpu`)**, and **L2-Regularized Logistic Regression** for binary retrospective classification of recorded **Rheumatoid Arthritis (`Target_RA = 1`)** versus **six clinically overlapping Non-RA cohorts (`Target_RA = 0`)**.
            - **Four Biomarker Configurations (16 Total Runs)**:
              1. **Full Features (`14` inputs → `27` encoded)**: Complete demographic, inflammatory, serological, and complement panel.
              2. **Without `RF + Anti-CCP` (`12` inputs → `25` encoded)**: Removes primary RA autoantibodies.
              3. **Without `ESR + CRP` (`12` inputs → `25` encoded)**: Removes systemic acute-phase inflammatory reactants.
              4. **Without All Four (`10` inputs → `23` encoded)**: Retains demographics, differential autoantibodies (`HLA-B27`, `ANA`, `Anti-Ro/La`, `Anti-dsDNA`, `Anti-Sm`), and `C3`/`C4`.
            - **TRIPOD+AI Analytical Rigor**: Paired DeLong & McNemar hypothesis tests with Holm-Bonferroni correction, `2,000`–`2,500` record-level stratified paired bootstrap 95% CIs, Cox calibration slope/intercept, validation-only Platt & isotonic recalibration, exploratory Decision Curve Analysis, and SHAP + permutation explainability.
            """
        )

    with col_split:
        st.subheader("Data Partitioning & Preprocessing Integrity")
        st.markdown(
            f"""
            <div class="method-box">
                <b>Verified Split & Preprocessing Audit:</b>
                <ul style="margin:0.4rem 0 0 1.1rem; padding:0;">
                    <li><b>Record-level train/validation/test separation verified</b>: <code>Sub-Train (7,734) ∩ Validation (1,934) ∩ Test (2,417) = ∅</code>.</li>
                    <li><b>Training-only fitting</b>: All imputers, scalers, one-hot encoders, hyperparameters, early-stopping checkpoints, validation thresholds (<code>XGB {t_map['XGBoost']:.2f}</code>, <code>RF {t_map['Random Forest']:.2f}</code>, <code>ANN {t_map['ANN (Standardized PyTorch)']:.2f}</code>, <code>LR {t_map['Logistic Regression']:.2f}</code>), and post-hoc calibrators were fitted strictly without accessing <code>test.csv</code>.</li>
                    <li><b>Patient-ID caveat</b>: Unique patient-level independence cannot be verified because genuine hospital medical record numbers (MRNs) are unavailable in the public release; repeated encounters cannot be ruled out.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        split_table = pd.DataFrame([
            {"Partition": "Sub-Training Split", "Records": "7,734 (64.0%)", "RA (1)": "1,822 (23.56%)", "Non-RA (0)": "5,912 (76.44%)", "Role": "Fit preprocessors & model weights"},
            {"Partition": "Internal Validation Split", "Records": "1,934 (16.0%)", "RA (1)": "456 (23.58%)", "Non-RA (0)": "1,478 (76.42%)", "Role": "Hyperparameters, early stopping, thresholds & Platt/Isotonic"},
            {"Partition": "Internal Held-Out Test Split", "Records": "2,417 (20.0%)", "RA (1)": "570 (23.58%)", "Non-RA (0)": "1,847 (76.42%)", "Role": "Single untouched final evaluation"},
        ])
        st.dataframe(split_table, width="stretch", hide_index=True)

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.plotly_chart(plot_cohort_distribution(ov["disease_counts"]), width="stretch")
    with c_chart2:
        st.plotly_chart(plot_missingness_profile(ov["feature_summary"]), width="stretch")

    with st.expander("View Complete 14-Feature Clinical Specification & Missingness Table", expanded=False):
        feat_disp = ov["feature_summary"].copy()
        feat_disp["Missing_Pct"] = feat_disp["Missing_Pct"].map(lambda x: f"{x:.2f}%")
        st.dataframe(feat_disp, width="stretch", hide_index=True)

    st.subheader("Important Research & Clinical Limitations")
    st.markdown(
        """
        <div class="caution-box">
            <b>Critical Methodological & Clinical Boundaries:</b>
            <ol style="margin:0.4rem 0 0 1.15rem; padding:0;">
                <li><b>Incorporation / Diagnostic Circularity Bias</b>: Because <code>RF</code>, <code>Anti-CCP</code>, <code>ESR</code>, and <code>CRP</code> are core components of the 2010 ACR/EULAR classification criteria, clinicians likely used them when recording the source diagnoses. Models therefore classify <i>recorded diagnostic assignment patterns</i> rather than an independent pathology gold standard.</li>
                <li><b>Single-Country Geography & No External Validation</b>: All <code>12,085</code> records originate from one hospital and three clinical laboratories in Iraq (<code>2019–2024</code>; Mahdi et al., <i>Data in Brief</i> 2025). No external validation on Indian or multi-center international clinical cohorts has been performed.</li>
                <li><b>Selective Missingness & Missing Modalities</b>: <code>96.26%</code> of records lack at least one laboratory test due to selective clinical ordering, and physical joint counts (<code>28/68-joint</code>), symptom duration, and joint imaging (ultrasound/X-ray) are unavailable.</li>
                <li><b>Retrospective Research Scope Only</b>: Not a prospective early-onset predictor and not a diagnostic medical device.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_2_performance() -> None:
    base = load_baseline_predictions_and_thresholds()
    m050 = base["metrics_050"]
    mtuned = base["metrics_tuned"]
    boot_ci = base["bootstrap_95ci"]
    delong_df = base["paired_delong"]
    mcnemar_df = base["paired_mcnemar"]
    thresholds = base["thresholds"]

    st.header("2. Baseline Four-Model Performance Comparison")
    st.caption(
        "Evaluated on the untouched internal held-out test split (N = 2,417 records: 570 RA, 1,847 Non-RA) using post-audit framework-standardized results."
    )

    t_mode = st.radio(
        "Select Operating Threshold Regime for Summary Table, Bar Chart, and Confusion Matrices:",
        options=[
            "Standard Operating Threshold (t = 0.50)",
            "Validation-Selected Sensitivity Thresholds (XGB 0.46 | RF 0.47 | ANN 0.32 | LR 0.26)",
        ],
        horizontal=True,
    )
    use_selected = t_mode.startswith("Validation-Selected")
    active_df = mtuned if use_selected else m050[m050["Model"].isin(PRIMARY_MODELS)].copy()

    # Top KPI cards for top rankers
    xgb_r = active_df[active_df["Model"] == "XGBoost"].iloc[0]
    rf_r = active_df[active_df["Model"] == "Random Forest"].iloc[0]
    ann_r = active_df[active_df["Model"] == "ANN (Standardized PyTorch)"].iloc[0]
    lr_r = active_df[active_df["Model"] == "Logistic Regression"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("1. XGBoost (Co-Top Tier)", f"AUC {xgb_r['ROC-AUC']:.4f}", f"Acc {xgb_r['Accuracy']:.2%} | Rec {xgb_r['Recall']:.2%} | F1 {xgb_r['F1-Score']:.4f} (t={xgb_r['Threshold']:.2f})")
    with k2:
        render_kpi_card("1. Random Forest (Co-Top Tier)", f"AUC {rf_r['ROC-AUC']:.4f}", f"Acc {rf_r['Accuracy']:.2%} | Rec {rf_r['Recall']:.2%} | F1 {rf_r['F1-Score']:.4f} (t={rf_r['Threshold']:.2f})")
    with k3:
        render_kpi_card("3. ANN (Std. PyTorch)", f"AUC {ann_r['ROC-AUC']:.4f}", f"Acc {ann_r['Accuracy']:.2%} | Rec {ann_r['Recall']:.2%} | F1 {ann_r['F1-Score']:.4f} (t={ann_r['Threshold']:.2f})")
    with k4:
        render_kpi_card("4. Logistic Regression", f"AUC {lr_r['ROC-AUC']:.4f}", f"Acc {lr_r['Accuracy']:.2%} | Rec {lr_r['Recall']:.2%} | F1 {lr_r['F1-Score']:.4f} (t={lr_r['Threshold']:.2f})")

    st.write("")
    st.plotly_chart(plot_baseline_metrics_grouped(active_df, t_mode), width="stretch")

    tab_std, tab_val, tab_ci = st.tabs([
        "Standard Threshold (0.50) Table",
        "Validation-Selected Threshold Table",
        "Record-Level Stratified Bootstrap 95% CIs (2,500 Resamples)",
    ])
    num_fmt = {
        "Threshold": "{:.2f}", "Accuracy": "{:.4f}", "Precision": "{:.4f}",
        "Recall": "{:.4f}", "Specificity": "{:.4f}", "F1-Score": "{:.4f}",
        "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}",
    }
    with tab_std:
        st.caption("Includes the preserved original TensorFlow/Keras ANN baseline row strictly as a read-only audit reference.")
        cols_order = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "PR-AUC", "TP", "FP", "TN", "FN"]
        st.dataframe(m050[cols_order].style.format(num_fmt), width="stretch", hide_index=True)
    with tab_val:
        st.caption(
            f"Thresholds selected strictly on the 1,934-record internal validation split (maximizing validation F1 subject to Recall ≥ 90%): "
            f"XGBoost = {thresholds['XGBoost']:.2f}, Random Forest = {thresholds['Random Forest']:.2f}, "
            f"Standardized ANN = {thresholds['ANN (Standardized PyTorch)']:.2f} (Original TF ANN = {thresholds['ANN (Original TF/Keras Reference)']:.2f}), "
            f"Logistic Regression = {thresholds['Logistic Regression']:.2f}."
        )
        cols_order = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "PR-AUC", "TP", "FP", "TN", "FN"]
        st.dataframe(mtuned[cols_order].style.format(num_fmt), width="stretch", hide_index=True)
    with tab_ci:
        piv = boot_ci.pivot(index="Model", columns="Metric", values="Formatted").reset_index()
        st.dataframe(piv, width="stretch", hide_index=True)

    c_roc, c_pr = st.columns(2)
    with c_roc:
        st.plotly_chart(plot_roc_curves(base["curves"], m050), width="stretch")
    with c_pr:
        st.plotly_chart(plot_pr_curves(base["curves"], m050), width="stretch")

    st.plotly_chart(
        plot_confusion_matrices_grid(base["y_true"], base["probs"], thresholds, use_selected=use_selected),
        width="stretch",
    )

    st.subheader("Model Ranking & Pairwise Statistical Significance (Holm–Bonferroni Adjusted)")
    c_dl, c_mc = st.columns(2)
    with c_dl:
        st.markdown("**Paired DeLong ROC-AUC Tests (Asymptotic Normal-Approximation Two-Sided p-Values)**")
        dl_disp = delong_df[["Model_A", "Model_B", "AUC_Diff_A_minus_B", "DeLong_Z", "p_value_Holm", "Significant_0.05"]].copy()
        dl_disp["AUC_Diff_A_minus_B"] = dl_disp["AUC_Diff_A_minus_B"].map(lambda x: f"{x:+.4f}")
        dl_disp["DeLong_Z"] = dl_disp["DeLong_Z"].map(lambda x: f"{x:+.3f}")
        dl_disp["p_value_Holm"] = dl_disp["p_value_Holm"].map(lambda x: f"{x:.3e}" if x < 1e-3 else f"{x:.4f}")
        st.dataframe(dl_disp, width="stretch", hide_index=True)
    with c_mc:
        st.markdown("**Paired McNemar Exact Binomial Error Tests (at Standard Threshold 0.50)**")
        mc_disp = mcnemar_df[["Model_A", "Model_B", "A_Only_Correct", "B_Only_Correct", "p_value_Holm", "Significant_0.05"]].copy()
        mc_disp["p_value_Holm"] = mc_disp["p_value_Holm"].map(lambda x: f"{x:.3e}" if x < 1e-3 else f"{x:.4f}")
        st.dataframe(mc_disp, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="method-box">
            <b>Statistical Ranking Summary:</b> <b>XGBoost</b> (<code>ROC-AUC 0.9850</code>) and <b>Random Forest</b> (<code>ROC-AUC 0.9841</code>) are statistically indistinguishable in both ROC-AUC (<code>p_Holm = 0.3066</code>) and <code>0.50</code>-threshold classification errors (<code>McNemar p_Holm = 0.4188</code>). Both tree ensembles significantly outperform <b>Standardized PyTorch ANN</b> in ROC-AUC (<code>p_Holm &lt; 10⁻⁶</code>), and all three nonlinear models significantly outperform <b>Logistic Regression</b> (<code>p_Holm ≤ 2 × 10⁻⁵</code>).
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_3_ablation() -> None:
    abl = load_ablation_data()
    runs_16 = abl["runs_16"]
    stats_sum = abl["stats_summary"]
    boot_168 = abl["bootstrap_168"]
    delong_12 = abl["delong_12"]
    mcnemar_24 = abl["mcnemar_24"]

    st.header("3. Biomarker Ablation Study (16 Framework-Standardized Runs)")
    st.caption(
        "Every model was retrained from scratch under identical partitioning and validation rules across four blood-marker configurations."
    )

    c_sel1, c_sel2 = st.columns(2)
    with c_sel1:
        bar_metric = st.selectbox(
            "Metric for 16-Run Grouped Comparison:",
            options=["ROC-AUC", "PR-AUC", "Recall", "Accuracy", "F1", "Specificity"],
            index=0,
        )
    with c_sel2:
        forest_metric = st.selectbox(
            "Metric for Paired Bootstrap 95% CI Degradation Forest Plot:",
            options=["ROC-AUC", "PR-AUC", "Recall", "Accuracy", "F1", "Specificity"],
            index=0,
        )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.plotly_chart(plot_ablation_metric_comparison(runs_16, bar_metric), width="stretch")
    with col_g2:
        st.plotly_chart(plot_ablation_bootstrap_forest(boot_168, forest_metric), width="stretch")

    st.markdown(
        """
        <div class="caution-box">
            <b>Why Removing <code>RF</code> and <code>Anti-CCP</code> Substantially Degrades Recorded-Label Classification:</b>
            <ul style="margin:0.4rem 0 0 1.1rem; padding:0;">
                <li><b>Differential Specificity vs. Non-Specific Inflammation</b>: Acute-phase reactants (<code>ESR</code>, <code>CRP</code>) are elevated across Ankylosing Spondylitis, Psoriatic Arthritis, Reactive Arthritis, and SLE flares as well as RA. Removing <code>ESR + CRP</code> reduces ROC-AUC by only <code>2.20 to 3.80 pp</code> because specific autoantibodies (<code>RF</code>, <code>Anti-CCP</code>) still anchor RA differentiation.</li>
                <li><b>Loss of RA-Specific Serology & Incorporation Circularity</b>: Removing <code>RF + Anti-CCP</code> causes a non-overlappingly steeper drop (<code>-11.40 to -14.87 pp</code> ROC-AUC; <code>-24.54 to -39.29 pp</code> PR-AUC; <code>-50.35 to -52.63 pp</code> Recall) both because citrullinated-peptide/rheumatoid autoantibodies carry primary disease specificity and because clinicians relied on these same markers under the 2010 ACR/EULAR criteria when assigning the recorded diagnoses.</li>
                <li><b>Clinical Caution</b>: High retained ROC-AUC without <code>ESR + CRP</code> does <i>not</i> make inflammatory markers clinically dispensable; <code>ESR</code> and <code>CRP</code> remain indispensable for quantifying active synovitis and monitoring DMARD response.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_s1, tab_s2, tab_s3, tab_s4 = st.tabs([
        "Inferential Summary (95% CIs + Holm p-Values)",
        "All 16 Retrained Runs (t = 0.50)",
        "Paired DeLong Tests (12 Contrasts)",
        "Paired McNemar Tests (0.50 & Validation Thresholds)",
    ])
    with tab_s1:
        disp = stats_sum.copy()
        disp["DeLong_p_Holm"] = disp["DeLong_p_Holm"].map(lambda x: f"{x:.2e}")
        disp["McNemar_p_Holm_0.50"] = disp["McNemar_p_Holm_0.50"].map(lambda x: f"{x:.2e}")
        disp["DeLong_Z"] = disp["DeLong_Z"].map(lambda x: f"{x:.2f}")
        disp["McNemar_Chi2_CC_0.50"] = disp["McNemar_Chi2_CC_0.50"].map(lambda x: f"{x:.2f}")
        st.dataframe(disp, width="stretch", hide_index=True)
    with tab_s2:
        fmt16 = {c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Specificity"]}
        fmt16["Threshold"] = "{:.2f}"
        st.dataframe(runs_16.style.format(fmt16), width="stretch", hide_index=True)
    with tab_s3:
        st.dataframe(delong_12, width="stretch", hide_index=True)
    with tab_s4:
        st.dataframe(mcnemar_24, width="stretch", hide_index=True)


def render_section_4_explainability() -> None:
    exp = load_explainability_data()
    shap_df = exp["global_shap"]
    perm_df = exp["permutation"]
    cases_df = exp["local_cases"]
    figs = exp["figures"]

    st.header("4. Explainable AI — Global & Local Feature Attribution")
    st.caption(
        "Displays verified exact TreeSHAP (XGBoost, Random Forest), LinearSHAP (Logistic Regression), constrained KernelSHAP (ANN), and 15-repeat test PR-AUC permutation importance. No ad-hoc or unsupported explanations are synthesized."
    )

    m_sel = st.selectbox(
        "Select Model to Explore Global Feature Attribution:",
        options=["XGBoost", "Random Forest", "ANN (Standardized PyTorch)", "Logistic Regression", "Cross-Model Mean Share"],
        index=0,
    )

    c_sh, c_pm = st.columns(2)
    with c_sh:
        st.plotly_chart(plot_global_shap_for_model(shap_df, m_sel), width="stretch")
    with c_pm:
        st.plotly_chart(plot_permutation_importance(perm_df, m_sel), width="stretch")

    st.markdown(
        """
        <div class="method-box">
            <b>Cross-Model Attribution Consensus:</b> Across all four architectures, five biomarkers account for <b>90.05%</b> of normalized global SHAP attribution: <code>RF</code> (<b>29.51%</b>), <code>ESR</code> (<b>22.99%</b>), <code>Anti-CCP</code> (<b>19.39%</b>), <code>HLA-B27</code> (<b>9.74%</b>, acting in the negative/Non-RA spondyloarthritis exclusion direction), and <code>CRP</code> (<b>8.42%</b>). Feature attributions quantify statistical reliance toward the recorded label, not biological causality.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_bee, tab_local, tab_tables = st.tabs([
        "SHAP Summary Beeswarm Plot (All 4 Models)",
        "Local Case Archetypes (TP, FN, TN, FP)",
        "Exact Global SHAP & Permutation Tables",
    ])
    with tab_bee:
        st.image(str(figs["beeswarm"]), caption="Verified 4-Model SHAP Summary Beeswarm Plot on Held-Out Test Set", width="stretch")
    with tab_local:
        st.markdown("**De-identified Held-Out Test Archetypes Illustrating Concordant & Error Behavior**")
        case_map = {
            "True Positive (TP) — Seropositive RA Encounter": ("TP", 0),
            "False Negative (FN) — Seronegative / Missing Anti-CCP RA Encounter": ("FN", 1),
            "True Negative (TN) — Low-Inflammation Non-RA Encounter": ("TN", 2),
            "False Positive (FP) — High-RF Seronegative Mimic Encounter": ("FP", 3),
        }
        chosen_case = st.radio("Select Local Explanation Archetype:", list(case_map.keys()), horizontal=True)
        fig_key, row_idx = case_map[chosen_case]
        crow = cases_df.iloc[row_idx]

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("XGBoost Prob", f"{float(crow['XGBoost_Prob']):.4f}")
        p2.metric("Random Forest Prob", f"{float(crow['RandomForest_Prob']):.4f}")
        p3.metric("ANN Prob", f"{float(crow['ANN_Prob']):.4f}")
        p4.metric("Logistic Reg. Prob", f"{float(crow['LogisticRegression_Prob']):.4f}")

        val_cols = [c for c in cases_df.columns if c.startswith("Val_")]
        prof_df = pd.DataFrame({
            "Feature": [c.replace("Val_", "") for c in val_cols],
            "Recorded Value": [str(crow[c]) for c in val_cols],
        })
        col_img, col_tbl = st.columns([2.1, 1.0])
        with col_img:
            st.image(str(figs[fig_key]), caption=f"Local SHAP Attribution — {crow['Archetype']} (Recorded Class: {crow['True_Diagnosis_Class']})", width="stretch")
        with col_tbl:
            st.markdown(f"**Recorded Class**: `{crow['True_Diagnosis_Class']}`")
            st.dataframe(prof_df, width="stretch", hide_index=True)

    with tab_tables:
        st.markdown("**Global SHAP Feature Attribution (14 Original Features)**")
        st.dataframe(shap_df.style.format({c: "{:.4f}" for c in shap_df.columns if c != "Feature"}), width="stretch", hide_index=True)
        st.markdown("**15-Repeat Permutation Importance (Test PR-AUC Drop) & RF Gini Impurity**")
        st.dataframe(perm_df.style.format({c: "{:.4f}" for c in perm_df.columns if c != "Feature"}), width="stretch", hide_index=True)


def render_section_5_calibration_dca() -> None:
    cal_data = load_calibration_and_dca_data()
    cal_metrics = cal_data["metrics"]
    cal_probs = cal_data["calibrated_probs"]
    rel_bins = cal_data["reliability_bins"]
    dca_df = cal_data["dca"]
    rf_meta = cal_data["rf_platt_metadata"]

    st.header("5. Probability Calibration & Exploratory Decision Curve Analysis")

    st.markdown(
        """
        <div class="caution-box">
            <b>Exploratory DCA & Validation-Only Calibration Caveat:</b> Decision Curve Analysis (DCA) is strictly <b>exploratory</b> and reflects retrospective alignment with recorded archive diagnoses at a <code>23.58%</code> specialty-laboratory prevalence; it <b>does not establish real-world clinical utility</b>. All post-hoc calibrators (including the persisted Random Forest Platt estimator) were fitted <b>exclusively on internal validation predictions (N = 1,934)</b>—saved test labels are never used to calibrate predictions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Highlight RF Uncalibrated vs Platt KPI row
    rf_unc = cal_metrics[(cal_metrics["Model"] == "Random Forest") & (cal_metrics["Calibration_Method"] == "Uncalibrated")].iloc[0]
    rf_plt = cal_metrics[(cal_metrics["Model"] == "Random Forest") & (cal_metrics["Calibration_Method"] == "Platt_Sigmoid_ValFitted")].iloc[0]
    xgb_unc = cal_metrics[(cal_metrics["Model"] == "XGBoost") & (cal_metrics["Calibration_Method"] == "Uncalibrated")].iloc[0]
    ann_unc = cal_metrics[(cal_metrics["Model"] == "ANN (Standardized PyTorch)") & (cal_metrics["Calibration_Method"] == "Uncalibrated")].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Lowest Raw Brier (XGBoost)", f"{xgb_unc['Brier_Score']:.4f}", f"LogLoss {xgb_unc['Log_Loss']:.4f} | ECE {xgb_unc['ECE_10_Uniform']:.4f}")
    with k2:
        render_kpi_card("RF Uncalibrated → Platt Brier", f"{rf_unc['Brier_Score']:.4f} → {rf_plt['Brier_Score']:.4f}", f"LogLoss {rf_unc['Log_Loss']:.4f} → {rf_plt['Log_Loss']:.4f}")
    with k3:
        render_kpi_card("RF Cox Slope Correction", f"{rf_unc['Calibration_Slope']:.2f} → {rf_plt['Calibration_Slope']:.2f}", f"Uniform ECE {rf_unc['ECE_10_Uniform']:.4f} → {rf_plt['ECE_10_Uniform']:.4f}")
    with k4:
        render_kpi_card("Lowest Raw ECE-10 (Std. ANN)", f"{ann_unc['ECE_10_Uniform']:.4f}", f"Slope {ann_unc['Calibration_Slope']:.4f} | Brier {ann_unc['Brier_Score']:.4f}")

    st.write("")
    ctrl1, ctrl2 = st.columns([2.2, 1.0])
    with ctrl1:
        rel_model = st.selectbox(
            "Select Model for Interactive Reliability Diagram:",
            options=["Random Forest", "XGBoost", "ANN (Standardized PyTorch)", "Logistic Regression"],
            index=0,
        )
    with ctrl2:
        show_iso = st.checkbox("Overlay Isotonic Step Curve", value=False)

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.plotly_chart(plot_reliability_diagram(rel_bins, cal_metrics, rel_model, show_isotonic=show_iso), width="stretch")
    with col_r2:
        st.plotly_chart(plot_rf_probability_shift_scatter(cal_probs), width="stretch")

    st.caption(
        f"Persisted RF Platt Estimator (`calibration/random_forest_platt_calibrator.joblib`): fitted on N = 1,934 validation records "
        f"(`coef = {rf_meta['fitted_coef']:.6f}`, `intercept = {rf_meta['fitted_intercept']:.6f}`, "
        f"reproduction error vs. Audit Phase 3 = `{rf_meta['verification_max_abs_diff_vs_audit_phase3']:.2e}`)."
    )

    st.subheader("Calibration Summary Table (Held-Out Test Split, N = 2,417)")
    cal_disp = cal_metrics[cal_metrics["Model"].isin(PRIMARY_MODELS)][[
        "Model", "Calibration_Method", "Brier_Score", "Log_Loss",
        "ECE_10_Uniform", "ECE_10_Adaptive", "Calibration_Intercept_CITL", "Calibration_Slope",
    ]].copy()
    fmt_cal = {
        "Brier_Score": "{:.4f}", "Log_Loss": "{:.4f}",
        "ECE_10_Uniform": "{:.4f}", "ECE_10_Adaptive": "{:.4f}",
        "Calibration_Intercept_CITL": "{:+.4f}", "Calibration_Slope": "{:.4f}",
    }
    st.dataframe(cal_disp.style.format(fmt_cal), width="stretch", hide_index=True)

    st.subheader("Exploratory Decision Curve Analysis (Threshold Probability 0.01 – 0.85)")
    st.plotly_chart(plot_decision_curves(dca_df), width="stretch")

    dca_Sample = dca_df[dca_df["Threshold_Probability"].round(2).isin([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60])][[
        "Threshold_Probability", "Harm_to_Benefit_Odds", "NB_Treat_All", "NB_Treat_None",
        "NB_XGBoost", "NB_Random_Forest", "NB_ANN_Standardized_PyTorch", "NB_Logistic_Regression",
    ]].copy()
    st.dataframe(dca_Sample.style.format("{:.4f}", subset=[c for c in dca_Sample.columns if c != "Harm_to_Benefit_Odds"]), width="stretch", hide_index=True)


def render_section_6_subgroups() -> None:
    sub = load_subgroup_data()
    sub_df = sub["subgroups"]
    cohorts_df = sub["non_ra_cohorts"]
    contrasts_df = sub["contrasts"]

    st.header("6. Subgroup & Differential Non-RA Cohort Uncertainty Analysis")
    st.caption(
        "Evaluated on the held-out test split (N = 2,417; standard threshold 0.50) with 95% Wilson binomial score intervals for proportions and 2,000-resample stratified bootstrap 95% CIs for ROC-AUC/PR-AUC."
    )

    c1, c2 = st.columns(2)
    with c1:
        axis_choice = st.selectbox(
            "Select Demographic or Clinical-Completeness Dimension:",
            options=["Sex", "Age Group", "Missingness Burden"],
            index=2,
        )
    with c2:
        metric_choice = st.selectbox(
            "Select Metric (with 95% Uncertainty Bars):",
            options=["Sensitivity / Recall", "Specificity", "ROC-AUC", "Accuracy"],
            index=0,
        )

    st.plotly_chart(plot_subgroup_ci_chart(sub_df, axis_choice, metric_choice), width="stretch")
    st.plotly_chart(plot_non_ra_cohort_specificity(cohorts_df), width="stretch")

    st.markdown(
        """
        <div class="caution-box">
            <b>Cautious Subgroup & Differential Interpretation (No Unsupported Fairness or Generalizability Claims):</b>
            <ul style="margin:0.4rem 0 0 1.1rem; padding:0;">
                <li><b>Sex & Age Strata</b>: Unpaired two-sample DeLong contrasts show no statistically significant ROC-AUC difference between Female (<code>n=1,193</code>) and Male (<code>n=1,224</code>) records (<code>p = 0.28–0.95</code>) or between Age <code>60–80</code> (<code>n=807</code>) and <code>40–59</code> (<code>n=816</code>) (<code>p = 0.09–0.38</code>). However, finite single-country sample sizes do <i>not</i> establish demographic fairness or invariance across external populations.</li>
                <li><b>High Missingness Vulnerability in Linear Models</b>: Under <code>High (4+ missing labs, n=692)</code> vs. <code>Low (0–1 missing, n=472)</code>, Logistic Regression sensitivity drops from <code>88.6% [81.1%, 93.3%]</code> to <code>64.9% [57.5%, 71.7%]</code>, whereas XGBoost (<code>90.6%</code>) and Random Forest (<code>90.6%</code>) retain &gt;90% sensitivity.</li>
                <li><b>Ankylosing Spondylitis Is the Primary False-Positive Mimic</b>: Specificity is <code>98.7%–100.0%</code> on Normal (<code>n=310</code>), SLE (<code>n=270</code>), and Sjögren's (<code>n=384</code>), but drops to <code>72.7% [68.3%, 76.7%]</code> (RF) – <code>82.4% [78.5%, 85.7%]</code> (LR) on Ankylosing Spondylitis (<code>n=432</code>) when <code>HLA-B27</code> or <code>Anti-CCP</code> are unrecorded and systemic inflammation is high.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t1, t2, t3 = st.tabs([
        "Subgroup Metrics & 95% CIs (32 Rows)",
        "Six Non-RA Disease Cohort Specificity & 95% CIs",
        "Between-Subgroup Unpaired DeLong Contrasts",
    ])
    with t1:
        disp_sub = sub_df[[
            "Subgroup_Axis", "Subgroup", "Model", "N_Total", "N_RA", "N_Non_RA",
            "Sensitivity", "Sens_CI95_Low", "Sens_CI95_High",
            "Specificity", "Spec_CI95_Low", "Spec_CI95_High",
            "ROC_AUC", "ROCAUC_CI95_Low", "ROCAUC_CI95_High",
        ]]
        st.dataframe(disp_sub.style.format("{:.4f}", subset=[c for c in disp_sub.columns if c not in ("Subgroup_Axis", "Subgroup", "Model", "N_Total", "N_RA", "N_Non_RA")]), width="stretch", hide_index=True)
    with t2:
        st.dataframe(cohorts_df[["Non_RA_Cohort", "Model", "N_Records", "TN_Count", "FP_Count", "Specificity_95CI_Formatted"]], width="stretch", hide_index=True)
    with t3:
        st.dataframe(contrasts_df, width="stretch", hide_index=True)


def render_section_7_prediction_demo() -> None:
    models_bundle = load_all_models()

    st.header("7. Interactive Prediction Demonstration (14 Clinical & Demographic Features)")

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>⚠️ Academic Research Disclaimer:</b> This is an academic research demonstration based on retrospective data. It is not a diagnostic medical device and must not be used for medical decisions or treatment. Entered values are processed strictly in transient memory—no inputs, patient details, or prediction histories are stored or transmitted externally.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Preset selector for quick viva / demonstration testing
    preset_names = list(EXAMPLE_CLINICAL_PROFILES.keys())
    selected_preset = st.selectbox(
        "Load Optional De-identified Demonstration Preset (or enter custom / blank values below):",
        options=preset_names,
        index=0,
    )
    preset_info = EXAMPLE_CLINICAL_PROFILES[selected_preset]
    st.caption(f"**Preset Profile Note**: {preset_info['description']}")
    defaults = preset_info["values"]

    # Key suffix keyed to selected_preset so switching presets cleanly populates widget defaults
    pkey = str(preset_names.index(selected_preset))

    with st.form("ra_14_feature_demo_form"):
        st.subheader("Enter 14 Original Input Features (Leave Any Numeric Field Blank or Select 'Blank (Missing)' for Untested Labs)")
        nc1, nc2, nc3, nc4 = st.columns(4)
        num_inputs: Dict[str, Optional[float]] = {}
        num_cols_ui = [nc1, nc2, nc3, nc4, nc1, nc2, nc3]
        for idx, feat in enumerate(NUMERIC_FEATURES):
            fmeta = FEATURE_UNITS_AND_INFO[feat]
            lo, hi = fmeta["range"]
            default_val = defaults.get(feat, None)
            with num_cols_ui[idx]:
                num_inputs[feat] = st.number_input(
                    f"{feat} ({fmeta['unit']}) — ref [{lo:g}–{hi:g}]",
                    min_value=0.0,
                    max_value=500.0,
                    value=float(default_val) if default_val is not None else None,
                    step=float(fmeta["step"]),
                    placeholder="Blank (Missing / Not Tested)",
                    help=f"{fmeta['desc']}. Clear the field to leave missing (NaN).",
                    key=f"num_{feat}_{pkey}",
                )

        st.divider()
        cc1, cc2, cc3, cc4 = st.columns(4)
        cat_inputs: Dict[str, Optional[str]] = {}
        cat_cols_ui = [cc1, cc2, cc3, cc4, cc1, cc2, cc3]
        for idx, feat in enumerate(CATEGORICAL_FEATURES):
            fmeta = FEATURE_UNITS_AND_INFO[feat]
            opts = ["Blank (Missing)"] + list(fmeta["options"])
            dval = defaults.get(feat, None)
            opt_idx = opts.index(dval) if dval in opts else 0
            with cat_cols_ui[idx]:
                chosen = st.selectbox(
                    f"{feat}",
                    options=opts,
                    index=opt_idx,
                    help=f"{fmeta['desc']}. Select 'Blank (Missing)' if not ordered.",
                    key=f"cat_{feat}_{pkey}",
                )
                cat_inputs[feat] = None if chosen == "Blank (Missing)" else chosen

        submitted = st.form_submit_button("Run Multi-Model Retrospective Pattern Inference", type="primary", width="stretch")

    # Run immediately using active form values so demonstration works seamlessly both on load and on submit
    combined_inputs: Dict[str, Optional[Any]] = {**num_inputs, **cat_inputs}
    result = run_single_encounter_inference(models_bundle, combined_inputs)
    sum_df = result["summary_df"]

    if submitted:
        st.success("Computed in-memory predictions across all four saved baseline pipelines and the persisted validation-fitted RF Platt calibrator.")

    if result["missing_count"] > 0:
        st.info(
            f"**Missingness Handling Active ({result['missing_count']}/14 features blank)**: "
            f"`{', '.join(result['missing_features'])}` passed as `NaN` to each model's training-fitted preprocessing pipeline "
            f"(training-median imputation for numeric features in ANN/RF/LR, `'Missing'` indicator encoding for categorical features, and native `NaN` split routing in XGBoost)."
        )
    else:
        st.info("**Complete 14-Feature Panel Provided**: 0 missing measurements.")

    st.subheader("Estimated Probability of Matching the Recorded RA Label Pattern in the Source Dataset")

    m_cols = st.columns(4)
    for idx, m_name in enumerate(PRIMARY_MODELS):
        r = sum_df[sum_df["Model"] == m_name].iloc[0]
        short_name = m_name.replace(" (Standardized PyTorch)", " (Std. PyTorch)")
        with m_cols[idx]:
            sub_line = (
                f"t=0.50: {r['Class_at_0.50']} | "
                f"Val t={r['Validation_Selected_Threshold']:.2f}: {r['Class_at_Selected_Threshold']}"
            )
            render_kpi_card(
                short_name,
                f"{r['Estimated_Probability']:.2%}",
                sub_line,
            )

    st.write("")
    rf_c1, rf_c2 = st.columns(2)
    with rf_c1:
        st.markdown(
            f"""
            <div class="method-box">
                <b>Random Forest Raw vs. Validation-Fitted Platt Calibration:</b><br>
                • <b>Uncalibrated Random Forest Probability</b>: <code>{result['rf_raw_probability']:.4f} ({result['rf_raw_probability']:.2%})</code><br>
                • <b>Platt-Calibrated Random Forest Probability</b> (via persisted <code>random_forest_platt_calibrator.joblib</code>): <code>{result['rf_platt_probability']:.4f} ({result['rf_platt_probability']:.2%})</code><br>
                • <b>Platt Classification</b>: <code>{result['rf_platt_class_050']}</code> at <code>t = 0.50</code> &nbsp;|&nbsp; <code>{result['rf_platt_class_selected']}</code> at validation-selected <code>t = {result['rf_selected_threshold']:.2f}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with rf_c2:
        st.markdown(
            """
            <div class="disclaimer-box" style="margin-bottom:1.0rem;">
                <b>Interpretation Wording & Clinical Boundary:</b> Every value shown represents the <i>"Estimated probability of matching the recorded RA label pattern in the source dataset."</i> It is not a medical diagnosis or a clinically validated prospective risk score.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.plotly_chart(plot_prediction_comparison(sum_df, result["rf_platt_probability"]), width="stretch")

    disp_pred = pd.DataFrame({
        "Model": sum_df["Model"],
        "Estimated Probability (Recorded RA Label Pattern)": sum_df["Estimated_Probability"].map(lambda x: f"{x:.4f} ({x:.2%})"),
        "Platt-Calibrated Probability (RF Only)": sum_df["RF_Platt_Calibrated_Probability"].map(lambda x: f"{x:.4f} ({x:.2%})" if pd.notna(x) else "N/A (Native Cross-Entropy)"),
        "Predicted Class (t = 0.50)": sum_df["Class_at_0.50"],
        "Validation-Selected Threshold": sum_df["Validation_Selected_Threshold"].map(lambda x: f"{x:.2f}"),
        "Predicted Class (Validation Threshold)": sum_df["Class_at_Selected_Threshold"],
    })
    st.dataframe(disp_pred, width="stretch", hide_index=True)


def main() -> None:
    inject_academic_css()

    # Support optional ?section=1..7 query parameter for reproducible navigation & testing
    qp_sec = st.query_params.get("section", None)
    default_idx = 0
    if qp_sec is not None:
        try:
            idx_cand = int(qp_sec) - 1
            if 0 <= idx_cand < len(SECTIONS):
                default_idx = idx_cand
        except ValueError:
            default_idx = 0

    with st.sidebar:
        st.markdown("### 🔬 RA Research Dashboard")
        st.caption("Retrospective RA vs. Non-RA Classification • TRIPOD+AI Aligned")
        selected_section = st.radio("Navigate Research Sections:", options=SECTIONS, index=default_idx)
        st.divider()
        st.markdown(
            """
            **Verified Artifacts Loaded**
            - **Dataset**: `12,085` records (`9,668` train / `2,417` test)
            - **XGBoost**: `t_val = 0.46` (`AUC 0.9850`)
            - **Random Forest**: `t_val = 0.47` (`AUC 0.9841` + Platt)
            - **ANN (PyTorch)**: `t_val = 0.32` (`AUC 0.9778`)
            - **Logistic Reg.**: `t_val = 0.26` (`AUC 0.9582`)
            """
        )
        st.divider()
        st.caption(
            "⚠️ **Academic Research Demonstration**: Retrospective pattern analysis only. Not a medical device; zero input data stored."
        )

    if selected_section == SECTIONS[0]:
        render_section_1_overview()
    elif selected_section == SECTIONS[1]:
        render_section_2_performance()
    elif selected_section == SECTIONS[2]:
        render_section_3_ablation()
    elif selected_section == SECTIONS[3]:
        render_section_4_explainability()
    elif selected_section == SECTIONS[4]:
        render_section_5_calibration_dca()
    elif selected_section == SECTIONS[5]:
        render_section_6_subgroups()
    elif selected_section == SECTIONS[6]:
        render_section_7_prediction_demo()


if __name__ == "__main__":
    main()
