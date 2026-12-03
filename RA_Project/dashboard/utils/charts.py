"""
Interactive Plotly visualization builders for the Rheumatoid Arthritis Research Dashboard.

Designed with a consistent academic visual palette, clear axis titles and units,
informative hover tooltips, and responsive sizing for laptop / viva presentations.
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix

MODEL_COLORS = {
    "XGBoost": "#1D4ED8",
    "Random Forest": "#0F766E",
    "ANN (Standardized PyTorch)": "#7C3AED",
    "ANN": "#7C3AED",
    "Logistic Regression": "#D97706",
    "ANN (Preserved Original TF/Keras Reference)": "#64748B",
    "Random Forest (Platt Calibrated)": "#059669",
}

EXPERIMENT_COLORS = {
    "Full Features": "#1E3A8A",
    "Without ESR + CRP": "#0D9488",
    "Without RF + Anti-CCP": "#D97706",
    "Without All Four": "#DC2626",
}

BASE_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color="#1E293B"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_color="#F8FAFC"),
    margin=dict(l=55, r=30, t=88, b=55),
)


def _apply_academic_layout(fig: go.Figure, title: str, height: int = 430) -> go.Figure:
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=title, font=dict(size=14, color="#0F172A"), x=0.0, y=0.96, yanchor="top"),
        height=height,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, linecolor="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, linecolor="#CBD5E1")
    return fig


def plot_cohort_distribution(disease_counts: pd.DataFrame) -> go.Figure:
    df = disease_counts.copy()
    df["Class_Group"] = np.where(df["Target_RA"] == 1, "Target_RA = 1 (RA)", "Target_RA = 0 (Non-RA Comparator)")
    colors = ["#1D4ED8" if r == 1 else "#0F766E" for r in df["Target_RA"]]
    fig = go.Figure(
        go.Bar(
            x=df["Records"],
            y=df["Disease"],
            orientation="h",
            marker_color=colors,
            text=[f"{r:,} ({pct:.1f}%)" for r, pct in zip(df["Records"], df["Share_Pct"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Records: %{x:,}<br>Cohort Share: %{customdata:.2f}%<extra></extra>",
            customdata=df["Share_Pct"],
        )
    )
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="Number of Anonymized Encounter Records", range=[0, df["Records"].max() * 1.22])
    return _apply_academic_layout(fig, "Diagnostic Composition Across All 12,085 Source Records", height=360)


def plot_missingness_profile(feature_df: pd.DataFrame) -> go.Figure:
    df = feature_df.sort_values("Missing_Pct", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["Missing_Pct"],
            y=df["Feature"],
            orientation="h",
            marker=dict(
                color=df["Missing_Pct"],
                colorscale=[[0.0, "#0F766E"], [0.5, "#D97706"], [1.0, "#B91C1C"]],
            ),
            text=[f"{p:.1f}% ({n:,})" for p, n in zip(df["Missing_Pct"], df["Missing_Records"])],
            textposition="outside",
            customdata=np.stack([df["Clinical_Group"], df["Description"]], axis=-1),
            hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>Missing: %{x:.2f}%<br>%{customdata[1]}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Missing Records (%)", range=[0, max(55.0, df["Missing_Pct"].max() * 1.25)])
    fig.update_yaxes(title="")
    return _apply_academic_layout(fig, "Selective Assay Missingness Across the 14 Input Features", height=390)


def plot_baseline_metrics_grouped(metrics_df: pd.DataFrame, threshold_label: str) -> go.Figure:
    metric_cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "PR-AUC"]
    primary_df = metrics_df[metrics_df["Model"].isin([
        "XGBoost", "Random Forest", "ANN (Standardized PyTorch)", "Logistic Regression"
    ])].copy()

    fig = go.Figure()
    for _, row in primary_df.iterrows():
        m_name = row["Model"]
        vals = [float(row[c]) for c in metric_cols]
        fig.add_trace(
            go.Bar(
                name=f"{m_name} (t={row['Threshold']:.2f})",
                x=metric_cols,
                y=vals,
                marker_color=MODEL_COLORS.get(m_name, "#334155"),
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{m_name}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(title="Score (0.0 – 1.0)", range=[0.70, 1.03])
    fig.update_xaxes(title="Evaluation Metric")
    return _apply_academic_layout(fig, f"Held-Out Test Performance Comparison ({threshold_label}, N = 2,417)", height=450)


def plot_roc_curves(curves: Dict[str, Any], metrics_050: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="#94A3B8", dash="dash", width=1.5),
            name="Chance Reference (AUC = 0.5000)",
            hoverinfo="skip",
        )
    )
    for m_name in ["XGBoost", "Random Forest", "ANN (Standardized PyTorch)", "Logistic Regression"]:
        auc_val = float(metrics_050.loc[metrics_050["Model"] == m_name, "ROC-AUC"].iloc[0])
        c = curves[m_name]
        step = max(1, len(c["fpr"]) // 450)
        fig.add_trace(
            go.Scatter(
                x=c["fpr"][::step],
                y=c["tpr"][::step],
                mode="lines",
                line=dict(color=MODEL_COLORS[m_name], width=2.6),
                name=f"{m_name} (AUC = {auc_val:.4f})",
                hovertemplate=f"<b>{m_name}</b><br>1 - Specificity (FPR): %{{x:.4f}}<br>Sensitivity (TPR): %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title="False Positive Rate (1 − Specificity)", range=[-0.01, 1.01])
    fig.update_yaxes(title="True Positive Rate (Sensitivity / Recall)", range=[-0.01, 1.02])
    fig.update_layout(legend=dict(x=0.40, y=0.08, bgcolor="rgba(255,255,255,0.9)", bordercolor="#E2E8F0", borderwidth=1))
    return _apply_academic_layout(fig, "Receiver Operating Characteristic (ROC) Curves — Internal Test Split (N = 2,417)", height=440)


def plot_pr_curves(curves: Dict[str, Any], metrics_050: pd.DataFrame, prevalence: float = 570 / 2417) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[prevalence, prevalence], mode="lines",
            line=dict(color="#94A3B8", dash="dash", width=1.5),
            name=f"RA Prevalence Baseline ({prevalence:.4f})",
            hoverinfo="skip",
        )
    )
    for m_name in ["XGBoost", "Random Forest", "ANN (Standardized PyTorch)", "Logistic Regression"]:
        pr_val = float(metrics_050.loc[metrics_050["Model"] == m_name, "PR-AUC"].iloc[0])
        c = curves[m_name]
        step = max(1, len(c["pr_recall"]) // 450)
        fig.add_trace(
            go.Scatter(
                x=c["pr_recall"][::step],
                y=c["pr_precision"][::step],
                mode="lines",
                line=dict(color=MODEL_COLORS[m_name], width=2.6),
                name=f"{m_name} (PR-AUC = {pr_val:.4f})",
                hovertemplate=f"<b>{m_name}</b><br>Recall: %{{x:.4f}}<br>Precision (PPV): %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Recall / Sensitivity", range=[-0.01, 1.01])
    fig.update_yaxes(title="Precision (Positive Predictive Value)", range=[0.20, 1.02])
    fig.update_layout(legend=dict(x=0.03, y=0.08, bgcolor="rgba(255,255,255,0.9)", bordercolor="#E2E8F0", borderwidth=1))
    return _apply_academic_layout(fig, "Precision–Recall Curves — Internal Test Split (N = 2,417)", height=440)


def plot_confusion_matrices_grid(y_true: np.ndarray, probs: Dict[str, np.ndarray], thresholds: Dict[str, float], use_selected: bool) -> go.Figure:
    models = ["XGBoost", "Random Forest", "ANN (Standardized PyTorch)", "Logistic Regression"]
    subtitles = [
        f"{m.replace(' (Standardized PyTorch)', ' (Std. PyTorch)')} (t = {(thresholds[m] if use_selected else 0.50):.2f})"
        for m in models
    ]
    fig = make_subplots(rows=2, cols=2, subplot_titles=subtitles, horizontal_spacing=0.14, vertical_spacing=0.18)

    for idx, m_name in enumerate(models):
        r, c = idx // 2 + 1, idx % 2 + 1
        t = thresholds[m_name] if use_selected else 0.50
        pred = (probs[m_name] >= t).astype(int)
        cm = confusion_matrix(y_true, pred)
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = 100.0 * cm / row_sums
        labels = np.array([
            [f"TN: {cm[0,0]:,}<br>({pct[0,0]:.1f}%)", f"FP: {cm[0,1]:,}<br>({pct[0,1]:.1f}%)"],
            [f"FN: {cm[1,0]:,}<br>({pct[1,0]:.1f}%)", f"TP: {cm[1,1]:,}<br>({pct[1,1]:.1f}%)"],
        ])
        fig.add_trace(
            go.Heatmap(
                z=pct,
                x=["Pred Non-RA (0)", "Pred RA (1)"],
                y=["True Non-RA (0)", "True RA (1)"],
                colorscale=[[0.0, "#F8FAFC"], [0.5, "#BFDBFE"], [1.0, "#1E40AF"]],
                zmin=0,
                zmax=100,
                showscale=False,
                text=labels,
                texttemplate="%{text}",
                textfont=dict(size=12),
                hovertemplate=f"<b>{m_name}</b><br>%{{y}} → %{{x}}<br>Row Rate: %{{z:.2f}}%<extra></extra>",
            ),
            row=r,
            col=c,
        )
        fig.update_yaxes(autorange="reversed", row=r, col=c)

    mode_str = "Validation-Selected Thresholds (Recall ≥ 90% Criterion)" if use_selected else "Standard Threshold (0.50)"
    return _apply_academic_layout(fig, f"Confusion Matrices Across All Four Models — {mode_str}", height=540)


def plot_ablation_metric_comparison(runs_16: pd.DataFrame, metric: str) -> go.Figure:
    exp_order = ["Full Features", "Without ESR + CRP", "Without RF + Anti-CCP", "Without All Four"]
    model_order = ["XGBoost", "Random Forest", "ANN", "Logistic Regression"]

    fig = go.Figure()
    for exp_name in exp_order:
        sub = runs_16[runs_16["Experiment"] == exp_name].set_index("Model").reindex(model_order)
        vals = sub[metric].to_numpy()
        fig.add_trace(
            go.Bar(
                name=exp_name,
                x=["XGBoost", "Random Forest", "ANN (Std. PyTorch)", "Logistic Regression"],
                y=vals,
                marker_color=EXPERIMENT_COLORS[exp_name],
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{exp_name}</b><br>Model: %{{x}}<br>{metric}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(title=metric, range=[0.0, 1.08])
    fig.update_xaxes(title="Model Architecture")
    return _apply_academic_layout(fig, f"16-Run Biomarker Ablation Comparison — {metric} (Threshold = 0.50)", height=450)


def plot_ablation_bootstrap_forest(bootstrap_168: pd.DataFrame, metric: str = "ROC-AUC") -> go.Figure:
    target_metric = "F1-Score" if metric == "F1" else metric
    df = bootstrap_168[
        (bootstrap_168["Analysis_Regime"] == "Primary_Standard_0.50")
        & (bootstrap_168["Metric"] == target_metric)
    ].copy()
    exp_order = ["Without ESR + CRP", "Without RF + Anti-CCP", "Without All Four"]
    df["Ablation_Configuration"] = pd.Categorical(df["Ablation_Configuration"], categories=exp_order, ordered=True)
    df = df.sort_values(["Ablation_Configuration", "Model"], ascending=[False, True])

    y_labels = [f"{r['Model']} | {r['Ablation_Configuration']}" for _, r in df.iterrows()]
    pts = 100.0 * df["Delta_Ablated_minus_Baseline"].to_numpy()
    err_plus = 100.0 * (df["CI95_High"] - df["Delta_Ablated_minus_Baseline"]).to_numpy()
    err_minus = 100.0 * (df["Delta_Ablated_minus_Baseline"] - df["CI95_Low"]).to_numpy()
    colors = [EXPERIMENT_COLORS[str(e)] for e in df["Ablation_Configuration"]]

    fig = go.Figure()
    fig.add_vline(x=0.0, line_dash="dash", line_color="#64748B", line_width=1.5)
    fig.add_trace(
        go.Scatter(
            x=pts,
            y=y_labels,
            mode="markers",
            marker=dict(size=10, color=colors, line=dict(width=1, color="#0F172A")),
            error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color="#334155", thickness=1.8, width=4),
            hovertemplate="<b>%{y}</b><br>Δ " + metric + ": %{x:.2f} pp<extra></extra>",
        )
    )
    fig.update_xaxes(title=f"Δ {metric} vs. Full Baseline (Percentage Points, 95% CI)")
    fig.update_yaxes(title="")
    return _apply_academic_layout(fig, f"Paired Bootstrap 95% CIs for Δ {metric} (2,000 Resamples)", height=470)


def plot_global_shap_for_model(shap_df: pd.DataFrame, model_choice: str) -> go.Figure:
    col_map = {
        "XGBoost": ("XGBoost_Rel_SHAP_Pct", "XGBoost_Mean_Abs_SHAP"),
        "Random Forest": ("Random Forest_Rel_SHAP_Pct", "Random Forest_Mean_Abs_SHAP"),
        "ANN (Standardized PyTorch)": ("ANN_Rel_SHAP_Pct", "ANN_Mean_Abs_SHAP"),
        "Logistic Regression": ("Logistic Regression_Rel_SHAP_Pct", "Logistic Regression_Mean_Abs_SHAP"),
        "Cross-Model Mean Share": ("Mean_Normalized_SHAP", "Mean_Normalized_SHAP"),
    }
    pct_col, raw_col = col_map[model_choice]
    df = shap_df.sort_values(pct_col, ascending=True)
    color = MODEL_COLORS.get(model_choice, "#1E3A8A")

    fig = go.Figure(
        go.Bar(
            x=df[pct_col],
            y=df["Feature"],
            orientation="h",
            marker_color=color,
            text=[f"{v:.2f}%" for v in df[pct_col]],
            textposition="outside",
            customdata=df[raw_col],
            hovertemplate="<b>%{y}</b><br>Normalized SHAP Share: %{x:.2f}%<br>Mean |SHAP|: %{customdata:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Normalized Global SHAP Attribution Share (%)", range=[0, df[pct_col].max() * 1.22])
    fig.update_yaxes(title="")
    return _apply_academic_layout(fig, f"Global SHAP Feature Attribution — {model_choice} (14 Original Features)", height=440)


def plot_permutation_importance(perm_df: pd.DataFrame, model_choice: str) -> go.Figure:
    key_prefix = "ANN" if "ANN" in model_choice else model_choice
    if key_prefix not in ("XGBoost", "Random Forest", "ANN", "Logistic Regression"):
        key_prefix = "XGBoost"
    mean_col = f"{key_prefix}_Perm_PRAUC_Drop_Mean"
    std_col = f"{key_prefix}_Perm_PRAUC_Drop_Std"
    df = perm_df.sort_values(mean_col, ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df[mean_col],
            y=df["Feature"],
            orientation="h",
            marker_color=MODEL_COLORS.get(model_choice, "#0F766E"),
            error_x=dict(type="data", array=df[std_col], visible=True, color="#1E293B", thickness=1.5, width=3),
            hovertemplate="<b>%{y}</b><br>Mean ΔPR-AUC Drop: %{x:.4f} ± %{error_x.array:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Test PR-AUC Drop When Feature Is Permuted (15 Repeats, Mean ± SD)", range=[-0.005, df[mean_col].max() * 1.26])
    fig.update_yaxes(title="")
    return _apply_academic_layout(fig, f"15-Repeat Held-Out Test Permutation Importance — {key_prefix}", height=440)


def plot_reliability_diagram(
    reliability_bins: Dict[str, Dict[str, pd.DataFrame]],
    cal_metrics: pd.DataFrame,
    selected_model: str,
    show_isotonic: bool = False,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="#64748B", dash="dash", width=1.6),
            name="Ideal Calibration (Diagonal)",
            hoverinfo="skip",
        )
    )

    m_bins = reliability_bins[selected_model]
    r_unc = cal_metrics[(cal_metrics["Model"] == selected_model) & (cal_metrics["Calibration_Method"] == "Uncalibrated")].iloc[0]
    r_plt = cal_metrics[(cal_metrics["Model"] == selected_model) & (cal_metrics["Calibration_Method"] == "Platt_Sigmoid_ValFitted")].iloc[0]

    b_unc = m_bins["Uncalibrated"]
    err_hi = np.maximum(0.0, (b_unc["Wilson_High"] - b_unc["Observed_Fraction"]).to_numpy())
    err_lo = np.maximum(0.0, (b_unc["Observed_Fraction"] - b_unc["Wilson_Low"]).to_numpy())

    fig.add_trace(
        go.Scatter(
            x=b_unc["Mean_Predicted"],
            y=b_unc["Observed_Fraction"],
            mode="lines+markers",
            line=dict(color=MODEL_COLORS[selected_model], width=2.6),
            marker=dict(size=9),
            error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color=MODEL_COLORS[selected_model], thickness=1.4),
            customdata=np.stack([b_unc["Bin_Range"], b_unc["Count"]], axis=-1),
            name=f"Uncalibrated (Brier={r_unc['Brier_Score']:.4f}, ECE={r_unc['ECE_10_Uniform']:.4f}, Slope={r_unc['Calibration_Slope']:.2f})",
            hovertemplate="<b>Uncalibrated</b> Bin %{customdata[0]} (n=%{customdata[1]})<br>Mean Pred: %{x:.3f}<br>Observed RA: %{y:.3f}<extra></extra>",
        )
    )

    b_plt = m_bins["Platt (Val-Fitted)"].query("Count >= 5")
    fig.add_trace(
        go.Scatter(
            x=b_plt["Mean_Predicted"],
            y=b_plt["Observed_Fraction"],
            mode="lines+markers",
            line=dict(color="#059669", dash="dot", width=2.4),
            marker=dict(symbol="square", size=8),
            customdata=np.stack([b_plt["Bin_Range"], b_plt["Count"]], axis=-1),
            name=f"Validation-Fitted Platt (Brier={r_plt['Brier_Score']:.4f}, ECE={r_plt['ECE_10_Uniform']:.4f}, Slope={r_plt['Calibration_Slope']:.2f})",
            hovertemplate="<b>Platt Calibrated</b> Bin %{customdata[0]} (n=%{customdata[1]})<br>Mean Pred: %{x:.3f}<br>Observed RA: %{y:.3f}<extra></extra>",
        )
    )

    if show_isotonic:
        r_iso = cal_metrics[(cal_metrics["Model"] == selected_model) & (cal_metrics["Calibration_Method"] == "Isotonic_ValFitted")].iloc[0]
        b_iso = m_bins["Isotonic (Val-Fitted)"].query("Count >= 5")
        fig.add_trace(
            go.Scatter(
                x=b_iso["Mean_Predicted"],
                y=b_iso["Observed_Fraction"],
                mode="lines+markers",
                line=dict(color="#D97706", dash="dashdot", width=2.0),
                marker=dict(symbol="triangle-up", size=8),
                name=f"Validation-Fitted Isotonic (Brier={r_iso['Brier_Score']:.4f}, LogLoss={r_iso['Log_Loss']:.4f})",
            )
        )

    fig.update_xaxes(title="Mean Predicted Probability in Bin", range=[-0.02, 1.02])
    fig.update_yaxes(title="Observed RA Fraction (with 95% Wilson CI)", range=[-0.02, 1.05])
    fig.update_layout(legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.92)", bordercolor="#E2E8F0", borderwidth=1))
    return _apply_academic_layout(fig, f"Reliability Diagram — {selected_model} (Internal Test Split, N = 2,417)", height=450)


def plot_rf_probability_shift_scatter(cal_probs: pd.DataFrame) -> go.Figure:
    p_raw = cal_probs["random_forest_uncal"].to_numpy()
    p_platt = cal_probs["random_forest_platt"].to_numpy()
    order = np.argsort(p_raw)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="#94A3B8", dash="dash", width=1.5),
            name="Identity (No Change)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=p_raw[order],
            y=p_platt[order],
            mode="lines",
            line=dict(color="#059669", width=3.0),
            name="Validation-Fitted Platt Sigmoid Mapping",
            hovertemplate="Raw RF Prob: %{x:.4f}<br>Platt-Calibrated Prob: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Uncalibrated Random Forest Probability", range=[-0.01, 1.01])
    fig.update_yaxes(title="Platt-Calibrated Random Forest Probability", range=[-0.01, 1.01])
    return _apply_academic_layout(fig, "RF Platt Sigmoid Mapping (Slope 1.69 → 1.08)", height=450)


def plot_decision_curves(dca_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_vrect(
        x0=0.05, x1=0.60,
        fillcolor="#EFF6FF", opacity=0.45, layer="below", line_width=0,
        annotation_text="Primary Triage Window [0.05, 0.60]", annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=dca_df["Threshold_Probability"], y=dca_df["NB_Treat_None"],
            mode="lines", line=dict(color="#64748B", width=1.8),
            name="Refer None (NB = 0)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dca_df["Threshold_Probability"], y=dca_df["NB_Treat_All"],
            mode="lines", line=dict(color="#DC2626", dash="dash", width=1.8),
            name="Refer All Strategy",
        )
    )
    col_series = [
        ("XGBoost", "NB_XGBoost"),
        ("Random Forest", "NB_Random_Forest"),
        ("ANN (Standardized PyTorch)", "NB_ANN_Standardized_PyTorch"),
        ("Logistic Regression", "NB_Logistic_Regression"),
    ]
    for m_name, col in col_series:
        fig.add_trace(
            go.Scatter(
                x=dca_df["Threshold_Probability"],
                y=dca_df[col],
                mode="lines",
                line=dict(color=MODEL_COLORS[m_name], width=2.5),
                name=m_name,
                hovertemplate=f"<b>{m_name}</b><br>Threshold p_t: %{{x:.2f}}<br>Net Benefit: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Threshold Probability (p_t)", range=[0.01, 0.85])
    fig.update_yaxes(title="Net Benefit (in True-Positive RA Units)", range=[-0.06, 0.255])
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return _apply_academic_layout(fig, "Exploratory Decision Curve Analysis — Retrospective Net Benefit (N = 2,417)", height=450)


def plot_subgroup_ci_chart(sub_df: pd.DataFrame, axis_name: str, metric_key: str) -> go.Figure:
    axis_csv_map = {
        "Sex": "Sex",
        "Age Group": "Age_Group",
        "Missingness Burden": "Missingness",
    }
    csv_axis = axis_csv_map.get(axis_name, axis_name)
    col_map = {
        "ROC-AUC": ("ROC_AUC", "ROCAUC_CI95_Low", "ROCAUC_CI95_High"),
        "Sensitivity / Recall": ("Sensitivity", "Sens_CI95_Low", "Sens_CI95_High"),
        "Specificity": ("Specificity", "Spec_CI95_Low", "Spec_CI95_High"),
        "Accuracy": ("Accuracy", "Acc_CI95_Low", "Acc_CI95_High"),
    }
    val_col, lo_col, hi_col = col_map[metric_key]
    df = sub_df[sub_df["Subgroup_Axis"] == csv_axis].copy()
    subgroups = list(dict.fromkeys(df["Subgroup"].tolist()))
    x_labels = [
        f"{sg}<br>(n={int(df[df['Subgroup']==sg]['N_Total'].iloc[0])}, RA={int(df[df['Subgroup']==sg]['N_RA'].iloc[0])})"
        for sg in subgroups
    ]

    fig = go.Figure()
    for m_csv, m_disp in [
        ("XGBoost", "XGBoost"),
        ("Random Forest", "Random Forest"),
        ("ANN", "ANN (Std. PyTorch)"),
        ("Logistic Regression", "Logistic Regression"),
    ]:
        mdf = df[df["Model"] == m_csv].set_index("Subgroup").reindex(subgroups)
        y = mdf[val_col].to_numpy()
        err_hi = np.maximum(0.0, (mdf[hi_col] - mdf[val_col]).to_numpy())
        err_lo = np.maximum(0.0, (mdf[val_col] - mdf[lo_col]).to_numpy())
        fig.add_trace(
            go.Bar(
                name=m_disp,
                x=x_labels,
                y=y,
                marker_color=MODEL_COLORS[m_csv],
                error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color="#0F172A", thickness=1.5, width=4),
                hovertemplate=f"<b>{m_disp}</b><br>%{{x}}<br>{metric_key}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(title=f"{metric_key} (with 95% CI)", range=[0.50, 1.03])
    fig.update_xaxes(title=axis_name)
    return _apply_academic_layout(fig, f"Subgroup {metric_key} with 95% Uncertainty Intervals — {axis_name}", height=450)


def plot_non_ra_cohort_specificity(cohort_df: pd.DataFrame) -> go.Figure:
    cohorts = [
        "Normal",
        "Systemic Lupus Erythematosus",
        "Sjögren's Syndrome",
        "Psoriatic Arthritis",
        "Reactive Arthritis",
        "Ankylosing Spondylitis",
    ]
    present_cohorts = [c for c in cohorts if c in set(cohort_df["Non_RA_Cohort"])]
    x_labels = [
        f"{c}<br>(n={int(cohort_df[cohort_df['Non_RA_Cohort']==c]['N_Records'].iloc[0])})"
        for c in present_cohorts
    ]

    fig = go.Figure()
    for m_csv, m_disp in [
        ("XGBoost", "XGBoost"),
        ("Random Forest", "Random Forest"),
        ("ANN", "ANN (Std. PyTorch)"),
        ("Logistic Regression", "Logistic Regression"),
    ]:
        mdf = cohort_df[cohort_df["Model"] == m_csv].set_index("Non_RA_Cohort").reindex(present_cohorts)
        y = mdf["Specificity"].to_numpy()
        err_hi = np.maximum(0.0, (mdf["Spec_CI95_High"] - mdf["Specificity"]).to_numpy())
        err_lo = np.maximum(0.0, (mdf["Specificity"] - mdf["Spec_CI95_Low"]).to_numpy())
        fig.add_trace(
            go.Bar(
                name=m_disp,
                x=x_labels,
                y=y,
                marker_color=MODEL_COLORS[m_csv],
                error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color="#0F172A", thickness=1.4, width=4),
                hovertemplate=f"<b>{m_disp}</b><br>%{{x}}<br>Specificity (True Non-RA Rate): %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(title="Specificity / True Negative Rate (95% Wilson CI)", range=[0.60, 1.03])
    fig.update_xaxes(title="Recorded Non-RA Diagnostic Cohort in Held-Out Test Split (N_Non-RA = 1,847)")
    return _apply_academic_layout(fig, "Differential Specificity Across the Six Non-RA Cohorts (Threshold = 0.50)", height=460)


def plot_prediction_comparison(summary_df: pd.DataFrame, rf_platt_prob: float) -> go.Figure:
    rows = []
    for _, r in summary_df.iterrows():
        rows.append({
            "Display_Model": r["Model"].replace(" (Standardized PyTorch)", " (Std. PyTorch)"),
            "Prob": float(r["Estimated_Probability"]),
            "Sel_T": float(r["Validation_Selected_Threshold"]),
            "Color": MODEL_COLORS.get(r["Model"], "#1E3A8A"),
        })
        if r["Model"] == "Random Forest":
            rows.append({
                "Display_Model": "Random Forest (Platt Calibrated)",
                "Prob": float(rf_platt_prob),
                "Sel_T": float(r["Validation_Selected_Threshold"]),
                "Color": MODEL_COLORS["Random Forest (Platt Calibrated)"],
            })
    pdf = pd.DataFrame(rows)

    fig = go.Figure()
    fig.add_vline(x=0.50, line_dash="dash", line_color="#334155", line_width=1.8, annotation_text="Standard t = 0.50", annotation_position="top")
    fig.add_trace(
        go.Bar(
            x=pdf["Prob"],
            y=pdf["Display_Model"],
            orientation="h",
            marker_color=pdf["Color"],
            text=[f"{p:.1%}" for p in pdf["Prob"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Estimated RA-Label Pattern Probability: %{x:.4f}<extra></extra>",
            name="Estimated Probability",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pdf["Sel_T"],
            y=pdf["Display_Model"],
            mode="markers",
            marker=dict(symbol="diamond", size=12, color="#DC2626", line=dict(width=1.5, color="#FFFFFF")),
            name="Validation-Selected Threshold",
            hovertemplate="<b>%{y}</b><br>Validation-Selected Threshold: %{x:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="Estimated Probability of Matching the Recorded RA Label Pattern in the Source Dataset", range=[0.0, 1.12])
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return _apply_academic_layout(fig, "Cross-Model Probability & Operating-Threshold Comparison", height=360)
