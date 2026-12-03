# Rheumatoid Arthritis (RA) vs. Non-RA Classification — Interactive Research Dashboard

An academic, TRIPOD+AI-aligned interactive **Streamlit + Plotly** research dashboard presenting the verified models, 16-run biomarker ablation experiments, paired statistical validation, probability calibration, exploratory Decision Curve Analysis, SHAP/permutation explainability, subgroup uncertainty intervals, and a stateless 14-feature prediction demonstration for the **Rheumatoid Arthritis Classification Research Project**.

---

## 1. Directory Structure

```text
RA_Project/dashboard/
├── app.py                        # Main 7-section Streamlit application
├── requirements-dashboard.txt    # Exact pinned dependency versions verified against saved artifacts
├── README.md                     # Setup, execution, architecture, and verification guide
├── .streamlit/
│   └── config.toml               # Clean light academic theme & headless server configuration
├── utils/
│   ├── __init__.py
│   ├── data_loader.py            # Read-only loader for updated post-audit CSVs & curves
│   ├── model_loader.py           # Read-only loader for XGBoost, RF (+Platt), LR & PyTorch ANN (.pt)
│   ├── prediction.py             # Stateless 14-feature inference & missing-measurement handling
│   └── charts.py                 # Interactive Plotly chart builders across all 7 sections
└── assets/
    └── screenshots/              # Verified screenshots of all 7 major dashboard sections
```

---

## 2. Environment Setup & Pinned Dependencies

Serialized scikit-learn (`1.9.1`), XGBoost (`3.4.1`), joblib (`1.6.0`), and PyTorch (`2.15.0+cpu`) artifacts require compatible runtime versions. Install the exact verified environment from the `RA_Project/` directory:

```powershell
cd d:\rheumatoid-arthritis-classification\RA_Project
pip install -r dashboard/requirements-dashboard.txt
```

*(Note: The original project-wide `RA_Project/requirements.txt` is preserved unmodified.)*

---

## 3. Launching the Dashboard

From the `RA_Project/` directory, run:

```powershell
cd d:\rheumatoid-arthritis-classification\RA_Project
streamlit run dashboard/app.py
```

The application opens locally at `http://localhost:8501`. You can also jump directly to any section via `?section=1` through `?section=7`.

---

## 4. Dashboard Sections & Verified Artifacts Used

1. **Section 1 — Research Overview**: Dataset provenance (`12,085` anonymized Iraqi clinical records; Harvard Dataverse `DOI: 10.7910/DVN/VM4OR3`), 14 input features (`27` encoded), `4 × 4 = 16` experimental matrix, verified record-level split separation (`7,734` Sub-Train / `1,934` Validation / `2,417` Held-Out Test), selective assay missingness, and key methodological limitations.
2. **Section 2 — Model Performance Comparison**: Interactive comparison of **XGBoost**, **Random Forest**, **ANN (Standardized PyTorch)**, and **Logistic Regression** at both the standard threshold (`0.50`) and validation-selected sensitivity thresholds (`XGBoost 0.46`, `Random Forest 0.47`, `Standardized ANN 0.32`, `Logistic Regression 0.26`), including ROC curves, PR curves, 2×2 confusion matrices, `2,500`-resample record-level stratified bootstrap 95% CIs, paired DeLong tests, and paired McNemar tests.
3. **Section 3 — Biomarker Ablation Study**: Complete 16-run framework-standardized comparison across `Full Features`, `Without RF + Anti-CCP`, `Without ESR + CRP`, and `Without All Four`, with `2,000`-resample stratified paired bootstrap 95% CI forest plots, paired DeLong & McNemar Holm-Bonferroni p-values, and incorporation-circularity interpretation.
4. **Section 4 — Explainable AI**: Interactive Global SHAP attribution shares & mean `|SHAP|`, 15-repeat held-out test permutation importance (`ΔPR-AUC ± SD`), SHAP beeswarm summary plot, and de-identified `TP`, `FN`, `TN`, and `FP` local case explanations.
5. **Section 5 — Calibration & Decision Curve Analysis**: Brier score, Log Loss, Uniform & Adaptive ECE-10, Cox calibration intercept (`CITL`) & slope, interactive reliability diagrams, comparison of raw vs. persisted validation-fitted Platt Random Forest probabilities (`calibration/random_forest_platt_calibrator.joblib`), and exploratory Decision Curve Analysis.
6. **Section 6 — Subgroup & Differential Cohort Analysis**: 95% Wilson and stratified bootstrap uncertainty intervals across Sex, Age groups, Missingness strata, and all six Non-RA disease cohorts (`Normal`, `SLE`, `Sjögren's`, `Psoriatic Arthritis`, `Reactive Arthritis`, `Ankylosing Spondylitis`).
7. **Section 7 — Interactive Prediction Demonstration**: Stateless 14-feature form supporting blank/missing laboratory measurements, simultaneous inference across all four saved models (including native `.pt` Standardized PyTorch ANN + preprocessor and persisted validation-fitted Platt-calibrated Random Forest), comparison at `0.50` and validation-selected thresholds, and prominent non-diagnostic research disclaimers.

---

## 5. Academic & Privacy Guarantees

- **Read-Only Research Integrity**: The dashboard never trains, refits, overwrites, or modifies any dataset, split, model checkpoint, or research CSV/Excel table.
- **Zero Data Retention**: Entered clinical values exist strictly in transient local memory for the active render cycle; nothing is written to disk or sent to external services.
- **Non-Diagnostic Scope**: Outputs represent *"Estimated probability of matching the recorded RA label pattern in the source dataset"* and must never be used for clinical diagnosis or patient treatment decisions.
