# Phase 2: Blood Marker Ablation Analysis and Clinical Interpretation

## 1. Master 16-Configuration Results Summary (Standard `0.50` Threshold, `N = 2,417`)

| Experiment            | Model               |   Accuracy |   Precision |   Recall |     F1 |   ROC-AUC |   PR-AUC |   Specificity |
|:----------------------|:--------------------|-----------:|------------:|---------:|-------:|----------:|---------:|--------------:|
| Full Features         | ANN                 |     0.9201 |      0.8055 |   0.8719 | 0.8374 |    0.9768 |   0.9252 |        0.9350 |
| Full Features         | XGBoost             |     0.9338 |      0.8173 |   0.9263 | 0.8684 |    0.9850 |   0.9511 |        0.9361 |
| Full Features         | Logistic Regression |     0.8982 |      0.7978 |   0.7614 | 0.7792 |    0.9582 |   0.8621 |        0.9404 |
| Full Features         | Random Forest       |     0.9309 |      0.7994 |   0.9439 | 0.8656 |    0.9841 |   0.9487 |        0.9269 |
| Without RF + Anti-CCP | ANN                 |     0.8051 |      0.6571 |   0.3632 | 0.4678 |    0.8391 |   0.5981 |        0.9415 |
| Without RF + Anti-CCP | XGBoost             |     0.8333 |      0.7811 |   0.4070 | 0.5352 |    0.8703 |   0.7057 |        0.9648 |
| Without RF + Anti-CCP | Logistic Regression |     0.7609 |      0.4865 |   0.2526 | 0.3326 |    0.8095 |   0.4692 |        0.9177 |
| Without RF + Anti-CCP | Random Forest       |     0.8279 |      0.7391 |   0.4175 | 0.5336 |    0.8702 |   0.6901 |        0.9545 |
| Without ESR + CRP     | ANN                 |     0.8821 |      0.7487 |   0.7526 | 0.7507 |    0.9507 |   0.8519 |        0.9220 |
| Without ESR + CRP     | XGBoost             |     0.8990 |      0.7638 |   0.8281 | 0.7946 |    0.9630 |   0.8756 |        0.9210 |
| Without ESR + CRP     | Logistic Regression |     0.8589 |      0.7473 |   0.6070 | 0.6699 |    0.9202 |   0.7517 |        0.9367 |
| Without ESR + CRP     | Random Forest       |     0.8962 |      0.7560 |   0.8263 | 0.7896 |    0.9622 |   0.8775 |        0.9177 |
| Without All Four      | ANN                 |     0.7646 |      0.5082 |   0.0544 | 0.0983 |    0.6768 |   0.3851 |        0.9838 |
| Without All Four      | XGBoost             |     0.7691 |      0.6034 |   0.0614 | 0.1115 |    0.6888 |   0.4011 |        0.9875 |
| Without All Four      | Logistic Regression |     0.7650 |      0.5185 |   0.0491 | 0.0897 |    0.6621 |   0.3666 |        0.9859 |
| Without All Four      | Random Forest       |     0.7642 |      0.0000 |   0.0000 | 0.0000 |    0.7020 |   0.4001 |        1.0000 |

## 2. Absolute Performance Change vs. Full-Feature Baseline (Percentage Points, `pp`)

| Experiment            | Model               |   Delta_Accuracy_pp |   Delta_Precision_pp |   Delta_Recall_pp |   Delta_F1_pp |   Delta_ROC-AUC_pp |   Delta_PR-AUC_pp |   Delta_Specificity_pp |
|:----------------------|:--------------------|--------------------:|---------------------:|------------------:|--------------:|-------------------:|------------------:|-----------------------:|
| Without RF + Anti-CCP | ANN                 |              -11.50 |               -14.84 |            -50.88 |        -36.96 |             -13.76 |            -32.71 |                  +0.65 |
| Without RF + Anti-CCP | XGBoost             |              -10.05 |                -3.62 |            -51.93 |        -33.32 |             -11.47 |            -24.54 |                  +2.87 |
| Without RF + Anti-CCP | Logistic Regression |              -13.74 |               -31.13 |            -50.88 |        -44.66 |             -14.87 |            -39.29 |                  -2.27 |
| Without RF + Anti-CCP | Random Forest       |              -10.30 |                -6.03 |            -52.63 |        -33.20 |             -11.40 |            -25.85 |                  +2.76 |
| Without ESR + CRP     | ANN                 |               -3.81 |                -5.68 |            -11.93 |         -8.67 |              -2.61 |             -7.33 |                  -1.30 |
| Without ESR + CRP     | XGBoost             |               -3.48 |                -5.36 |             -9.82 |         -7.38 |              -2.20 |             -7.55 |                  -1.52 |
| Without ESR + CRP     | Logistic Regression |               -3.93 |                -5.05 |            -15.44 |        -10.93 |              -3.80 |            -11.04 |                  -0.38 |
| Without ESR + CRP     | Random Forest       |               -3.48 |                -4.34 |            -11.75 |         -7.60 |              -2.20 |             -7.11 |                  -0.92 |
| Without All Four      | ANN                 |              -15.56 |               -29.73 |            -81.75 |        -73.91 |             -30.00 |            -54.01 |                  +4.87 |
| Without All Four      | XGBoost             |              -16.47 |               -21.39 |            -86.49 |        -75.70 |             -29.62 |            -55.00 |                  +5.14 |
| Without All Four      | Logistic Regression |              -13.32 |               -27.93 |            -71.23 |        -68.94 |             -29.62 |            -49.56 |                  +4.55 |
| Without All Four      | Random Forest       |              -16.67 |               -79.94 |            -94.39 |        -86.56 |             -28.21 |            -54.85 |                  +7.31 |

## 3. Answers to the Seven Core Research Questions

### Q1. How much does removing `RF` and `Anti-CCP` affect classification performance?
- Removing the two RA-specific autoantibodies (`RF` and `Anti-CCP`, Experiment B) causes a marked decline across all four models, with mean cohort changes of **-30.60 pp in PR-AUC**, **-12.88 pp in ROC-AUC**, **-37.04 pp in F1-score**, and **-51.58 pp in Recall**.
- Because `RF` and `Anti-CCP` directly capture seropositive Rheumatoid Arthritis pathology (representing 6 of 10 maximum points under ACR/EULAR 2010 criteria when high-positive), removing them forces classifiers to rely on non-specific systemic inflammation (`ESR`, `CRP`) and exclusion markers (`HLA-B27`, lupus/Sjögren's serology).

### Q2. How much does removing `ESR` and `CRP` affect classification performance?
- Removing the two acute-phase inflammatory reactants (`ESR` and `CRP`, Experiment C) produces a mean change of **-8.26 pp in PR-AUC**, **-2.70 pp in ROC-AUC**, **-8.65 pp in F1-score**, and **-12.24 pp in Recall**.
- Comparing Experiment B vs. Experiment C demonstrates the relative informational contribution of RA-specific autoantibodies (`RF`, `Anti-CCP`) versus systemic acute-phase reactants (`ESR`, `CRP`) within this differential rheumatic cohort.

### Q3. What happens when all four blood markers (`RF`, `Anti-CCP`, `ESR`, `CRP`) are removed?
- Simultaneous removal of both serological and inflammatory pillars (Experiment D, leaving only `Age`, `Gender`, `C3`, `C4`, and the 6 non-RA differential serologies `HLA-B27`, `ANA`, `Anti-Ro`, `Anti-La`, `Anti-dsDNA`, `Anti-Sm`) induces severe synergistic degradation: mean **PR-AUC drops by -53.36 pp**, **ROC-AUC by -29.36 pp**, **F1-score by -76.28 pp**, and **Recall by -83.46 pp**.
- Notably, residual discrimination above chance (`ROC-AUC > 0.50`) persists solely via *diagnosis-by-exclusion* signals (e.g., negative `HLA-B27`, `Anti-Ro/La`, `Anti-dsDNA/Sm`, normal `C3/C4`, and missingness/ordering patterns), which cannot positively confirm RA against healthy controls or seronegative arthritides.

### Q4. Which model is most robust to the removal of clinical biomarkers?
- In terms of smallest relative PR-AUC loss under complete four-marker ablation, **Logistic Regression** exhibits the smallest percentage-point drop (`-49.56 pp`), while **XGBoost** retains the highest absolute discrimination (`PR-AUC = 0.4011`, `ROC-AUC = 0.6888`).
- In partial ablations (`Without RF + Anti-CCP` and `Without ESR + CRP`), gradient-boosted and bagged decision trees (**XGBoost** and **Random Forest**) consistently preserve higher absolute ROC-AUC and PR-AUC than ANN and Logistic Regression by exploiting non-linear interactions among remaining serologies and missingness indicators.

### Q5. Which model experiences the largest performance degradation?
- Under complete four-marker removal (`Without All Four`), **XGBoost** experiences the largest absolute PR-AUC decline (`-55.00 pp` in PR-AUC; `-86.49 pp` in Recall at threshold `0.50`).

### Q6. Can the models maintain high RA sensitivity without these important markers?
- In partial ablations (`Without ESR + CRP` or `Without RF + Anti-CCP`), tree ensembles partially compensate using the remaining biomarker pair, though sensitivity and precision trade off noticeably.
- When **all four markers** are removed (`Experiment D`), standard-threshold (`0.50`) RA sensitivity collapses substantially across models, and attempting to force `≥ 90%` sensitivity via threshold lowering severely erodes precision and specificity (generating unacceptably high false-positive rates). Thus, high-specificity, high-sensitivity RA detection **cannot** be sustained without core serological and inflammatory markers.

### Q7. Does removing markers affect Logistic Regression differently from tree-based models and ANN?
- **Yes**: Logistic Regression is constrained to an additive linear hyperplane in log-odds space and relies on median imputation for missing numeric values. When primary linear predictors (`RF`, `Anti-CCP`, `ESR`, `CRP`) are removed, Logistic Regression cannot model conditional rules (such as *"seronegative across all lupus/Sjögren/spondyloarthritis panels AND normal complement C3/C4"*) as flexibly as **XGBoost** (which also leverages native `NaN` routing) and **Random Forest**, while **ANN** occupies an intermediate non-linear regime.

## 4. Critical Clinical Caveat on Biomarker Necessity
- Moderate mathematical retention of ROC-AUC after removing `ESR + CRP` or `RF + Anti-CCP` in a retrospective dataset **must never be interpreted as evidence that those laboratory tests are clinically redundant**. In real-world rheumatology, `RF`/`Anti-CCP` establish autoantibody seropositivity and prognostic erosive risk, whereas `ESR`/`CRP` quantify active synovitis and treatment response; residual retrospective accuracy partly reflects differential test-ordering patterns across pre-diagnosed cohorts.