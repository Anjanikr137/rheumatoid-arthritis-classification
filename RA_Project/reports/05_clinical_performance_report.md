# Phase 5: Clinical Performance & Operating-Threshold Trade-Off Report

> **Clinical Governance Disclaimer**: These models are developed strictly for **retrospective classification research and exploratory clinical decision-support investigation**. They are **not** autonomous diagnostic devices and cannot substitute for rheumatologist clinical examination, joint imaging, or longitudinal evaluation.

## 1. Comprehensive Clinical Metrics (`N = 2,417`: `570` RA, `1,847` Non-RA)

| Model               | Operating_Regime        |   Sensitivity_Recall |   Specificity |   FNR_Missed_RA_Rate |   FPR_False_Alarm_Rate |   Precision_PPV |    NPV |   F1_Score |   FN_Missed_RA |   FP_False_Positive |
|:--------------------|:------------------------|---------------------:|--------------:|---------------------:|-----------------------:|----------------:|-------:|-----------:|---------------:|--------------------:|
| ANN                 | Standard (0.50)         |               0.8719 |        0.9350 |               0.1281 |                 0.0650 |          0.8055 | 0.9594 |     0.8374 |             73 |                 120 |
| ANN                 | Validation-Tuned (0.39) |               0.9140 |        0.9172 |               0.0860 |                 0.0828 |          0.7730 | 0.9719 |     0.8376 |             49 |                 153 |
| XGBoost             | Standard (0.50)         |               0.9263 |        0.9361 |               0.0737 |                 0.0639 |          0.8173 | 0.9763 |     0.8684 |             42 |                 118 |
| XGBoost             | Validation-Tuned (0.46) |               0.9509 |        0.9296 |               0.0491 |                 0.0704 |          0.8065 | 0.9840 |     0.8728 |             28 |                 130 |
| Logistic Regression | Standard (0.50)         |               0.7614 |        0.9404 |               0.2386 |                 0.0596 |          0.7978 | 0.9274 |     0.7792 |            136 |                 110 |
| Logistic Regression | Validation-Tuned (0.26) |               0.8982 |        0.8852 |               0.1018 |                 0.1148 |          0.7072 | 0.9657 |     0.7913 |             58 |                 212 |
| Random Forest       | Standard (0.50)         |               0.9439 |        0.9269 |               0.0561 |                 0.0731 |          0.7994 | 0.9817 |     0.8656 |             32 |                 135 |
| Random Forest       | Validation-Tuned (0.47) |               0.9596 |        0.9247 |               0.0404 |                 0.0753 |          0.7974 | 0.9867 |     0.8710 |             23 |                 139 |

## 2. Clinical Analysis of Sensitivity vs. Specificity Trade-Offs
1. **Why False Negatives Matter in Rheumatology Triage**: Missing an active Rheumatoid Arthritis patient (`FN`) risks delaying referral and disease-modifying anti-rheumatic drug (DMARD) evaluation during the therapeutic window of opportunity, whereas a False Positive (`FP`) among autoimmune clinic patients typically triggers confirmatory specialist review rather than irreversible harm.
2. **Impact of Validation-Only Threshold Selection**:
   - **ANN (`0.50 -> 0.39`)**: Missed RA cases drop by **32.9%** (`73 -> 49` missed out of 570; Sensitivity `87.19% -> 91.40%`, NPV `95.94% -> 97.19%`), at the cost of `33` additional false positives (`120 -> 153`, Specificity `93.50% -> 91.72%`).
   - **XGBoost (`0.50 -> 0.46`)**: Missed RA cases drop by **33.3%** (`42 -> 28` missed; Sensitivity `92.63% -> 95.09%`, FNR `7.37% -> 4.91%`, NPV `97.63% -> 98.40%`), while **simultaneously increasing overall F1 (`0.8684 -> 0.8728`) and Accuracy (`93.38% -> 93.46%`)** with minimal specificity change (`93.61% -> 92.96%`).
   - **Logistic Regression (`0.50 -> 0.26`)**: Because linear log-odds under-detect RA at `0.50` (`Sensitivity = 76.14%`, `136` missed RA cases), lowering the threshold to `0.26` recovers **78 additional RA patients** (`136 -> 58` missed; Sensitivity `89.82%`, F1 `0.7792 -> 0.7913`), but increases false positives from `110` to `212` (`Specificity = 88.52%`, `PPV = 70.72%`).
   - **Random Forest (`0.50 -> 0.47`)**: Achieves the **lowest False Negative Rate of any model** at both thresholds—missing only `32` RA cases (`FNR = 5.61%`, `Sensitivity = 94.39%`) at `0.50` and only **`23` RA cases (`FNR = 4.04%`, `Sensitivity = 95.96%`, `NPV = 98.67%`)** at `0.47`, while preserving `92.47%` specificity.