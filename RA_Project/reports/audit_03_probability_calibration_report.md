# Audit Phase 3: Probability Calibration & Validation-Only Recalibration Report

## 1. Calibration Methodology & ECE Binning Protocol
- **Evaluation Set**: Untouched held-out test set (`N = 2,417` records; `570` RA [`23.58%`], `1,847` Non-RA [`76.42%`]).
- **ECE Binning Strategy**: Primary Expected Calibration Error (`ECE_10_Uniform`) uses `10` fixed equal-width intervals `[0.0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]`. Empty bins (`Count == 0`) receive exact weight `0/N` and are omitted from plotted curve segments rather than imputed as zero; low-population intermediate bins (`Count < 15`) are explicitly flagged in bin tables and annotated with exact `n` and 95% Wilson binomial confidence intervals on reliability diagrams. Secondary `ECE_10_Adaptive` uses `10` equal-mass decile bins (~`242` records/bin).
- **Cox Logistic Calibration**: Calibration-in-the-Large (`CITL`, ideal `0.0`) fits an unpenalized Binomial GLM with `offset = logit(p)`; Calibration Slope (`ideal = 1.0`) fits `logit(P(Y=1)) = α + β · logit(p)`.
- **Validation-Only Post-Hoc Recalibration**: Record-level train/validation/test split separation was verified, and Platt sigmoid scaling and isotonic regression were fitted **exclusively on internal validation predictions (`N = 1,934`)** and evaluated once on `test.csv`, preserving all uncalibrated baseline predictions intact (unique patient-level independence cannot be verified without hospital MRNs, so repeated encounters cannot be ruled out).

## 2. Complete Calibration Results Table (`N = 2,417`)

| Model                      | Calibration_Method      |   Brier_Score |   Log_Loss |   ECE_10_Uniform |   ECE_10_Adaptive |   Calibration_Intercept_CITL |   Calibration_Slope |
|:---------------------------|:------------------------|--------------:|-----------:|-----------------:|------------------:|-----------------------------:|--------------------:|
| ANN (Standardized PyTorch) | Uncalibrated            |        0.0512 |     0.1546 |           0.0059 |            0.0043 |                       0.0793 |              1.0504 |
| ANN (Standardized PyTorch) | Platt_Sigmoid_ValFitted |        0.0512 |     0.1544 |           0.0075 |            0.0035 |                       0.0649 |              1.0233 |
| ANN (Standardized PyTorch) | Isotonic_ValFitted      |        0.0521 |     0.1765 |           0.0123 |            0.0154 |                       0.0951 |              0.6963 |
| ANN (Original TF/Keras)    | Uncalibrated            |        0.0528 |     0.1590 |           0.0111 |            0.0073 |                      -0.0455 |              0.9286 |
| ANN (Original TF/Keras)    | Platt_Sigmoid_ValFitted |        0.0527 |     0.1588 |           0.0100 |            0.0058 |                       0.0365 |              0.9853 |
| ANN (Original TF/Keras)    | Isotonic_ValFitted      |        0.0540 |     0.1708 |           0.0127 |            0.0079 |                       0.0541 |              0.7349 |
| XGBoost                    | Uncalibrated            |        0.0408 |     0.1228 |           0.0102 |            0.0071 |                       0.0186 |              1.2762 |
| XGBoost                    | Platt_Sigmoid_ValFitted |        0.0409 |     0.1209 |           0.0131 |            0.0027 |                      -0.0104 |              1.0518 |
| XGBoost                    | Isotonic_ValFitted      |        0.0419 |     0.1636 |           0.0123 |            0.0046 |                       0.0029 |              0.5116 |
| Logistic Regression        | Uncalibrated            |        0.0704 |     0.2232 |           0.0175 |            0.0172 |                       0.0586 |              1.0003 |
| Logistic Regression        | Platt_Sigmoid_ValFitted |        0.0704 |     0.2233 |           0.0188 |            0.0174 |                       0.0630 |              1.0107 |
| Logistic Regression        | Isotonic_ValFitted      |        0.0710 |     0.2375 |           0.0202 |            0.0146 |                       0.0604 |              0.8608 |
| Random Forest              | Uncalibrated            |        0.0437 |     0.1326 |           0.0175 |            0.0175 |                      -0.0280 |              1.6943 |
| Random Forest              | Platt_Sigmoid_ValFitted |        0.0426 |     0.1257 |           0.0096 |            0.0023 |                       0.0031 |              1.0814 |
| Random Forest              | Isotonic_ValFitted      |        0.0431 |     0.1438 |           0.0085 |            0.0073 |                      -0.0283 |              0.6663 |

## 3. Interpretation: Does Post-Hoc Calibration Improve Performance?
1. **Uncalibrated Baseline Calibration Quality**: **XGBoost** exhibits the lowest uncalibrated Brier score and Log Loss on the test set, whereas **Random Forest** shows a characteristic Calibration Slope `> 1.0` (typical of bagged decision trees, whose averaged leaf probabilities shrink slightly away from `0` and `1` due to tree variance, making raw probabilities slightly under-confident at the extremes).
2. **Effect of Validation-Fitted Platt vs. Isotonic Calibration**: Platt scaling corrects Random Forest's under-confident slope closer toward `1.0` and improves its Log Loss, whereas Isotonic Regression—being a piecewise-constant step function fitted on `1,934` validation points—introduces boundary clipping (`0.0` / `1.0`) that can slightly inflate test Log Loss despite low Brier/ECE. For models already trained under cross-entropy loss (**XGBoost**, **ANN**, **Logistic Regression**), uncalibrated probabilities are already well-calibrated and post-hoc recalibration yields negligible or mixed changes.