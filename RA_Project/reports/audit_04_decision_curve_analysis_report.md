# Audit Phase 4: Exploratory Decision Curve Analysis (DCA) Report

## 1. Rationale for Threshold-Probability Range (`0.05` to `0.60`, Extended `[0.01, 0.85]`)
- In Decision Curve Analysis (Vickers & Elkin, 2006), a threshold probability $p_t$ encodes the relative clinical harm of a false-positive specialist workup versus a missed RA encounter via the odds $p_t / (1 - p_t)$.
- A primary range of **$p_t \in [0.05, 0.60]$** (`1:19` to `3:2` harm-to-benefit ratio) reflects plausible clinical triage preferences: at $p_t = 0.10$, missing one RA diagnosis is weighted as `9×` worse than one unnecessary confirmatory rheumatology evaluation; above $p_t = 0.60$, an aggressive rule-in threshold demands high certainty before intervention. The extended range `[0.01, 0.85]` documents full curve behavior around cohort prevalence (`23.58%`).

## 2. Net Benefit Summary at Key Threshold Probabilities (`N = 2,417`)

|   Threshold_Probability |   NB_Treat_All |   NB_Treat_None |   NB_XGBoost |   NB_Random_Forest |   NB_ANN_Standardized_PyTorch |   NB_Logistic_Regression |
|------------------------:|---------------:|----------------:|-------------:|-------------------:|------------------------------:|-------------------------:|
|                  0.0500 |         0.1956 |          0.0000 |       0.2318 |             0.2306 |                        0.2294 |                   0.2224 |
|                  0.1000 |         0.1509 |          0.0000 |       0.2276 |             0.2252 |                        0.2220 |                   0.2115 |
|                  0.2000 |         0.0448 |          0.0000 |       0.2176 |             0.2138 |                        0.2076 |                   0.1905 |
|                  0.3000 |        -0.0917 |          0.0000 |       0.2050 |             0.2010 |                        0.1935 |                   0.1750 |
|                  0.4000 |        -0.2736 |          0.0000 |       0.1892 |             0.1869 |                        0.1764 |                   0.1571 |
|                  0.5000 |        -0.5283 |          0.0000 |       0.1696 |             0.1667 |                        0.1593 |                   0.1341 |
|                  0.6000 |        -0.9104 |          0.0000 |       0.1527 |             0.1527 |                        0.1398 |                   0.1158 |
|                  0.7500 |        -2.0567 |          0.0000 |       0.1258 |             0.1200 |                        0.1138 |                   0.0782 |

## 3. Careful Clinical Interpretation & Strict Limitations
1. **Comparative Net Benefit**: Across the entire `[0.05, 0.80]` range, all four models yield higher retrospective net benefit than both the *Refer-All* (`Treat-All`, which becomes negative above prevalence `p_t = 0.2358`) and *Refer-None* (`NB = 0`) baselines. **XGBoost** and **Random Forest** consistently achieve the highest net benefit curves, closely followed by **ANN**, with **Logistic Regression** trailing across intermediate thresholds (`0.20–0.65`).
2. **Prohibition on Claiming Real-World Clinical Utility**: Positive net benefit on this retrospective dataset **must not be interpreted as proof of real-world clinical utility or improved patient outcomes**, for three reasons: (a) cohort RA prevalence (`23.58%`) reflects a pre-selected Iraqi hospital/laboratory referral archive rather than primary-care incidence (~`0.5%–1.0%`), and net benefit scales directly with prevalence; (b) diagnostic labels are subject to **incorporation bias** because `RF`, `Anti-CCP`, `ESR`, and `CRP` informed original clinician diagnoses; and (c) prospective impact requires external multi-center trials evaluating actual referral timing and DMARD initiation.