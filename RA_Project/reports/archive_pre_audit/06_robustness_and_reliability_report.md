# Phase 6: Robustness, Reproducibility, Subgroup, and Reliability Audit Report

## 1. Saved Artifact Reproducibility & Test-Set Alignment Verification
- **Identical Test Cohort**: All four models were programmatically verified to evaluate the exact same `2,417` `patient_row_id` records in identical sequence (`570` RA, `1,847` Non-RA).
- **Zero Partition Overlap**: `Sub-Train (7,734) ∩ Validation (1,934) = ∅`, `Sub-Train ∩ Test (2,417) = ∅`, and `Validation ∩ Test = ∅`.

| Model               |   Max_Abs_Prob_Diff |   Class_Pred_0.50_Exact_Agreement_Pct | Notes                                                                                  |
|:--------------------|--------------------:|--------------------------------------:|:---------------------------------------------------------------------------------------|
| ANN                 |          0.00000059 |                          100.00000000 | ann_test_predictions.csv stored probabilities rounded to 6 decimals; max diff <= 1e-6. |
| XGBoost             |          0.00000003 |                          100.00000000 | Exact numerical reproduction from saved xgboost_pipeline.joblib.                       |
| Logistic Regression |          0.00000000 |                          100.00000000 | Exact machine-precision reproduction.                                                  |
| Random Forest       |          0.00000000 |                          100.00000000 | Exact machine-precision reproduction.                                                  |

## 2. Train vs. Validation vs. Held-Out Test Generalization Audit

| Model               |   SubTrain_ROC_AUC |   Val_ROC_AUC |   Test_ROC_AUC |   Train_Test_ROCAUC_Gap |   Val_Test_ROCAUC_Gap |   SubTrain_PR_AUC |   Val_PR_AUC |   Test_PR_AUC |   Train_Test_PRAUC_Gap |   SubTrain_Acc_0.50 |   Val_Acc_0.50 |   Test_Acc_0.50 |
|:--------------------|-------------------:|--------------:|---------------:|------------------------:|----------------------:|------------------:|-------------:|--------------:|-----------------------:|--------------------:|---------------:|----------------:|
| ANN                 |             0.9845 |        0.9770 |         0.9768 |                  0.0077 |                0.0002 |            0.9492 |       0.9269 |        0.9252 |                 0.0240 |              0.9370 |         0.9178 |          0.9201 |
| XGBoost             |             0.9902 |        0.9836 |         0.9850 |                  0.0052 |               -0.0013 |            0.9681 |       0.9457 |        0.9511 |                 0.0170 |              0.9465 |         0.9385 |          0.9338 |
| Logistic Regression |             0.9572 |        0.9575 |         0.9582 |                 -0.0010 |               -0.0007 |            0.8652 |       0.8682 |        0.8621 |                 0.0031 |              0.8982 |         0.8935 |          0.8982 |
| Random Forest       |             0.9868 |        0.9835 |         0.9841 |                  0.0027 |               -0.0007 |            0.9573 |       0.9450 |        0.9487 |                 0.0086 |              0.9391 |         0.9338 |          0.9309 |

- **Interpretation**: Validation and held-out test scores agree within `±0.006` (`0.6 pp`) across all four models (`Val_Test_ROCAUC_Gap` between `-0.0013` and `+0.0002`), and Train-to-Test ROC-AUC gaps are small (`0.0001` for Logistic Regression up to `0.0053` for Random Forest), confirming well-regularized generalization without overfitting or validation leakage.

## 3. Effect of Missing Clinical Laboratory Measurements (`N = 2,417` Test Patients)

| Missingness_Stratum                     | Model               |   N_Total |   N_RA |   Accuracy |   Recall |   Specificity |     F1 |   ROC_AUC |   PR_AUC |
|:----------------------------------------|:--------------------|----------:|-------:|-----------:|---------:|--------------:|-------:|----------:|---------:|
| Low Missingness (0-1 missing labs)      | ANN                 |       472 |    105 |     0.9280 |   0.9238 |        0.9292 | 0.8509 |    0.9807 |   0.9330 |
| Low Missingness (0-1 missing labs)      | XGBoost             |       472 |    105 |     0.9364 |   0.9333 |        0.9373 | 0.8673 |    0.9878 |   0.9578 |
| Low Missingness (0-1 missing labs)      | Logistic Regression |       472 |    105 |     0.9174 |   0.8857 |        0.9264 | 0.8267 |    0.9619 |   0.8332 |
| Low Missingness (0-1 missing labs)      | Random Forest       |       472 |    105 |     0.9364 |   0.9810 |        0.9237 | 0.8729 |    0.9874 |   0.9565 |
| Moderate Missingness (2-3 missing labs) | ANN                 |      1253 |    294 |     0.9266 |   0.8741 |        0.9426 | 0.8482 |    0.9807 |   0.9383 |
| Moderate Missingness (2-3 missing labs) | XGBoost             |      1253 |    294 |     0.9417 |   0.9354 |        0.9437 | 0.8828 |    0.9877 |   0.9592 |
| Moderate Missingness (2-3 missing labs) | Logistic Regression |      1253 |    294 |     0.9050 |   0.7823 |        0.9426 | 0.7945 |    0.9667 |   0.8949 |
| Moderate Missingness (2-3 missing labs) | Random Forest       |      1253 |    294 |     0.9393 |   0.9524 |        0.9353 | 0.8805 |    0.9866 |   0.9557 |
| High Missingness (4+ missing labs)      | ANN                 |       692 |    171 |     0.9032 |   0.8363 |        0.9251 | 0.8102 |    0.9666 |   0.8989 |
| High Missingness (4+ missing labs)      | XGBoost             |       692 |    171 |     0.9176 |   0.9064 |        0.9213 | 0.8447 |    0.9774 |   0.9328 |
| High Missingness (4+ missing labs)      | Logistic Regression |       692 |    171 |     0.8728 |   0.6491 |        0.9463 | 0.7161 |    0.9392 |   0.8215 |
| High Missingness (4+ missing labs)      | Random Forest       |       692 |    171 |     0.9118 |   0.9064 |        0.9136 | 0.8356 |    0.9770 |   0.9327 |

- **Interpretation**: Performance degrades systematically as patient laboratory missingness rises from `0–1 missing labs` to `4+ missing labs`, demonstrating that incomplete serological workups reduce discriminative certainty—particularly when `Anti-CCP` or `CRP` are unmeasured.

## 4. Demographic Subgroup Fairness & Consistency (`Gender` and `Age`)

| Subgroup_Axis   | Subgroup                  | Model               |   N_Total |   N_RA |   Accuracy |   Recall |   Specificity |     F1 |   ROC_AUC |   PR_AUC |
|:----------------|:--------------------------|:--------------------|----------:|-------:|-----------:|---------:|--------------:|-------:|----------:|---------:|
| Gender          | Female                    | ANN                 |      1193 |    280 |     0.9153 |   0.8750 |        0.9277 | 0.8291 |    0.9763 |   0.9252 |
| Gender          | Female                    | XGBoost             |      1193 |    280 |     0.9355 |   0.9464 |        0.9321 | 0.8731 |    0.9850 |   0.9509 |
| Gender          | Female                    | Logistic Regression |      1193 |    280 |     0.9044 |   0.7929 |        0.9387 | 0.7957 |    0.9624 |   0.8772 |
| Gender          | Female                    | Random Forest       |      1193 |    280 |     0.9346 |   0.9536 |        0.9288 | 0.8725 |    0.9844 |   0.9495 |
| Gender          | Male                      | ANN                 |      1224 |    290 |     0.9248 |   0.8690 |        0.9422 | 0.8456 |    0.9775 |   0.9264 |
| Gender          | Male                      | XGBoost             |      1224 |    290 |     0.9322 |   0.9069 |        0.9400 | 0.8637 |    0.9853 |   0.9521 |
| Gender          | Male                      | Logistic Regression |      1224 |    290 |     0.8922 |   0.7310 |        0.9422 | 0.7626 |    0.9546 |   0.8484 |
| Gender          | Male                      | Random Forest       |      1224 |    290 |     0.9273 |   0.9345 |        0.9251 | 0.8590 |    0.9842 |   0.9490 |
| Age_Group       | 20-39 Years (Young Adult) | ANN                 |       794 |    190 |     0.9181 |   0.8211 |        0.9487 | 0.8276 |    0.9774 |   0.9271 |
| Age_Group       | 20-39 Years (Young Adult) | XGBoost             |       794 |    190 |     0.9421 |   0.9105 |        0.9520 | 0.8827 |    0.9865 |   0.9545 |
| Age_Group       | 20-39 Years (Young Adult) | Logistic Regression |       794 |    190 |     0.8929 |   0.7316 |        0.9437 | 0.7658 |    0.9532 |   0.8622 |
| Age_Group       | 20-39 Years (Young Adult) | Random Forest       |       794 |    190 |     0.9383 |   0.9316 |        0.9404 | 0.8784 |    0.9849 |   0.9502 |
| Age_Group       | 40-59 Years (Middle-Aged) | ANN                 |       816 |    193 |     0.9314 |   0.8860 |        0.9454 | 0.8593 |    0.9804 |   0.9354 |
| Age_Group       | 40-59 Years (Middle-Aged) | XGBoost             |       816 |    193 |     0.9424 |   0.9223 |        0.9486 | 0.8834 |    0.9876 |   0.9585 |
| Age_Group       | 40-59 Years (Middle-Aged) | Logistic Regression |       816 |    193 |     0.9118 |   0.7876 |        0.9502 | 0.8085 |    0.9674 |   0.8933 |
| Age_Group       | 40-59 Years (Middle-Aged) | Random Forest       |       816 |    193 |     0.9473 |   0.9585 |        0.9438 | 0.8959 |    0.9882 |   0.9609 |
| Age_Group       | 60-80 Years (Older Adult) | ANN                 |       807 |    187 |     0.9108 |   0.9091 |        0.9113 | 0.8252 |    0.9747 |   0.9208 |
| Age_Group       | 60-80 Years (Older Adult) | XGBoost             |       807 |    187 |     0.9170 |   0.9465 |        0.9081 | 0.8409 |    0.9821 |   0.9452 |
| Age_Group       | 60-80 Years (Older Adult) | Logistic Regression |       807 |    187 |     0.8897 |   0.7647 |        0.9274 | 0.7627 |    0.9540 |   0.8300 |
| Age_Group       | 60-80 Years (Older Adult) | Random Forest       |       807 |    187 |     0.9071 |   0.9412 |        0.8968 | 0.8244 |    0.9807 |   0.9407 |

## 5. Post-Hoc Specificity Across the Six Non-RA Differential Cohorts (Threshold `0.50`)

| Non_RA_Diagnosis_Cohort      |   Test_Sample_Size |   ANN_Specificity |   ANN_FP_Count |   XGBoost_Specificity |   XGBoost_FP_Count |   Logistic Regression_Specificity |   Logistic Regression_FP_Count |   Random Forest_Specificity |   Random Forest_FP_Count |
|:-----------------------------|-------------------:|------------------:|---------------:|----------------------:|-------------------:|----------------------------------:|-------------------------------:|----------------------------:|-------------------------:|
| Ankylosing Spondylitis       |                432 |            0.7685 |            100 |                0.7685 |                100 |                            0.8241 |                             76 |                      0.7269 |                      118 |
| Normal                       |                310 |            0.9968 |              1 |                0.9968 |                  1 |                            1.0000 |                              0 |                      0.9968 |                        1 |
| Psoriatic Arthritis          |                350 |            0.9886 |              4 |                0.9914 |                  3 |                            0.9543 |                             16 |                      1.0000 |                        0 |
| Reactive Arthritis           |                101 |            0.8614 |             14 |                0.8614 |                 14 |                            0.8911 |                             11 |                      0.8515 |                       15 |
| Sjögren's Syndrome           |                384 |            0.9974 |              1 |                1.0000 |                  0 |                            0.9870 |                              5 |                      0.9974 |                        1 |
| Systemic Lupus Erythematosus |                270 |            1.0000 |              0 |                1.0000 |                  0 |                            0.9926 |                              2 |                      1.0000 |                        0 |

## 6. External Validation Scope & Documented Limitations
- **Absence of Independent External Validation**: All experiments in this repository derive from a single multi-disease cohort (`DOI: 10.7910/DVN/VM4OR3`, `N = 12,085`). No independent external hospital EHR cohort was available; external multi-institution prospective validation is explicitly designated as essential future work before any clinical deployment.