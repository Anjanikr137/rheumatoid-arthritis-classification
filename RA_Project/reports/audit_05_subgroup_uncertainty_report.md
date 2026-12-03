# Audit Phase 5: Subgroup & Differential Cohort Uncertainty Report

## 1. Subgroup Sample Sizes, 95% Confidence Intervals & Uncertainty Protocol
- **Proportion Metrics (`Sensitivity`, `Specificity`, `Accuracy`, `PPV`, `NPV`)**: Exact two-sided 95% Wilson score binomial confidence intervals (well-behaved near `0.0` and `1.0`, including cohorts where `Specificity = 1.000`).
- **Composite/Ranking Metrics (`ROC-AUC`, `PR-AUC`, `F1`)**: `2,000`-iteration stratified record-level bootstrap 95% percentile intervals within each subgroup.
- **Scope Caveat**: Observing overlapping subgroup confidence intervals in this single Iraqi archive **does not prove algorithmic fairness or demographic invariance**; unmeasured socioeconomic, ethnic, genetic, and referral-pathway confounders are absent from the dataset.

## 2. Sex, Age, and Missingness-Stratum Performance with 95% CIs (Threshold `0.50`)

| Axis        | Subgroup                                     | Model               | Sensitivity_95CI     | Specificity_95CI     | ROC_AUC_95CI            |
|:------------|:---------------------------------------------|:--------------------|:---------------------|:---------------------|:------------------------|
| Sex         | Female (N=1193, RA=280)                      | ANN                 | 0.875 [0.831, 0.909] | 0.936 [0.919, 0.951] | 0.9776 [0.9709, 0.9833] |
| Sex         | Female (N=1193, RA=280)                      | XGBoost             | 0.946 [0.914, 0.967] | 0.932 [0.914, 0.947] | 0.9850 [0.9799, 0.9894] |
| Sex         | Female (N=1193, RA=280)                      | Logistic Regression | 0.793 [0.742, 0.836] | 0.939 [0.921, 0.952] | 0.9624 [0.9522, 0.9714] |
| Sex         | Female (N=1193, RA=280)                      | Random Forest       | 0.954 [0.922, 0.973] | 0.929 [0.910, 0.944] | 0.9844 [0.9790, 0.9891] |
| Sex         | Male (N=1224, RA=290)                        | ANN                 | 0.859 [0.814, 0.894] | 0.945 [0.929, 0.958] | 0.9784 [0.9719, 0.9842] |
| Sex         | Male (N=1224, RA=290)                        | XGBoost             | 0.907 [0.868, 0.935] | 0.940 [0.923, 0.954] | 0.9853 [0.9800, 0.9895] |
| Sex         | Male (N=1224, RA=290)                        | Logistic Regression | 0.731 [0.677, 0.779] | 0.942 [0.925, 0.955] | 0.9546 [0.9439, 0.9645] |
| Sex         | Male (N=1224, RA=290)                        | Random Forest       | 0.934 [0.900, 0.958] | 0.925 [0.906, 0.940] | 0.9842 [0.9788, 0.9887] |
| Age_Group   | 20-39 Years (N=794, RA=190)                  | ANN                 | 0.853 [0.795, 0.896] | 0.957 [0.938, 0.970] | 0.9785 [0.9703, 0.9858] |
| Age_Group   | 20-39 Years (N=794, RA=190)                  | XGBoost             | 0.911 [0.861, 0.943] | 0.952 [0.932, 0.966] | 0.9865 [0.9806, 0.9919] |
| Age_Group   | 20-39 Years (N=794, RA=190)                  | Logistic Regression | 0.732 [0.664, 0.790] | 0.944 [0.922, 0.959] | 0.9532 [0.9388, 0.9652] |
| Age_Group   | 20-39 Years (N=794, RA=190)                  | Random Forest       | 0.932 [0.886, 0.960] | 0.940 [0.919, 0.957] | 0.9849 [0.9786, 0.9905] |
| Age_Group   | 40-59 Years (N=816, RA=193)                  | ANN                 | 0.860 [0.804, 0.902] | 0.944 [0.923, 0.959] | 0.9807 [0.9737, 0.9871] |
| Age_Group   | 40-59 Years (N=816, RA=193)                  | XGBoost             | 0.922 [0.876, 0.952] | 0.949 [0.928, 0.963] | 0.9876 [0.9824, 0.9926] |
| Age_Group   | 40-59 Years (N=816, RA=193)                  | Logistic Regression | 0.788 [0.725, 0.839] | 0.950 [0.930, 0.965] | 0.9674 [0.9567, 0.9777] |
| Age_Group   | 40-59 Years (N=816, RA=193)                  | Random Forest       | 0.959 [0.920, 0.979] | 0.944 [0.923, 0.959] | 0.9882 [0.9829, 0.9929] |
| Age_Group   | 60-80 Years (N=807, RA=187)                  | ANN                 | 0.888 [0.834, 0.925] | 0.923 [0.899, 0.941] | 0.9759 [0.9670, 0.9834] |
| Age_Group   | 60-80 Years (N=807, RA=187)                  | XGBoost             | 0.947 [0.904, 0.971] | 0.908 [0.883, 0.928] | 0.9821 [0.9751, 0.9880] |
| Age_Group   | 60-80 Years (N=807, RA=187)                  | Logistic Regression | 0.765 [0.699, 0.820] | 0.927 [0.904, 0.945] | 0.9540 [0.9410, 0.9670] |
| Age_Group   | 60-80 Years (N=807, RA=187)                  | Random Forest       | 0.941 [0.898, 0.967] | 0.897 [0.870, 0.918] | 0.9807 [0.9734, 0.9872] |
| Missingness | Low (0-1 missing labs) (N=472, RA=105)       | ANN                 | 0.924 [0.857, 0.961] | 0.937 [0.908, 0.958] | 0.9823 [0.9722, 0.9904] |
| Missingness | Low (0-1 missing labs) (N=472, RA=105)       | XGBoost             | 0.933 [0.869, 0.967] | 0.937 [0.908, 0.958] | 0.9878 [0.9803, 0.9936] |
| Missingness | Low (0-1 missing labs) (N=472, RA=105)       | Logistic Regression | 0.886 [0.811, 0.933] | 0.926 [0.895, 0.949] | 0.9619 [0.9462, 0.9764] |
| Missingness | Low (0-1 missing labs) (N=472, RA=105)       | Random Forest       | 0.981 [0.933, 0.995] | 0.924 [0.892, 0.947] | 0.9874 [0.9798, 0.9935] |
| Missingness | Moderate (2-3 missing labs) (N=1253, RA=294) | ANN                 | 0.878 [0.835, 0.910] | 0.943 [0.926, 0.956] | 0.9809 [0.9752, 0.9863] |
| Missingness | Moderate (2-3 missing labs) (N=1253, RA=294) | XGBoost             | 0.935 [0.901, 0.958] | 0.944 [0.927, 0.957] | 0.9877 [0.9831, 0.9914] |
| Missingness | Moderate (2-3 missing labs) (N=1253, RA=294) | Logistic Regression | 0.782 [0.732, 0.826] | 0.943 [0.926, 0.956] | 0.9667 [0.9576, 0.9748] |
| Missingness | Moderate (2-3 missing labs) (N=1253, RA=294) | Random Forest       | 0.952 [0.922, 0.971] | 0.935 [0.918, 0.949] | 0.9866 [0.9821, 0.9906] |
| Missingness | High (4+ missing labs) (N=692, RA=171)       | ANN                 | 0.813 [0.748, 0.864] | 0.940 [0.917, 0.958] | 0.9692 [0.9582, 0.9787] |
| Missingness | High (4+ missing labs) (N=692, RA=171)       | XGBoost             | 0.906 [0.853, 0.942] | 0.921 [0.895, 0.941] | 0.9774 [0.9682, 0.9849] |
| Missingness | High (4+ missing labs) (N=692, RA=171)       | Logistic Regression | 0.649 [0.575, 0.717] | 0.946 [0.923, 0.963] | 0.9392 [0.9217, 0.9555] |
| Missingness | High (4+ missing labs) (N=692, RA=171)       | Random Forest       | 0.906 [0.853, 0.942] | 0.914 [0.886, 0.935] | 0.9770 [0.9678, 0.9853] |

## 3. Between-Subgroup Statistical Evidence Contrasts (Unpaired Two-Sample DeLong ROC-AUC)

| Contrast                             | Model               |   AUC_Group1 |   AUC_Group2 |   Delta_AUC |   CI95_Low |   CI95_High |   Z_Stat |   p_value |
|:-------------------------------------|:--------------------|-------------:|-------------:|------------:|-----------:|------------:|---------:|----------:|
| Sex: Female vs. Male                 | ANN                 |       0.9776 |       0.9784 |     -0.0008 |    -0.0097 |      0.0081 |  -0.1685 |    0.8662 |
| Sex: Female vs. Male                 | XGBoost             |       0.9850 |       0.9853 |     -0.0003 |    -0.0071 |      0.0065 |  -0.0867 |    0.9309 |
| Sex: Female vs. Male                 | Logistic Regression |       0.9624 |       0.9546 |      0.0078 |    -0.0063 |      0.0220 |   1.0861 |    0.2775 |
| Sex: Female vs. Male                 | Random Forest       |       0.9844 |       0.9842 |      0.0002 |    -0.0068 |      0.0073 |   0.0668 |    0.9468 |
| Age: 60-80 vs. 40-59 Years           | ANN                 |       0.9759 |       0.9807 |     -0.0048 |    -0.0156 |      0.0060 |  -0.8769 |    0.3805 |
| Age: 60-80 vs. 40-59 Years           | XGBoost             |       0.9821 |       0.9876 |     -0.0056 |    -0.0139 |      0.0028 |  -1.3012 |    0.1932 |
| Age: 60-80 vs. 40-59 Years           | Logistic Regression |       0.9540 |       0.9674 |     -0.0135 |    -0.0301 |      0.0032 |  -1.5828 |    0.1135 |
| Age: 60-80 vs. 40-59 Years           | Random Forest       |       0.9807 |       0.9882 |     -0.0075 |    -0.0160 |      0.0011 |  -1.7075 |    0.0877 |
| Missingness: High (4+) vs. Low (0-1) | ANN                 |       0.9692 |       0.9823 |     -0.0132 |    -0.0268 |      0.0005 |  -1.8817 |    0.0599 |
| Missingness: High (4+) vs. Low (0-1) | XGBoost             |       0.9774 |       0.9878 |     -0.0103 |    -0.0210 |      0.0004 |  -1.8886 |    0.0589 |
| Missingness: High (4+) vs. Low (0-1) | Logistic Regression |       0.9392 |       0.9619 |     -0.0227 |    -0.0457 |      0.0004 |  -1.9295 |    0.0537 |
| Missingness: High (4+) vs. Low (0-1) | Random Forest       |       0.9770 |       0.9874 |     -0.0104 |    -0.0213 |      0.0005 |  -1.8697 |    0.0615 |

## 4. Non-RA Differential Cohort Specificity with 95% Wilson CIs (`N_RA = 0` per Negative Sub-Cohort)

| Non_RA_Cohort                | Model               |   N_Records |   FP_Count | Specificity_95CI_Formatted   |
|:-----------------------------|:--------------------|------------:|-----------:|:-----------------------------|
| Ankylosing Spondylitis       | ANN                 |         432 |         95 | 0.7801 [0.7387, 0.8166]      |
| Ankylosing Spondylitis       | XGBoost             |         432 |        100 | 0.7685 [0.7265, 0.8058]      |
| Ankylosing Spondylitis       | Logistic Regression |         432 |         76 | 0.8241 [0.7854, 0.8571]      |
| Ankylosing Spondylitis       | Random Forest       |         432 |        118 | 0.7269 [0.6830, 0.7667]      |
| Normal                       | ANN                 |         310 |          1 | 0.9968 [0.9820, 0.9994]      |
| Normal                       | XGBoost             |         310 |          1 | 0.9968 [0.9820, 0.9994]      |
| Normal                       | Logistic Regression |         310 |          0 | 1.0000 [0.9878, 1.0000]      |
| Normal                       | Random Forest       |         310 |          1 | 0.9968 [0.9820, 0.9994]      |
| Psoriatic Arthritis          | ANN                 |         350 |          2 | 0.9943 [0.9794, 0.9984]      |
| Psoriatic Arthritis          | XGBoost             |         350 |          3 | 0.9914 [0.9751, 0.9971]      |
| Psoriatic Arthritis          | Logistic Regression |         350 |         16 | 0.9543 [0.9270, 0.9717]      |
| Psoriatic Arthritis          | Random Forest       |         350 |          0 | 1.0000 [0.9891, 1.0000]      |
| Reactive Arthritis           | ANN                 |         101 |          9 | 0.9109 [0.8393, 0.9524]      |
| Reactive Arthritis           | XGBoost             |         101 |         14 | 0.8614 [0.7807, 0.9156]      |
| Reactive Arthritis           | Logistic Regression |         101 |         11 | 0.8911 [0.8154, 0.9381]      |
| Reactive Arthritis           | Random Forest       |         101 |         15 | 0.8515 [0.7693, 0.9079]      |
| Sjögren's Syndrome           | ANN                 |         384 |          2 | 0.9948 [0.9812, 0.9986]      |
| Sjögren's Syndrome           | XGBoost             |         384 |          0 | 1.0000 [0.9901, 1.0000]      |
| Sjögren's Syndrome           | Logistic Regression |         384 |          5 | 0.9870 [0.9699, 0.9944]      |
| Sjögren's Syndrome           | Random Forest       |         384 |          1 | 0.9974 [0.9854, 0.9995]      |
| Systemic Lupus Erythematosus | ANN                 |         270 |          0 | 1.0000 [0.9860, 1.0000]      |
| Systemic Lupus Erythematosus | XGBoost             |         270 |          0 | 1.0000 [0.9860, 1.0000]      |
| Systemic Lupus Erythematosus | Logistic Regression |         270 |          2 | 0.9926 [0.9734, 0.9980]      |
| Systemic Lupus Erythematosus | Random Forest       |         270 |          0 | 1.0000 [0.9860, 1.0000]      |

## 5. Evidence Assessment
1. **Sex (`Female n=1,193` vs. `Male n=1,224`) & Age (`20–39`, `40–59`, `60–80`)**: Across tree ensembles and ANN, 95% confidence intervals for ROC-AUC largely overlap (`p > 0.05` on Female-vs-Male DeLong contrasts), providing insufficient statistical evidence of meaningful sex-based ROC-AUC disparity within this dataset, though small subgroup sample sizes (~`187–290` RA cases per stratum) limit power to detect subtle differences (`< 2–3 pp`).
2. **Missingness Burden (`High 4+ missing labs n=692` vs. `Low 0–1 missing labs n=472`)**: High missingness produces a consistent negative trend in unpaired two-sample ROC-AUC contrasts (`ΔAUC = -0.0103` to `-0.0227`, `p = 0.0537–0.0615`, borderline at `α = 0.05`) and a sharp, non-overlapping Wilson 95% CI drop in standard-threshold RA Sensitivity for Logistic Regression (`0.886 [0.811, 0.933]` down to `0.649 [0.575, 0.717]`), demonstrating that sparse laboratory workups meaningfully degrade sensitivity—most severely in linear models.
3. **Differential Cohort heterogeneity**: Cohort-specific 95% Wilson CIs prove that **Ankylosing Spondylitis (`n = 432`, Specificity `72.7%–82.4%`)** and **Reactive Arthritis (`n = 101`, Specificity `85.1%–89.1%`, wider CIs due to smaller `n=101`)** have non-overlappingly lower specificity than **Normal (`99.7%–100%`)**, **SLE (`99.3%–100%`)**, and **Sjögren's (`98.7%–100%`)**, corroborating the multiclass error pattern reported by Elmesiry et al. (2025/2026).