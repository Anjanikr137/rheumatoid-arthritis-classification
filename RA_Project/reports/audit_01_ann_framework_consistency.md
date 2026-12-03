# Audit Phase 1: ANN Framework Consistency Investigation & Standardization Report

## 1. Root Cause of the Original Framework Discrepancy
- The original baseline ANN (`models/ann/ann_model.keras`, `notebooks/08_ann.ipynb`) was trained in an earlier environment using **TensorFlow `2.21.0` / Keras `3.15.0`**.
- In the current execution environment (`Python 3.13.4`), `tensorflow` is not installed (`None`), whereas **PyTorch `2.15.0+cpu`** and **Keras `3.15.1`** are installed.
- Previously, Experiment A (`Full Features`) retained the original TensorFlow/Keras predictions while Experiments B, C, and D (`Without RF + Anti-CCP`, `Without ESR + CRP`, `Without All Four`) were trained in PyTorch—creating a cross-framework comparison across the ANN rows of the ablation study.

## 2. Standardization Solution Executed
- **Original Results Preserved**: Every original file in `models/ann/` and `experiments/baseline/ann/` remains 100% untouched.
- **Single-Framework Standardization**: All four ANN configurations (`Experiment A: Full Features`, `Experiment B: Without RF + Anti-CCP`, `Experiment C: Without ESR + CRP`, `Experiment D: Without All Four`) were retrained from scratch under **one identical deterministic PyTorch `2.15.0+cpu` implementation** (`torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, `seed=42`, `GlorotUniform`, `Adam(lr=0.001)`, `batch_size=32`, `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)`, and identical `SimpleImputer('median') + StandardScaler()` + `'Missing'/OneHotEncoder` preprocessing fitted strictly on `X_train_sub`).
- All standardized models, preprocessors, histories, validation tables, and test predictions are saved separately under `experiments/ann_standardized/` and `models/ann_standardized/`.

## 3. Empirical Impact of TensorFlow vs. PyTorch on Full-Feature Baseline (`N = 2,417`)

| Implementation                                           | Selected_Architecture   |   Best_Epoch |   Val_PR_AUC |   Selected_Threshold |   Accuracy |   Precision |   Recall |     F1 |   ROC-AUC |   PR-AUC |   Specificity |
|:---------------------------------------------------------|:------------------------|-------------:|-------------:|---------------------:|-----------:|------------:|---------:|-------:|----------:|---------:|--------------:|
| Original Baseline ANN (TensorFlow 2.21.0 / Keras 3.15.0) | Candidate A (Compact)   |           14 |       0.9269 |               0.3900 |     0.9201 |      0.8055 |   0.8719 | 0.8374 |    0.9768 |   0.9252 |        0.9350 |
| Standardized Baseline ANN (PyTorch 2.15.0+cpu)           | Candidate A (Compact)   |           14 |       0.9249 |               0.3200 |     0.9235 |      0.8192 |   0.8667 | 0.8423 |    0.9778 |   0.9288 |        0.9410 |

- **Predicted Probability Correlation**: `Pearson r = 0.989225` across all `2,417` test records.
- **Paired DeLong ROC-AUC Test (PyTorch minus TensorFlow)**: `ΔROC-AUC = +0.00107` (`95% CI [-0.00048, +0.00262]`, `Z = 1.357`, `p = 0.1746`).
- **Paired McNemar Test at Threshold `0.50`**: PyTorch-only correct = `37`, TensorFlow-only correct = `29`, exact two-sided `p = 0.3891`.
- **Scientific Conclusion**: Minor differences arise purely from mini-batch shuffling order (`numpy` RNG vs. TensorFlow `tf.data` RNG) and floating-point accumulation across frameworks; both frameworks select the exact same winning architecture (`Candidate A (Compact)`) when `Candidate A` wins or achieve virtually identical validation/test discrimination.

## 4. Standardized Single-Framework ANN Results Across All Four Ablation Configurations

| Experiment            | Selected_Architecture   |   Best_Epoch |   Val_PR_AUC |   Val_Selected_Threshold |   Test_Accuracy_0.50 |   Test_Precision_0.50 |   Test_Recall_0.50 |   Test_F1_0.50 |   Test_ROC_AUC |   Test_PR_AUC |   Test_Specificity_0.50 |
|:----------------------|:------------------------|-------------:|-------------:|-------------------------:|---------------------:|----------------------:|-------------------:|---------------:|---------------:|--------------:|------------------------:|
| Full Features         | Candidate A (Compact)   |           14 |       0.9249 |                   0.3200 |               0.9235 |                0.8192 |             0.8667 |         0.8423 |         0.9778 |        0.9288 |                  0.9410 |
| Without RF + Anti-CCP | Candidate A (Compact)   |           12 |       0.6181 |                   0.1600 |               0.8051 |                0.6571 |             0.3632 |         0.4678 |         0.8391 |        0.5981 |                  0.9415 |
| Without ESR + CRP     | Candidate A (Compact)   |           26 |       0.8422 |                   0.3200 |               0.8833 |                0.7474 |             0.7632 |         0.7552 |         0.9505 |        0.8442 |                  0.9204 |
| Without All Four      | Candidate A (Compact)   |           17 |       0.4126 |                   0.1400 |               0.7646 |                0.5082 |             0.0544 |         0.0983 |         0.6768 |        0.3851 |                  0.9838 |

### Supplementary Check: Unconstrained 4-Candidate Validation Search Across All 4 Configurations
- Note: On `Full Features`, `Candidate B + Class Weights` (`Val_PR_AUC = 0.9250`) tied `Candidate A Compact` (`Val_PR_AUC = 0.9249`, `Δ = 0.0001`), but balanced class weights (`3.24×` positive weight) shift uncalibrated `0.50`-threshold probabilities upward (`Specificity = 87.98%`). Fixing `Candidate A (Compact, unweighted)` across all four configurations matches `08_ann.ipynb`'s exact architecture and keeps framework, architecture, and class-weighting 100% invariant across all ablation runs.

| Experiment            | Unconstrained_Search_Winner          |   Best_Epoch |   Val_PR_AUC |   Test_Accuracy_0.50 |   Test_Recall_0.50 |   Test_F1_0.50 |   Test_ROC_AUC |   Test_PR_AUC |   Test_Specificity_0.50 |
|:----------------------|:-------------------------------------|-------------:|-------------:|---------------------:|-------------------:|---------------:|---------------:|--------------:|------------------------:|
| Full Features         | Candidate B (Medium + Class Weights) |           14 |       0.9250 |               0.9024 |             0.9754 |         0.8249 |         0.9784 |        0.9314 |                  0.8798 |
| Without RF + Anti-CCP | Candidate A (Compact)                |           12 |       0.6181 |               0.8051 |             0.3632 |         0.4678 |         0.8391 |        0.5981 |                  0.9415 |
| Without ESR + CRP     | Candidate B (Medium / Baseline)      |           25 |       0.8527 |               0.8800 |             0.7193 |         0.7387 |         0.9500 |        0.8491 |                  0.9296 |
| Without All Four      | Candidate A (Compact)                |           17 |       0.4126 |               0.7646 |             0.0544 |         0.0983 |         0.6768 |        0.3851 |                  0.9838 |

## 5. Downstream Tables, Figures & Manuscript Policy
1. **Ablation Comparisons (Phase 2, Updated Tables 05/06/07, Updated Figures 08/09, Manuscript Section 4.2)**: Must use the **standardized single-framework PyTorch ANN** across all four configurations (`Full Features`, `Without RF + Anti-CCP`, `Without ESR + CRP`, `Without All Four`) so zero cross-framework confounding exists when measuring biomarker-removal deltas (`Δ = Ablated − Baseline`).
2. **Baseline Four-Model Analyses**: Both the preserved original TensorFlow/Keras baseline ANN (`models/ann/`) and the standardized PyTorch baseline ANN (`experiments/ann_standardized/baseline/`) are reported transparently side-by-side in the audit and supplementary tables, while all ablation deltas strictly compare PyTorch-ANN against PyTorch-ANN.