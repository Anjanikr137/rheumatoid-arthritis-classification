# Machine Learning-Based Classification of Rheumatoid Arthritis (RA) and Non-Rheumatoid Arthritis (Non-RA) Using Clinical and Demographic Features: A Comparative, Explainable, and Biomarker-Ablated Study

---

## Abstract

**Background and Objective**: Distinguishing Rheumatoid Arthritis (RA) from clinically overlapping autoimmune and inflammatory arthritides—including Ankylosing Spondylitis, Psoriatic Arthritis, Systemic Lupus Erythematosus (SLE), Sjögren's Syndrome, and Reactive Arthritis—remains challenging in retrospective clinical datasets characterized by substantial selective laboratory missingness. This study develops, benchmarks, explains, and statistically validates four machine learning paradigms for binary retrospective classification of recorded RA (`Target_RA = 1`) versus Non-RA (`Target_RA = 0`) encounters, and quantifies model reliance on serological autoantibodies versus acute-phase inflammatory reactants through controlled biomarker ablation.

**Methods**: Using the Harvard Dataverse Rheumatic and Autoimmune Diseases Dataset (`DOI: 10.7910/DVN/VM4OR3`; `N = 12,085` encounters: `2,848` RA [`23.57%`] and `9,237` Non-RA [`76.43%`] spanning six comparator cohorts), we enforced a leakage-free stratified 80:20 train-test split (`9,668` training; `2,417` held-out testing) and an internal stratified 80:20 training-validation split (`7,734` sub-train; `1,934` validation; `seed = 42`). Fourteen demographic and laboratory features (`Age`, `Gender`, `ESR`, `CRP`, `RF`, `Anti-CCP`, `HLA-B27`, `ANA`, `Anti-Ro`, `Anti-La`, `Anti-dsDNA`, `Anti-Sm`, `C3`, `C4`) were transformed strictly on sub-training data into 27 encoded features while excluding diagnostic labels (`Disease`) and record identifiers (`patient_row_id`). Four classifiers—Artificial Neural Network (ANN), Extreme Gradient Boosting (XGBoost), regularized Logistic Regression, and Random Forest—were evaluated across four biomarker configurations (16 total model-experiment runs): Full Features (`Exp A`), Without `RF + Anti-CCP` (`Exp B`), Without `ESR + CRP` (`Exp C`), and Without All Four blood markers (`Exp D`). Explainability was assessed via exact/constrained Shapley Additive Explanations (SHAP) and 15-repeat permutation importance, and model differences were tested using 2,500-iteration paired bootstrap 95% confidence intervals (CIs), paired DeLong ROC-AUC tests, and paired McNemar tests with Holm-Bonferroni correction.

**Results**: On the held-out test set (`N = 2,417`), **XGBoost** (`ROC-AUC = 0.9850` [95% CI: `0.9813–0.9882`], `PR-AUC = 0.9511`, `Accuracy = 93.38%`, `F1 = 0.8684`, `Recall = 92.63%` at threshold `0.50`) and **Random Forest** (`ROC-AUC = 0.9841` [`0.9805–0.9876`], `PR-AUC = 0.9487`, `Accuracy = 93.09%`, `F1 = 0.8656`, `Recall = 94.39%`) achieved the strongest overall performance and were statistically indistinguishable (`ΔROC-AUC = +0.00083`, Holm-adjusted DeLong `p = 0.3066`; McNemar `p = 0.4188`). Both tree ensembles statistically outperformed **ANN** (`ROC-AUC = 0.9768`, `F1 = 0.8374`, Holm `p < 0.03`) and **Logistic Regression** (`ROC-AUC = 0.9582`, `F1 = 0.7792`, Holm `p < 10^{-5}`). Validation-tuned clinical thresholds (`0.39, 0.46, 0.26, 0.47`) elevated RA sensitivity to `89.82%–95.96%`, with Random Forest missing only `23/570` RA cases (`FNR = 4.04%`, `NPV = 98.67%`). In biomarker ablation, removing `ESR + CRP` induced modest degradation (`-2.20` to `-3.80` percentage points [pp] in ROC-AUC; `-7.11` to `-11.04` pp in PR-AUC), whereas removing `RF + Anti-CCP` caused severe drops (`-11.40` to `-14.87` pp in ROC-AUC; `-24.54` to `-39.29` pp in PR-AUC; `-50.88` to `-52.63` pp in Recall at `0.50`). Removing all four markers collapsed positive RA detection (`Recall = 0.00%–6.14%` at `0.50`; `ROC-AUC = 0.6621–0.7020`). Global SHAP and permutation analyses confirmed that `RF` (`29.51%` mean SHAP share), `ESR` (`22.99%`), `Anti-CCP` (`19.39%`), `HLA-B27` (`9.74%`), and `CRP` (`8.42%`) drive ~90% of predictive attribution.

**Conclusions and Limitations**: Tree-based ensembles provide high retrospective discriminative accuracy and superior resilience to partial biomarker missingness compared with neural and linear baselines. However, this study reflects retrospective classification of recorded diagnoses within a single multi-disease cohort (`96.26%` incomplete full-panel rate) without physical joint examination or independent external validation; the models are strictly intended for retrospective research and exploratory clinical decision-support investigation, not autonomous clinical diagnosis or prospective disease-onset prediction.

---

## 1. Introduction

### 1.1 Clinical Context of Rheumatoid Arthritis
Rheumatoid Arthritis (RA) is a chronic, systemic autoimmune inflammatory disorder primarily targeting synovial joints, leading to progressive cartilage degradation, osseous erosion, functional disability, and premature systemic morbidity if left untreated [1, 2]. Modern rheumatology emphasizes early identification within a therapeutic "window of opportunity," during which prompt initiation of disease-modifying anti-rheumatic drugs (DMARDs) substantially attenuates irreversible structural joint damage [1, 2].

### 1.2 Differential Complexity in Rheumatology Workflows
In clinical practice, evaluating suspected inflammatory arthritis is rarely a binary comparison between severe disease and healthy physiology. Instead, clinicians must differentiate RA from a spectrum of mimicking systemic autoimmune and spondyloarthritic conditions—including Ankylosing Spondylitis, Psoriatic Arthritis, Reactive Arthritis, Systemic Lupus Erythematosus (SLE), and Sjögren's Syndrome—alongside non-autoimmune individuals. Several real-world factors complicate this differential process:
1. **Biomarker Overlap**: Acute-phase reactants such as Erythrocyte Sedimentation Rate (`ESR`) and C-Reactive Protein (`CRP`) are non-specific markers of systemic inflammation that elevate across spondyloarthropathies, crystalline/reactive arthritides, and connective tissue diseases [1]. Similarly, Rheumatoid Factor (`RF`) can be positive in Sjögren's Syndrome, SLE, chronic infections, and healthy older adults, whereas Anti-Cyclic Citrullinated Peptide (`Anti-CCP`) offers high specificity (>95%) but leaves 20–30% of seronegative RA patients undetected by autoantibodies alone [3].
2. **Selective Laboratory Ordering and Informative Missingness**: Routine diagnostic workups rarely execute every specialized autoantibody assay simultaneously. Panels such as `Anti-dsDNA` and `Anti-Sm` are preferentially ordered when lupus is suspected, while `HLA-B27` is ordered when axial spondyloarthritis is suspected. Consequently, real-world clinical datasets exhibit pervasive, non-random laboratory missingness where complete-case filtering (`dropna()`) discards over 95% of encounters and induces severe selection bias.

### 1.3 Motivation and Research Gap
While prior machine learning studies in rheumatology have examined electronic health record (EHR) phenotyping or imaging-based scoring, important methodological gaps persist in biomarker-based tabular classification:
- Studies frequently compare algorithms without enforcing identical training/validation/testing partitions, leak-free within-fold imputation, or formal paired hypothesis testing (e.g., DeLong and McNemar tests with multiplicity control).
- Few studies systematically quantify how progressively removing serological autoantibodies (`RF`, `Anti-CCP`) versus acute-phase inflammatory markers (`ESR`, `CRP`) degrades linear, neural, bagged-tree, and boosted-tree architectures.
- Post-hoc explainability is often restricted to a single model's internal impurity score rather than cross-comparing exact Shapley attributions and model-independent permutation importance across diverse model families.

### 1.4 Study Contributions
Addressing these gaps, this study conducts an end-to-end comparative investigation on `12,085` patient encounters from the Harvard Dataverse Rheumatic and Autoimmune Diseases Dataset (`DOI: 10.7910/DVN/VM4OR3`):
1. Benchmarks four distinct machine learning paradigms—**ANN**, **XGBoost**, **Logistic Regression**, and **Random Forest**—under identical frozen partitions and strict zero-leakage preprocessing.
2. Executes a 16-experiment **Blood Marker Ablation Study** (`Full Features`, `Without RF + Anti-CCP`, `Without ESR + CRP`, and `Without All Four`), retraining every model from scratch to isolate serological versus inflammatory biomarker reliance.
3. Unifies **Global and Local Explainability** across all four models using exact C++ TreeSHAP (XGBoost), exact interventional TreeSHAP (Random Forest), exact LinearSHAP (Logistic Regression), constrained antithetic KernelSHAP (ANN), and 15-repeat permutation importance.
4. Establishes rigorous **Statistical and Clinical Validation** via 2,500-iteration paired bootstrap 95% CIs, paired DeLong and McNemar tests with Holm-Bonferroni correction, clinical threshold trade-off curves, missingness-stratum audits, and differential Non-RA cohort error analysis.

---

## 2. Related Work

### 2.1 Clinical Biomarkers and ACR/EULAR Classification Criteria
The 2010 American College of Rheumatology / European League Against Rheumatism (ACR/EULAR) classification criteria for RA established quantitative weighting across four domains: joint involvement, serology (`RF` and `Anti-CCP` [ACPA]), acute-phase reactants (`ESR` and `CRP`), and symptom duration [1]. Meta-analyses by Nishimura et al. [3] demonstrated that `Anti-CCP` exhibits substantially higher diagnostic specificity (~95%) than `RF` (~85%) at comparable sensitivity (~67%), establishing citrullinated peptide autoantibodies alongside `RF` as primary serological pillars of RA classification [2, 3]. Complement components (`C3`, `C4`) and extractable nuclear antigen antibodies (`ANA`, `Anti-Ro/SSA`, `Anti-La/SSB`, `Anti-dsDNA`, `Anti-Sm`) serve primarily to characterize immune-complex consumption in SLE and Sjögren's Syndrome, while `HLA-B27` characterizes spondyloarthropathies.

### 2.2 Machine Learning on Clinical Tabular Data and RA Phenotyping
Supervised machine learning has increasingly supported retrospective EHR phenotyping and clinical outcome modeling in rheumatology. Liao et al. [4] demonstrated that structured laboratory and codified EHR variables improve positive predictive value in identifying RA cohorts compared with billing codes alone, while Norgeot et al. [5] applied deep neural networks to structured clinical records to model RA disease activity trajectories. More broadly, across structured clinical and tabular benchmarks, gradient-boosted decision trees (XGBoost; Chen & Guestrin [6]) and bagged tree ensembles (Random Forests; Breiman [7]) consistently match or outperform deep multilayer perceptrons on medium-sized heterogeneous tabular datasets with skewed distributions, irregular decision boundaries, and missing values, as systematically demonstrated by Grinsztajn et al. [8].

### 2.3 Explainable AI and Rigorous Statistical Comparison in Healthcare ML
Clinical interpretability requires mathematically consistent attribution frameworks. Lundberg and Lee [9] unified local feature attribution through Shapley Additive Explanations (SHAP), uniquely satisfying local accuracy (efficiency), missingness, and consistency axioms. Subsequent polynomial-time TreeSHAP formulations by Lundberg et al. [10] enabled exact Shapley computation for tree ensembles without Monte Carlo variance. For statistical model comparison on correlated predictions from a shared test cohort, DeLong et al. [11] derived a non-parametric U-statistic covariance test for paired ROC-AUC differences, McNemar [12] established discordant-pair testing for binary classification errors, and Holm [13] formulated sequentially rejective family-wise error control. Our reporting structure adheres to transparent predictive modeling principles emphasized in the TRIPOD statement [14].

---

## 3. Dataset and Methodology

### 3.1 Dataset Provenance and Cohort Composition
We analyzed the publicly archived **Rheumatic and Autoimmune Diseases Dataset** from Harvard Dataverse (`DOI: 10.7910/DVN/VM4OR3`), comprising `12,085` patient laboratory encounters across `15` raw attributes (`14` clinical/demographic variables and `1` recorded diagnostic category `Disease`). Forensic auditing (`01_dataset_audit.ipynb`) established zero duplicate rows and seven underlying clinical cohorts:
- **Positive Class (`Target_RA = 1`)**: Rheumatoid Arthritis (`2,848` records; `23.57%`).
- **Negative Class (`Target_RA = 0`)**: Six combined Non-RA cohorts (`9,237` records; `76.43%`), comprising Ankylosing Spondylitis (`2,127`; `17.60%`), Sjögren's Syndrome (`1,852`; `15.32%`), Psoriatic Arthritis (`1,783`; `14.75%`), Normal non-autoimmune controls (`1,604`; `13.27%`), Systemic Lupus Erythematosus (`1,355`; `11.21%`), and Reactive Arthritis (`516`; `4.27%`).

### 3.2 Contiguous-Block Remediation, Stratified Partitioning, and Anti-Leakage Protocol
Audit inspection uncovered two critical structural properties in the raw workbook:
1. **Contiguous Diagnosis Block Ordering**: Records in the source Excel file are arranged in seven unshuffled contiguous diagnosis blocks (e.g., rows `0–2,847` are 100% RA). Any sequential split would cause catastrophic partition bias.
2. **Pervasive Selective Missingness**: Only `452` of `12,085` records (`3.74%`) have complete values across all 14 features; missingness spans from `0.00%` (`Age`, `Gender`) and `9.00%` (`ESR`) up to `27.00%` (`Anti-CCP`), `39.00%` (`Anti-dsDNA`), and `43.00%` (`Anti-Sm`).

To guarantee unbiased evaluation and zero target leakage:
- A surrogate audit index (`patient_row_id` `0..12,084`) was assigned solely for overlap verification, and **both `Disease` and `patient_row_id` were strictly excluded from all feature matrices `X`**.
- The full cohort was partitioned once via shuffled stratified splitting (`random_state = 42`) into a frozen **Training Set (`9,668` records; `2,278` RA [`23.56%`])** and a frozen **Held-Out Test Set (`2,417` records; `570` RA [`23.58%`])**.
- Within every model pipeline, `train.csv` was further divided via stratified 80:20 splitting (`random_state = 42`) into an **Internal Sub-Training Set (`7,734` records; `1,822` RA [`23.56%`])** and an **Internal Validation Set (`1,934` records; `456` RA [`23.58%`])**. All preprocessors, hyperparameters, early-stopping checkpoints, and optional clinical thresholds were fitted/selected exclusively on `(Sub-Train, Validation)` prior to single-pass test evaluation.

### 3.3 Feature Schema and Model-Specific Preprocessing (`14 -> 27` Features)
The 14 input features comprise 7 numeric features (`Age` [years], `ESR` [mm/hr], `CRP` [mg/L], `RF` [IU/mL], `Anti-CCP` [U/mL], `C3` [mg/dL], `C4` [mg/dL]) and 7 categorical features (`Gender` [Male/Female] plus 6 binary autoantibody/serotype assays `HLA-B27`, `ANA`, `Anti-Ro`, `Anti-La`, `Anti-dsDNA`, `Anti-Sm` [Positive/Negative/`NaN`]). Using `ColumnTransformer` fitted strictly on `X_train_sub`:
- **Categorical Pipeline (All 4 Models)**: `SimpleImputer(strategy='constant', fill_value='Missing')` followed by `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`, preserving clinician non-ordering as an explicit `'Missing'` indicator (`2` `Gender` columns + `6 × 3 = 18` serological columns = `20` encoded columns).
- **Numeric Pipeline**:
  - *ANN & Logistic Regression*: `SimpleImputer(strategy='median')` + `StandardScaler()` (`7` scaled columns -> `27` total features).
  - *Random Forest*: `SimpleImputer(strategy='median')` without scaling (`7` unscaled columns -> `27` total features).
  - *XGBoost*: Native `NaN` passthrough leveraging learned default split directions during histogram tree construction (`7` numeric columns -> `27` total features).

### 3.4 Classification Algorithms and Validation Hyperparameter Tuning
Validation PR-AUC (Average Precision) served as the primary model-selection criterion due to the `23.57%` positive class prevalence:
1. **Artificial Neural Network (ANN)**: Evaluated compact, medium, and wider feedforward architectures (with and without balanced class weights) trained via Adam (`lr = 0.001`), binary cross-entropy loss, `ReduceLROnPlateau(factor=0.5, patience=5)`, and `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`. Winner: `Candidate A (Compact)` (`Dense(32, ReLU) -> Dropout(0.20) -> Dense(16, ReLU) -> Dense(1, Sigmoid)`, best epoch 14).
2. **XGBoost Classifier**: Evaluated unweighted versus `scale_pos_weight` baselines followed by 8 structured depth/regularization/subsampling regimes (`n_estimators = 500`, `early_stopping_rounds = 30`, `tree_method = 'hist'`). Winner: `Shallow-HighReg` (`max_depth = 3`, `learning_rate = 0.05`, `min_child_weight = 5`, `subsample = 0.8`, `colsample_bytree = 0.8`, `reg_lambda = 5.0`, unweighted, best iteration 300).
3. **Logistic Regression**: Evaluated 40 configurations spanning L2 (`l1_ratio = 0.0`, `lbfgs`), L1 (`l1_ratio = 1.0`, `saga`), and ElasticNet (`l1_ratio = 0.5`, `saga`) penalties across `C ∈ [0.01, 100.0]` and `class_weight ∈ {None, 'balanced'}`. Winner: unweighted L2 (`C = 1.0`, `solver = 'lbfgs'`).
4. **Random Forest Classifier**: Evaluated 32 configurations across `n_estimators ∈ {100, 200, 300, 500}`, `max_depth ∈ {6, 8, 10, 12, 14, 18, None}`, `min_samples_split ∈ {2, 5, 10, 20}`, `min_samples_leaf ∈ {1, 2, 4, 8}`, `max_features ∈ {'sqrt', 'log2', 0.5, 0.7}`, and `class_weight ∈ {None, 'balanced', 'balanced_subsample'}`. Winner: `Feat_0.5_d8_l4` (`n_estimators = 300`, `max_depth = 8`, `min_samples_split = 10`, `min_samples_leaf = 4`, `max_features = 0.5`, unweighted).

### 3.5 Blood Marker Ablation Study Design (16 Model-Experiment Runs)
To isolate the discriminative necessity of RA autoantibodies versus systemic inflammatory reactants, all four models were retrained from scratch (including fresh preprocessor fitting and fresh validation hyperparameter search) across four configurations:
- **Experiment A (`Full Features`)**: All 14 clinical features (`27` processed features).
- **Experiment B (`Without RF + Anti-CCP`)**: Removes Rheumatoid Factor and Anti-CCP (`12` raw -> `25` processed features).
- **Experiment C (`Without ESR + CRP`)**: Removes Erythrocyte Sedimentation Rate and C-Reactive Protein (`12` raw -> `25` processed features).
- **Experiment D (`Without All Four`)**: Removes `RF`, `Anti-CCP`, `ESR`, and `CRP` (`10` raw -> `23` processed features).

### 3.6 Explainability and Statistical Validation Protocols
- **SHAP & Permutation Attribution**: Global and local attributions were computed on a stratified `500`-patient test cohort using exact C++ TreeSHAP for XGBoost, exact closed-form interventional LinearSHAP for Logistic Regression, exact closed-form interventional TreeSHAP (verified efficiency error `2.55 × 10^{-15}`) for Random Forest, and constrained antithetic KernelSHAP (`256` paired coalitions over `40` K-Means training medoids; efficiency error `1.16 × 10^{-7}`) for ANN. Encoded one-hot SHAP values were summed per parent clinical feature by exact Shapley coalitional additivity and cross-checked against 15-repeat test PR-AUC permutation importance (`N = 2,417`).
- **Statistical Testing**: Uncertainty was quantified via `2,500` patient-level paired bootstrap resamples on `test.csv`. Pairwise ROC-AUC differences were tested via exact two-sided paired DeLong tests [11], and binary classification errors were compared via exact paired McNemar tests [12], with Holm-Bonferroni step-down adjustment (`α = 0.05`) [13].

---

## 4. Results and Discussion

### 4.1 Baseline Four-Model Comparison (`Experiment A`, `N = 2,417`)
At the standard `0.50` probability threshold, all four models achieved strong retrospective discrimination on the held-out test cohort (`Table 04`, `Figures 04–07`):

| Model | Accuracy (95% CI) | Precision (95% CI) | Recall / Sens. (95% CI) | Specificity (95% CI) | F1-Score (95% CI) | ROC-AUC (95% CI) | PR-AUC (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | `0.9338` `[0.9239, 0.9437]` | `0.8173` `[0.7876, 0.8469]` | `0.9263` `[0.9045, 0.9460]` | `0.9361` `[0.9249, 0.9473]` | `0.8684` `[0.8475, 0.8877]` | `0.9850` `[0.9813, 0.9882]` | `0.9511` `[0.9387, 0.9619]` |
| **Random Forest** | `0.9309` `[0.9210, 0.9412]` | `0.7994` `[0.7691, 0.8303]` | `0.9439` `[0.9241, 0.9610]` | `0.9269` `[0.9148, 0.9391]` | `0.8656` `[0.8442, 0.8854]` | `0.9841` `[0.9805, 0.9876]` | `0.9487` `[0.9364, 0.9602]` |
| **ANN** | `0.9201` `[0.9090, 0.9309]` | `0.8055` `[0.7734, 0.8369]` | `0.8719` `[0.8444, 0.8990]` | `0.9350` `[0.9235, 0.9460]` | `0.8374` `[0.8149, 0.8599]` | `0.9768` `[0.9721, 0.9812]` | `0.9252` `[0.9091, 0.9403]` |
| **Logistic Regression** | `0.8982` `[0.8854, 0.9106]` | `0.7978` `[0.7629, 0.8319]` | `0.7614` `[0.7256, 0.7964]` | `0.9404` `[0.9290, 0.9514]` | `0.7792` `[0.7501, 0.8060]` | `0.9582` `[0.9507, 0.9653]` | `0.8621` `[0.8337, 0.8887]` |

Consistent with tabular ML theory [8], tree ensembles outperformed both the compact MLP and linear Logistic Regression because axis-aligned splits naturally capture sharp clinical reference cutoffs (e.g., `RF > 20 IU/mL`, `Anti-CCP > 20 U/mL`) and conditional serological exclusion rules.

### 4.2 Blood Marker Ablation Study Findings (`Experiments A–D`)
Retraining all four models across the four biomarker configurations revealed a striking, clinically coherent hierarchy (`Tables 05–06`, `Figures 08–09`):

1. **Moderate Impact of Removing Acute-Phase Reactants (`Without ESR + CRP`, Exp C)**: Removing `ESR` and `CRP` reduced ROC-AUC by only `-2.20 pp` (XGBoost: `0.9630`; Random Forest: `0.9622`) to `-3.80 pp` (Logistic Regression: `0.9202`), and PR-AUC by `-7.11 pp` to `-11.04 pp`. Because `RF` and `Anti-CCP` remained present, tree ensembles still detected `82.63%–82.81%` of RA cases at threshold `0.50`.
2. **Severe Degradation When Removing RA Autoantibodies (`Without RF + Anti-CCP`, Exp B)**: Removing `RF` and `Anti-CCP` caused dramatic losses across every model: PR-AUC plunged by `-24.54 pp` (XGBoost: `0.7057`), `-25.85 pp` (Random Forest: `0.6901`), `-32.71 pp` (ANN: `0.5981`), and `-39.29 pp` (Logistic Regression: `0.4692`), while standard-threshold RA Recall fell by more than `50 percentage points` across all four models (`25.26%–41.75%`). Clinically, `ESR` and `CRP` are elevated across nearly all inflammatory arthritides in the Non-RA comparator pool, making systemic inflammation insufficient to confirm RA without autoantibodies.
3. **Collapse Under Complete Four-Marker Removal (`Without All Four`, Exp D)**: Removing `RF`, `Anti-CCP`, `ESR`, and `CRP` simultaneously collapsed positive RA sensitivity at `t = 0.50` to `0.00%` (Random Forest), `4.91%` (Logistic Regression), `5.44%` (ANN), and `6.14%` (XGBoost), reducing PR-AUC by `-49.56` to `-55.00 pp` (`0.3666–0.4011`) and ROC-AUC to `0.6621–0.7020`. Residual ranking above `0.50` AUC arose purely from *diagnosis-by-exclusion* (ruling out `HLA-B27+` spondyloarthritis, `Anti-dsDNA+/Anti-Sm+` SLE, and `Anti-Ro+/Anti-La+` Sjögren's Syndrome), proving that remaining markers cannot positively identify RA against Normal controls or seronegative arthritides.
4. **Differential Robustness Across Paradigms**: In partial ablations (`Exp B` and `Exp C`), **XGBoost** and **Random Forest** were substantially more robust than Logistic Regression and ANN—for example, retaining `+23.65 pp` higher PR-AUC than Logistic Regression when `RF + Anti-CCP` were removed (`0.7057` vs. `0.4692`). Importantly, moderate mathematical retention after removing `ESR + CRP` in retrospective data **does not imply clinical dispensability**, as acute-phase reactants remain indispensable clinically for grading synovial disease activity (e.g., DAS28-ESR/CRP) and monitoring treatment response [1, 2].

### 4.3 Model Explainability: SHAP, Permutation, and Gini Synthesis
Cross-model global SHAP (`Table 08`, `Figures 10–11`) demonstrated strong consensus across all four paradigms:
- **Top Five Predictors (~90.05% of Mean Normalized SHAP)**: `RF` (`29.51%`), `ESR` (`22.99%`), `Anti-CCP` (`19.39%`), `HLA-B27` (`9.74%`), and `CRP` (`8.42%`), followed by `C3` (`2.74%`). Demographic variables (`Age = 0.85%`, `Gender = 0.56%`) contributed `< 1.5%` combined.
- **Directional Clinical Logic**: Beeswarm summaries (`Figure 10`) confirmed that elevated `RF`, `Anti-CCP`, `ESR`, and `CRP` push log-odds/probabilities strongly toward RA, whereas positive `HLA-B27` pushes predictions strongly *negative* (toward Non-RA spondyloarthropathies).
- **SHAP vs. Permutation vs. Gini Differences**: Random Forest Gini importance concentrated heavily on continuous split variables (`RF = 37.19%`, `ESR = 25.39%`, `Anti-CCP = 20.84%`) due to multi-threshold node impurity reductions, whereas 15-repeat test PR-AUC permutation importance (`Figure 13`) yielded smaller single-feature drops when correlated markers partially compensated for one another. Local de-identified waterfall plots (`explainability/shap/local_shap_case_*.png`) illustrated that False Negatives predominantly reflect seronegative or unmeasured `RF`/`Anti-CCP` profiles, while False Positives reflect `HLA-B27`-negative encounters with high `ESR`/`CRP`.

### 4.4 Statistical Validation of Model Differences
Paired hypothesis testing on the `2,417` test patients (`Table 09`, `Figure 15`) resolved the close competition between tree ensembles:
- **XGBoost vs. Random Forest (No Statistically Significant Difference)**: Paired DeLong `ΔROC-AUC = +0.00083` (95% CI: `[-0.00076, +0.00242]`, `Z = 1.022`, Holm-adjusted `p = 0.3066`). Paired McNemar testing likewise showed non-significant discordant error counts both at `t = 0.50` (`31` vs. `24`, `p_Holm = 0.4188`) and at validation-tuned thresholds (`23` vs. `19`, `p_Holm = 0.6440`).
- **Statistically Significant Hierarchy Across Families**: Both XGBoost and Random Forest significantly outperformed ANN (`DeLong p_Holm < 10^{-8}`; `McNemar p_Holm = 0.0028` and `0.0296` at `0.50`, and `< 0.0002` at tuned thresholds) and Logistic Regression (`p_Holm < 10^{-5}` across all tests), while ANN significantly outperformed Logistic Regression (`DeLong Z = 7.573, p_Holm < 10^{-12}`; `McNemar p_Holm = 0.00036`). Thus, the empirical ranking is statistically established as **`{XGBoost ≈ Random Forest} > ANN > Logistic Regression`**.

### 4.5 Clinical Threshold Analysis, Missingness Strata, and Subgroup Diagnostics
- **Validation-Tuned Clinical Thresholds (`Table 10`, `Figure 14`)**: Applying validation-selected `Recall ≥ 90%` thresholds (`ANN: 0.39`, `XGBoost: 0.46`, `Logistic Regression: 0.26`, `Random Forest: 0.47`) reduced missed RA cases (`FN`) across every model: from `42 -> 28` in XGBoost (`Sensitivity = 95.09%`, `NPV = 98.40%`, `F1 = 0.8728`), `32 -> 23` in Random Forest (`Sensitivity = 95.96%`, `NPV = 98.67%`, `F1 = 0.8710`), `73 -> 49` in ANN (`Sensitivity = 91.40%`), and `136 -> 58` in Logistic Regression (`Sensitivity = 89.82%`).
- **Missingness & Subgroup Reliability (`Phase 6 Report`)**: Train-to-test ROC-AUC gaps were `≤ 0.0077` across all models, confirming absence of overfitting. Across missingness strata, XGBoost and Random Forest maintained `ROC-AUC = 0.9774` and `0.9770` even in patients with `≥ 4` missing labs (`n = 692`), whereas Logistic Regression recall fell from `88.57%` (`0–1` missing labs) to `64.91%` (`4+` missing labs). Performance remained consistent across `Female` (`n = 1,193`) and `Male` (`n = 1,224`) patients and across age brackets (`20–39`, `40–59`, `60–80` years). Post-hoc specificity breakdown across the six Non-RA cohorts revealed near-perfect rule-out of Normal controls (`99.68%–100.0%`), SLE (`99.26%–100.0%`), Sjögren's (`98.70%–100.0%`), and Psoriatic Arthritis (`95.43%–100.0%`), whereas Ankylosing Spondylitis accounted for the majority of false positives (`Specificity = 72.69%–82.41%`), pinpointing seronegative/missing-`HLA-B27` inflammatory spondyloarthritis as the primary differential boundary.

---

## 5. Limitations

1. **Retrospective Recorded-Diagnosis Classification vs. Early Detection**: Labels in this dataset represent established retrospective diagnostic assignments rather than longitudinal pre-clinical cohorts. High retrospective ROC-AUC **does not imply prospective capability to predict future RA onset** or diagnose early undifferentiated synovitis.
2. **Informative Clinical Missingness**: Because `96.26%` of encounters lack at least one laboratory test, missingness reflects clinician diagnostic suspicion (selective panel ordering). Models inevitably learn partly from assay-ordering patterns (`'Missing'` indicators in categorical serologies and native `NaN` routing in XGBoost), which may differ across hospital ordering protocols.
3. **Absence of Physical Joint Examination and Imaging**: Clinical RA assessment under ACR/EULAR 2010 criteria integrates swollen/tender small-joint counts, symptom duration (`≥ 6` weeks), and radiographic/ultrasound synovitis [1], none of which are present in this laboratory-only dataset.
4. **Lack of Independent External Validation**: All partitions derive from a single archived multi-disease dataset (`N = 12,085`, `DOI: 10.7910/DVN/VM4OR3`) lacking hospital medical record numbers to rule out repeat encounters. External validation across independent multi-center EHR systems was not available and is mandatory prior to clinical translation.
5. **Non-Causal Attribution**: SHAP, permutation, and Gini feature importances describe predictive reliance within statistical models and do not establish biological causation.

---

## 6. Conclusion and Future Work

This study presented a rigorous, leakage-free benchmark of ANN, XGBoost, Logistic Regression, and Random Forest models for retrospective classification of Rheumatoid Arthritis versus six differential autoimmune and control cohorts (`N = 12,085`). Tree-based ensembles (**XGBoost** `ROC-AUC = 0.9850` and **Random Forest** `ROC-AUC = 0.9841`) performed comparably with no statistically significant difference (`p_Holm = 0.31`) while significantly outperforming ANN (`0.9768`) and Logistic Regression (`0.9582`). Systematic 16-run biomarker ablation and exact Shapley analyses demonstrated that RA-specific autoantibodies (`RF`, `Anti-CCP`) provide the primary positive diagnostic signal, acute-phase reactants (`ESR`, `CRP`) provide secondary inflammatory refinement, and removing all four blood markers collapses RA sensitivity below `7%` at standard thresholds.

**Future Work**: Prior to any clinical decision-support deployment, future research must: (1) conduct **independent multi-center external EHR validation** across diverse healthcare institutions with standardized laboratory assays; (2) integrate **physical joint counts, symptom duration, and musculoskeletal ultrasound/radiographs**; (3) evaluate **post-hoc probability calibration** across shifting referral prevalences; and (4) prospectively evaluate clinician-in-the-loop triage utility in early arthritis clinics.

---

## References

1. Aletaha D, Neogi T, Silman AJ, Funovits J, Felson DT, Bingham CO III, et al. 2010 Rheumatoid arthritis classification criteria: an American College of Rheumatology/European League Against Rheumatism collaborative initiative. *Arthritis & Rheumatism*. 2010;62(9):2569–2581. `DOI: 10.1002/art.27584`
2. Smolen JS, Aletaha D, McInnes IB. Rheumatoid arthritis. *The Lancet*. 2016;388(10055):2023–2038. `DOI: 10.1016/S0140-6736(16)30173-8`
3. Nishimura K, Sugiyama D, Kogata Y, Tsuji G, Nakazawa T, Kawano S, et al. Meta-analysis: diagnostic accuracy of anti-cyclic citrullinated peptide antibody and rheumatoid factor for rheumatoid arthritis. *Annals of Internal Medicine*. 2007;146(11):797–808. `DOI: 10.7326/0003-4819-146-11-200706050-00008`
4. Liao KP, Cai T, Gainer V, Goryachev S, Zeng-Treitler Q, Raychaudhuri S, et al. Electronic medical records for discovery research in rheumatoid arthritis. *Arthritis Care & Research*. 2010;62(8):1120–1127. `DOI: 10.1002/acr.20041`
5. Norgeot B, Glicksberg BS, Trupin L, Lituiev D, Gianfrancesco M, Oskotsky B, et al. Assessment of a deep learning model based on electronic health record data to forecast clinical outcomes in patients with rheumatoid arthritis. *JAMA Network Open*. 2019;2(3):e190606. `DOI: 10.1001/jamanetworkopen.2019.0606`
6. Chen T, Guestrin C. XGBoost: A scalable tree boosting system. In: *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*. 2016:785–794. `DOI: 10.1145/2939672.2939785`
7. Breiman L. Random forests. *Machine Learning*. 2001;45(1):5–32. `DOI: 10.1023/A:1010933404324`
8. Grinsztajn L, Oyallon E, Varoquaux G. Why do tree-based models still outperform deep learning on typical tabular data? In: *Advances in Neural Information Processing Systems (NeurIPS)*. 2022;35:507–520.
9. Lundberg SM, Lee SI. A unified approach to interpreting model predictions. In: *Advances in Neural Information Processing Systems (NeurIPS)*. 2017;30:4765–4774.
10. Lundberg SM, Erion G, Chen H, DeGrave A, Prutkin JM, Nair B, et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*. 2020;2(1):56–67. `DOI: 10.1038/s42256-019-0138-9`
11. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*. 1988;44(3):837–845. `DOI: 10.2307/2531595`
12. McNemar Q. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*. 1947;12(2):153–157. `DOI: 10.1007/BF02295996`
13. Holm S. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*. 1979;6(2):65–70.
14. Collins GS, Reitsma JB, Altman DG, Moons KGM. Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD): the TRIPOD statement. *BMJ*. 2015;350:g7594. `DOI: 10.1136/bmj.g7594`
15. Rheumatic and Autoimmune Diseases Dataset. *Harvard Dataverse*. `DOI: 10.7910/DVN/VM4OR3`
