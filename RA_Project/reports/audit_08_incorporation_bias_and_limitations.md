# Audit Phase 8: Incorporation (Circularity) Bias & Clinical Limitations Analysis

## 1. Incorporation / Circularity Bias in Biomarker-Driven Diagnostic Records

A foundational epidemiological limitation of retrospective laboratory classification studies—appropriately highlighted in the framing of Elmesiry et al. (*BMC Rheumatology*, 2025/2026, *"to characterize diagnostic assignment patterns"* `DOI: 10.1186/s41927-025-00607-7`) and TRIPOD+AI (`DOI: 10.1136/bmj-2023-078378`)—is **incorporation bias (diagnostic circularity)**:

1. **Mechanism of Circularity**: Under clinical rheumatology standards (including the 2010 ACR/EULAR RA classification criteria), serology (`RF` and `Anti-CCP`, worth up to 3 points) and acute-phase reactants (`ESR` and `CRP`, worth 1 point) are **direct components of the diagnostic workup** used by clinicians to assign the recorded `Disease` label in the first place. Similarly, `HLA-B27` informs Ankylosing Spondylitis assignment, `Anti-dsDNA`/`Anti-Sm`/hypocomplementemia (`C3`, `C4`) inform SLE assignment, and `Anti-Ro`/`Anti-La` inform Sjögren's Syndrome assignment.
2. **Consequence for Model Interpretation**: High retrospective ROC-AUC (`0.9850` for XGBoost; `0.9841` for Random Forest) and steep ablation drops when `RF + Anti-CCP` are removed (`-11.4` to `-14.9 pp` ROC-AUC) primarily demonstrate that **machine learning models accurately reconstruct clinicians' recorded diagnostic assignment rules from laboratory panels**, *not* that the models have discovered an independent biological gold standard free of serological circularity.
3. **Selective Ordering Amplification**: Because `96.26%` of records have incomplete 14-marker panels, clinicians ordered specialized tests selectively based on pre-test clinical presentation. Explicit `'Missing'` indicators and native `NaN` routing therefore capture clinician ordering behavior alongside physiological values.

---

## 2. Strict Separation of Three Clinical Tasks

| Task Definition | Supported by This Study? | Scientific Justification |
| :--- | :---: | :--- |
| **1. Retrospective Classification of Recorded Diagnoses** | **YES (Supported)** | Models ingest recorded demographic and routine/serological laboratory panels from `12,085` anonymized encounters and discriminate recorded RA vs. Non-RA diagnostic labels on a held-out internal split (`N = 2,417`). |
| **2. Prospective Early Disease / Pre-Clinical Onset Prediction** | **NO (Unsupported)** | Cross-sectional dataset contains zero longitudinal timestamps, pre-symptomatic baseline draws, or symptom-duration trajectories; cannot predict future RA emergence. |
| **3. Autonomous Clinical Diagnosis** | **NO (Unsupported)** | Lacks physical swollen/tender joint examination, joint ultrasonography/radiography, clinical history, exclusion of infection/crystal arthropathy, and external prospective clinical trial validation. |

---

## 3. Geographic, Structural, and External Validation Constraints

1. **Geographic Origin & Population Specificity (Iraq, 2019–2024)**: As documented by Mahdi et al. (*Data in Brief*, 2025, `DOI: 10.1016/j.dib.2025.111623`), all `12,085` records originate from **one hospital and three clinical laboratories in Iraq**. Autoantibody titers, referral thresholds, genetic backgrounds (e.g., `HLA-B27` and shared-epitope `HLA-DRB1` allele frequencies), and assay kits vary substantially across populations.
2. **Absence of Indian or Multi-Center External Validation**: **No external validation on Indian hospital cohorts or other international EHR systems** has been performed. Generalizability to Indian primary-care or tertiary rheumatology clinics—where infectious arthritis mimics (e.g., chikungunya/post-viral arthralgia, tuberculosis), referral prevalence, and panel ordering habits differ—remains unverified and requires dedicated prospective external validation.
3. **Absence of Verified Unique Patient Identifiers (`patient_row_id` Limitation)**: Because the source workbook is anonymized without hospital medical record numbers (MRNs), `patient_row_id` represents positional row order (`0..12,084`) only. Although exact feature-row duplicates are zero, **repeated laboratory visits from the same individual over 2019–2024 cannot be independently ruled out**, which could slightly optimism-bias internal random splits if longitudinal encounters exist.
4. **Missing Physical Examination & Imaging Modalities**: Tender/swollen joint counts (`28/68-joint counts`), symptom duration, DAS28/CDAI scores, and musculoskeletal X-ray/MRI/ultrasound findings are absent.
