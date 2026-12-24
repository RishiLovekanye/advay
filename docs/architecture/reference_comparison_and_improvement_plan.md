# ADVAY — Reference Repository Technical Comparison & Prioritised Improvement Plan

> **Governance Gate**: This document is a technical comparison and prioritised improvement plan for user review. **No major architectural changes or model training will be performed until approved.**

---

## 1. Reference Repository Licenses & Scope

| Repository | License | Core Purpose | Reuse Policy for ADVAY |
|---|---|---|---|
| **sunlabuiuc/PyHealth** | **MIT License** | Modular Python EHR deep-learning toolkit (`BaseDataset` → `SampleDataset` → `Task` → `Trainer`) | Reference for `Dataset`/`Task` separation, Polars caching patterns, and patient-level splitting; do **not** adopt PyTorch/Polars dependencies unless deep sequential modeling is later needed. |
| **MIT-LCP/mimic-code** | **MIT License** | Standardized SQL concept definitions for MIMIC-IV / MIMIC-IV-ED (`first_day_vitalsign`, `first_day_sofa`, `ed/triage`) | Reference for clinically vetted physiologic bounds, unit conversions, and SOFA/deterioration event definitions. |
| **synthetichealth/synthea** | **Apache-2.0** (code) / **CC0** (generated data) | Synthetic longitudinal EHR population simulator | Reference for CSV table relationships, LOINC/SNOMED coding, and strict `START < index_timestamp` baseline history filtering. |
| **OHDSI/CommonDataModel** | **Apache-2.0** | OMOP CDM v5.4 relational schema (`person`, `visit_occurrence`, `condition_occurrence`, `measurement`) | Reference for harmonized canonical schema design and explicit `unit_concept_id` / provenance separation. |
| **MIT-LCP/eicu-code** | **MIT License** | Standardized SQL concepts for eICU-CRD (`pivoted-vital`, `apache_patient_result`) | Reference for sparse long-to-wide vital pivoting and handling relative minute offsets (`unitdischargeoffset`). |

---

## 2. Technical Comparison Across 7 Engineering Dimensions

### 2.1 Data Ingestion & Preprocessing Architecture
- **Reference Patterns**:
  - *PyHealth*: Separates raw dataset parsing (`BaseDataset` with Polars/on-disk event caching) from task-specific sample extraction (`set_task`), fitting processors/vocabularies strictly on the training split.
  - *OHDSI OMOP CDM*: Enforces a canonical intermediate schema (`person`, `visit_occurrence`, `measurement`, `condition_occurrence`) with explicit units and concept IDs before any downstream analytics.
- **Current ADVAY (`advay/ingestion/`, `advay/preprocessing/`)**:
  - Uses per-dataset adapters (`synthea.py`, `mimic_iv_ed.py`, `mietic.py`, `eicu.py`) producing flat encounter-level `DataFrame`s validated against `FeatureSchema`, followed by a `sklearn.ColumnTransformer` fitted strictly on `splits.train`.
- **Gap**: ADVAY's flat per-encounter adapter approach duplicates observation-pivoting and unit-normalization logic across adapters and lacks a unified pre-index longitudinal history builder (`02_PROCESSED_DATA/patient_history.csv` is currently minimal).

### 2.2 Clinical Feature Engineering
- **Reference Patterns**:
  - *MIT-LCP `mimic-code` & `eicu-code`*: Use `pivoted-vital` / `first_day_vitalsign` scripts with explicit outlier/unit rules (e.g., °F→°C normalization, physiologically plausible ranges, aggregation of first-window min/max/first/last) and organ-dysfunction concepts (`first_day_sofa`).
  - *Synthea*: Stores longitudinal `conditions`, `medications`, `procedures`, and `observations` with `START`/`STOP` intervals.
- **Current ADVAY**:
  - Defines `physical_bounds` on `FeatureSpec` and extracts point-in-time initial observations, with missingness indicators (`SimpleImputer(..., add_indicator=True)`).
- **Gap**: ADVAY does not yet apply `physical_bounds` clipping/nullification during preprocessing, does not normalize °F vs. °C across adapters, and does not yet extract rich `START < index_timestamp` baseline comorbidity/prior-utilization features from Synthea or MIMIC-IV.

### 2.3 Dataset Adapters & Schema Mapping
- **Reference Patterns**:
  - *OMOP CDM*: Decouples source vocabulary/units from canonical analytical tables.
  - *PyHealth*: Every dataset class maps raw tables into a uniform `(patient_id, visit_id, timestamp, events)` representation.
- **Current ADVAY**:
  - Four separate adapters (`synthea.py`, `mimic_iv_ed.py`, `mietic.py`, `eicu.py`) with dataset-specific column names (`heartrate` in MIETIC/MIMIC vs. `heart_rate` in Synthea/synthetic).
- **Gap**: Training a model on MIMIC-IV-ED and externally validating on eICU or MIETIC requires a **canonical feature name + unit mapping layer** so feature names match across datasets.

### 2.4 Patient-Level Splitting & Leakage Prevention
- **Reference Patterns**:
  - *PyHealth*: `split_by_patient` and `PatientSplit` guarantee zero patient overlap and fit vocabularies/encoders strictly on training patients.
- **Current ADVAY (`advay/ingestion/splitters.py`, `validators.py`)**:
  - Implements both `GroupShuffleSplit` (`PATIENT_GROUP`) and chronological patient-grouped splitting (`TEMPORAL`), reporting `temporal_dropped_encounters`, plus `CollectionPhase` leakage guards and PHI column rejection.
- **Assessment**: ADVAY is already strong here; the main improvement is adding explicit `START < index_timestamp` temporal-boundary assertions inside longitudinal baseline-history builders.

### 2.5 Clinical Outcome & Label Construction
- **Reference Patterns**:
  - *PyHealth*: Encapsulates label logic inside modular `Task` classes (`MortalityPrediction`, `ReadmissionPrediction`).
  - *MIT-LCP `mimic-code`*: Derives clinical events (ICU transfer, vasopressors, mechanical ventilation, mortality) from timestamped `transfers`, `icustays`, `inputevents`, and `admissions`.
- **Current ADVAY**:
  - Enforces `AcuityLabelSchema` and `DeteriorationLabelSchema` with `OutcomeValidationStatus`, `outcome_timestamp`, `observation_end_timestamp`, and `outcome_event_source` provenance.
- **Gap**: When `MIMIC-IV` becomes available, `mimic_iv_ed.py` should incorporate `mimic-code`-style critical-intervention event tables (e.g., vasopressor start, mechanical ventilation start, unanticipated ICU transfer, in-hospital death) rather than relying solely on `icustays`/`transfers`.

### 2.6 Model Training & Evaluation
- **Reference Patterns**:
  - *PyHealth*: Standardized model interface + multi-metric evaluation (AUROC, AUPRC, F1, calibration) + checkpointing on validation split.
- **Current ADVAY (`advay/training/`, `advay/evaluation/`)**:
  - Supports Scikit-learn baselines (`dummy`, `logistic_regression`, `random_forest`, `hist_gradient_boosting`), validation-split model selection (`select_best_model_on_validation`), per-class metrics, subgroup metrics, missingness reporting, and single-class calibration guards.
- **Assessment**: Well-suited for tabular triage baselines; no need to add heavy PyTorch/Polars dependencies at this stage.

### 2.7 Reproducibility, Testing & Documentation
- **Reference Patterns**:
  - *PyHealth & OHDSI*: Extensive docstrings, schema tables, and unit tests per dataset/task.
- **Current ADVAY**:
  - Strict `mypy`, `ruff`, `pytest` (26 tests), `RunManifest` with SHA-256/HMAC-SHA256, and generated model cards.
- **Assessment**: Solid foundation; needs canonical schema documentation once harmonized cross-dataset features are approved.

---

## 3. Prioritised Improvement Plan (Awaiting Approval)

| Priority | Improvement | Rationale & Reference Inspiration | New Dependencies |
|---|---|---|---|
| **P0 (Immediate)** | **Canonical Triage Feature & Unit Normalization Layer** | Align column names (`heart_rate`, `systolic_bp`, `temperature_c`, etc.) and units (°F→°C) across `synthea`, `mimic_iv_ed`, `mietic`, and `eicu` (inspired by *OHDSI OMOP CDM* & *mimic-code*), enabling cross-dataset external validation. | None |
| **P1 (High)** | **Strict Pre-Index Longitudinal Baseline History Builder (`START < index_timestamp`)** | Extract prior comorbidity flags, medication counts, and prior ED/inpatient utilization strictly before `index_timestamp` from Synthea and MIMIC-IV (inspired by *Synthea* & *PyHealth*). | None |
| **P1 (High)** | **Physical-Bounds Outlier Handling in Preprocessing** | Enforce `FeatureSpec.physical_bounds` by converting implausible sensor artifacts to `NaN` (preserving missingness indicators) before imputation, matching *mimic-code* / *eicu-code* `pivoted-vital` cleaning. | None |
| **P2 (Medium)** | **Expanded MIMIC-IV Deterioration Event Extractors** | Extend `mimic_iv_ed.py` to support critical-care interventions (vasopressors, mechanical ventilation) alongside ICU transfer and mortality (inspired by *MIT-LCP/mimic-code*) once local MIMIC-IV CSVs are provided. | None |
| **P3 (Future)** | **Optional Text / Time-Series Encoders** | Only after tabular baselines are validated on real `MIMIC-IV-ED` / `MIETIC` data: evaluate lightweight TF-IDF for `chiefcomplaint` (already in `scikit-learn`) before considering PyTorch/Polars (*PyHealth*). | None for TF-IDF |

---

## 4. Next Step & Approval Gate

- **Current State**: Only Synthea (`nov2021`) is present locally; `MIMIC_IV_ED`, `MIETIC`, `MIMIC_IV`, and `EICU` directories are prepared and empty awaiting your credentialed PhysioNet downloads.
- **Awaiting Your Approval**: Please confirm whether you approve the **P0–P2 improvement plan** above (starting with P0 canonical feature/unit normalization and P1 strict pre-index baseline history + physical-bounds cleaning) before any architectural code changes are made.
