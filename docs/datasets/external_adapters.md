# ADVAY External Dataset Adapters & Schema Mappings

> **Data Governance Reminder**: MIMIC-IV, MIMIC-IV-ED, MIETIC, and eICU are credentialed datasets governed by the PhysioNet Data Use Agreement. Never commit raw files, derived patient tables, or model binaries trained on credentialed data to GitHub or external AI services.

## 1. MIETIC v1.0.0 — ADVAY ACUITY (`advay/ingestion/mietic.py`)

- **Source**: PhysioNet MIETIC v1.0.0 (`https://physionet.org/content/mietic/1.0.0/`)
- **Outcome Validation Status**: `clinically_validated` (5-level ESI triage acuity)
- **Column Mapping**:
  - `stay_id` → `encounter_id`
  - `subject_id` → `patient_id`
  - `intime` → `index_timestamp`
  - `acuity_corrected` (if present, else `acuity`) → `acuity_level` (filtered to `{1, 2, 3, 4, 5}`)
  - `gender` → `DEMOGRAPHICS_STATIC`
  - `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain`, `chiefcomplaint` → `TRIAGE_INITIAL`
- **Limitations**: Curated 9,629-case subset of MIMIC-IV-ED; requires local PhysioNet credentialed download.

## 2. MIMIC-IV + MIMIC-IV-ED — ADVAY ACUITY & DETERIORATION (`advay/ingestion/mimic_iv_ed.py`)

- **Source**: PhysioNet MIMIC-IV-ED v2.2 & MIMIC-IV
- **Outcome Validation Status**:
  - Acuity: `clinically_validated` (`triage.acuity`)
  - Deterioration: `engineered_unvalidated` (24-hour composite from `transfers` / `icustays` / `admissions.deathtime`)
- **Limitations**: Engineered 24h deterioration is not a hospital-documented ground-truth label; encounters without verified 24h follow-up must be excluded rather than assumed negative.

## 3. eICU Collaborative Research Database v2.0 — External Validation (`advay/ingestion/eicu.py`)

- **Source**: PhysioNet eICU-CRD v2.0 (`https://physionet.org/content/eicu-crd/`)
- **Outcome Validation Status**: `engineered_unvalidated` (24h ICU mortality from `patient.unitdischargestatus == "Expired"` and `0 < unitdischargeoffset <= 1440`)
- **Column Mapping**:
  - `patientunitstayid` → `encounter_id`
  - `uniquepid` → `patient_id`
  - `age` (`"> 89"` mapped to `90.0`), `gender` → `DEMOGRAPHICS_STATIC`
  - `apacheadmissiondx`, `admissionheight`, `admissionweight` → `ASSESSMENT_INITIAL`
  - `unitdischargeoffset` → relative minute offset from a deterministic UTC anchor (`2020-01-01T00:00:00Z`)
- **Limitations**:
  - eICU de-identifies calendar timestamps into relative minute offsets (`unitdischargeoffset`), so temporal splitting across calendar years is not meaningful without hospital-year metadata.
  - Represents ICU stays rather than general ED triage encounters; intended for external validation of deterioration risk rather than ED acuity.
