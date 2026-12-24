# ADVAY — Clinical Dataset Acquisition & Inspection Report (Phases 1–5)

> **Experimental Research Prototype — Not for Clinical Use**
>
> Synthea data is synthetic and does not establish clinical predictive validity. No models were trained during this inspection phase.

---

## 1. Dataset Inventory (Phase 1 & Phase 5.1)

Local directory structure under `ADVAY_DATA/01_RAW_DATA/`:

| Dataset | Local Directory | Status | File Count | Official Source |
|---|---|---|---|---|
| **Synthea (`nov2021`)** | `ADVAY_DATA/01_RAW_DATA/SYNTHEA/` | **Present (intact)** | 18 CSVs | `https://github.com/synthetichealth/synthea` |
| **MIMIC-IV-ED v2.2** | `ADVAY_DATA/01_RAW_DATA/MIMIC_IV_ED/` | **Missing (0 files)** | 0 | `https://physionet.org/content/mimic-iv-ed/2.2/` |
| **MIETIC v1.0.0** | `ADVAY_DATA/01_RAW_DATA/MIETIC/` | **Missing (0 files)** | 0 | `https://physionet.org/content/mietic/1.0.0/` |
| **MIMIC-IV v2.2** | `ADVAY_DATA/01_RAW_DATA/MIMIC_IV/` | **Missing (0 files)** | 0 | `https://physionet.org/content/mimiciv/2.2/` |
| **eICU-CRD v2.0** | `ADVAY_DATA/01_RAW_DATA/EICU/` | **Missing (0 files)** | 0 | `https://physionet.org/content/eicu-crd/` |

*(Note: `C:\Users\mahad\Downloads` also contains only Synthea archives: `synthea_sample_data_ccda_latest.zip`, `synthea_sample_data_csv_latest.zip`, `synthea_sample_data_csv_nov2021.zip`, and `synthea_sample_data_fhir_dstu2_latest.zip`. No PhysioNet credentialed datasets are present locally.)*

---

## 2. Synthea Data Dictionary (Phase 2 & Phase 5.2)

Observed across all 18 CSV files in `ADVAY_DATA/01_RAW_DATA/SYNTHEA/`:

| File | Rows | Primary / Foreign Keys | Timestamp Columns | Clinical / Modeling Relevance |
|---|---|---|---|---|
| `patients.csv` | 1,163 | `Id` (`patient_id`) | `BIRTHDATE`, `DEATHDATE` | Demographics (`GENDER`, `RACE`, `ETHNICITY`), age at `index_timestamp`, death outcome proxy. **Must strip PII** (`SSN`, `DRIVERS`, `PASSPORT`, `FIRST`, `LAST`, `ADDRESS`, etc.). |
| `encounters.csv` | 61,459 | `Id` (`encounter_id`), `PATIENT` | `START`, `STOP` | Observation unit (`ENCOUNTERCLASS`: `wellness`=24,038, `ambulatory`=20,124, `outpatient`=10,837, `urgentcare`=2,564, `emergency`=2,168, `inpatient`=1,728). |
| `observations.csv` | 531,144 | `PATIENT`, `ENCOUNTER` | `DATE` | LOINC-coded labs, vitals, surveys (`CODE`, `DESCRIPTION`, `VALUE`, `UNITS`, `TYPE`). |
| `conditions.csv` | 38,094 | `PATIENT`, `ENCOUNTER` | `START`, `STOP` | Pre-existing diagnoses (`START < index_timestamp` for baseline history). |
| `medications.csv` | 56,430 | `PATIENT`, `ENCOUNTER` | `START`, `STOP` | Prior active medications (`START < index_timestamp`). |
| `allergies.csv` | 794 | `PATIENT`, `ENCOUNTER` | `START`, `STOP` | Documented allergies (`START < index_timestamp`). |
| `procedures.csv` | 83,823 | `PATIENT`, `ENCOUNTER` | `START`, `STOP` | Historical procedures (`START < index_timestamp`). |
| `careplans.csv` | 3,931 | `Id`, `PATIENT`, `ENCOUNTER` | `START`, `STOP` | Care plans (`START < index_timestamp`). |
| `immunizations.csv` | 17,009 | `PATIENT`, `ENCOUNTER` | `DATE` | Vaccination history. |
| `imaging_studies.csv` | 151,637 | `Id`, `PATIENT`, `ENCOUNTER` | `DATE` | Imaging modality/bodysite metadata. |
| `devices.csv` | 89 | `PATIENT`, `ENCOUNTER` | `START`, `STOP` | Medical devices. |
| `supplies.csv` | 1,573 | `PATIENT`, `ENCOUNTER` | `DATE` | Healthcare supplies (administrative/non-triage). |
| `organizations.csv` | 1,127 | `Id` | — | Facility metadata. |
| `providers.csv` | 5,056 | `Id`, `ORGANIZATION` | — | Provider metadata. |
| `payers.csv` | 10 | `Id` | — | Insurance payers (excluded from clinical predictors). |
| `payer_transitions.csv` | 53,101 | `PATIENT`, `PAYER` | `START_YEAR`, `END_YEAR` | Insurance coverage intervals. |
| `claims.csv` | 117,889 | `Id`, `PATIENTID` | `CURRENTILLNESSDATE`, `SERVICEDATE` | Billing claims (post-encounter/administrative; exclude to prevent leakage). |
| `claims_transactions.csv` | 711,238 | `ID`, `CLAIMID`, `PATIENTID` | `FROMDATE`, `TODATE` | Billing transactions (exclude to prevent leakage). |

---

## 3. Missing-Data Report (Phase 5.3)

Observed missingness in `ADVAY_DATA/01_RAW_DATA/SYNTHEA/` (first 50,000 rows per table):

- **Critical Finding for Emergency Triage Features**: Among the 2,168 `emergency` encounters in `encounters.csv`, `observations.csv` contains routine labs/measurements (`4548-4` HbA1c, `29463-7` Body Weight, `17861-6` Calcium, `2345-7` Glucose, etc.), while initial 1-hour ED triage vitals (`heart_rate`, `systolic_bp`, `respiratory_rate`) have **100.0% missingness** (`0` observed values).
- **Table-Level Nulls**:
  - `patients.csv`: `DEATHDATE` 86.0% null (living synthetic patients), `ZIP` 46.9%, `MARITAL` 33.0%.
  - `encounters.csv`: `REASONCODE` 74.4% null, `REASONDESCRIPTION` 74.4% null.
  - `observations.csv`: `ENCOUNTER` 7.0% null (annual QALY/DALY metrics), `CATEGORY` 7.0% null, `UNITS` 34.3% null.
  - `conditions.csv`: `STOP` 21.4% null (ongoing chronic conditions).
  - `medications.csv`: `STOP` 4.8% null, `REASONCODE` 27.9% null.
  - `allergies.csv`: `STOP` 100.0% null.

---

## 4. Dataset Compatibility Report (Phase 5.4)

| Dimension | Synthea (`nov2021`) | MIMIC-IV-ED v2.2 | MIETIC v1.0.0 | MIMIC-IV v2.2 | eICU-CRD v2.0 |
|---|---|---|---|---|---|
| **Population** | Synthetic outpatient/ED/inpatient | Real US tertiary ED | Curated MIMIC-IV-ED subset (9,629 cases) | Real US tertiary inpatient & ICU | Multicentre US ICU |
| **Observation Unit** | `encounters.Id` | `stay_id` | `stay_id` | `hadm_id` / `stay_id` | `patientunitstayid` |
| **Timestamp Format** | ISO-8601 UTC | De-identified shifted calendar datetimes | De-identified shifted calendar datetimes | De-identified shifted calendar datetimes | Relative minute offsets (`unitdischargeoffset`) |
| **Temperature Unit** | °C (when present) | °F (`triage.temperature`) | °F (`temperature`) | °C / °F (varies by `itemid`) | °C / °F |
| **5-Level ESI Label** | **Absent** | **Present** (`triage.acuity`) | **Present** (`acuity` / `acuity_corrected`) | **Absent** | **Absent** |
| **24h Deterioration** | **Synthetic proxy only** | Needs linkage to MIMIC-IV | **Absent** | **Engineered** (`transfers`, `icustays`, `admissions.deathtime`) | **Engineered** (`unitdischargestatus` within 1440 min) |

**Incompatible Fields**:
- Temperature units differ (°F in MIMIC-IV-ED/MIETIC vs. °C in Synthea LOINC). Unit normalization must happen explicitly in adapters rather than silently pooling columns.
- eICU lacks calendar timestamps (uses `unitdischargeoffset`), making calendar-based temporal splitting incompatible with eICU.
- Claims/billing tables (`claims.csv`, `claims_transactions.csv`) and `REASONCODE` post-discharge fields in Synthea have no pre-triage equivalent and must not be mapped into features.

---

## 5. Label Availability Report (Phase 5.5)

- **ADVAY ACUITY (5-level ESI)**:
  - **Available locally**: **None** (Synthea does not record ESI 1–5; ADVAY correctly refuses Synthea for Acuity).
  - **Required external datasets**: `MIMIC-IV-ED v2.2` and/or `MIETIC v1.0.0`.
- **ADVAY DETERIORATION (24h Binary Composite)**:
  - **Available locally**: **Synthetic proxy only** in Synthea `nov2021` (`2,131` eligible ED encounters, `7` deaths within 24h, `0` ED-to-inpatient transfers within 24h). This is **not** clinically validated deterioration.
  - **Required external datasets**: `MIMIC-IV v2.2 + MIMIC-IV-ED v2.2` (training/internal validation) and `eICU-CRD v2.0` (external ICU validation).

---

## 6. Data Leakage Risk Report (Phase 5.6)

1. **Future Observation Leakage**: `observations.csv`, `conditions.csv`, and `medications.csv` contain records across the entire encounter and subsequent visits.
   - *Control*: Initial ED observations must satisfy `index_timestamp <= OBS_TS <= index_timestamp + initial_window_hours`; baseline history must strictly satisfy `START < index_timestamp`.
2. **Patient Repeat-Encounter Leakage**: Patients appear across multiple encounters (`61,459` encounters for `1,163` patients in Synthea).
   - *Control*: Patient-level `GroupShuffleSplit` or patient-grouped temporal splitting (`split_dataset`).
3. **Post-Encounter Administrative Leakage**: `encounters.STOP`, `TOTAL_CLAIM_COST`, `claims.csv`, and `claims_transactions.csv` encode post-encounter utilization/severity.
   - *Control*: Explicitly excluded from feature schemas (`POST_INDEX_FORBIDDEN`).
4. **Censoring / Insufficient Follow-Up Bias**: Labelling short ED visits (<24h) as negative (`0`) without verified follow-up fabricates false negatives.
   - *Control*: Exclude encounters with `observation_end_timestamp < index_timestamp + 24h` when no positive event occurred.

---

## 7. Recommended Feature Lists (Phase 5.7)

### ADVAY ACUITY (Initial Triage Only — Requires MIMIC-IV-ED / MIETIC)
- **Demographics (`DEMOGRAPHICS_STATIC`)**: `age_years`, `gender`
- **Triage Vitals (`TRIAGE_INITIAL`)**: `temperature` (normalized °C), `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain`, plus explicit missingness indicators
- **Initial Complaint (`TRIAGE_INITIAL`)**: `chiefcomplaint`

### ADVAY DETERIORATION (Initial Assessment + Strict Pre-Index History)
- **Demographics (`DEMOGRAPHICS_STATIC`)**: `age_years`, `gender`
- **Initial Triage / Assessment (`TRIAGE_INITIAL` / `ASSESSMENT_INITIAL`)**: initial vitals (with missingness indicators), initial ED labs within assessment window (when available with verified `charttime`/`DATE`)
- **Pre-Index Baseline History (`START < index_timestamp`)**: prior chronic condition counts/flags (cardiovascular, respiratory, renal, diabetes, malignancy), prior ED/inpatient encounter count in preceding 12 months, prior active medication count

---

## 8. Datasets & Labels Still Missing (Phase 5.8)

1. **`MIMIC-IV-ED v2.2`** (`ADVAY_DATA/01_RAW_DATA/MIMIC_IV_ED/`): Needed for documented 5-level ESI labels and real ED triage vitals.
2. **`MIETIC v1.0.0`** (`ADVAY_DATA/01_RAW_DATA/MIETIC/`): Needed for curated/corrected ESI triage evaluation.
3. **`MIMIC-IV v2.2`** (`ADVAY_DATA/01_RAW_DATA/MIMIC_IV/`): Needed for hospital `admissions`, `transfers`, `icustays`, `labevents`, and `chartevents` to construct clinically defensible 24h deterioration targets.
4. **`eICU-CRD v2.0`** (`ADVAY_DATA/01_RAW_DATA/EICU/`): Needed for multicentre external validation of deterioration.
