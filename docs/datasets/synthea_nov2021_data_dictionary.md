# Synthea `nov2021` — 18-File Data Dictionary & ADVAY Gap Analysis

Inspected from extracted files in `data/synthea_nov2021/csv/`.

---

## 1. Complete 18-File Schema & Row Inventory

### Priority 1: Essential Clinical Records
| File | Rows | Exact Columns |
| :--- | ---: | :--- |
| `patients.csv` | 1,163 | `Id, BIRTHDATE, DEATHDATE, SSN, DRIVERS, PASSPORT, PREFIX, FIRST, LAST, SUFFIX, MAIDEN, MARITAL, RACE, ETHNICITY, GENDER, BIRTHPLACE, ADDRESS, CITY, STATE, COUNTY, ZIP, LAT, LON, HEALTHCARE_EXPENSES, HEALTHCARE_COVERAGE` |
| `encounters.csv` | 61,459 | `Id, START, STOP, PATIENT, ORGANIZATION, PROVIDER, PAYER, ENCOUNTERCLASS, CODE, DESCRIPTION, BASE_ENCOUNTER_COST, TOTAL_CLAIM_COST, PAYER_COVERAGE, REASONCODE, REASONDESCRIPTION` |
| `observations.csv` | 531,144 | `DATE, PATIENT, ENCOUNTER, CATEGORY, CODE, DESCRIPTION, VALUE, UNITS, TYPE` |
| `conditions.csv` | 38,094 | `START, STOP, PATIENT, ENCOUNTER, CODE, DESCRIPTION` |
| `medications.csv` | 56,430 | `START, STOP, PATIENT, PAYER, ENCOUNTER, CODE, DESCRIPTION, BASE_COST, PAYER_COVERAGE, DISPENSES, TOTALCOST, REASONCODE, REASONDESCRIPTION` |
| `allergies.csv` | 794 | `START, STOP, PATIENT, ENCOUNTER, CODE, SYSTEM, DESCRIPTION, TYPE, CATEGORY, REACTION1, DESCRIPTION1, SEVERITY1, REACTION2, DESCRIPTION2, SEVERITY2` |

### Priority 2: Additional Clinical Records
| File | Rows | Exact Columns |
| :--- | ---: | :--- |
| `careplans.csv` | 3,931 | `Id, START, STOP, PATIENT, ENCOUNTER, CODE, DESCRIPTION, REASONCODE, REASONDESCRIPTION` |
| `procedures.csv` | 83,823 | `START, STOP, PATIENT, ENCOUNTER, CODE, DESCRIPTION, BASE_COST, REASONCODE, REASONDESCRIPTION` |
| `immunizations.csv` | 17,009 | `DATE, PATIENT, ENCOUNTER, CODE, DESCRIPTION, BASE_COST` |
| `imaging_studies.csv` | 151,637 | `Id, DATE, PATIENT, ENCOUNTER, SERIES_UID, BODYSITE_CODE, BODYSITE_DESCRIPTION, MODALITY_CODE, MODALITY_DESCRIPTION, INSTANCE_UID, SOP_CODE, SOP_DESCRIPTION, PROCEDURE_CODE` |
| `devices.csv` | 89 | `START, STOP, PATIENT, ENCOUNTER, CODE, DESCRIPTION, UDI` |
| `supplies.csv` | 1,573 | `DATE, PATIENT, ENCOUNTER, CODE, DESCRIPTION, QUANTITY` |

### Priority 3: Administrative & Provider Records
| File | Rows | Exact Columns |
| :--- | ---: | :--- |
| `organizations.csv` | 1,127 | `Id, NAME, ADDRESS, CITY, STATE, ZIP, LAT, LON, PHONE, REVENUE, UTILIZATION` |
| `providers.csv` | 5,056 | `Id, ORGANIZATION, NAME, GENDER, SPECIALITY, ADDRESS, CITY, STATE, ZIP, LAT, LON, UTILIZATION` |
| `payers.csv` | 10 | `Id, NAME, ADDRESS, CITY, STATE_HEADQUARTERED, ZIP, PHONE, AMOUNT_COVERED, AMOUNT_UNCOVERED, REVENUE, COVERED_ENCOUNTERS, UNCOVERED_ENCOUNTERS, COVERED_MEDICATIONS, UNCOVERED_MEDICATIONS, COVERED_PROCEDURES, UNCOVERED_PROCEDURES, COVERED_IMMUNIZATIONS, UNCOVERED_IMMUNIZATIONS, UNIQUE_CUSTOMERS, QOLS_AVG, MEMBER_MONTHS` |
| `payer_transitions.csv` | 53,101 | `PATIENT, MEMBERID, START_YEAR, END_YEAR, PAYER, SECONDARY_PAYER, OWNERSHIP, OWNERNAME` |
| `claims.csv` | 117,889 | `Id, PATIENTID, PROVIDERID, PRIMARYPATIENTINSURANCEID, SECONDARYPATIENTINSURANCEID, DEPARTMENTID, PATIENTDEPARTMENTID, DIAGNOSIS1..DIAGNOSIS8, REFERRINGPROVIDERID, APPOINTMENTID, CURRENTILLNESSDATE, SERVICEDATE, SUPERVISINGPROVIDERID, STATUS1, STATUS2, STATUSP, OUTSTANDING1, OUTSTANDING2, OUTSTANDINGP, LASTBILLEDDATE1, LASTBILLEDDATE2, LASTBILLEDDATEP, HEALTHCARECLAIMTYPEID1, HEALTHCARECLAIMTYPEID2` |
| `claims_transactions.csv` | 711,238 | `ID, CLAIMID, CHARGEID, PATIENTID, TYPE, AMOUNT, METHOD, FROMDATE, TODATE, PLACEOFSERVICE, PROCEDURECODE, MODIFIER1, MODIFIER2, DIAGNOSISREF1..DIAGNOSISREF4, UNITS, DEPARTMENTID, NOTES, UNITAMOUNT, TRANSFEROUTID, TRANSFERTYPE, PAYMENTS, ADJUSTMENTS, TRANSFERS, OUTSTANDING, APPOINTMENTID, LINENOTE, PATIENTINSURANCEID, FEESCHEDULEID, PROVIDERID, SUPERVISINGPROVIDERID` |

---

## 2. `observations.csv` Breakdown (Avoiding Blind Duplication)

- **Categories**: `survey` (`218,284`), `laboratory` (`163,502`), `vital-signs` (`116,274`), `NaN` (`31,662`), `exam` (`508`), `procedure` (`467`), `social-history` (`378`), `imaging` (`42`), `therapy` (`27`).
- **Top Vital-Sign LOINC Codes & Units already present**:
  - `72514-3`: Pain severity (0-10) `{score}` (`14,537`)
  - `8480-6`: Systolic Blood Pressure `mm[Hg]` (`14,467`)
  - `8462-4`: Diastolic Blood Pressure `mm[Hg]` (`14,450`)
  - `29463-7`: Body Weight `kg` (`13,275`)
  - `9279-1`: Respiratory rate `/min` (`13,014`)
  - `8867-4`: Heart rate `/min` (`13,014`)
  - `8302-2`: Body Height `cm` (`12,699`)
  - `39156-5`: Body Mass Index `kg/m2` (`11,571`)
- **Social History already present**: `72166-2` (Tobacco smoking status NHIS, `12,666`) + SDOH survey items.

> [!IMPORTANT]
> While `vital-signs` and `laboratory` records exist in `observations.csv`, Synthea almost exclusively attaches vitals to `ambulatory` and `wellness` encounters rather than `emergency` encounters (100% missingness for HR/SBP/RR/Pain on `emergency` encounters in `nov2021`).

---

## 3. Genuine Gaps vs. ADVAY Requirements

| Requirement | Present in Synthea `nov2021`? | Genuinely Missing / External Dataset Needed |
| :--- | :--- | :--- |
| **5-level ESI Acuity Labels** | **No** | **MIMIC-IV-ED v2.2** (or MIETIC) for documented `acuity` `1`–`5` |
| **ED Triage Vitals** | **No** (0% on `emergency` stays; present on outpatient/wellness) | **MIMIC-IV-ED v2.2** `triage.csv` |
| **Longitudinal Baseline History** | **Yes** (`conditions.csv`, `medications.csv`, `allergies.csv`, outpatient `observations.csv`) | Already extractable with strict `START < index_timestamp` filtering |
| **Critical-Care / 24h Deterioration Events** | **Minimal** (`7` deaths in 24h, `0` ED-to-inpatient in 24h) | **MIMIC-IV** (`icustays`, `transfers`, `admissions`, `chartevents`) + **eICU** for external validation |
| **Outcome Evidence & Audit Trail** | Derived only (`outcome_event_source`, `outcome_timestamp`) | **MIMIC-IV** event timestamps for `outcome_evidence.csv` |
