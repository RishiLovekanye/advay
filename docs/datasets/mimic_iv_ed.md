# MIMIC-IV-ED v2.2 & MIMIC-IV Dataset Adapter

## Overview
[mimic_iv_ed.py](file:///C:/Users/mahad/.gemini/antigravity/scratch/advay/advay/ingestion/mimic_iv_ed.py) maps authorized local exports of **MIMIC-IV-ED v2.2** (`10.13026/5ntk-km72`) and **MIMIC-IV** into ADVAY's two independent prediction systems:

1. **ADVAY ACUITY (`load_mimic_ed_acuity`)**
   - Observation unit: `stay_id` -> `encounter_id`, `subject_id` -> `patient_id`, `intime` -> `index_timestamp`.
   - Features: initial triage vitals (`temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`), `pain`, `chiefcomplaint`, and `gender`.
   - Label: documented 5-level ESI `acuity` (`1`–`5`) -> `acuity_level`.

2. **ADVAY DETERIORATION (`load_mimic_ed_deterioration`)**
   - Engineered 24-hour composite outcome derived from `icustays.intime` and `admissions.deathtime` strictly within `(index_timestamp, index_timestamp + 24h]`.
   - **Auditability**: Preserves `outcome_event_source`, `outcome_definition`, and `outcome_timestamp` on every row so engineered labels are never misrepresented as hospital-documented ground-truth labels.
   - **Censoring**: Negative encounters without a documented 24-hour observation window (`observation_end_timestamp < index_timestamp + 24h`) are excluded rather than labeled `0`.

## Governance
`DatasetCard.is_synthetic` is set to `False`, so `AdvayConfig(allow_real_patient_data=False)` blocks execution by default unless explicitly enabled in an authorized research environment.
