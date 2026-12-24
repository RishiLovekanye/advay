# ADVAY Data Contracts & Label Schemas

## Observation Unit
Every dataset row represents a single patient encounter (`encounter_id`, `patient_id`, `index_timestamp`).

## Task Separation
- **ADVAY ACUITY**: Multiclass (`1..5`) recorded ED acuity using initial triage + static demographic features only. Requires a `DatasetCard` declaring `supports_five_level_esi=True` and a valid license.
- **ADVAY DETERIORATION**: Binary (`0`/`1`) 24-hour experimental composite outcome using initial assessment + initial triage + static demographic features. Positive events require `index_timestamp < outcome_timestamp <= index_timestamp + 24h`; negative events require `observation_end_timestamp >= index_timestamp + 24h`.

## Missingness Contract
Missing observations are preserved as `NaN`/`None` and converted into explicit binary missingness indicators inside the `scikit-learn` preprocessing pipeline fit exclusively on the training split.
