# ADVAY Model Card — DETERIORATION (`synthea-nov2021-dummy_stratified`)

> **EXPERIMENTAL RESEARCH OUTPUT ONLY. Not clinically validated and NOT a medical recommendation. Requires explicit human oversight.**

## Model & Run Metadata
- **Task**: `deterioration`
- **Model**: `dummy_stratified`
- **Seed**: `42`
- **Config Hash**: `01fc1b0a7508f923`
- **Split Strategy**: `patient_group` (train=1338, val=259, test=534, temporal_dropped=0)
- **Validation Selection**: `auprc` = `0.007722`

## Dataset Provenance & Outcome Status
- **Dataset ID**: `synthea_csv_nov2021` (`nov2021-sample`)
- **Synthetic Data**: `True`
- **Outcome Validation Status**: `synthetic_proxy`
- **License**: `CC0-1.0-Synthea-Sample`
- **Documentation**: `https://synthea.mitre.org/downloads`

## Evaluation Summary
- **Split**: `test` (`n=534`)
- **Class Distribution**: `{'0': 534, '1': 0}`
- **Positive Rate**: `0.0`
- **AUROC**: `None`
- **AUPRC**: `None`
- **Brier Score**: `None`
- **Expected Calibration Error (ECE)**: `None`
- **Per-Class Metrics**: `{'0': {'precision': 1.0, 'recall': 0.996255, 'f1': 0.998124, 'support': 534.0}, '1': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 0.0}}`

## Evaluation Warnings
- Features with >= 95% missingness in evaluated split: ['heart_rate', 'pain_score', 'respiratory_rate', 'systolic_bp']
- Calibration and discrimination metrics omitted: evaluation split contains only one class.

## Subgroup Metrics (`sex_at_birth`)
- `F`: `{'n_samples': 217, 'accuracy': 0.995392, 'positive_or_mean_target': 0.0}`
- `M`: `{'n_samples': 317, 'accuracy': 0.996845, 'positive_or_mean_target': 0.0}`

## Missingness Profile (Evaluated Split)
- `age_years`: `0.0000`
- `sex_at_birth`: `0.0000`
- `encounter_reason`: `0.7303`
- `prior_condition_count`: `0.0000`
- `prior_active_medication_count`: `0.0000`
- `prior_ed_encounters_365d`: `0.0000`
- `prior_inpatient_encounters_365d`: `0.0000`
- `heart_rate`: `1.0000`
- `systolic_bp`: `1.0000`
- `respiratory_rate`: `1.0000`
- `pain_score`: `1.0000`

## Intended Use & Limitations
- Educational and software-engineering research prototype only.
- Not validated for clinical triage, diagnosis, or operational deployment.
- Human oversight is mandatory for all downstream reviews.
