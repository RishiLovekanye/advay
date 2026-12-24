# ADVAY Model Card — ACUITY (`synthetic-acuity-logistic_regression`)

> **EXPERIMENTAL RESEARCH OUTPUT ONLY. Not clinically validated and NOT a medical recommendation. Requires explicit human oversight.**

## Model & Run Metadata
- **Task**: `acuity`
- **Model**: `logistic_regression`
- **Seed**: `42`
- **Config Hash**: `01fc1b0a7508f923`
- **Split Strategy**: `patient_group` (train=382, val=93, test=125, temporal_dropped=0)
- **Validation Selection**: `macro_f1` = `0.528442`

## Dataset Provenance & Outcome Status
- **Dataset ID**: `synthetic_acuity_research_v1` (`1.0.0`)
- **Synthetic Data**: `True`
- **Outcome Validation Status**: `synthetic_proxy`
- **License**: `CC0-1.0-Synthetic-Research`
- **Documentation**: `docs/datasets/synthetic_acuity.md`

## Evaluation Summary
- **Split**: `test` (`n=125`)
- **Class Distribution**: `{'1': 10, '2': 23, '3': 36, '4': 36, '5': 20}`
- **Accuracy**: `0.472`
- **Macro F1**: `0.48997`
- **Weighted F1**: `0.434051`
- **Quadratic Weighted Kappa**: `0.749524`
- **Per-Class Metrics**: `{'1': {'precision': 0.777778, 'recall': 0.7, 'f1': 0.736842, 'support': 10.0}, '2': {'precision': 0.529412, 'recall': 0.391304, 'f1': 0.45, 'support': 23.0}, '3': {'precision': 0.415385, 'recall': 0.75, 'f1': 0.534653, 'support': 36.0}, '4': {'precision': 0.363636, 'recall': 0.111111, 'f1': 0.170213, 'support': 36.0}, '5': {'precision': 0.521739, 'recall': 0.6, 'f1': 0.55814, 'support': 20.0}}`

## Subgroup Metrics (`sex_at_birth`)
- `F`: `{'n_samples': 58, 'accuracy': 0.448276, 'positive_or_mean_target': 3.206897}`
- `M`: `{'n_samples': 62, 'accuracy': 0.467742, 'positive_or_mean_target': 3.322581}`
- `__MISSING__`: `{'n_samples': 5, 'accuracy': 0.8, 'positive_or_mean_target': 3.2}`

## Missingness Profile (Evaluated Split)
- `age_years`: `0.0000`
- `sex_at_birth`: `0.0400`
- `heart_rate`: `0.0640`
- `systolic_bp`: `0.0000`
- `respiratory_rate`: `0.0000`
- `temperature_c`: `0.0560`
- `spo2_pct`: `0.1120`
- `chief_complaint_group`: `0.0640`
- `pain_score`: `0.0960`
- `hx_cardiovascular`: `0.0000`
- `hx_respiratory`: `0.0000`

## Intended Use & Limitations
- Educational and software-engineering research prototype only.
- Not validated for clinical triage, diagnosis, or operational deployment.
- Human oversight is mandatory for all downstream reviews.
