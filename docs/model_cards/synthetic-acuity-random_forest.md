# ADVAY Model Card — ACUITY (`synthetic-acuity-random_forest`)

> **EXPERIMENTAL RESEARCH OUTPUT ONLY. Not clinically validated and NOT a medical recommendation. Requires explicit human oversight.**

## Model & Run Metadata
- **Task**: `acuity`
- **Model**: `random_forest`
- **Seed**: `42`
- **Config Hash**: `01fc1b0a7508f923`
- **Split Strategy**: `patient_group` (train=382, val=93, test=125, temporal_dropped=0)
- **Validation Selection**: `macro_f1` = `0.535271`

## Dataset Provenance & Outcome Status
- **Dataset ID**: `synthetic_acuity_research_v1` (`1.0.0`)
- **Synthetic Data**: `True`
- **Outcome Validation Status**: `synthetic_proxy`
- **License**: `CC0-1.0-Synthetic-Research`
- **Documentation**: `docs/datasets/synthetic_acuity.md`

## Evaluation Summary
- **Split**: `test` (`n=125`)
- **Class Distribution**: `{'1': 10, '2': 23, '3': 36, '4': 36, '5': 20}`
- **Accuracy**: `0.464`
- **Macro F1**: `0.456102`
- **Weighted F1**: `0.447797`
- **Quadratic Weighted Kappa**: `0.748274`
- **Per-Class Metrics**: `{'1': {'precision': 1.0, 'recall': 0.3, 'f1': 0.461538, 'support': 10.0}, '2': {'precision': 0.5, 'recall': 0.565217, 'f1': 0.530612, 'support': 23.0}, '3': {'precision': 0.433333, 'recall': 0.722222, 'f1': 0.541667, 'support': 36.0}, '4': {'precision': 0.36, 'recall': 0.25, 'f1': 0.295082, 'support': 36.0}, '5': {'precision': 0.636364, 'recall': 0.35, 'f1': 0.451613, 'support': 20.0}}`

## Subgroup Metrics (`sex_at_birth`)
- `F`: `{'n_samples': 58, 'accuracy': 0.431034, 'positive_or_mean_target': 3.206897}`
- `M`: `{'n_samples': 62, 'accuracy': 0.483871, 'positive_or_mean_target': 3.322581}`
- `__MISSING__`: `{'n_samples': 5, 'accuracy': 0.6, 'positive_or_mean_target': 3.2}`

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
