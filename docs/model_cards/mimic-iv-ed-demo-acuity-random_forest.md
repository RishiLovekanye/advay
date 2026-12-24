# ADVAY Model Card — ACUITY (`mimic-iv-ed-demo-acuity-random_forest`)

> **EXPERIMENTAL RESEARCH OUTPUT ONLY. Not clinically validated and NOT a medical recommendation. Requires explicit human oversight.**

## Model & Run Metadata
- **Task**: `acuity`
- **Model**: `random_forest`
- **Seed**: `42`
- **Config Hash**: `aee6972d009da10e`
- **Split Strategy**: `patient_group` (train=127, val=46, test=34, temporal_dropped=0)
- **Validation Selection**: `macro_f1` = `0.531501`

## Dataset Provenance & Outcome Status
- **Dataset ID**: `mimic_iv_ed_demo_v2_2` (`2.2`)
- **Synthetic Data**: `False`
- **Outcome Validation Status**: `clinically_validated`
- **License**: `PhysioNet-Open-Demo-2.2`
- **Documentation**: `https://physionet.org/content/mimic-iv-ed/2.2/`

## Evaluation Summary
- **Split**: `test` (`n=34`)
- **Class Distribution**: `{'1': 5, '2': 13, '3': 16, '4': 0, '5': 0}`
- **Accuracy**: `0.5`
- **Macro F1**: `0.434524`
- **Weighted F1**: `0.494748`
- **Quadratic Weighted Kappa**: `0.366853`
- **Per-Class Metrics**: `{'1': {'precision': 0.333333, 'recall': 0.2, 'f1': 0.25, 'support': 5.0}, '2': {'precision': 0.4, 'recall': 0.461538, 'f1': 0.428571, 'support': 13.0}, '3': {'precision': 0.625, 'recall': 0.625, 'f1': 0.625, 'support': 16.0}, '4': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 0.0}, '5': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 0.0}}`

## Missingness Profile (Evaluated Split)
- `gender`: `0.0000`
- `temperature`: `0.0294`
- `heartrate`: `0.0294`
- `resprate`: `0.0294`
- `o2sat`: `0.0588`
- `sbp`: `0.0294`
- `dbp`: `0.0294`
- `pain`: `0.0882`
- `chiefcomplaint`: `0.0000`

## Intended Use & Limitations
- Educational and software-engineering research prototype only.
- Not validated for clinical triage, diagnosis, or operational deployment.
- Human oversight is mandatory for all downstream reviews.
