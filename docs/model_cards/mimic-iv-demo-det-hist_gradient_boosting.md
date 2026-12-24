# ADVAY Model Card — DETERIORATION (`mimic-iv-demo-det-hist_gradient_boosting`)

> **EXPERIMENTAL RESEARCH OUTPUT ONLY. Not clinically validated and NOT a medical recommendation. Requires explicit human oversight.**

## Model & Run Metadata
- **Task**: `deterioration`
- **Model**: `hist_gradient_boosting`
- **Seed**: `42`
- **Config Hash**: `aee6972d009da10e`
- **Split Strategy**: `patient_group` (train=101, val=31, test=23, temporal_dropped=0)
- **Validation Selection**: `auprc` = `0.401499`

## Dataset Provenance & Outcome Status
- **Dataset ID**: `mimic_iv_ed_deterioration_demo_v2_2` (`2.2`)
- **Synthetic Data**: `False`
- **Outcome Validation Status**: `engineered_unvalidated`
- **License**: `PhysioNet-Open-Demo-2.2`
- **Documentation**: `https://physionet.org/content/mimic-iv-ed/2.2/`

## Evaluation Summary
- **Split**: `test` (`n=23`)
- **Class Distribution**: `{'0': 10, '1': 13}`
- **Positive Rate**: `0.565217`
- **AUROC**: `0.765385`
- **AUPRC**: `0.83308`
- **Brier Score**: `0.247141`
- **Expected Calibration Error (ECE)**: `0.206218`
- **Per-Class Metrics**: `{'0': {'precision': 0.5, 'recall': 0.9, 'f1': 0.642857, 'support': 10.0}, '1': {'precision': 0.8, 'recall': 0.307692, 'f1': 0.444444, 'support': 13.0}}`

## Missingness Profile (Evaluated Split)
- `gender`: `0.0000`
- `temperature`: `0.2609`
- `heartrate`: `0.2174`
- `resprate`: `0.2174`
- `o2sat`: `0.2174`
- `sbp`: `0.2174`
- `dbp`: `0.2174`
- `pain`: `0.1739`
- `chiefcomplaint`: `0.0000`

## Intended Use & Limitations
- Educational and software-engineering research prototype only.
- Not validated for clinical triage, diagnosis, or operational deployment.
- Human oversight is mandatory for all downstream reviews.
