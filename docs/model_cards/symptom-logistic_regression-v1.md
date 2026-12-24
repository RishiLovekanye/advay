# ADVAY Model Card — SYMPTOM_CLASSIFIER (`symptom-logistic_regression-v1`)

> **Experimental dataset association scores only — NOT a medical diagnosis, NOT clinically validated, and NOT calibrated disease probabilities.**

## Model & Provenance
- **Model**: `logistic_regression` (`v1.0.0`)
- **Dataset**: `diseases_and_symptoms_structured_v1` (SHA-256: `01ad1d8ce5d5489e…`)
- **Split Strategy**: `vector_hash_group_split` (train=62,409, val=14,491, test=19,188)
- **Validation Selection**: `macro_f1` = `0.889731`
- **Calibrated Probabilities**: `False`
- **Classes / Features**: `100` / `230`

## Test-Split Evaluation Metrics
- **Macro F1**: `0.895223`
- **Weighted F1**: `0.895966`
- **Balanced Accuracy**: `0.897729`
- **Conflict-Vector Slice Accuracy**: `0.37672` (n=1744)
- **OOD All-Zero Vector Flagged**: `dental caries` (top score `0.0253` — must be treated as OOD in inference)
- **Fit Seconds**: `41.19`

## Key Limitations
- Upstream dataset publisher/license is unverified.
- All 100 diseases overlap with `symptomssingle.csv` (potential shared synthetic generator).
- 4,046 unique identical symptom vectors carry conflicting labels; macro F1 reflects irreducible Bayes noise under exact vector-grouped splitting.
- Uncalibrated scores must NOT be presented as disease probabilities.
