# ADVAY Model Card — SYMPTOM_CLASSIFIER (`symptom-random_forest-v1`)

> **Experimental dataset association scores only — NOT a medical diagnosis, NOT clinically validated, and NOT calibrated disease probabilities.**

## Model & Provenance
- **Model**: `random_forest` (`v1.0.0`)
- **Dataset**: `diseases_and_symptoms_structured_v1` (SHA-256: `01ad1d8ce5d5489e…`)
- **Split Strategy**: `vector_hash_group_split` (train=62,409, val=14,491, test=19,188)
- **Validation Selection**: `macro_f1` = `0.877049`
- **Calibrated Probabilities**: `False`
- **Classes / Features**: `100` / `230`

## Test-Split Evaluation Metrics
- **Macro F1**: `0.883531`
- **Weighted F1**: `0.884225`
- **Balanced Accuracy**: `0.877113`
- **Conflict-Vector Slice Accuracy**: `0.351491` (n=1744)
- **OOD All-Zero Vector Flagged**: `pneumonia` (top score `0.0172` — must be treated as OOD in inference)
- **Fit Seconds**: `14.28`

## Key Limitations
- Upstream dataset publisher/license is unverified.
- All 100 diseases overlap with `symptomssingle.csv` (potential shared synthetic generator).
- 4,046 unique identical symptom vectors carry conflicting labels; macro F1 reflects irreducible Bayes noise under exact vector-grouped splitting.
- Uncalibrated scores must NOT be presented as disease probabilities.
