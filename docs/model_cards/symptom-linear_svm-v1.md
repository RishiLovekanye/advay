# ADVAY Model Card — SYMPTOM_CLASSIFIER (`symptom-linear_svm-v1`)

> **Experimental dataset association scores only — NOT a medical diagnosis, NOT clinically validated, and NOT calibrated disease probabilities.**

## Model & Provenance
- **Model**: `linear_svm` (`v1.0.0`)
- **Dataset**: `diseases_and_symptoms_structured_v1` (SHA-256: `01ad1d8ce5d5489e…`)
- **Split Strategy**: `vector_hash_group_split` (train=62,409, val=14,491, test=19,188)
- **Validation Selection**: `macro_f1` = `0.888476`
- **Calibrated Probabilities**: `False`
- **Classes / Features**: `100` / `230`

## Test-Split Evaluation Metrics
- **Macro F1**: `0.893814`
- **Weighted F1**: `0.894852`
- **Balanced Accuracy**: `0.894958`
- **Conflict-Vector Slice Accuracy**: `0.374427` (n=1744)
- **OOD All-Zero Vector Flagged**: `infectious gastroenteritis` (top score `0.0139` — must be treated as OOD in inference)
- **Fit Seconds**: `12.72`

## Key Limitations
- Upstream dataset publisher/license is unverified.
- All 100 diseases overlap with `symptomssingle.csv` (potential shared synthetic generator).
- 4,046 unique identical symptom vectors carry conflicting labels; macro F1 reflects irreducible Bayes noise under exact vector-grouped splitting.
- Uncalibrated scores must NOT be presented as disease probabilities.
