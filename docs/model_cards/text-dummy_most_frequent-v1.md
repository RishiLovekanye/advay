# ADVAY Model Card — TEXT_CLASSIFIER (`text-dummy_most_frequent-v1`)

> **Experimental dataset association scores only — NOT a medical diagnosis, NOT clinically validated, and NOT calibrated disease probabilities.**

## Model & Provenance
- **Model**: `dummy_most_frequent` (`v1.0.0`)
- **Dataset**: `symptom2disease_nlp_v1` (SHA-256: `00c14a2f38c04117…`)
- **Split Strategy**: `normalized_text_group_split` (train=780, val=182, test=238)
- **Validation Selection**: `macro_f1` = `0.001792`
- **Classes**: `24`

## Test-Split Evaluation Metrics
- **Macro F1**: `0.001715`
- **Weighted F1**: `0.000865`
- **Balanced Accuracy**: `0.041667`
- **Fit Seconds**: `0.109`

## Key Limitations
- Only 50 examples per disease class (`1,200` rows total across 24 classes).
- Insufficient sample size to generalize to real-world patient conversations.
- Uncalibrated scores must NOT be presented as clinical probabilities.
