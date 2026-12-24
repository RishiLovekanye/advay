# ADVAY Conversational Datasets Audit Report

> **Governance & Epistemic Notice**: All three datasets are user-uploaded local CSVs with unverified upstream publisher/license provenance. None establish clinical diagnostic validity, and none are merged into a single training table.

## Dataset A — `Diseases_and_Symptoms_dataset.csv`
- **SHA-256**: `01ad1d8ce5d5489eb7ff67d6ecce65486d50517d85738d28f7437307ffc03448`
- **Shape**: `96,088` rows × `231` cols (`230` binary symptom features `[0, 1]`)
- **Classes**: `100` (min `803`, max `1219`)
- **Missing Values**: `0`
- **Exact Duplicate Rows**: `0`
- **Rows Sharing Identical Symptom Vector**: `8,924`
- **Conflicting Identical Vectors (`nunique label > 1`)**: `4,046` unique vectors (`8,924` rows)
- **Split Strategy Control**: Group split by exact 230-bit symptom vector hash so identical vectors never leak between train, validation, and test splits.

## Dataset B — `Symptom2Disease.csv`
- **SHA-256**: `00c14a2f38c041179d24a91de80c4b3a9d105f58982aa52e96a7226ca994dba8`
- **Shape**: `1,200` rows, `24` classes (`50`–`50` per class)
- **Missing Values**: `0`
- **Duplicate Texts**: `47` extra duplicates (`90` rows total, `0` label conflicts)
- **Split Strategy Control**: Group split by normalized text so duplicate texts never leak across splits.

## Dataset C — `symptomssingle.csv`
- **SHA-256**: `9e7662a14f01048161aa8f42cb66c14094e3116bb8114cf1f3a0f381cd7b9586`
- **Parse Outcome**: `796` / `796` rows parsed (`0` failures)
- **Extracted Records**: `9,102` (`796` unique diseases, `376` unique symptoms)
- **Raw Numeric Range**: `[1.0, 100.0]` (unverified semantics — **NOT treated as clinical probabilities**)

## Cross-Dataset Overlap
- Diseases in both Dataset A and `symptomssingle`: `100` / `100`
- Diseases in both Dataset A and `Symptom2Disease`: `6`
- Symptoms in both Dataset A and `symptomssingle`: `229` / `230`
- Canonical symptom vocabulary entries exported: `314`
