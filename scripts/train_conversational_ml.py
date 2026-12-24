"""Reproducible training runner for ADVAY Symptom & Text Intelligence baselines."""

from __future__ import annotations

import json

from advay.ml import train_and_evaluate_symptom_models, train_and_evaluate_text_models


def main() -> None:
    print("[1/2] Training ADVAY Symptom Classifier baselines (Diseases_and_Symptoms_dataset.csv)...")
    symptom_results = train_and_evaluate_symptom_models()
    print(json.dumps(symptom_results, indent=2))

    print("\n[2/2] Training ADVAY Text Classifier baselines (Symptom2Disease.csv)...")
    text_results = train_and_evaluate_text_models()
    print(json.dumps(text_results, indent=2))


if __name__ == "__main__":
    main()
