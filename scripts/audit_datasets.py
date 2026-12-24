"""Reproducible dataset audit script for the three conversational-supporting CSV datasets.

Generates:
- datasets/manifests/conversational_datasets_manifest.json
- datasets/manifests/canonical_symptom_vocabulary.json
- datasets/processed/symptomssingle_parsed.csv
- docs/datasets/conversational_datasets_audit.md

Does NOT modify raw source files in datasets/raw/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from advay.nlp import CanonicalSymptomVocabulary, parse_symptomssingle_csv


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_all(
    raw_dir: Path = Path("datasets/raw"),
    manifests_dir: Path = Path("datasets/manifests"),
    processed_dir: Path = Path("datasets/processed"),
    docs_path: Path = Path("docs/datasets/conversational_datasets_audit.md"),
) -> dict[str, Any]:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    docs_path.parent.mkdir(parents=True, exist_ok=True)

    # Dataset A: Diseases_and_Symptoms_dataset.csv
    ds_path = raw_dir / "Diseases_and_Symptoms_dataset.csv"
    df1 = pd.read_csv(ds_path)
    label_col = str(df1.columns[0])
    feat_cols = [str(c) for c in df1.columns[1:]]
    vc1 = df1[label_col].value_counts()
    feat_dup_mask = df1.duplicated(subset=feat_cols, keep=False)
    conflicts = df1[feat_dup_mask].groupby(feat_cols)[label_col].nunique()
    conflicting_vectors = int((conflicts > 1).sum())
    conflicting_rows = int(
        df1[feat_dup_mask]
        .groupby(feat_cols)[label_col]
        .transform("nunique")
        .gt(1)
        .sum()
    )

    audit_a: dict[str, Any] = {
        "dataset_id": "diseases_and_symptoms_structured_v1",
        "filename": ds_path.name,
        "sha256": sha256_file(ds_path),
        "publisher_and_license": "unverified_user_uploaded_csv",
        "rows": int(len(df1)),
        "columns": int(len(df1.columns)),
        "feature_count": len(feat_cols),
        "n_classes": int(len(vc1)),
        "min_class_count": int(vc1.min()),
        "max_class_count": int(vc1.max()),
        "total_nulls": int(df1.isna().sum().sum()),
        "exact_duplicate_rows": int(df1.duplicated().sum()),
        "rows_with_repeated_feature_vector": int(feat_dup_mask.sum()),
        "unique_conflicting_feature_vectors": conflicting_vectors,
        "total_rows_with_label_conflict": conflicting_rows,
        "feature_value_set": sorted(set(df1[feat_cols].to_numpy().ravel().tolist())),
        "intended_use": "experimental_structured_symptom_classifier",
        "clinical_validity": "not_clinically_validated",
    }

    # Dataset B: Symptom2Disease.csv
    s2d_path = raw_dir / "Symptom2Disease.csv"
    df2 = pd.read_csv(s2d_path)
    vc2 = df2["label"].value_counts()
    dup_text_mask = df2.duplicated(subset=["text"], keep=False)
    s2d_conflicts = df2[dup_text_mask].groupby("text")["label"].nunique()

    audit_b: dict[str, Any] = {
        "dataset_id": "symptom2disease_nlp_v1",
        "filename": s2d_path.name,
        "sha256": sha256_file(s2d_path),
        "publisher_and_license": "unverified_user_uploaded_csv",
        "rows": int(len(df2)),
        "columns": [str(c) for c in df2.columns],
        "n_classes": int(len(vc2)),
        "min_class_count": int(vc2.min()),
        "max_class_count": int(vc2.max()),
        "total_nulls": int(df2.isna().sum().sum()),
        "extra_duplicate_text_rows": int(df2.duplicated(subset=["text"]).sum()),
        "rows_sharing_duplicate_text": int(dup_text_mask.sum()),
        "conflicting_duplicate_texts": int((s2d_conflicts > 1).sum()),
        "intended_use": "experimental_nlp_baseline_and_extraction_testing",
        "clinical_validity": "not_clinically_validated_small_sample",
    }

    # Dataset C: symptomssingle.csv
    ss_path = raw_dir / "symptomssingle.csv"
    parsed = parse_symptomssingle_csv(ss_path)
    records_df = pd.DataFrame([r.model_dump(mode="json") for r in parsed.records])
    records_df.to_csv(processed_dir / "symptomssingle_parsed.csv", index=False)

    ds_diseases = {str(x).strip().lower() for x in vc1.index}
    ss_diseases = {str(x).strip().lower() for x in records_df["disease_label"].unique()}
    s2d_diseases = {str(x).strip().lower() for x in vc2.index}
    ss_symptoms = {str(x).strip().lower() for x in records_df["symptom_raw"].unique()}
    ds_symptoms = {c.strip().lower() for c in feat_cols}

    audit_c: dict[str, Any] = {
        "dataset_id": "symptomssingle_associations_v1",
        "filename": ss_path.name,
        "sha256": sha256_file(ss_path),
        "publisher_and_license": "unverified_user_uploaded_csv",
        "total_rows": parsed.total_rows,
        "parsed_rows": parsed.parsed_rows,
        "failed_rows": parsed.failed_rows,
        "extracted_association_records": len(parsed.records),
        "unique_diseases": len(ss_diseases),
        "unique_symptoms": len(ss_symptoms),
        "raw_numeric_min": float(records_df["raw_numeric_value"].min()),
        "raw_numeric_max": float(records_df["raw_numeric_value"].max()),
        "value_semantics": "unverified_source_number_not_probability",
        "intended_use": "symptom_disease_association_inspection_only",
        "clinical_validity": "not_clinically_validated_unverified_numeric_provenance",
    }

    overlap: dict[str, Any] = {
        "disease_overlap_ds_and_symptomssingle": len(ds_diseases & ss_diseases),
        "disease_overlap_ds_and_s2d": len(ds_diseases & s2d_diseases),
        "symptom_overlap_ds_and_symptomssingle": len(ds_symptoms & ss_symptoms),
        "note": (
            "Datasets are kept strictly separate and NEVER merged into one training table. "
            "Exact disease/symptom overlap signals potential shared upstream provenance."
        ),
    }

    # Export canonical symptom vocabulary
    (manifests_dir / "symptom_columns_raw.json").write_text(
        json.dumps(feat_cols, indent=2), encoding="utf-8"
    )
    vocab = CanonicalSymptomVocabulary(feat_cols)
    (manifests_dir / "canonical_symptom_vocabulary.json").write_text(
        json.dumps(vocab.export_manifest(), indent=2), encoding="utf-8"
    )

    manifest = {
        "diseases_and_symptoms": audit_a,
        "symptom2disease": audit_b,
        "symptomssingle": audit_c,
        "cross_dataset_overlap": overlap,
        "canonical_vocabulary_entries": len(vocab.entries),
    }
    (manifests_dir / "conversational_datasets_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# ADVAY Conversational Datasets Audit Report",
        "",
        "> **Governance & Epistemic Notice**: All three datasets are user-uploaded local CSVs "
        "with unverified upstream publisher/license provenance. None establish clinical "
        "diagnostic validity, and none are merged into a single training table.",
        "",
        "## Dataset A — `Diseases_and_Symptoms_dataset.csv`",
        f"- **SHA-256**: `{audit_a['sha256']}`",
        f"- **Shape**: `{audit_a['rows']:,}` rows × `{audit_a['columns']}` cols "
        f"(`{audit_a['feature_count']}` binary symptom features `[0, 1]`)",
        f"- **Classes**: `{audit_a['n_classes']}` "
        f"(min `{audit_a['min_class_count']}`, max `{audit_a['max_class_count']}`)",
        f"- **Missing Values**: `{audit_a['total_nulls']}`",
        f"- **Exact Duplicate Rows**: `{audit_a['exact_duplicate_rows']}`",
        f"- **Rows Sharing Identical Symptom Vector**: `{audit_a['rows_with_repeated_feature_vector']:,}`",
        f"- **Conflicting Identical Vectors (`nunique label > 1`)**: "
        f"`{audit_a['unique_conflicting_feature_vectors']:,}` unique vectors "
        f"(`{audit_a['total_rows_with_label_conflict']:,}` rows)",
        "- **Split Strategy Control**: Group split by exact 230-bit symptom vector hash so "
        "identical vectors never leak between train, validation, and test splits.",
        "",
        "## Dataset B — `Symptom2Disease.csv`",
        f"- **SHA-256**: `{audit_b['sha256']}`",
        f"- **Shape**: `{audit_b['rows']:,}` rows, `{audit_b['n_classes']}` classes "
        f"(`{audit_b['min_class_count']}`–`{audit_b['max_class_count']}` per class)",
        f"- **Missing Values**: `{audit_b['total_nulls']}`",
        f"- **Duplicate Texts**: `{audit_b['extra_duplicate_text_rows']}` extra duplicates "
        f"(`{audit_b['rows_sharing_duplicate_text']}` rows total, "
        f"`{audit_b['conflicting_duplicate_texts']}` label conflicts)",
        "- **Split Strategy Control**: Group split by normalized text so duplicate texts never "
        "leak across splits.",
        "",
        "## Dataset C — `symptomssingle.csv`",
        f"- **SHA-256**: `{audit_c['sha256']}`",
        f"- **Parse Outcome**: `{audit_c['parsed_rows']}` / `{audit_c['total_rows']}` rows parsed "
        f"(`{audit_c['failed_rows']}` failures)",
        f"- **Extracted Records**: `{audit_c['extracted_association_records']:,}` "
        f"(`{audit_c['unique_diseases']}` unique diseases, `{audit_c['unique_symptoms']}` unique symptoms)",
        f"- **Raw Numeric Range**: `[{audit_c['raw_numeric_min']}, {audit_c['raw_numeric_max']}]` "
        "(unverified semantics — **NOT treated as clinical probabilities**)",
        "",
        "## Cross-Dataset Overlap",
        f"- Diseases in both Dataset A and `symptomssingle`: "
        f"`{overlap['disease_overlap_ds_and_symptomssingle']}` / `{audit_a['n_classes']}`",
        f"- Diseases in both Dataset A and `Symptom2Disease`: "
        f"`{overlap['disease_overlap_ds_and_s2d']}`",
        f"- Symptoms in both Dataset A and `symptomssingle`: "
        f"`{overlap['symptom_overlap_ds_and_symptomssingle']}` / `{audit_a['feature_count']}`",
        f"- Canonical symptom vocabulary entries exported: `{len(vocab.entries)}`",
    ]
    docs_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    summary = audit_all()
    print(json.dumps(summary, indent=2))
