"""Strict parser for the JSON-like concatenated `symptomssingle.csv` dataset.

Each row in `symptomssingle.csv` has a single `data` column shaped like:
`{"symptoms":"Anxiety and nervousness"},{"symptoms":"88"},...],Panic disorder `

IMPORTANT: The numerical values have unverified provenance. They are stored as
`raw_numeric_value` (float | None) and MUST NOT be interpreted as clinical
probabilities or incidence rates until source provenance is confirmed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

_ENTRY_PATTERN = re.compile(r'\{"symptoms"\s*:\s*"((?:\\.|[^"\\])*)"\}')
_TRAILING_LABEL_PATTERN = re.compile(r"\]\s*,\s*(.+?)\s*$")
_NUMBER_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?$")


class SymptomAssociationRecord(BaseModel):
    """Single parsed (disease, symptom, raw_numeric_value) association entry."""

    row_index: int
    disease_label: str
    symptom_raw: str
    raw_numeric_value: float | None = None
    value_semantics: str = "unverified_source_number_not_probability"


class SymptomSingleParseResult(BaseModel):
    """Structured parse output with explicit failure tracking."""

    total_rows: int
    parsed_rows: int
    failed_rows: int
    records: list[SymptomAssociationRecord] = Field(default_factory=list)
    failures: list[dict[str, Any]] = Field(default_factory=list)


def parse_symptomssingle_row(
    raw: str, row_index: int = 0
) -> tuple[list[SymptomAssociationRecord], str | None]:
    """Parse one `data` cell from `symptomssingle.csv`.

    Returns `(records, error_reason)`. On malformed rows, returns `([], reason)`
    rather than silently dropping data.
    """
    if not isinstance(raw, str) or not raw.strip():
        return [], "empty_or_non_string_row"

    label_match = _TRAILING_LABEL_PATTERN.search(raw)
    if label_match is None:
        return [], "missing_trailing_disease_label"

    disease_label = label_match.group(1).strip()
    if not disease_label:
        return [], "blank_disease_label"

    body = raw[: label_match.start()]
    tokens = [m.group(1).strip() for m in _ENTRY_PATTERN.finditer(body)]
    if not tokens:
        return [], "no_symptom_tokens_found"

    if len(tokens) % 2 != 0:
        return [], f"odd_token_count:{len(tokens)}"

    records: list[SymptomAssociationRecord] = []
    for idx in range(0, len(tokens), 2):
        symptom_name = tokens[idx]
        value_token = tokens[idx + 1]
        if not symptom_name:
            return [], f"empty_symptom_name_at_pair:{idx // 2}"
        if not _NUMBER_PATTERN.match(value_token):
            return [], f"non_numeric_value_token:{value_token!r}_for:{symptom_name!r}"
        records.append(
            SymptomAssociationRecord(
                row_index=row_index,
                disease_label=disease_label,
                symptom_raw=symptom_name,
                raw_numeric_value=float(value_token),
            )
        )
    return records, None


def parse_symptomssingle_csv(csv_path: Path) -> SymptomSingleParseResult:
    """Parse an entire `symptomssingle.csv` file and track every failure."""
    df = pd.read_csv(csv_path)
    if "data" not in df.columns:
        raise ValueError(f"Expected 'data' column in {csv_path}, found {list(df.columns)}.")

    all_records: list[SymptomAssociationRecord] = []
    failures: list[dict[str, Any]] = []
    parsed_rows = 0

    for row_idx, val in enumerate(df["data"].tolist()):
        recs, err = parse_symptomssingle_row(str(val) if pd.notna(val) else "", row_index=row_idx)
        if err is not None:
            failures.append(
                {
                    "row_index": row_idx,
                    "error": err,
                    "preview": str(val)[:160],
                }
            )
            continue
        parsed_rows += 1
        all_records.extend(recs)

    return SymptomSingleParseResult(
        total_rows=len(df),
        parsed_rows=parsed_rows,
        failed_rows=len(failures),
        records=all_records,
        failures=failures,
    )
