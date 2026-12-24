"""Canonical symptom vocabulary and synonym mapping with provenance.

Preserves:
- Exact original column/phrase strings
- Canonical snake_case identifiers matching the 230-feature structured schema
- Explicit mapping provenance (`exact_dataset_column` vs `curated_synonym`)
- Ambiguity flags where lay language maps broadly to a narrower schema column
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

_DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[2] / "datasets" / "manifests" / "symptom_columns_raw.json"
)


def to_canonical_id(phrase: str) -> str:
    """Normalize a raw symptom phrase into a deterministic snake_case ID."""
    cleaned = phrase.strip().lower()
    cleaned = cleaned.replace("(s)", "s")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return cleaned.strip("_")


class SymptomAliasEntry(BaseModel):
    """Single phrase-to-canonical-symptom mapping with provenance metadata."""

    raw_phrase: str
    canonical_id: str
    dataset_column: str
    mapping_provenance: str
    ambiguous: bool = False
    ambiguity_note: str | None = None


# Curated lay-language synonyms pointing to exact columns in `Diseases_and_Symptoms_dataset.csv`.
# Format: (phrase, exact_dataset_column, ambiguous, note)
_CURATED_SYNONYMS: tuple[tuple[str, str, bool, str | None], ...] = (
    ("difficulty breathing", "shortness of breath", False, None),
    ("trouble breathing", "shortness of breath", False, None),
    ("hard time breathing", "shortness of breath", False, None),
    ("struggling to breathe", "shortness of breath", False, None),
    ("can't catch my breath", "shortness of breath", False, None),
    ("breathless", "shortness of breath", False, None),
    ("dyspnea", "shortness of breath", False, None),
    ("short of breath", "shortness of breath", False, None),
    ("feeling dizzy", "dizziness", False, None),
    ("lightheaded", "dizziness", True, "Lightheadedness may differ from vertigo."),
    ("lightheadedness", "dizziness", True, "Lightheadedness may differ from vertigo."),
    ("vertigo", "dizziness", True, "Vertigo is a specific subtype of dizziness."),
    ("chest pain", "sharp chest pain", True, "Quality (sharp/pressure/burning) unspecified."),
    ("pain in the chest", "sharp chest pain", True, "Quality unspecified."),
    ("chest discomfort", "chest tightness", True, "May represent pressure, pain, or tightness."),
    ("head hurts", "headache", False, None),
    ("headaches", "headache", False, None),
    ("pain in my head", "headache", False, None),
    ("feeling nauseated", "nausea", False, None),
    ("feeling nauseous", "nausea", False, None),
    ("nauseous", "nausea", False, None),
    ("queasy", "nausea", False, None),
    ("throwing up", "vomiting", False, None),
    ("throw up", "vomiting", False, None),
    ("puking", "vomiting", False, None),
    ("high temperature", "fever", True, "Exact temperature reading not provided."),
    ("running a fever", "fever", False, None),
    ("febrile", "fever", False, None),
    ("mild fever", "fever", False, None),
    ("high fever", "fever", False, None),
    ("tired", "fatigue", True, "Lay 'tired' can indicate fatigue or sleepiness."),
    ("exhausted", "fatigue", False, None),
    ("worn out", "fatigue", False, None),
    ("coughing", "cough", False, None),
    ("dry cough", "cough", False, None),
    ("runny nose", "nasal congestion", True, "Rhinorrhea differs from nasal blockage."),
    ("stuffy nose", "nasal congestion", False, None),
    ("blocked nose", "nasal congestion", False, None),
    ("sore throat", "sore throat", False, None),
    ("scratchy throat", "sore throat", False, None),
    ("heart racing", "palpitations", True, "May represent tachycardia or palpitations."),
    ("racing heart", "palpitations", True, "May represent tachycardia or palpitations."),
    ("heart pounding", "palpitations", False, None),
    ("stomach ache", "sharp abdominal pain", True, "Location and quality unspecified."),
    ("belly pain", "sharp abdominal pain", True, "Location and quality unspecified."),
    ("abdominal pain", "sharp abdominal pain", True, "Quality unspecified."),
    ("stomach pain", "sharp abdominal pain", True, "Location and quality unspecified."),
    ("loose stools", "diarrhea", False, None),
    ("itchy skin", "itching of skin", False, None),
    ("itchy", "itching of skin", True, "Site of itching not specified."),
    ("rash", "skin rash", False, None),
    ("rashes", "skin rash", False, None),
    ("blurred vision", "diminished vision", True, "Blurring differs from acuity loss."),
    ("blurry vision", "diminished vision", True, "Blurring differs from acuity loss."),
    ("trouble sleeping", "insomnia", False, None),
    ("can't sleep", "insomnia", False, None),
    ("joint aches", "joint pain", False, None),
    ("sore joints", "joint pain", False, None),
    ("muscle aches", "muscle pain", False, None),
    ("sore muscles", "muscle pain", False, None),
    ("backache", "back pain", False, None),
    ("swollen legs", "leg swelling", False, None),
    ("blood in my stool", "blood in stool", False, None),
    ("bloody stool", "blood in stool", False, None),
    ("bloody stools", "blood in stool", False, None),
    ("blood in my urine", "blood in urine", False, None),
    ("bloody urine", "blood in urine", False, None),
    ("pain when peeing", "painful urination", False, None),
    ("burning when I pee", "painful urination", False, None),
    ("peeing a lot", "frequent urination", False, None),
    ("constipated", "constipation", False, None),
    ("chilly", "chills", False, None),
    ("shivering", "chills", True, "Could reflect chills or rigors."),
    ("sweating profusely", "sweating", False, None),
    ("perspiring", "sweating", False, None),
    ("passed out", "fainting", False, None),
    ("passing out", "fainting", False, None),
    ("numbness", "loss of sensation", True, "Numbness can mean paresthesia or anesthesia."),
    ("tingling", "paresthesia", False, None),
    ("slurred speech", "slurring words", False, None),
    ("trouble speaking", "difficulty speaking", False, None),
    ("trouble swallowing", "difficulty in swallowing", False, None),
    ("anxious", "anxiety and nervousness", False, None),
    ("depressed", "depression", True, "Mood vs clinical depression requires assessment."),
    ("low energy", "fatigue", False, None),
    ("loss of appetite", "decreased appetite", False, None),
    ("lost my appetite", "decreased appetite", False, None),
    ("ringing in my ears", "ringing in ear", False, None),
    ("earache", "ear pain", False, None),
)


class CanonicalSymptomVocabulary:
    """Lookup vocabulary mapping raw text phrases to canonical symptom columns."""

    def __init__(self, dataset_columns: list[str]) -> None:
        self.dataset_columns = list(dataset_columns)
        self._col_set = set(dataset_columns)
        self.canonical_to_column: dict[str, str] = {
            to_canonical_id(col): col for col in dataset_columns
        }
        self.entries: dict[str, SymptomAliasEntry] = {}

        for col in dataset_columns:
            cid = to_canonical_id(col)
            phrase = col.strip().lower()
            self.entries[phrase] = SymptomAliasEntry(
                raw_phrase=phrase,
                canonical_id=cid,
                dataset_column=col,
                mapping_provenance="exact_dataset_column",
                ambiguous=False,
            )

        for phrase, target_col, ambiguous, note in _CURATED_SYNONYMS:
            if target_col in self._col_set and phrase.lower() not in self.entries:
                self.entries[phrase.lower()] = SymptomAliasEntry(
                    raw_phrase=phrase.lower(),
                    canonical_id=to_canonical_id(target_col),
                    dataset_column=target_col,
                    mapping_provenance="curated_synonym",
                    ambiguous=ambiguous,
                    ambiguity_note=note,
                )

        # Longest phrases first to avoid partial shadowing (e.g., "sharp chest pain" > "chest pain")
        self.ordered_phrases: list[str] = sorted(self.entries.keys(), key=len, reverse=True)

    @classmethod
    def load_default(cls, manifest_path: Path = _DEFAULT_MANIFEST) -> CanonicalSymptomVocabulary:
        """Load the canonical vocabulary from `symptom_columns_raw.json`."""
        cols: list[str] = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(cols)

    def lookup(self, phrase: str) -> SymptomAliasEntry | None:
        """Look up an exact raw phrase (case-insensitive)."""
        return self.entries.get(phrase.strip().lower())

    def export_manifest(self) -> list[dict[str, object]]:
        """Serialize all vocabulary mappings for auditable documentation."""
        return [self.entries[p].model_dump(mode="json") for p in sorted(self.entries.keys())]
