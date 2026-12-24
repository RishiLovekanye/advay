"""Unit tests for symptomssingle parser, canonical vocabulary, and assertion extraction."""

from pathlib import Path

from advay.nlp import (
    CanonicalSymptomVocabulary,
    SymptomExtractor,
    parse_symptomssingle_row,
)


def _sample_vocab() -> CanonicalSymptomVocabulary:
    return CanonicalSymptomVocabulary(
        dataset_columns=["headache", "fever", "dizziness", "nausea"]
    )


def test_parse_symptomssingle_valid_and_malformed() -> None:
    good = (
        '[{"symptoms":"Anxiety and nervousness"}, {"symptoms":"88"}, '
        '{"symptoms":"Depression"}, {"symptoms":"55"}],Panic disorder'
    )
    recs, err = parse_symptomssingle_row(good, row_index=0)
    assert err is None
    assert len(recs) == 2
    assert recs[0].disease_label == "Panic disorder"
    assert recs[0].raw_numeric_value == 88.0
    assert recs[0].value_semantics == "unverified_source_number_not_probability"

    bad_recs, bad_err = parse_symptomssingle_row("not json at all", row_index=1)
    assert bad_recs == []
    assert bad_err is not None


def test_extractor_preserves_assertion_statuses_and_duration() -> None:
    extractor = SymptomExtractor(_sample_vocab())
    res = extractor.extract(
        "I have a headache and feeling nauseated for two days, but no fever."
    )
    by_col = {e.dataset_column: e.status for e in res.entities}
    assert by_col["headache"] == "present"
    assert by_col["nausea"] == "present"
    assert by_col["fever"] == "denied"
    assert res.duration is not None
    assert res.duration.estimated_days == 2.0

    vec = res.to_binary_vector(["headache", "fever", "dizziness", "nausea"])
    assert vec == {"headache": 1, "fever": 0, "dizziness": 0, "nausea": 1}


def test_extractor_historical_hypothetical_and_other_person() -> None:
    extractor = SymptomExtractor(_sample_vocab())
    assert extractor.extract("I previously had dizziness last year.").entities[0].status == (
        "historical"
    )
    assert extractor.extract("What if I get fever?").entities[0].status == "hypothetical"
    assert extractor.extract("My mother has headache.").entities[0].status == "other_person"


def test_local_manifest_vocabulary_loads_if_present() -> None:
    manifest = Path("datasets/manifests/symptom_columns_raw.json")
    if manifest.is_file():
        vocab = CanonicalSymptomVocabulary.load_default(manifest)
        assert len(vocab.dataset_columns) == 230
        assert len(vocab.entries) >= 230
