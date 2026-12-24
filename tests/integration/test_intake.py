"""Intake ordering, persistence and answer validation."""

from types import SimpleNamespace

import pytest

from advay.conversation.session import ClinicalContextState
from advay.intelligence.intake import capture, next_question, validate_answer

NONE = SimpleNamespace(duration=None, entities=[])


def test_severity_first_then_duration_and_never_repeated():
    ctx = ClinicalContextState()
    capture(ctx, "I have a headache", NONE, None)
    assert next_question(ctx).id == "symptom_severity"
    assert capture(ctx, "moderate", NONE, "symptom_severity")
    assert next_question(ctx).id == "symptom_duration"
    assert capture(ctx, "1-2 days", NONE, "symptom_duration")
    assert next_question(ctx).id == "additional_symptoms"


def test_negated_severity_is_not_captured():
    ctx = ClinicalContextState()
    capture(ctx, "it is not severe", NONE, None)
    assert ctx.severity is None


@pytest.mark.parametrize("qid,value", [("symptom_duration", "today"), ("symptom_severity", "huge")])
def test_bad_structured_answers_rejected(qid, value):
    with pytest.raises(ValueError):
        validate_answer("symptom_severity", qid, value)


@pytest.mark.parametrize("reply", ["2 days", "a few weeks", "3-7 days", "since Monday"])
def test_bare_duration_replies_are_captured(reply):
    ctx = ClinicalContextState(severity="mild")
    assert capture(ctx, reply, NONE, "symptom_duration")
