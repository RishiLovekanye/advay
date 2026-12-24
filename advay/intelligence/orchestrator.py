"""Independent hybrid AI orchestrator combining safety, NLP, ML, RAG, and LLM."""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field

from advay.intelligence.intake import NextQuestion, capture, next_question
from advay.conversation.prompts import build_grounded_messages
from advay.conversation.provider.base import LanguageModelProvider, LLMProviderError
from advay.conversation.session import SessionRecord, StoredMessage, SymptomStateRecord
from advay.conversation_store.repository import SessionRepository
from advay.knowledge.retriever import KnowledgeRetriever
from advay.knowledge.schema import Citation
from advay.ml.inference import ConversationalMLRegistry
from advay.ml.schemas import MLPredictionEnvelope
from advay.nlp.extractor import SymptomExtractionResult, SymptomExtractor
from advay.safety import (
    INFORMATIONAL_DISCLAIMER,
    EmergencyScreeningResult,
    detect_prompt_injection,
    redact_sensitive_text,
    screen_emergency_signs,
    validate_response_text,
)

IntentLabel = Literal["emergency", "system_info", "greeting", "symptom_report", "health_question"]

_GREETING_RE = re.compile(r"^\s*(?:hi|hello|hey|good (?:morning|afternoon|evening))\W*$", re.I)
_SYSTEM_INFO_RE = re.compile(
    r"\b(?:how (?:do|does) (?:you|advay) work|about advay|what models|limitations|"
    r"privacy policy|disclaimer|are you a doctor)\b",
    re.I,
)


class ChatTurnResult(BaseModel):
    """Structured response contract returned by POST /api/v1/chat."""

    response_id: str
    session_id: str
    status: Literal[
        "completed",
        "completed_without_llm",
        "emergency_escalated",
        "llm_error_fallback",
    ]
    intent: IntentLabel
    assistant_text: str
    follow_up_question: str | None = None
    next_question: NextQuestion | None = None
    safety: dict[str, Any] = Field(default_factory=dict)
    extracted_symptoms: list[dict[str, Any]] = Field(default_factory=list)
    ml_outputs: list[MLPredictionEnvelope] = Field(default_factory=list)
    sources: list[Citation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _route_intent(
    message: str,
    extraction: SymptomExtractionResult,
    emergency: EmergencyScreeningResult,
) -> IntentLabel:
    if emergency.escalation_required:
        return "emergency"
    if _SYSTEM_INFO_RE.search(message):
        return "system_info"
    if _GREETING_RE.match(message) and not extraction.entities:
        return "greeting"
    if extraction.entities:
        return "symptom_report"
    return "health_question"


def _update_session_context(
    session: SessionRecord,
    extraction: SymptomExtractionResult,
) -> None:
    """Update structured clinical context without silently erasing or flipping unknowns."""
    by_col: dict[str, SymptomStateRecord] = {
        rec.dataset_column: rec for rec in session.clinical_context.symptoms
    }
    for ent in extraction.entities:
        by_col[ent.dataset_column] = SymptomStateRecord(
            canonical_id=ent.canonical_id,
            dataset_column=ent.dataset_column,
            raw_phrase=ent.raw_phrase,
            status=ent.status,
            mapping_provenance=ent.mapping_provenance,
            ambiguous=ent.ambiguous,
        )
    session.clinical_context.symptoms = list(by_col.values())

    if extraction.duration is not None:
        session.clinical_context.duration = extraction.duration.raw_text

    unknowns: list[str] = []
    if session.clinical_context.duration is None:
        unknowns.append("duration")
    if session.clinical_context.severity is None:
        unknowns.append("severity")
    if not session.clinical_context.medications:
        unknowns.append("medications")
    if not session.clinical_context.allergies:
        unknowns.append("allergies")
    session.clinical_context.unknown_fields = unknowns


def _build_deterministic_fallback_text(
    *,
    intent: IntentLabel,
    session: SessionRecord,
    ml_outputs: list[MLPredictionEnvelope],
    citations: list[Citation],
    follow_up_question: str | None,
    llm_reason: str,
) -> str:
    """Honest structured response used when no hosted LLM API key is configured."""
    lines: list[str] = []
    if intent == "greeting":
        lines.append(
            "Hello — I am ADVAY, an experimental hybrid AI health information prototype. "
            "You can describe symptoms you are experiencing, ask about how ADVAY works, "
            "or inspect the research model cards."
        )
        lines.append(
            "Note: No external hosted LLM API key is currently configured on the server, "
            "so responses use ADVAY's deterministic NLP, safety, ML, and knowledge modules."
        )
        return "\n\n".join(lines)

    if intent == "system_info" and citations:
        top = citations[0]
        lines.append(
            f"From ADVAY's local documentation ({top.source_name} — {top.section}): "
            f"{top.snippet}"
        )
        return "\n\n".join(lines)

    present = [s.dataset_column for s in session.clinical_context.symptoms if s.status == "present"]
    denied = [s.dataset_column for s in session.clinical_context.symptoms if s.status == "denied"]
    historical = [
        s.dataset_column for s in session.clinical_context.symptoms if s.status == "historical"
    ]
    other = [
        s.dataset_column for s in session.clinical_context.symptoms if s.status == "other_person"
    ]

    if present or denied or historical or other:
        summary_bits: list[str] = []
        if present:
            summary_bits.append(f"Reported present: {', '.join(present)}")
        if denied:
            summary_bits.append(f"Explicitly denied (kept negative): {', '.join(denied)}")
        if historical:
            summary_bits.append(f"Mentioned as past history: {', '.join(historical)}")
        if other:
            summary_bits.append(f"Mentioned for another person: {', '.join(other)}")
        if session.clinical_context.duration:
            summary_bits.append(f"Duration noted: {session.clinical_context.duration}")
        lines.append("What you told me:\n- " + "\n- ".join(summary_bits))

    if citations:
        src_lines = [f"- {c.source_name} ({c.section})" for c in citations]
        lines.append("Matching reviewed local sources:\n" + "\n".join(src_lines))
    else:
        lines.append(
            "I have no reviewed medical source for this, so I can't offer care or prevention "
            "advice. Please speak with a clinician, and seek urgent care if symptoms worsen."
        )

    return "\n\n".join(lines)


class ConversationOrchestrator:
    """Coordinates safety, NLP, ML inference, RAG, and replaceable LLM synthesis."""

    def __init__(
        self,
        *,
        repository: SessionRepository,
        extractor: SymptomExtractor,
        ml_registry: ConversationalMLRegistry,
        retriever: KnowledgeRetriever,
        llm_provider: LanguageModelProvider | None = None,
    ) -> None:
        self.repository = repository
        self.extractor = extractor
        self.ml_registry = ml_registry
        self.retriever = retriever
        self.llm_provider = llm_provider

    def _active_secrets(self) -> tuple[str, ...]:
        return tuple(
            v
            for v in (
                os.environ.get("ADVAY_API_TOKEN", ""),
                os.environ.get("GEMINI_API_KEY", ""),
                os.environ.get("OPENAI_API_KEY", ""),
            )
            if v
        )

    async def process_turn(
        self,
        *,
        session: SessionRecord,
        user_message: str,
    ) -> ChatTurnResult:
        """Execute one complete auditable conversation turn for an authorized session."""
        response_id = str(uuid.uuid4())
        redacted_user_msg, redaction_tags = redact_sensitive_text(user_message.strip())
        injection_flags = detect_prompt_injection(redacted_user_msg)

        # Auto-title first user turn concisely
        if not session.messages and redacted_user_msg:
            session.title = redacted_user_msg[:48].rstrip()

        # 1. Deterministic emergency screening ALWAYS runs first and can short-circuit.
        emergency = screen_emergency_signs(redacted_user_msg)
        if emergency.escalation_required:
            session.safety_state.screening_status = "escalated"
            session.safety_state.escalation_required = True
            session.safety_state.matched_categories = emergency.matched_categories
            assistant_text = emergency.guidance_message or (
                "Please contact local emergency medical services immediately."
            )
            session.messages.append(
                StoredMessage(
                    message_id=str(uuid.uuid4()),
                    role="user",
                    content=redacted_user_msg,
                )
            )
            session.messages.append(
                StoredMessage(
                    message_id=response_id,
                    role="assistant",
                    content=assistant_text,
                    status="emergency_escalated",
                )
            )
            self.repository.save_session(session)
            return ChatTurnResult(
                response_id=response_id,
                session_id=session.session_id,
                status="emergency_escalated",
                intent="emergency",
                assistant_text=assistant_text,
                safety={
                    "escalation_required": True,
                    "severity_level": emergency.severity_level,
                    "matched_categories": emergency.matched_categories,
                    "redaction_tags": redaction_tags,
                    "input_flags": injection_flags,
                    "guard_flags": [],
                    "disclaimer": emergency.disclaimer,
                },
                metadata={
                    "conversation_engine": "advay",
                    "llm_provider_status": "bypassed_for_emergency_safety",
                    "knowledge_version": self.retriever.knowledge_version,
                },
            )

        session.safety_state.screening_status = "cleared"
        session.safety_state.escalation_required = False

        # 2. NLP symptom extraction preserving assertion status.
        extraction = self.extractor.extract(redacted_user_msg)
        _update_session_context(session, extraction)
        intent = _route_intent(redacted_user_msg, extraction, emergency)
        context = session.clinical_context
        answered = capture(context, redacted_user_msg, extraction, session.pending_question)
        if session.pending_question and (answered or "?" not in redacted_user_msg):
            intent = "symptom_report"
        if extraction.entities and not context.description:
            context.description = redacted_user_msg
        if context.subject == "other":
            for symptom in context.symptoms:
                if symptom.status == "present":
                    symptom.status = "other_person"
        question = None
        if intent == "symptom_report" and context.symptoms:
            if any(s.status in ("present", "other_person") for s in context.symptoms):
                question = next_question(context)
            session.pending_question = question.id if question else None
        follow_up = question.question if question else None

        # 3. Independent ML inference when appropriate (never fabricated by LLM).
        ml_outputs: list[MLPredictionEnvelope] = []
        present_cols = {
            s.dataset_column for s in session.clinical_context.symptoms if s.status == "present"
        }
        if question is None and intent == "symptom_report" and present_cols and self.ml_registry.symptom_bundle:
            _, manifest, _ = self.ml_registry.symptom_bundle
            vec = {col: (1 if col in present_cols else 0) for col in manifest.feature_names}
            env = self.ml_registry.predict_symptoms(vec, top_k=5)
            if env is not None:
                ml_outputs.append(env)
        if (
            question is None
            and intent == "symptom_report"
            and present_cols
            and not any(s.status in ("denied", "other_person") for s in context.symptoms)
            and len(context.description.split()) >= 4
            and self.ml_registry.text_bundle
        ):
            t_env = self.ml_registry.predict_text(context.description, top_k=3)
            if t_env is not None:
                ml_outputs.append(t_env)

        # 4. Prompt-injection-filtered knowledge retrieval.
        chunks, citations, rag_flags = self.retriever.retrieve(
            context.description if intent == "symptom_report" else redacted_user_msg, top_k=3
        )

        # 5. Hosted LLM synthesis if configured, else explicit deterministic fallback.
        llm_status = "unconfigured"
        llm_usage: dict[str, int] = {}
        llm_model_id: str | None = None
        turn_status: Literal["completed", "completed_without_llm", "llm_error_fallback"] = (
            "completed_without_llm"
        )
        draft_text: str

        if question is not None:
            llm_status = "not_needed_for_intake"
            draft_text = question.question
        elif self.llm_provider is not None and not injection_flags:
            messages = build_grounded_messages(
                session=session,
                user_message=redacted_user_msg,
                ml_outputs=ml_outputs,
                retrieved_chunks=chunks,
                follow_up_question=follow_up,
            )
            try:
                llm_resp = await self.llm_provider.generate(messages)
                draft_text = llm_resp.text
                llm_status = f"active:{llm_resp.provider_name}"
                llm_model_id = llm_resp.model_name
                llm_usage = llm_resp.usage
                turn_status = "completed"
            except LLMProviderError:
                llm_status = "error_fallback"
                turn_status = "llm_error_fallback"
                draft_text = _build_deterministic_fallback_text(
                    intent=intent,
                    session=session,
                    ml_outputs=ml_outputs,
                    citations=citations,
                    follow_up_question=follow_up,
                    llm_reason="error",
                )
        else:
            if injection_flags:
                llm_status = "skipped_prompt_injection_flag"
            draft_text = _build_deterministic_fallback_text(
                intent=intent,
                session=session,
                ml_outputs=ml_outputs,
                citations=citations,
                follow_up_question=follow_up,
                llm_reason="unconfigured",
            )

        # 6. Independent deterministic post-generation guardrails.
        guard = validate_response_text(draft_text, secrets_to_scrub=self._active_secrets())

        session.messages.append(
            StoredMessage(
                message_id=str(uuid.uuid4()),
                role="user",
                content=redacted_user_msg,
            )
        )
        session.messages.append(
            StoredMessage(
                message_id=response_id,
                role="assistant",
                content=guard.safe_text,
                status=turn_status,
            )
        )
        self.repository.save_session(session)

        return ChatTurnResult(
            response_id=response_id,
            session_id=session.session_id,
            status=turn_status,
            intent=intent,
            assistant_text=guard.safe_text,
            follow_up_question=follow_up,
            next_question=question,
            safety={
                "escalation_required": False,
                "severity_level": "none",
                "matched_categories": [],
                "negated_red_flags": emergency.negated_red_flags,
                "redaction_tags": redaction_tags,
                "input_flags": injection_flags + rag_flags,
                "guard_flags": guard.flags,
                "guard_passed": guard.passed,
                "disclaimer": INFORMATIONAL_DISCLAIMER,
            },
            extracted_symptoms=[
                s.model_dump(mode="json") for s in session.clinical_context.symptoms
            ],
            ml_outputs=ml_outputs,
            sources=citations,
            metadata={
                "conversation_engine": "advay",
                "llm_provider_status": llm_status,
                "llm_model": llm_model_id,
                "llm_usage": llm_usage,
                "knowledge_version": self.retriever.knowledge_version,
                "ml_models": self.ml_registry.metadata(),
                "unknown_fields": session.clinical_context.unknown_fields,
            },
        )

    async def stream_turn_events(
        self,
        *,
        session: SessionRecord,
        user_message: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield SSE-compatible events after full deterministic safety validation."""
        yield {"event": "stage", "data": {"stage": "screening_safety"}}
        result = await self.process_turn(session=session, user_message=user_message)
        yield {
            "event": "metadata",
            "data": result.model_dump(mode="json", exclude={"assistant_text"}),
        }
        # Chunk guarded text so clients never receive unvalidated tokens prior to guard check.
        words = result.assistant_text.split(" ")
        step = 6
        for idx in range(0, len(words), step):
            chunk = " ".join(words[idx : idx + step])
            if idx + step < len(words):
                chunk += " "
            yield {"event": "delta", "data": {"text": chunk}}
        yield {
            "event": "done",
            "data": {"response_id": result.response_id, "status": result.status},
        }
