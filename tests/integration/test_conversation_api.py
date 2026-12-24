"""Integration tests for session-scoped `/api/v1` chat, streaming, isolation, and rate limits."""

from pathlib import Path

from fastapi.testclient import TestClient

from advay.api.app import create_app
from advay.conversation_store import SessionRepository
from advay.intelligence import ConversationOrchestrator
from advay.knowledge import KnowledgeRetriever, TfidfCosineIndex
from advay.ml.inference import ConversationalMLRegistry
from advay.nlp import CanonicalSymptomVocabulary, SymptomExtractor


def _build_test_client(
    tmp_path: Path,
    *,
    session_max_per_minute: int = 30,
    api_token: str = "research-secret-token",
) -> TestClient:
    repo = SessionRepository(db_path=":memory:")
    vocab = CanonicalSymptomVocabulary(dataset_columns=["headache", "fever"])
    extractor = SymptomExtractor(vocab)
    registry = ConversationalMLRegistry(artifact_root=tmp_path / "no_artifacts")
    retriever = KnowledgeRetriever(TfidfCosineIndex([]), knowledge_version="empty-test")
    orchestrator = ConversationOrchestrator(
        repository=repo,
        extractor=extractor,
        ml_registry=registry,
        retriever=retriever,
        llm_provider=None,
    )
    app = create_app(
        bundles={},
        api_token=api_token,
        repository=repo,
        orchestrator=orchestrator,
        session_max_per_minute=session_max_per_minute,
    )
    return TestClient(app)


def test_session_isolation_crud_and_experimental_separation(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # Create two separate sessions
    s1 = client.post("/api/v1/sessions", json={"title": "User One"}).json()
    s2 = client.post("/api/v1/sessions", json={"title": "User Two"}).json()
    assert s1["owner_token"] != s2["owner_token"]
    assert s1["owner_token"] != "research-secret-token"

    # Missing token -> 401
    assert client.get(f"/api/v1/sessions/{s1['session_id']}").status_code == 401
    # Wrong owner token -> 403
    wrong = client.get(
        f"/api/v1/sessions/{s1['session_id']}",
        headers={"Authorization": f"Bearer {s2['owner_token']}"},
    )
    assert wrong.status_code == 403
    # Non-existent session -> uniform 403 (prevents ID enumeration)
    missing = client.get(
        "/api/v1/sessions/does-not-exist",
        headers={"Authorization": f"Bearer {s1['owner_token']}"},
    )
    assert missing.status_code == 403

    # Session owner token CANNOT access protected /experimental/models
    exp_resp = client.get(
        "/experimental/models",
        headers={"Authorization": f"Bearer {s1['owner_token']}"},
    )
    assert exp_resp.status_code == 401

    # Owner rename & delete
    renamed = client.patch(
        f"/api/v1/sessions/{s1['session_id']}",
        json={"title": "Renamed"},
        headers={"Authorization": f"Bearer {s1['owner_token']}"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed"

    deleted = client.delete(
        f"/api/v1/sessions/{s1['session_id']}",
        headers={"Authorization": f"Bearer {s1['owner_token']}"},
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_chat_flow_negation_followup_emergency_stream_and_security_headers(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    sess = client.post("/api/v1/sessions", json={}).json()
    headers = {"Authorization": f"Bearer {sess['owner_token']}"}

    # Symptom report with negation and missing duration
    r1 = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"session_id": sess["session_id"], "message": "I have a headache but no fever."},
    )
    assert r1.status_code == 200
    assert "content-security-policy" in r1.headers
    assert r1.headers.get("referrer-policy") == "no-referrer"
    d1 = r1.json()
    assert d1["status"] == "completed_without_llm"
    assert d1["follow_up_question"] is not None
    statuses = {s["dataset_column"]: s["status"] for s in d1["extracted_symptoms"]}
    assert statuses["headache"] == "present"
    assert statuses["fever"] == "denied"

    # Emergency short-circuit
    r2 = client.post(
        "/api/v1/chat",
        headers=headers,
        json={
            "session_id": sess["session_id"],
            "message": "I have severe chest pain and I can't breathe.",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "emergency_escalated"
    assert d2["safety"]["escalation_required"] is True
    assert d2["metadata"]["llm_provider_status"] == "bypassed_for_emergency_safety"

    # SSE stream over POST
    r3 = client.post(
        "/api/v1/chat/stream",
        headers=headers,
        json={"session_id": sess["session_id"], "message": "Hello"},
    )
    assert r3.status_code == 200
    assert "text/event-stream" in r3.headers["content-type"]
    assert "event: stage" in r3.text
    assert "event: metadata" in r3.text
    assert "event: delta" in r3.text
    assert "event: done" in r3.text

    # Feedback endpoint
    fb = client.post(
        "/api/v1/feedback",
        headers=headers,
        json={
            "session_id": sess["session_id"],
            "response_id": d1["response_id"],
            "rating": "helpful",
            "comment": "Clear response, email me at test@example.com",
        },
    )
    assert fb.status_code == 200
    assert fb.json()["recorded"] is True


def test_chat_rate_limiting(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, session_max_per_minute=2)
    sess = client.post("/api/v1/sessions", json={}).json()
    headers = {"Authorization": f"Bearer {sess['owner_token']}"}
    body = {"session_id": sess["session_id"], "message": "Hello"}

    assert client.post("/api/v1/chat", headers=headers, json=body).status_code == 200
    assert client.post("/api/v1/chat", headers=headers, json=body).status_code == 200
    assert client.post("/api/v1/chat", headers=headers, json=body).status_code == 429
