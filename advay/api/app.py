"""FastAPI gateway preserving protected research endpoints and adding `/api/v1` chat."""

import hmac
import logging
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from advay.api.rate_limit import SlidingWindowRateLimiter
from advay.api.routes.chat import build_chat_router
from advay.conversation.provider.base import LanguageModelProvider
from advay.conversation.provider.factory import create_llm_provider_from_env
from advay.conversation_store.repository import SessionRepository
from advay.core import FeatureSpec, RunManifest, TaskType
from advay.intelligence.orchestrator import ConversationOrchestrator
from advay.knowledge.retriever import KnowledgeRetriever
from advay.ml.inference import ConversationalMLRegistry
from advay.nlp.extractor import SymptomExtractor
from advay.nlp.vocabulary import CanonicalSymptomVocabulary
from advay.safety import (
    ExperimentalPredictionEnvelope,
    InputQualityPolicyHook,
    wrap_experimental_prediction,
)

logger = logging.getLogger("advay.api")
_bearer_scheme = HTTPBearer(auto_error=False)
_STATIC_DIR = Path(__file__).resolve().parent / "static"


class EncounterPredictionRequest(BaseModel):
    """HTTP request payload for experimental research inference."""

    features: dict[str, Any]


class LoadedModelBundle:
    """In-memory container for a verified model pipeline and its metadata."""

    def __init__(
        self,
        pipeline: Any,
        manifest: RunManifest,
        sha256: str,
        feature_specs: list[FeatureSpec],
        evaluation_summary: dict[str, Any] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.manifest = manifest
        self.sha256 = sha256
        self.feature_specs = feature_specs
        self.evaluation_summary = evaluation_summary


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get("ADVAY_CORS_ORIGINS", "")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _build_default_orchestrator(
    *,
    artifact_root: Path,
    vocab_path: Path,
    knowledge_raw_dir: Path,
    knowledge_index_dir: Path,
    db_path: str | Path,
    llm_provider: LanguageModelProvider | None,
) -> tuple[SessionRepository, ConversationOrchestrator]:
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if database_url:
        from advay.conversation_store.postgres import PostgresSessionRepository

        repository: SessionRepository = PostgresSessionRepository(database_url)
    else:
        repository = SessionRepository(db_path=db_path)
    vocab = (
        CanonicalSymptomVocabulary.load_default(vocab_path)
        if vocab_path.is_file()
        else CanonicalSymptomVocabulary(dataset_columns=[])
    )
    extractor = SymptomExtractor(vocab)
    ml_registry = ConversationalMLRegistry(artifact_root=artifact_root)
    retriever = KnowledgeRetriever.from_directories(
        raw_dir=knowledge_raw_dir,
        index_dir=knowledge_index_dir,
    )
    orchestrator = ConversationOrchestrator(
        repository=repository,
        extractor=extractor,
        ml_registry=ml_registry,
        retriever=retriever,
        llm_provider=llm_provider,
    )
    return repository, orchestrator


def create_app(
    bundles: dict[TaskType, LoadedModelBundle] | None = None,
    api_token: str | None = None,
    *,
    repository: SessionRepository | None = None,
    orchestrator: ConversationOrchestrator | None = None,
    llm_provider: LanguageModelProvider | None = None,
    session_max_per_minute: int = 30,
    ip_max_per_minute: int = 60,
    artifact_root: Path | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    """Create FastAPI app with protected `/experimental/*` and session-scoped `/api/v1/*`."""
    app = FastAPI(
        title="ADVAY Conversational Health Intelligence",
        version="2.0.0-prototype",
        description=(
            "Experimental research prototype — NOT for clinical use. "
            "Protected research endpoints require ADVAY_API_TOKEN; chat uses per-session tokens."
        ),
    )

    cors_origins = _parse_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; connect-src 'self'; base-uri 'self'; frame-ancestors 'self'",
        )
        return response

    @app.exception_handler(Exception)
    async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        # Never expose stack traces, credentials, or internal file paths in API responses.
        logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, type(exc))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error. Please try again later."},
        )

    registry: dict[TaskType, LoadedModelBundle] = dict(bundles or {})
    policy_hook = InputQualityPolicyHook()
    configured_token = api_token if api_token is not None else os.environ.get("ADVAY_API_TOKEN")

    def require_auth(
        credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),  # noqa: B008
    ) -> None:
        if not configured_token:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="API access disabled: ADVAY_API_TOKEN is not configured.",
            )
        if credentials is None or not hmac.compare_digest(
            credentials.credentials, configured_token
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/", include_in_schema=False)
    def ui_index() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="UI assets not found.")
        return FileResponse(index_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "advay",
            "version": "2.0.0-prototype",
            "experimental_research_only": True,
            "auth_configured": bool(configured_token),
            "loaded_tasks": [t.value for t in registry],
        }

    @app.get("/experimental/models", dependencies=[Depends(require_auth)])
    def list_loaded_models() -> dict[str, Any]:
        models_out: dict[str, Any] = {}
        for task, bundle in registry.items():
            models_out[task.value] = {
                "run_id": bundle.manifest.run_id,
                "model_name": bundle.manifest.model_name,
                "artifact_sha256": bundle.sha256,
                "val_selection_metric": bundle.manifest.val_selection_metric,
                "val_selection_score": bundle.manifest.val_selection_score,
                "dataset_card": bundle.manifest.dataset_card.model_dump(mode="json"),
                "feature_specs": [spec.model_dump(mode="json") for spec in bundle.feature_specs],
                "evaluation_summary": bundle.evaluation_summary,
            }
        return {"experimental_research_only": True, "models": models_out}

    @app.post(
        "/experimental/predict/{task}",
        response_model=ExperimentalPredictionEnvelope,
        dependencies=[Depends(require_auth)],
    )
    def predict(
        task: TaskType, request: EncounterPredictionRequest
    ) -> ExperimentalPredictionEnvelope:
        bundle = registry.get(task)
        if bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"No verified artifact loaded for '{task.value}'.",
            )

        safety_res = policy_hook.evaluate(request.features, bundle.feature_specs)
        row = {spec.name: request.features.get(spec.name, None) for spec in bundle.feature_specs}
        x_df = pd.DataFrame([row])

        pred = int(bundle.pipeline.predict(x_df)[0])
        probs_arr = bundle.pipeline.predict_proba(x_df)[0]
        classes = list(bundle.pipeline.classes_)
        probs = {str(c): round(float(p), 6) for c, p in zip(classes, probs_arr, strict=True)}

        return wrap_experimental_prediction(
            task=task,
            model_name=bundle.manifest.model_name,
            run_id=bundle.manifest.run_id,
            artifact_sha256=bundle.sha256,
            prediction=pred,
            probabilities=probs,
            safety_result=safety_res,
        )

    if orchestrator is None or repository is None:
        resolved_artifacts = artifact_root or Path(
            os.environ.get("ADVAY_ARTIFACT_ROOT", "artifacts_store")
        )
        resolved_db = db_path or os.environ.get("ADVAY_SESSION_DB", "data/advay_sessions.db")
        resolved_llm = llm_provider if llm_provider is not None else create_llm_provider_from_env()
        repository, orchestrator = _build_default_orchestrator(
            artifact_root=resolved_artifacts,
            vocab_path=Path(
                os.environ.get(
                    "ADVAY_VOCAB_PATH",
                    "datasets/manifests/symptom_columns_raw.json",
                )
            ),
            knowledge_raw_dir=Path(
                os.environ.get("ADVAY_KNOWLEDGE_RAW_DIR", "knowledge_base/raw")
            ),
            knowledge_index_dir=Path(
                os.environ.get("ADVAY_KNOWLEDGE_INDEX_DIR", "knowledge_base/indexes")
            ),
            db_path=resolved_db,
            llm_provider=resolved_llm,
        )

    chat_router = build_chat_router(
        repository=repository,
        orchestrator=orchestrator,
        session_limiter=SlidingWindowRateLimiter(max_requests=session_max_per_minute),
        ip_limiter=SlidingWindowRateLimiter(max_requests=ip_max_per_minute),
    )
    app.include_router(chat_router)
    app.state.repository = repository
    app.state.orchestrator = orchestrator

    return app
