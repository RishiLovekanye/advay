"""Versioned Joblib artifact store with SHA-256 and HMAC-SHA256 verification.

SECURITY NOTE: Joblib deserialization (`joblib.load`) executes pickle opcodes and
must be treated as loading trusted executable code. A SHA-256 checksum alone only
detects accidental corruption; use HMAC-SHA256 (`signing_key`) to verify
authenticity from a trusted keyholder before deserializing.
"""

import hashlib
import hmac
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from pydantic import BaseModel, Field

from advay.core import ArtifactIntegrityError, RunManifest, TaskType


class ArtifactRecord(BaseModel):
    """Metadata describing a persisted model artifact bundle."""

    task: TaskType
    run_id: str
    model_name: str
    artifact_dir: Path
    model_path: Path
    manifest_path: Path
    sha256: str
    signed: bool = False
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_hmac_sha256(file_path: Path, signing_key: bytes) -> str:
    """Compute hex HMAC-SHA256 signature of a file for authenticity verification."""
    mac = hmac.new(signing_key, digestmod=hashlib.sha256)
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            mac.update(chunk)
    return mac.hexdigest()


def _resolve_signing_key(signing_key: bytes | None) -> bytes | None:
    if signing_key is not None:
        return signing_key
    env_key = os.environ.get("ADVAY_ARTIFACT_SIGNING_KEY")
    return env_key.encode("utf-8") if env_key else None


def save_model_artifact(
    artifact_root: Path,
    task: TaskType,
    run_id: str,
    model_obj: Any,
    manifest: RunManifest,
    signing_key: bytes | None = None,
) -> ArtifactRecord:
    """Serialize a trained model pipeline alongside its RunManifest, SHA-256, and optional HMAC."""
    artifact_dir = artifact_root / task.value / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifact_dir / "model.joblib"
    manifest_path = artifact_dir / "manifest.json"
    checksums_path = artifact_dir / "checksums.json"

    joblib.dump(model_obj, model_path)
    sha256 = compute_sha256(model_path)

    key = _resolve_signing_key(signing_key)
    checksum_payload: dict[str, Any] = {"model.joblib": sha256}
    signed = False
    if key is not None:
        checksum_payload["hmac_sha256"] = compute_hmac_sha256(model_path, key)
        signed = True

    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    checksums_path.write_text(json.dumps(checksum_payload, indent=2), encoding="utf-8")

    return ArtifactRecord(
        task=task,
        run_id=run_id,
        model_name=manifest.model_name,
        artifact_dir=artifact_dir,
        model_path=model_path,
        manifest_path=manifest_path,
        sha256=sha256,
        signed=signed,
    )


def load_model_artifact(
    artifact_dir: Path,
    expected_root: Path | None = None,
    signing_key: bytes | None = None,
    require_signature: bool = False,
) -> tuple[Any, RunManifest, str]:
    """Verify path boundaries, SHA-256, and optional HMAC-SHA256 before joblib.load."""
    resolved_dir = artifact_dir.resolve()
    if expected_root is not None:
        resolved_root = expected_root.resolve()
        if not resolved_dir.is_relative_to(resolved_root):
            raise ArtifactIntegrityError(
                f"Artifact path '{resolved_dir}' is outside expected root '{resolved_root}'."
            )

    model_path = resolved_dir / "model.joblib"
    manifest_path = resolved_dir / "manifest.json"
    checksums_path = resolved_dir / "checksums.json"

    for p in (model_path, manifest_path, checksums_path):
        if not p.is_file():
            raise ArtifactIntegrityError(f"Missing required artifact file: '{p.name}'.")

    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    expected_sha = checksums.get("model.joblib")
    actual_sha = compute_sha256(model_path)
    if not expected_sha or not hmac.compare_digest(actual_sha, str(expected_sha)):
        raise ArtifactIntegrityError(
            "Artifact SHA-256 verification failed; refusing unsafe deserialization."
        )

    key = _resolve_signing_key(signing_key)
    expected_hmac = checksums.get("hmac_sha256")
    if require_signature and (key is None or not expected_hmac):
        raise ArtifactIntegrityError(
            "Artifact HMAC signature is required for authenticity verification."
        )
    if key is not None and expected_hmac is not None:
        actual_hmac = compute_hmac_sha256(model_path, key)
        if not hmac.compare_digest(actual_hmac, str(expected_hmac)):
            raise ArtifactIntegrityError(
                "Artifact HMAC-SHA256 signature verification failed; refusing deserialization."
            )

    manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    model_obj = joblib.load(model_path)
    return model_obj, manifest, actual_sha
