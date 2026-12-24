"""Configuration and reproducible run-manifest contracts."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from advay.core.schemas import DatasetCard
from advay.core.types import SplitStrategy, TaskType


class AdvayConfig(BaseModel):
    """Top-level configuration for ADVAY experiments."""

    seed: int = 42
    allow_real_patient_data: bool = False
    artifact_root: Path = Path("artifacts_store")
    split_strategy: SplitStrategy = SplitStrategy.PATIENT_GROUP
    val_size: float = Field(default=0.15, gt=0.0, lt=0.5)
    test_size: float = Field(default=0.20, gt=0.0, lt=0.5)
    calibrate_probabilities: bool = True

    def config_hash(self) -> str:
        payload = self.model_dump(mode="json")
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


class RunManifest(BaseModel):
    """Immutable metadata record for a reproducible training run."""

    run_id: str
    task: TaskType
    model_name: str
    seed: int
    config_hash: str
    dataset_card: DatasetCard
    feature_names: list[str]
    split_strategy: SplitStrategy
    train_count: int
    val_count: int
    test_count: int
    temporal_dropped_encounters: int = 0
    val_selection_metric: str | None = None
    val_selection_score: float | None = None
    package_versions: dict[str, str]
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
