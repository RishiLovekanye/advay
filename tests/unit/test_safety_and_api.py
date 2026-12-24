"""Unit tests for safety boundaries, placeholder hooks, and FastAPI stub."""

from pathlib import Path

from fastapi.testclient import TestClient

from advay.api import LoadedModelBundle, create_app
from advay.core import AdvayConfig, TaskType
from advay.ingestion import generate_synthetic_deterioration_dataset
from advay.safety import InputQualityPolicyHook, wrap_experimental_prediction
from advay.training import train_deterioration_model


def test_input_quality_policy_hook_flags_bounds_and_missingness() -> None:
    _, _, schema = generate_synthetic_deterioration_dataset(n_encounters=20, seed=1)
    specs = schema.allowed_for_task(TaskType.DETERIORATION, {f.name for f in schema.features})
    hook = InputQualityPolicyHook(max_missing_fraction=0.3)

    res_bad = hook.evaluate({"heart_rate": 999.0}, specs)
    assert not res_bad.passed
    assert res_bad.requires_human_review is True
    assert "out_of_physical_bounds:heart_rate" in res_bad.flags
    assert any(f.startswith("high_missingness:") for f in res_bad.flags)


def test_experimental_envelope_enforces_oversight_and_disclaimer() -> None:
    env = wrap_experimental_prediction(
        task=TaskType.ACUITY,
        model_name="logistic_regression",
        run_id="r1",
        artifact_sha256="abc123",
        prediction=3,
        probabilities={"1": 0.05, "2": 0.15, "3": 0.6, "4": 0.15, "5": 0.05},
    )
    assert env.is_experimental_research_output is True
    assert env.requires_human_oversight is True
    assert "NOT a medical recommendation" in env.disclaimer


def test_fastapi_stub_health_and_experimental_predict(tmp_path: Path) -> None:
    df, card, schema = generate_synthetic_deterioration_dataset(n_encounters=160, seed=9)
    cfg = AdvayConfig(seed=9, artifact_root=tmp_path)
    res = train_deterioration_model(df, card, schema, config=cfg, run_id="api-det-01")

    bundle = LoadedModelBundle(
        pipeline=res.pipeline,
        manifest=res.manifest,
        sha256=res.artifact_record.sha256,
        feature_specs=res.feature_specs,
    )
    # Unconfigured token must fail closed with 403
    unauth_app = create_app(bundles={TaskType.DETERIORATION: bundle})
    unauth_client = TestClient(unauth_app)
    no_cfg_resp = unauth_client.post(
        "/experimental/predict/deterioration",
        json={"features": {"age_years": 62, "heart_rate": 108, "systolic_bp": 102}},
    )
    assert no_cfg_resp.status_code == 403

    app = create_app(bundles={TaskType.DETERIORATION: bundle}, api_token="test-token")
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["experimental_research_only"] is True

    # Missing or invalid Bearer token must return 401
    missing_auth = client.post(
        "/experimental/predict/deterioration",
        json={"features": {"age_years": 62, "heart_rate": 108, "systolic_bp": 102}},
    )
    assert missing_auth.status_code == 401

    wrong_auth = client.post(
        "/experimental/predict/deterioration",
        headers={"Authorization": "Bearer wrong-token"},
        json={"features": {"age_years": 62, "heart_rate": 108, "systolic_bp": 102}},
    )
    assert wrong_auth.status_code == 401

    pred_resp = client.post(
        "/experimental/predict/deterioration",
        headers={"Authorization": "Bearer test-token"},
        json={"features": {"age_years": 62, "heart_rate": 108, "systolic_bp": 102}},
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["is_experimental_research_output"] is True
    assert body["requires_human_oversight"] is True
    assert body["artifact_sha256"] == res.artifact_record.sha256

    unloaded = client.post(
        "/experimental/predict/acuity",
        headers={"Authorization": "Bearer test-token"},
        json={"features": {}},
    )
    assert unloaded.status_code == 503

    # UI index & static security headers
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "EXPERIMENTAL RESEARCH PROTOTYPE" in ui_resp.text
    assert ui_resp.headers.get("x-content-type-options") == "nosniff"
    assert ui_resp.headers.get("x-frame-options") == "SAMEORIGIN"

    # /experimental/models requires Bearer auth and returns loaded metadata
    assert client.get("/experimental/models").status_code == 401
    models_resp = client.get(
        "/experimental/models",
        headers={"Authorization": "Bearer test-token"},
    )
    assert models_resp.status_code == 200
    assert "deterioration" in models_resp.json()["models"]


def test_load_default_bundles_picks_verified_artifact(tmp_path: Path) -> None:
    from advay.api import load_default_bundles

    df, card, schema = generate_synthetic_deterioration_dataset(n_encounters=160, seed=11)
    cfg = AdvayConfig(seed=11, artifact_root=tmp_path)
    res = train_deterioration_model(df, card, schema, config=cfg, run_id="loader-det-01")
    bundles = load_default_bundles(artifact_root=tmp_path)
    assert TaskType.DETERIORATION in bundles
    assert bundles[TaskType.DETERIORATION].manifest.run_id == res.manifest.run_id
