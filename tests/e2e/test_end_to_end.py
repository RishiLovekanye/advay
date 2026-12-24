"""End-to-end reproducibility, evaluation, explainability, and artifact isolation tests."""

from pathlib import Path

from advay.artifacts import load_model_artifact
from advay.core import AdvayConfig, TaskType
from advay.evaluation import (
    evaluate_acuity_model,
    evaluate_deterioration_model,
    generate_model_card_markdown,
    save_evaluation_bundle,
)
from advay.explainability import compute_permutation_importance
from advay.ingestion import (
    generate_synthetic_acuity_dataset,
    generate_synthetic_deterioration_dataset,
)
from advay.training import (
    select_best_model_on_validation,
    train_acuity_model,
    train_deterioration_model,
)


def test_independent_acuity_and_deterioration_e2e_reproducibility(tmp_path: Path) -> None:
    acuity_df, acuity_card, acuity_schema = generate_synthetic_acuity_dataset(
        n_encounters=300, seed=42
    )
    det_df, det_card, det_schema = generate_synthetic_deterioration_dataset(
        n_encounters=300, seed=42
    )

    cfg = AdvayConfig(seed=42, artifact_root=tmp_path)

    ac_res_1 = train_acuity_model(
        acuity_df, acuity_card, acuity_schema, config=cfg, run_id="acuity-01"
    )
    ac_res_2 = train_acuity_model(
        acuity_df, acuity_card, acuity_schema, config=cfg, run_id="acuity-02"
    )

    ac_rep_1 = evaluate_acuity_model(
        ac_res_1.pipeline, ac_res_1.splits.test, ac_res_1.feature_specs, run_id="acuity-01"
    )
    ac_rep_2 = evaluate_acuity_model(
        ac_res_2.pipeline, ac_res_2.splits.test, ac_res_2.feature_specs, run_id="acuity-02"
    )
    assert ac_rep_1.macro_f1 == ac_rep_2.macro_f1
    assert ac_rep_1.accuracy == ac_rep_2.accuracy

    ac_card_md = generate_model_card_markdown(ac_rep_1, ac_res_1.manifest)
    rep_path, card_path = save_evaluation_bundle(
        ac_res_1.artifact_record.artifact_dir, ac_rep_1, ac_card_md
    )
    assert rep_path.is_file() and card_path.is_file()
    assert "EXPERIMENTAL RESEARCH OUTPUT ONLY" in card_path.read_text(encoding="utf-8")

    # Deterioration independent pipeline
    det_res = train_deterioration_model(det_df, det_card, det_schema, config=cfg, run_id="det-01")
    det_rep = evaluate_deterioration_model(
        det_res.pipeline, det_res.splits.test, det_res.feature_specs, run_id="det-01"
    )
    assert det_rep.auroc is not None
    det_card_md = generate_model_card_markdown(det_rep, det_res.manifest)
    save_evaluation_bundle(det_res.artifact_record.artifact_dir, det_rep, det_card_md)

    # Verify artifact isolation & SHA-256 verified reload
    assert (tmp_path / TaskType.ACUITY.value / "acuity-01" / "model.joblib").is_file()
    assert (tmp_path / TaskType.DETERIORATION.value / "det-01" / "model.joblib").is_file()
    _, reloaded_manifest, _ = load_model_artifact(
        det_res.artifact_record.artifact_dir, expected_root=tmp_path
    )
    assert reloaded_manifest.task == TaskType.DETERIORATION

    # Explainability with provenance mapping
    imp = compute_permutation_importance(
        det_res.pipeline,
        det_res.splits.test,
        det_res.splits.test["deterioration_24h"].to_numpy(),
        det_res.feature_specs,
        scoring="roc_auc",
        seed=42,
        n_repeats=3,
    )
    assert len(imp) == len(det_res.feature_specs)
    assert all(entry.provenance for entry in imp)

    # Validation selection & rich evaluation fields
    best = select_best_model_on_validation([ac_res_1, ac_res_2])
    assert best.manifest.val_selection_score is not None
    assert ac_rep_1.per_class_metrics
    assert ac_rep_1.class_distribution
    assert det_rep.subgroup_metrics

    # Single-class eval split must omit calibration metrics and emit a warning
    single_class_test = det_res.splits.test[det_res.splits.test["deterioration_24h"] == 0].copy()
    if len(single_class_test) >= 2:
        sc_rep = evaluate_deterioration_model(
            det_res.pipeline,
            single_class_test,
            det_res.feature_specs,
            run_id="det-single-class",
            split_name="test",
        )
        assert sc_rep.brier_score is None
        assert sc_rep.expected_calibration_error is None
        assert any("only one class" in w.lower() for w in sc_rep.evaluation_warnings)
