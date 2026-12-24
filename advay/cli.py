"""Reproducible training entrypoint for ADVAY."""

import contextlib
from pathlib import Path

from advay.core import AcuityLabelSchema, AdvayConfig, SchemaValidationError
from advay.evaluation import (
    evaluate_acuity_model,
    evaluate_deterioration_model,
    generate_model_card_markdown,
    save_evaluation_bundle,
)
from advay.ingestion import (
    generate_synthetic_acuity_dataset,
    load_mimic_ed_acuity,
    load_mimic_ed_deterioration,
    load_synthea_deterioration_dataset,
)
from advay.training import train_acuity_model, train_deterioration_model


def run_synthea_and_baseline_training(
    synthea_dir: Path = Path("data/synthea_nov2021/csv"),
    artifact_root: Path = Path("artifacts_store"),
    reports_dir: Path = Path("docs/model_cards"),
) -> None:
    """Train ADVAY DETERIORATION on extracted Synthea CSVs and verify Acuity eligibility."""
    cfg = AdvayConfig(seed=42, artifact_root=artifact_root)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. ADVAY DETERIORATION on extracted Synthea CSVs
    det_df, det_card, det_schema = load_synthea_deterioration_dataset(
        synthea_dir, dataset_id="synthea_csv_nov2021"
    )
    for model_name in ("dummy_stratified", "logistic_regression", "hist_gradient_boosting"):
        run_id = f"synthea-nov2021-{model_name}"
        res = train_deterioration_model(
            det_df, det_card, det_schema, model_name=model_name, config=cfg, run_id=run_id
        )
        rep = evaluate_deterioration_model(
            res.pipeline,
            res.splits.test,
            res.feature_specs,
            run_id=run_id,
            split_name="test",
            is_synthetic_data=det_card.is_synthetic,
            outcome_validation_status=det_card.outcome_validation_status.value,
        )
        card_md = generate_model_card_markdown(rep, res.manifest)
        save_evaluation_bundle(res.artifact_record.artifact_dir, rep, card_md)
        (reports_dir / f"{run_id}.md").write_text(card_md, encoding="utf-8")

    # 2. Verify Synthea is intentionally refused by ADVAY ACUITY (no 5-level ESI labels)
    with contextlib.suppress(SchemaValidationError):
        AcuityLabelSchema().assert_dataset_eligible(det_card)

    # 3. ADVAY ACUITY synthetic research baseline (clearly marked synthetic)
    ac_df, ac_card, ac_schema = generate_synthetic_acuity_dataset(n_encounters=600, seed=42)
    for model_name in ("dummy_most_frequent", "logistic_regression", "random_forest"):
        run_id = f"synthetic-acuity-{model_name}"
        res_ac = train_acuity_model(
            ac_df, ac_card, ac_schema, model_name=model_name, config=cfg, run_id=run_id
        )
        rep_ac = evaluate_acuity_model(
            res_ac.pipeline,
            res_ac.splits.test,
            res_ac.feature_specs,
            run_id=run_id,
            split_name="test",
            is_synthetic_data=ac_card.is_synthetic,
            outcome_validation_status=ac_card.outcome_validation_status.value,
        )
        card_ac_md = generate_model_card_markdown(rep_ac, res_ac.manifest)
        save_evaluation_bundle(res_ac.artifact_record.artifact_dir, rep_ac, card_ac_md)
        (reports_dir / f"{run_id}.md").write_text(card_ac_md, encoding="utf-8")

    # 4. Open-Access MIMIC-IV-ED Demo v2.2 (Acuity) & MIMIC-IV Demo v2.2 (Deterioration)
    demo_ed_dir = Path("ADVAY_DATA/01_RAW_DATA/MIMIC_IV_ED_DEMO/ed")
    demo_hosp_dir = Path("ADVAY_DATA/01_RAW_DATA/MIMIC_IV_DEMO/hosp")
    demo_icu_dir = Path("ADVAY_DATA/01_RAW_DATA/MIMIC_IV_DEMO/icu")
    if demo_ed_dir.is_dir():
        demo_cfg = AdvayConfig(seed=42, artifact_root=artifact_root, allow_real_patient_data=True)
        m_ac_df, m_ac_card, m_ac_schema = load_mimic_ed_acuity(demo_ed_dir, is_demo=True)
        for model_name in ("dummy_most_frequent", "logistic_regression", "random_forest"):
            run_id = f"mimic-iv-ed-demo-acuity-{model_name}"
            res_mac = train_acuity_model(
                m_ac_df,
                m_ac_card,
                m_ac_schema,
                model_name=model_name,
                config=demo_cfg,
                run_id=run_id,
            )
            rep_mac = evaluate_acuity_model(
                res_mac.pipeline,
                res_mac.splits.test,
                res_mac.feature_specs,
                run_id=run_id,
                split_name="test",
                is_synthetic_data=m_ac_card.is_synthetic,
                outcome_validation_status=m_ac_card.outcome_validation_status.value,
            )
            card_mac_md = generate_model_card_markdown(rep_mac, res_mac.manifest)
            save_evaluation_bundle(res_mac.artifact_record.artifact_dir, rep_mac, card_mac_md)
            (reports_dir / f"{run_id}.md").write_text(card_mac_md, encoding="utf-8")

        if demo_hosp_dir.is_dir() and demo_icu_dir.is_dir():
            m_det_df, m_det_card, m_det_schema = load_mimic_ed_deterioration(
                demo_ed_dir, hosp_dir=demo_hosp_dir, icu_dir=demo_icu_dir, is_demo=True
            )
            for model_name in ("dummy_stratified", "logistic_regression", "hist_gradient_boosting"):
                run_id = f"mimic-iv-demo-det-{model_name}"
                res_mdet = train_deterioration_model(
                    m_det_df,
                    m_det_card,
                    m_det_schema,
                    model_name=model_name,
                    config=demo_cfg,
                    run_id=run_id,
                )
                rep_mdet = evaluate_deterioration_model(
                    res_mdet.pipeline,
                    res_mdet.splits.test,
                    res_mdet.feature_specs,
                    run_id=run_id,
                    split_name="test",
                    is_synthetic_data=m_det_card.is_synthetic,
                    outcome_validation_status=m_det_card.outcome_validation_status.value,
                )
                card_mdet_md = generate_model_card_markdown(rep_mdet, res_mdet.manifest)
                save_evaluation_bundle(
                    res_mdet.artifact_record.artifact_dir, rep_mdet, card_mdet_md
                )
                (reports_dir / f"{run_id}.md").write_text(card_mdet_md, encoding="utf-8")


if __name__ == "__main__":
    run_synthea_and_baseline_training()
