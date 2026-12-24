"""Contract tests for independent Acuity and Deterioration label schemas."""

import pytest

from advay.core import (
    AcuityLabelSchema,
    DatasetCard,
    DeteriorationLabelSchema,
    SchemaValidationError,
)


def test_acuity_schema_requires_esi_support() -> None:
    card = DatasetCard(
        dataset_id="no_esi",
        dataset_version="1.0",
        is_synthetic=True,
        license_name="MIT",
        documentation_uri="docs/datasets/synthetic.md",
        supports_five_level_esi=False,
    )
    schema = AcuityLabelSchema()
    with pytest.raises(SchemaValidationError, match="5-level ESI"):
        schema.assert_dataset_eligible(card)


def test_deterioration_schema_requires_24h_support() -> None:
    card = DatasetCard(
        dataset_id="no_det",
        dataset_version="1.0",
        is_synthetic=True,
        license_name="MIT",
        documentation_uri="docs/datasets/synthetic.md",
        supports_24h_deterioration=False,
    )
    schema = DeteriorationLabelSchema()
    with pytest.raises(SchemaValidationError, match="24h deterioration"):
        schema.assert_dataset_eligible(card)
