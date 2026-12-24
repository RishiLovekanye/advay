"""Deployment contracts."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "name", ["index.html", "static/app.js", "static/styles.css"]
)
def test_vercel_frontend_matches_backend_ui(name):
    source = ROOT / "advay/api/static" / Path(name).name
    assert (ROOT / "frontend" / name).read_text() == source.read_text()
