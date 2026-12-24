"""Local development launcher for ADVAY Conversational Health Intelligence 2.0."""

import os
from pathlib import Path

import uvicorn

from advay.api.app import create_app
from advay.api.loader import load_default_bundles


def main() -> None:
    artifact_root = Path(os.environ.get("ADVAY_ARTIFACT_ROOT", "artifacts_store"))
    bundles = load_default_bundles(artifact_root=artifact_root)
    if not os.environ.get("ADVAY_API_TOKEN"):
        print(
            "[ADVAY] Notice: ADVAY_API_TOKEN is not set. Protected /experimental/* endpoints "
            "return 403; /api/v1/* chat uses per-session tokens."
        )
    app = create_app(bundles=bundles, artifact_root=artifact_root)
    host = os.environ.get("ADVAY_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT") or os.environ.get("ADVAY_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
