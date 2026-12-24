# ADVAY Backend — Python + FastAPI
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ADVAY_HOST=0.0.0.0 \
    ADVAY_PORT=8000

WORKDIR /app

COPY pyproject.toml README.md ./
COPY advay ./advay
COPY datasets/manifests ./datasets/manifests
COPY knowledge_base/raw ./knowledge_base/raw
COPY docs ./docs
COPY artifacts_store ./artifacts_store

RUN pip install --no-cache-dir ".[api]" "httpx>=0.27,<1.0" "psycopg[binary]>=3.2,<4.0" "scikit-learn==1.9.1" "numpy==2.5.4" "joblib==1.6.0"

# Run as non-root user
RUN useradd --create-home advay && mkdir -p /app/data /app/knowledge_base/indexes /app/artifacts_store \
    && chown -R advay:advay /app
USER advay

EXPOSE 8000
CMD ["python", "-m", "advay.api"]
