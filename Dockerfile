# Catalog API image (SQLModel + FastAPI). Weights/training deps are not included.
# Connection strings come from the environment (see `.env.example`).

FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app \
    DATABASE_ENABLED=true \
    DATABASE_LOAD_DOTENV=false

# Catalog API runtime only — keep the image free of torch/MLflow.
RUN uv pip install --system --no-cache \
    "fastapi>=0.115" \
    "uvicorn[standard]>=0.30" \
    "sqlmodel>=0.0.22" \
    "psycopg[binary]>=3.2.0" \
    "pyyaml>=6.0"

COPY api/ /app/api/
COPY models/__init__.py /app/models/__init__.py
COPY models/db/ /app/models/db/
COPY configs/database.yml /app/configs/database.yml

RUN useradd --system --uid 10001 --home /app --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
