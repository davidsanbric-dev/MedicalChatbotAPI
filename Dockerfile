FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Build tools for any dependency without a prebuilt wheel; curl for the compose healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

# uv from its official image, at a fixed version: no download script that can fail silently
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /usr/local/bin/

# Dependencies first, from the lockfile only: this layer is reused until they change
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Then the code, and the project itself (it installs editable, so it needs its code)
COPY . .
RUN uv sync --frozen --no-dev

# Port uvicorn binds; override with API_PORT (on the VPS or in compose)
ENV API_PORT=8000
EXPOSE ${API_PORT}

# Shell form so ${API_PORT} expands at runtime; exec so uvicorn receives SIGTERM directly
CMD ["sh", "-c", "exec uv run --no-dev uvicorn app.main:app --host 0.0.0.0 --port ${API_PORT:-8000}"]
