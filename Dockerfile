# The bitrl-rest-api server: FastAPI and the Gymnasium environments, on port 8001

# Build the environment: swig and a compiler build Box2D, for LunarLander
FROM python:3.12-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

RUN apt-get update && apt-get install -y --no-install-recommends build-essential swig && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --frozen --no-dev --no-install-project

# The server, with the environment only
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY . /app

ARG VERSION=dev
LABEL org.opencontainers.image.title="bitrl-rest-api" \
      org.opencontainers.image.description="A REST API for reinforcement learning environments" \
      org.opencontainers.image.source="https://github.com/pockerman/bitrl-rest-api" \
      org.opencontainers.image.version="${VERSION}"

EXPOSE 8001

CMD ["fastapi", "run", "main.py", "--host", "0.0.0.0", "--port", "8001"]
