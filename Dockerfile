# syntax=docker/dockerfile:1.7
FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM node:22-slim AS frontend
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend ./
RUN npm run build

FROM base AS deps
COPY requirements.lock ./
RUN pip install --prefix=/install -r requirements.lock

FROM base AS runtime
COPY --from=deps /install /usr/local
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY --from=frontend /web/dist ./frontend/dist
RUN pip install --no-deps . \
 && useradd --create-home --uid 10001 app \
 && mkdir -p /app/artifacts/models /app/logs /app/reports /app/data \
 && chown -R app:app /app
USER app
ENV CREDIT_RISK_CONFIG=/app/configs/config.yaml FRONTEND_DIST=/app/frontend/dist LOG_FORMAT=json WEB_CONCURRENCY=2
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready').status==200 else 1)"
# Models, data and logs are mounted as volumes (see docker-compose.yml); the image holds code only.
CMD ["sh", "-c", "uvicorn credit_risk.api.app:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY} --proxy-headers --no-server-header"]
