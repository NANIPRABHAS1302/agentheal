FROM node:22-alpine AS dashboard-builder
WORKDIR /build/dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --upgrade pip && pip install .
COPY --from=dashboard-builder /build/dashboard/dist ./dashboard/dist

RUN useradd --create-home --shell /bin/bash agentheal && \
    mkdir -p /data && \
    chown -R agentheal:agentheal /app /data

USER agentheal
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["agentheal", "serve", "--host", "0.0.0.0", "--port", "8000", "--db", "/data/agentheal.sqlite3"]
