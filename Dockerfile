# syntax=docker/dockerfile:1
# ---- build: install pinned deps into a venv --------------------------------
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
COPY requirements.lock .
RUN pip install -r requirements.lock
COPY pyproject.toml .
COPY src/ ./src/
RUN pip install --no-deps .

# ---- runtime: slim image, non-root user ------------------------------------
FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080
COPY --from=build /opt/venv /opt/venv
RUN useradd --create-home --uid 10001 app
USER app
WORKDIR /home/app
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8080\")}/healthz', timeout=4)"

# Secrets (OPENAI_API_KEY, FINANCIAL_MODELING_PREP_API_KEY, API_KEYS) come from
# the platform's secret manager at runtime, never from the image.
# One worker: jobs live in process memory (see jobs.py). Scale with instances
# only after moving the job store to Redis/Firestore/DynamoDB.
CMD ["sh", "-c", "exec uvicorn financial_analyzer.api:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
