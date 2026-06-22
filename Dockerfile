# Ethiopian Orthodox OCR API
# Multi-stage Docker build for the FastAPI OCR microservice.
# Build:   docker build -t eotc-ocr-api .
# Run:     docker run -p 8000:8000 eotc-ocr-api

# Stage 1: dependency installation
FROM python:3.12-slim AS deps

WORKDIR /build

# System deps for Pillow and asyncpg
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    libjpeg62-turbo-dev \
    zlib1g-dev \
    libpq-dev && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[api]"

# Stage 2: runtime image
FROM python:3.12-slim AS runtime

# Minimal runtime libs
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libjpeg62-turbo \
    libpq5 && \
    rm -rf /var/lib/apt/lists/*

# Non-root user for security
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --create-home appuser

WORKDIR /app

# Copy installed packages from deps stage
COPY --from=deps /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=deps /usr/local/bin /usr/local/bin

# Copy application source
COPY src/ ./src/
COPY synthetic/fonts/ ./synthetic/fonts/
COPY synthetic/symbol_sets/ ./synthetic/symbol_sets/
COPY synthetic/corpora/ ./synthetic/corpora/
COPY configs/ ./configs/

# Set Python path so both src/eotc_ocr and src/api are importable
ENV PYTHONPATH="/app/src"
ENV EOTC_DB_ENABLED="false"
ENV EOTC_LOG_LEVEL="INFO"

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["gunicorn", "api.main:app", "--workers", "4", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000", "--timeout", "120"]
