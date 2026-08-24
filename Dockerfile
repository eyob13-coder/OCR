FROM python:3.12-slim

# Tesseract with the Amharic language pack for the v1 OCR engine.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-amh \
        tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .[api]

RUN useradd --create-home appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app
USER appuser

ENV EOTC_OCR_DATABASE_URL=sqlite:////app/data/eotc_ocr.db

EXPOSE 8000
CMD ["sh", "-c", "uvicorn eotc_ocr.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
