# EOTC OCR API

Self-service OCR REST API for Ethiopic/Amharic document images.
Users sign up, receive an API key, and POST images for text recognition.

## Run locally

```powershell
pip install -e ".[api]"
# Optional: install Tesseract + Amharic pack (https://github.com/UB-Mannheim/tesseract/wiki)
uvicorn eotc_ocr.api.main:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/healthz` | none | Service status + engine availability |
| POST | `/v1/auth/signup` | none | Create account, returns API key **once** |
| POST | `/v1/auth/login` | none | Re-issue API key (old key is deactivated) |
| POST | `/v1/ocr` | `X-API-Key` | Recognize text in an uploaded image |
| GET | `/v1/me` | `X-API-Key` | Account info + usage counters |

### Signup

```bash
curl -X POST https://your-host/v1/auth/signup \
  -H "Content-Type: application/json" \
  -d '{"email": "you@example.com", "password": "at-least-8-chars"}'
```

Response (store the key - it is shown only once):

```json
{"email": "you@example.com", "api_key": "eotc_live_...", "daily_limit": 500, "hourly_limit": 60}
```

### Recognize an image

```bash
curl -X POST https://your-host/v1/ocr \
  -H "X-API-Key: eotc_live_..." \
  -F "file=@page.png" \
  -F "language=amh"
```

Optional form fields:

- `engine`: `auto` (default) | `tesseract` | `eotc-model`
- `language`: Tesseract language code(s), default from config (`amh`)

Response:

```json
{"text": "...", "engine": "tesseract", "language": "amh", "duration_ms": 812, "remaining_today": 499}
```

Errors: `401` bad/missing key, `413` image too large, `415` wrong file type,
`429` rate limit exceeded (includes `Retry-After`), `502` engine failure.

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `EOTC_OCR_DATABASE_URL` | `sqlite:///./eotc_ocr.db` | SQLAlchemy URL; use Postgres in production |
| `EOTC_OCR_RATE_LIMIT_DAILY` | `500` | Rolling 24h requests per key |
| `EOTC_OCR_RATE_LIMIT_HOURLY` | `60` | Rolling 1h requests per key |
| `EOTC_OCR_MAX_UPLOAD_MB` | `10` | Max upload size |
| `EOTC_OCR_TESSERACT_LANG` | `amh` | Default language |
| `EOTC_OCR_MODEL_PATH` | unset | Path to trained checkpoint; enables `eotc-model` engine |
| `EOTC_OCR_ALLOWED_ORIGINS` | empty | Comma-separated CORS origins |

## Deploy to Render (free tier)

1. Push this repo to GitHub.
2. Render dashboard: **New > Blueprint**, select the repo - `render.yaml`
   provisions the web service with a Docker build (Tesseract + Amharic included).
3. Free-tier storage is ephemeral: accounts reset on redeploy. For durable
   accounts set `EOTC_OCR_DATABASE_URL` to a free Postgres (e.g. Neon)
   before the first deploy.

Railway/Fly.io work identically: deploy the Dockerfile and set the env vars above.

## Swapping in the trained model

Once you have trained a model (see [docs/training/colab-training.md](../training/colab-training.md)):

1. Copy `eotc_crnn_best.pt` to a path visible to the service.
2. Set `EOTC_OCR_MODEL_PATH=/path/to/eotc_crnn_best.pt` and install `torch`.
3. Restart. `engine=auto` requests now use your model; `engine=tesseract`
   still works as fallback.

No client changes are required - same endpoint, same response shape.
