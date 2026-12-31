FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install -r requirements.txt

# Non-root user and writable data folders
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data/processed /app/data/cache \
    && chown -R app:app /app

# Copy ONLY the code, the chunks and the compact embeddings. No .env, no big JSON, no tests.
COPY --chown=app:app src/ ./src/
COPY --chown=app:app data/processed/osha_chunks.jsonl ./data/processed/osha_chunks.jsonl
# Compact embeddings (about 9 MB) and their fingerprint file. The big JSON is never copied.
COPY --chown=app:app data/processed/osha_embeddings.npy ./data/processed/osha_embeddings.npy
COPY --chown=app:app data/processed/osha_embeddings.meta.json ./data/processed/osha_embeddings.meta.json

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT','8000') + '/health', timeout=4)"

CMD ["sh", "-c", "python -m uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]