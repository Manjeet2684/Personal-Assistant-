# Frontend build
FROM node:20-alpine AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Application
FROM python:3.12-slim
WORKDIR /srv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/srv/data \
    PA_HOST=0.0.0.0 \
    PA_PORT=8000 \
    FASTEMBED_CACHE_PATH=/srv/models

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY samples/ ./samples/
COPY eval/ ./eval/
COPY scripts/ ./scripts/
COPY --from=web /app/static ./app/static

# The embedding model is downloaded on first use into a mounted volume, so the
# image stays small and the container works offline on later runs.
VOLUME ["/srv/data", "/srv/models"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health').read()"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
