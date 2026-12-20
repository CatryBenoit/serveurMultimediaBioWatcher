FROM python:3.12-slim

WORKDIR /app
# le serveur Java stocke des dates locales (LocalDateTime) : même fuseau partout dans la pile
ENV TZ=Europe/Paris \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MEDIA_MODELS_DIR=/app/models \
    MEDIA_STORAGE_DIR=/app/storage

RUN apt-get update && apt-get install -y --no-install-recommends tzdata && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY mediaserver ./mediaserver
RUN pip install . && useradd --system --uid 1000 media && mkdir -p /app/storage && chown media /app/storage

# les modèles peuvent aussi être montés en volume (docker-compose.yml)
COPY models ./models

USER media
EXPOSE 8765
CMD ["python", "-m", "mediaserver"]
