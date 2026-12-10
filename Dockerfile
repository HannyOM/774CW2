# Prediction API image. Built in the cloud with:  az acr build -r <registry> -t incident-api:<tag> .
# Python 3.14 matches the version the model was trained and saved with.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/app/models/champion
WORKDIR /app

# Dependencies first: this layer is cached and only rebuilt when they change.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Only the code the API needs, plus one model. Default is the quality-gated champion;
# --build-arg MODEL_SRC=models/v2 builds an image of an older registered version.
COPY config/params.yaml config/
COPY src/__init__.py src/config.py src/features.py src/api.py src/
ARG MODEL_SRC=models/champion
COPY ${MODEL_SRC}/ models/champion/

# Don't run as root.
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
# One process per container; Azure Container Apps scales by adding containers.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
