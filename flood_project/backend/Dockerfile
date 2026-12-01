FROM python:3.12-slim

WORKDIR /app

# System dependencies for scientific Python & LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY flood_project/backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY flood_project/backend /app/backend
ARG FLOODSENTINEL_CNN_V2_URL
RUN if [ -n "$FLOODSENTINEL_CNN_V2_URL" ]; then \
      curl -fL "$FLOODSENTINEL_CNN_V2_URL" -o /app/backend/saved_models/cnn_v2_best.keras; \
    else echo "CNN checkpoint URL not configured; backend will report degraded status"; fi
COPY flood_project/frontend/src/data/model_metrics.json /app/frontend/src/data/model_metrics.json

WORKDIR /app/backend
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
