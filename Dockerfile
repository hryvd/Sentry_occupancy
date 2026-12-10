# SENTRY Parking AI & 3-Camera CCTV Studio — Production Server Image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    SENTRY_SERVER_MODE=1 \
    SENTRY_HOST=0.0.0.0 \
    SENTRY_PORT=8080 \
    BACKEND_MODE=mock

WORKDIR /app

# Minimal native libraries for OpenCV headless & Shapely
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python runtime dependencies
RUN pip install --no-cache-dir \
        numpy \
        opencv-python-headless \
        onnxruntime \
        pillow \
        PyYAML \
        shapely

# Copy application source, configs, UI, and trained models
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY ui/ /app/ui/
COPY configs/ /app/configs/
COPY data/seed_v1/ /app/data/seed_v1/
COPY models/ /app/models/

# Optional bundled CCTV seed frames if present in build context
RUN mkdir -p /app/outputs /app/data/captured_cctv /app/bundled_cctv

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/healthz || exit 1

CMD ["python", "scripts/launch_ui.py", "--server", "--host", "0.0.0.0", "--port", "8080"]
