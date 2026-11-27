# ==============================================================================
# Universal Production Backend Dockerfile for ArogyaSaathi
# Resilient to build contexts: functions whether Railway root is / or /backend
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy build context (resilient to root or backend context)
COPY . /app/

# Install Python backend dependencies
RUN if [ -f "/app/backend/requirements.txt" ]; then \
        pip install --no-cache-dir -r /app/backend/requirements.txt; \
    elif [ -f "/app/requirements.txt" ]; then \
        pip install --no-cache-dir -r /app/requirements.txt; \
    fi

ENV PYTHONPATH="/app:/app/backend"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT:-8000}/health || exit 1

# Launch uvicorn from whichever path contains the app directory
CMD ["sh", "-c", "if [ -d '/app/backend/app' ]; then cd /app/backend; else cd /app; fi && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
