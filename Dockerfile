# Stage 1: Build React + Vite + Tailwind frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
COPY outputs/ /app/outputs/
RUN npm run build

# Stage 2: Lightweight Python serving image (HF Spaces Docker SDK compatible: UID 1000, port 7860)
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY src/ ./src/
COPY api/ ./api/
COPY outputs/ ./outputs/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN chown -R user:user /app
USER user

ENV PYTHONPATH=/app/src:/app \
    PYTHONUNBUFFERED=1 \
    PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
