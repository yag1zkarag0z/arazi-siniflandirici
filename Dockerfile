FROM node:24-bookworm-slim AS web
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt requirements-map.txt ./
RUN python -m pip install --no-cache-dir -r requirements-map.txt
COPY geo_api.py geo_data.py geo_model.py model.py ./
COPY artifacts/ ./artifacts/
COPY --from=web /build/dist ./web/dist
RUN useradd --create-home app
USER app
EXPOSE 8784
CMD ["sh", "-c", "exec python -m uvicorn geo_api:app --host 0.0.0.0 --port ${PORT:-8784}"]
