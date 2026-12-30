FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2
COPY api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY api ./api
COPY weights/capsnet.tflite ./weights/capsnet.tflite
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
# Render sets $PORT; default to 8000 elsewhere.
CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
