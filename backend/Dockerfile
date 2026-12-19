# CPU inference image (GPU: see README, use a CUDA base + cu128 torch wheel).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt
COPY src/ src/
COPY backend/ backend/
COPY configs/ configs/
RUN useradd -m appuser && mkdir -p /data/results /models && chown -R appuser /data
USER appuser
ENV MODEL_CHECKPOINT=/models/model.pt RESULTS_DIR=/data/results SAMPLES_DIR=/data/samples DEVICE=cpu
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
