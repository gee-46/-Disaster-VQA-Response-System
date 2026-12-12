FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt .
RUN --mount=type=secret,id=certs if [ -f /run/secrets/certs ]; then export PIP_CERT=/run/secrets/certs; fi; pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY frontend frontend
ENV HF_HOME=/models/hf YOLO_SOURCE=/models/yolov8n.pt
RUN mkdir -p /models && chown 1000:1000 /models /app
USER 1000
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
