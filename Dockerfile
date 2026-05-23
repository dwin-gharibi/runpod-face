FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
       python3-pip python3-dev build-essential \
       libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
       ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN ldconfig /usr/local/cuda-12.1/compat/ || true

RUN python3 -m pip install --no-cache-dir --upgrade pip

COPY requirements.txt /requirements.txt
RUN python3 -m pip install --no-cache-dir -r /requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1 \
    INSIGHTFACE_HOME=/root/.insightface \
    FACE_MODEL_PACK=buffalo_l

RUN python3 -c "import os; os.environ['INSIGHTFACE_HOME']='/root/.insightface'; \
import insightface; \
app = insightface.app.FaceAnalysis(name=os.environ.get('FACE_MODEL_PACK','buffalo_l'), root='/root/.insightface', providers=['CPUExecutionProvider']); \
app.prepare(ctx_id=-1, det_size=(640,640))" || echo "Model prefetch skipped (will download at first invocation)."

CMD ["python3", "-u", "handler.py"]
