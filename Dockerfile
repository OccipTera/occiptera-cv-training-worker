# syntax=docker/dockerfile:1.7

# GPU training service: Ultralytics YOLOv8 and YOLO26 detection/OBB fine-tuning.
#
# Uses the same CUDA base image family as the tracking service so both run on
# the host's NVIDIA GPU. The training worker (ultralytics + torch) is
# self-contained — it does not need the SAM 2 checkout, so this image is much
# smaller than Dockerfile.tracking.

ARG CUDA_IMAGE_TAG=13.0.0-devel-ubuntu24.04

FROM nvidia/cuda:${CUDA_IMAGE_TAG}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/opt"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    libxcb1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv \
    && python -m pip install --upgrade pip setuptools wheel

# torch + torchvision first (large CUDA wheels), then the rest from the
# requirements file.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    torch==2.13.0 \
    torchvision==0.28.0

COPY requirements_training.txt /tmp/requirements_training.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir -r /tmp/requirements_training.txt

# Pre-download supported base weights so the first training run works offline.
RUN python -c "from ultralytics import YOLO; [YOLO(f'{m}{suffix}.pt', task='obb' if suffix else 'detect') for m in ('yolov8n','yolov8s','yolov8m','yolo26n','yolo26s','yolo26m') for suffix in ('', '-obb')]"

COPY workers/training_worker.py /opt/workers/training_worker.py
COPY workers/services/training_service.py /opt/workers/services/training_service.py
# The training poller imports the shared logging client (common_logging) to
# publish curated training.* events to NATS (plan CENTRALIZED-LOGGING-PLAN.md
# §3.6). It does NOT import the rest of the Tracking API.
COPY common_logging/ /opt/common_logging/
COPY tracking_api/blob/ /opt/tracking_api/blob/
COPY tracking_api/config/__init__.py /opt/tracking_api/config/__init__.py
COPY tracking_api/config/settings.json /opt/tracking_api/config/settings.json

RUN mkdir -p /opt/tracking_jobs

WORKDIR /opt
CMD ["python", "workers/services/training_service.py"]
