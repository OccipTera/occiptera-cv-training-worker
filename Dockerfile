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

# Unprivileged runtime user (created early so the Ultralytics config directory
# below can be owned by it).
RUN useradd --uid 10001 --create-home app

# Ultralytics keeps settings and the plotting font in this directory. It must be
# writable by the runtime user (a root-owned directory made the first training
# run fail), and the font is fetched now so training also works offline.
ENV YOLO_CONFIG_DIR=/opt/ultralytics-config
RUN mkdir -p /opt/ultralytics-config

# Pre-download supported base weights INTO /opt: the worker runs with /opt as its
# working directory and Ultralytics resolves "yolov8n.pt" relative to it, so
# weights downloaded elsewhere were fetched again at run time.
WORKDIR /opt
RUN python -c "from ultralytics import YOLO; [YOLO(f'{m}{suffix}.pt', task='obb' if suffix else 'detect') for m in ('yolov8n','yolov8s','yolov8m','yolo26n','yolo26s','yolo26m') for suffix in ('', '-obb')]" \
    && python -c "from ultralytics.utils.checks import check_font; check_font('Arial.ttf')" \
    && mkdir -p /opt/weights && cp -l /opt/*.pt /opt/weights/ \
    && chown -R app /opt/ultralytics-config

COPY requirements_worker.txt /tmp/requirements_worker.txt
RUN --mount=type=cache,target=/root/.cache/pip     pip install -r /tmp/requirements_worker.txt

COPY workers/ /opt/workers/
COPY common_logging/ /opt/common_logging/
COPY auth_core/ /opt/auth_core/
COPY foundry_api/ /opt/foundry_api/

# /scratch holds downloaded training data and models (mount a volume there).
# Ultralytics also creates weights/, runs/ and datasets/ under its working
# directory (/opt), which the runtime user must be able to write.
RUN mkdir -p /scratch /opt/tracking_jobs /opt/weights /opt/runs /opt/datasets \
    && chown -R app /scratch /opt/tracking_jobs /opt/weights /opt/runs /opt/datasets
ENV UPLOAD_DIR=/scratch \
    TRACKING_JOBS_DIR=/opt/tracking_jobs \
    WORKER_MODE=loop \
    WORKER_QUEUES=jobs-training

LABEL org.opencontainers.image.title="cv-foundry-worker-training"

USER app
WORKDIR /opt
CMD ["python", "-m", "workers.main"]
