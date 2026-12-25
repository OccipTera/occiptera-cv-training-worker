# syntax=docker/dockerfile:1.7

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# The shared core package (occiptera-cv-core), built into /core. With a build context named core-src (the monorepo and
# local builds: --build-context core-src=<core checkout>) it is installed from that folder; without one it is installed from
# the release tag pinned in requirements_core.txt, using a read token passed as the BuildKit secret "core_token".
FROM scratch AS core-src
FROM python:3.12-slim AS core
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements_core.txt /tmp/requirements_core.txt
RUN --mount=type=secret,id=core_token --mount=type=bind,from=core-src,target=/src/core,rw \
    set -eu; \
    if [ -f /src/core/pyproject.toml ]; then \
        pip install --no-cache-dir --no-deps --target /core /src/core; \
    else \
        git config --global url."https://x-access-token:$(cat /run/secrets/core_token)@github.com/".insteadOf "https://github.com/"; \
        pip install --no-cache-dir --no-deps --target /core -r /tmp/requirements_core.txt; \
    fi

# GPU training worker: Ultralytics YOLOv8 and YOLO26 detection/OBB fine-tuning. It does not need the
# SAM 2 checkout. Two stages:
#   build   - installs the Python packages and fetches the base weights, font and config
#   runtime - copies only the results, with no pip cache
#
# The base is plain Debian + Python: the PyTorch wheels carry their own CUDA libraries and the NVIDIA
# container runtime supplies the driver at start-up, so no CUDA base image is needed.

FROM ${PYTHON_IMAGE} AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/opt/ultralytics-config \
    PATH="/opt/venv/bin:$PATH"

# Libraries OpenCV loads when the weights are exercised below.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.13.0 torchvision==0.28.0

COPY requirements_training.txt /tmp/requirements_training.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements_training.txt

COPY requirements_worker.txt /tmp/requirements_worker.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements_worker.txt

# The export runner's packages (onnx, and onnxruntime, the CPU build): hash-checked and wheels only, as the same versions the bundle's lock carries.
COPY requirements_export.lock /tmp/requirements_export.lock
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps --require-hashes --only-binary=:all: -r /tmp/requirements_export.lock

# The RF-DETR runner (an external runner, see docs/repositories/occiptera-cv-training-worker.md): its own libraries go into their own folder, installed
# only from the hashed lock and only as wheels, so the worker's environment above is not changed. Its self-check imports rfdetr from that folder, and
# `pip check` must still be clean for the worker's own environment.
COPY runners/ /tmp/runners/
RUN --mount=type=cache,target=/root/.cache/pip set -eu; \
    R=/opt/venv/lib/python3.12/site-packages/cvf_runners; \
    pip install --no-deps --require-hashes --only-binary=:all: --target "$R/rfdetr/site" -r /tmp/runners/rfdetr/requirements.lock; \
    cp /tmp/runners/__init__.py "$R/__init__.py"; \
    cp /tmp/runners/rfdetr/run_rfdetr.py "$R/rfdetr/"; \
    python -m compileall -q "$R"; \
    /opt/venv/bin/python -I "$R/rfdetr/run_rfdetr.py" --self-check; \
    pip check

# The timm classification runner (workspace #241): the same pattern, its libraries in $R/timm/site from its own hashed lock. The self-check prints the timm
# version; `python -c "import timm"` in the worker's own interpreter must keep failing (the runner's libraries are not the worker's).
RUN --mount=type=cache,target=/root/.cache/pip set -eu; \
    R=/opt/venv/lib/python3.12/site-packages/cvf_runners; \
    pip install --no-deps --require-hashes --only-binary=:all: --target "$R/timm/site" -r /tmp/runners/timm/requirements.lock; \
    cp /tmp/runners/timm/run_timm.py "$R/timm/"; \
    python -m compileall -q "$R/timm"; \
    /opt/venv/bin/python -I "$R/timm/run_timm.py" --self-check; \
    if /opt/venv/bin/python -I -c "import timm" 2>/dev/null; then echo "timm leaked into the worker environment" >&2; exit 1; fi; \
    pip check

# The model export runner (workspace #236): a self-contained script in its own folder beside rfdetr, with no site folder, because it uses the worker's
# environment (torch, Ultralytics, onnx, onnxruntime). The self-check imports all of them and prints their versions; it fails the build if one is missing.
RUN set -eu; \
    R=/opt/venv/lib/python3.12/site-packages/cvf_runners; \
    mkdir -p "$R/export"; \
    cp /tmp/runners/export/run_export.py "$R/export/"; \
    python -m compileall -q "$R/export"; \
    /opt/venv/bin/python -I "$R/export/run_export.py" --self-check; \
    /opt/venv/bin/python -I -c "import onnx, onnxruntime; assert 'CPUExecutionProvider' in onnxruntime.get_available_providers(); print(onnx.__version__, onnxruntime.get_available_providers())"; \
    pip check

# The model evaluation runner (workspace #264): the same pattern as export, a script only, using the worker's environment (torch, Ultralytics, OpenCV, numpy, Pillow).
# No package is added. The self-check imports them and fails the build if one is missing.
RUN set -eu; \
    R=/opt/venv/lib/python3.12/site-packages/cvf_runners; \
    mkdir -p "$R/predict"; \
    cp /tmp/runners/predict/run_predict.py "$R/predict/"; \
    python -m compileall -q "$R/predict"; \
    /opt/venv/bin/python -I "$R/predict/run_predict.py" --self-check; \
    pip check

# Base weights and the plotting font are fetched now so training also works offline. The worker runs
# with /opt as its working directory and Ultralytics resolves "yolov8n.pt" relative to it.
WORKDIR /opt
RUN mkdir -p /opt/ultralytics-config /opt/weights \
    && python -c "from ultralytics import YOLO; [YOLO(f'{m}{suffix}.pt', task='obb' if suffix else 'detect') for m in ('yolov8n','yolov8s','yolov8m','yolo26n','yolo26s','yolo26m') for suffix in ('', '-obb')]" \
    && python -c "from ultralytics import YOLO; [YOLO(f'yolo26{s}-seg.pt', task='segment') for s in 'nsm']" \
    && python -c "from ultralytics import YOLO; [YOLO(f'yolo26{s}-cls.pt', task='classify') for s in 'nsm']" \
    && python -c "from ultralytics.utils.checks import check_font; check_font('Arial.ttf')" \
    && mv /opt/*.pt /opt/weights/

# The two smaller RF-DETR base models (Nano, Small) are baked in; Medium and Large are fetched at the start of a run that uses them (about 0.4 GB
# each). The address and the SHA-256 come from the catalogue the core package ships; a file that does not match stops the build.
COPY --from=core /core/cvf_core/domain/catalog.yaml /tmp/catalog.yaml
COPY scripts/bake_weights.py /tmp/bake_weights.py
RUN python /tmp/bake_weights.py /tmp/catalog.yaml /opt/weights rfdetr-nano rfdetr-small

# The timm base weights are not baked (they are fetched at the start of a run and cached). Here the three pinned files are fetched into a temporary folder only to
# prove each loads through the runner's own load path (two classes, CPU; ViT-Small must load with custom_load False), then the folder is deleted in the same step.
COPY scripts/check_timm_weights.py /tmp/check_timm_weights.py
RUN set -eu; \
    mkdir /tmp/timm-check; \
    python /tmp/bake_weights.py /tmp/catalog.yaml /tmp/timm-check timm-efficientnet-b0 timm-convnext-tiny timm-vit-small; \
    python /tmp/check_timm_weights.py /opt/venv/lib/python3.12/site-packages/cvf_runners/timm /tmp/timm-check; \
    rm -rf /tmp/timm-check


FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/opt" \
    YOLO_CONFIG_DIR=/opt/ultralytics-config \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update \
    && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Unprivileged runtime user.
RUN useradd --uid 10001 --create-home app

COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/ultralytics-config /opt/ultralytics-config
# Owned by app at copy time: a later chown -R would store every weight file a second time in its own layer.
COPY --from=build --chown=app /opt/weights /opt/weights

# Ultralytics resolves "yolov8n.pt" in its working directory (/opt), so link each weight there (symbolic links: a hard link
# made in a later layer is copied up by the overlay filesystem and stores every weight file a second time). It also creates
# runs/ and datasets/ there, and /scratch holds downloaded training data and models (mount a volume on it), so the runtime user must own all of these.
RUN for f in /opt/weights/*.pt; do ln -s "$f" "/opt/$(basename "$f")"; done \
    && mkdir -p /scratch /opt/runs /opt/datasets \
    && chown -R app /scratch /opt/runs /opt/datasets /opt/ultralytics-config

COPY training_worker/ /opt/training_worker/
# No local defaults in the image: the package's appsettings.json points at the emulators and is left out of the build. A
# container takes its settings from its environment and the settings store only.
COPY appsettings.image.json /opt/training_worker/appsettings.json
# The shared core package (queue, blob, settings, domain, auth, logging), built in the "core" stage above.
COPY --from=core /core/ /opt/

ENV UPLOAD_DIR=/scratch \
    WORKER_MODE=loop \
    WORKER_QUEUES=jobs-training

LABEL org.opencontainers.image.title="occiplab-worker-training"

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3     CMD ["python", "-m", "cvf_core.worker.liveness", "--max-age", "180"]
USER app
WORKDIR /opt
CMD ["python", "-m", "training_worker.main"]
