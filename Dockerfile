# syntax=docker/dockerfile:1

# The PyTorch lock below supplies the CUDA 12.8 runtime libraries. The host must
# provide an NVIDIA driver/container runtime. Pin the deployment mirror digest
# before a production release.
FROM python:3.10-slim-bookworm

ARG DEBIAN_FRONTEND=noninteractive

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        libglib2.0-0 \
        libgomp1 \
        util-linux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install the exact, clean-environment lock before copying source code so that
# application edits do not invalidate the dependency layer.
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade "pip==26.0.1" \
    && python -m pip install --no-deps --requirement requirements.txt \
    && python -m pip check

COPY artifacts/ ./artifacts/
COPY callbacks/ ./callbacks/
COPY dataset/ ./dataset/
COPY experiments/ ./experiments/
COPY model/ ./model/
COPY scripts/ ./scripts/
COPY tuning/ ./tuning/
COPY *.py *.yaml *.yml *.sh ./

# Image builds have no GPU device; deployment can enforce the accelerator with
# `python scripts/check_environment.py --require-cuda` after starting the image.
RUN python scripts/check_environment.py

CMD ["python", "main.py", "--help"]
