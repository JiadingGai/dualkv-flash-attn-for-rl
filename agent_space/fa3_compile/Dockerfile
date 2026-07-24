FROM nvidia/cuda:12.8.2-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/opt/fa3-venv/bin:${PATH}
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        ninja-build \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/fa3-venv \
    && python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install \
        torch==2.9.0 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install einops ninja numpy packaging pytest

CMD ["bash"]
