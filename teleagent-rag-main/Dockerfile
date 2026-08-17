FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip python3.10-venv build-essential git \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

# Install torch from CUDA index FIRST (so requirements.txt doesn't pull CPU version)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies (torch already installed, pip will skip it)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project and install as editable package
COPY . .
RUN pip install --no-cache-dir -e .

EXPOSE 7860

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
# Cache HuggingFace models in a mounted volume (see docker-compose.yml)
ENV HF_HOME=/app/hf_cache

CMD ["python", "-m", "teleagent_rag.cli", "--ui"]
