FROM python:3.11-bullseye

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# System deps + texlive
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget git build-essential \
    libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
    libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
    libffi-dev liblzma-dev \
    texlive-full \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip

# Python deps
RUN pip install --no-cache-dir \
    anthropic \
    aider-chat \
    backoff \
    "openai>=1.0.0" \
    google-generativeai \
    matplotlib \
    pypdf \
    pymupdf4llm \
    torch \
    numpy \
    transformers \
    datasets \
    tiktoken \
    wandb \
    tqdm \
    scikit-learn \
    einops \
    arxiv

# NPEET (needed for 2D diffusion template)
RUN git clone https://github.com/gregversteeg/NPEET.git /app/NPEET \
    && cd /app/NPEET \
    && git checkout 8b0d9485423f74e5eb199324cf362765596538d3 \
    && pip install .

# Copy project files
COPY . /app/AI-Scientist
WORKDIR /app/AI-Scientist

# Prepare data for NanoGPT template
RUN python data/enwik8/prepare.py && \
    python data/shakespeare_char/prepare.py && \
    python data/text8/prepare.py

# Default Ollama endpoint — override with -e OLLAMA_HOST at runtime
ENV OLLAMA_HOST=http://ollama:11434

ENTRYPOINT ["python", "launch_scientist.py"]
CMD []
