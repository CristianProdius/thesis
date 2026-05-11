# Deterministic research verification environment.
# No live provider credentials are included or required.
#
# Usage:
#   docker build -t god-rlm-research .
#   docker run --rm god-rlm-research make verify-research

FROM python:3.12-slim AS base

# Deterministic locale
ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPYCACHEPREFIX=/tmp/pycache \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# Install uv for dependency management
RUN pip install uv

# Copy dependency metadata first for layer caching
COPY pyproject.toml uv.lock ./

# Install all dependencies (including dev)
RUN uv sync --all-extras --frozen

# Copy project sources (exclude upstream repos and data via .dockerignore)
COPY src/ src/
COPY benchmarks/ benchmarks/
COPY tests/ tests/
COPY tools/ tools/
COPY scripts/ scripts/
COPY Makefile ./
COPY docs/ docs/

# Ensure no provider API keys leak into the image
ENV OPENAI_API_KEY="" \
    ANTHROPIC_API_KEY="" \
    OPENROUTER_API_KEY=""

# Default: run full offline verification
CMD ["make", "verify-research"]
