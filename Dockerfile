# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Multi-stage build using openenv-base
# CloudScale-RL: Cloud Auto-Scaling RL Environment
# 
# HF Spaces Compatibility:
# - Runs as non-root user (UID 1000)
# - No BuildKit cache mounts (compatibility mode)

ARG BASE_IMAGE=ghcr.io/meta-pytorch/openenv-base:latest
FROM ${BASE_IMAGE} AS builder

WORKDIR /app

# Ensure git is available (required for installing dependencies from VCS)
RUN apt-get update && \
    apt-get install -y --no-install-recommends git curl && \
    rm -rf /var/lib/apt/lists/*

# Build argument to control whether we're building standalone or in-repo
ARG BUILD_MODE=in-repo
ARG ENV_NAME=cloudscale_rl

# Set up the environment directory
WORKDIR /app/env

# Copy dependency files FIRST (for better caching)
COPY pyproject.toml ./
COPY uv.lock* ./

# Copy the server code
COPY server/ ./server/

# Copy root-level Python files (models, client, graders)
COPY models.py ./
COPY client.py ./
COPY graders.py ./
COPY __init__.py ./

# Copy inference script and README
COPY inference.py ./
COPY README.md ./
COPY openenv.yaml ./

# Ensure uv is available (for local builds where base image lacks it)
RUN if ! command -v uv >/dev/null 2>&1; then \
        curl -LsSf https://astral.sh/uv/install.sh | sh && \
        mv /root/.local/bin/uv /usr/local/bin/uv && \
        mv /root/.local/bin/uvx /usr/local/bin/uvx; \
    fi
    
# Install dependencies using uv sync (no BuildKit cache for HF Spaces compatibility)
RUN if [ -f uv.lock ]; then \
        uv sync --frozen --no-install-project --no-editable; \
    else \
        uv sync --no-install-project --no-editable; \
    fi

RUN if [ -f uv.lock ]; then \
        uv sync --frozen --no-editable; \
    else \
        uv sync --no-editable; \
    fi

# Final runtime stage
FROM ${BASE_IMAGE}

WORKDIR /app

# Copy the virtual environment from builder
COPY --from=builder /app/env/.venv /app/.venv

# Copy the environment code
COPY --from=builder /app/env /app/env

# Set PATH to use the virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# Set PYTHONPATH so imports work correctly
ENV PYTHONPATH="/app/env:$PYTHONPATH"

# Enable the web interface
ENV ENABLE_WEB_INTERFACE=true

# Set working directory to env for proper imports
WORKDIR /app/env

# HF Spaces: Create writable directories and set permissions for non-root user (UID 1000)
RUN mkdir -p /app/env/.cache /app/env/tmp && \
    chmod -R 777 /app/env/.cache /app/env/tmp && \
    chmod -R 755 /app/env

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose the port
EXPOSE 8000

# Run the FastAPI server
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
