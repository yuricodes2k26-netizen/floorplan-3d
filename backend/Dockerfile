FROM python:3.12-slim

# System deps for OpenCV, easyocr, trimesh
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer-cached unless pyproject.toml changes)
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]" 2>/dev/null || pip install --no-cache-dir -e .

# Copy source (mounted as volume in dev; baked in for prod)
COPY . .

# easyocr models download on first use — nothing to pre-bake here
ENV PYTHONUNBUFFERED=1
