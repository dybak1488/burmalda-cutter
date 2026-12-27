# Debian bookworm keeps stable package names (trixie renamed several libs to *t64)
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    FFMPEG_BIN=/usr/bin/ffmpeg \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    NO_PROXY=localhost,127.0.0.1,host.docker.internal

# System dependencies:
# - ffmpeg: rendering (libx264, libass, loudnorm), probing and yt-dlp muxing
#   (yt-dlp itself comes from requirements.txt as a Python package)
# - libgomp1: OpenMP runtime for CTranslate2 / faster-whisper
# - libgl1, libegl1, libglib2.0-0, libx11-6, libxext6, libsm6: moderngl/OpenGL
#   (optional GPU retention renderer, CPU fallback is used when no context) + OpenCV
# - fontconfig, fonts-dejavu-core, fonts-liberation: Cyrillic-capable fonts for
#   ASS subtitles (Arial/Arial Black aliases) and Pillow rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgomp1 \
        libgl1 \
        libegl1 \
        libglib2.0-0 \
        libx11-6 \
        libxext6 \
        libsm6 \
        fontconfig \
        fonts-dejavu-core \
        fonts-liberation \
        ca-certificates \
    && fc-cache -f \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Fail fast if the tracked YuNet face detector model is missing from the build context
RUN test -s /app/models/face_detection_yunet_2023mar.onnx

# Runtime directories (also used as bind-mount targets in docker-compose.yml)
RUN mkdir -p /app/output /app/downloads /app/gradio_tmp /app/.cache /app/retention_bg

EXPOSE 7860

CMD ["python", "app.py"]
