FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SDL_VIDEODRIVER=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY config ./config
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . yt-dlp

RUN mkdir -p /app/watch_inbox /app/calibrations /app/runs /app/deliverables/ipad_ready

VOLUME ["/app/watch_inbox", "/app/calibrations", "/app/runs", "/app/deliverables"]

CMD ["hockey-sidekick", "watch", "--inbox", "/app/watch_inbox", "--profile", "halftime_fast"]
