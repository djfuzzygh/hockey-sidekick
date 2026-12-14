"""YouTube VOD and live-stream ingest for Hockey Sidekick using yt-dlp and ffmpeg."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import imageio_ffmpeg


class YouTubeIngestError(RuntimeError):
    """Raised when probing or downloading a YouTube VOD/live stream fails."""


@dataclass
class YouTubeMetadata:
    video_id: str
    title: str
    is_live: bool
    duration_sec: float | None
    uploader: str
    webpage_url: str


@dataclass
class YouTubeIngestResult:
    match_id: str
    video_path: Path
    source_url: str
    is_live: bool
    title: str
    duration_sec: float | None


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def is_youtube_url(url: str) -> bool:
    """Return True if url points to youtube.com or youtu.be."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host in ("youtube.com", "m.youtube.com", "youtu.be", "youtube-nocookie.com")


def sanitize_match_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")
    return (cleaned[:48] or "yt_match").lower()


def probe_youtube_video(
    url: str,
    runner: CommandRunner | None = None,
) -> YouTubeMetadata:
    """Inspect YouTube video or live stream metadata without downloading media."""
    if not is_youtube_url(url):
        raise YouTubeIngestError(f"Not a valid YouTube URL: {url!r}")

    run = runner or _default_runner
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--dump-single-json",
        "--no-playlist",
        "--no-warnings",
        url,
    ]
    proc = run(cmd)
    if proc.returncode != 0:
        raise YouTubeIngestError(
            f"yt-dlp metadata probe failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    try:
        data: dict[str, Any] = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise YouTubeIngestError(f"Invalid JSON from yt-dlp: {exc}") from exc

    return YouTubeMetadata(
        video_id=str(data.get("id", "yt_video")),
        title=str(data.get("title", "YouTube Match")),
        is_live=bool(data.get("is_live", False)),
        duration_sec=float(data["duration"]) if data.get("duration") is not None else None,
        uploader=str(data.get("uploader", "")),
        webpage_url=str(data.get("webpage_url", url)),
    )


def download_youtube_match(
    url: str,
    output_dir: str | Path = "watch_inbox",
    match_id: str | None = None,
    max_height: int = 1080,
    live_duration_sec: float = 120.0,
    live_from_start: bool = False,
    runner: CommandRunner | None = None,
) -> YouTubeIngestResult:
    """Download a recorded YouTube match (VOD) or capture a bounded live-stream segment."""
    run = runner or _default_runner
    meta = probe_youtube_video(url, runner=run)

    resolved_id = sanitize_match_id(match_id or f"yt_{meta.video_id}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_mp4 = out_dir / f"{resolved_id}.mp4"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    if not meta.is_live:
        fmt = (
            f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"best[height<={max_height}][ext=mp4]/best[height<={max_height}]/best"
        )
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "--ffmpeg-location",
            ffmpeg_exe,
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "-o",
            str(target_mp4),
            url,
        ]
        proc = run(cmd)
        if proc.returncode != 0:
            raise YouTubeIngestError(
                f"YouTube VOD download failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
    else:
        # Live stream: resolve direct stream URL and capture bounded MP4 via ffmpeg
        url_cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "-g",
            "-f",
            f"best[height<={max_height}]/best",
        ]
        if live_from_start:
            url_cmd.append("--live-from-start")
        url_cmd.append(url)

        url_proc = run(url_cmd)
        if url_proc.returncode != 0 or not url_proc.stdout.strip():
            raise YouTubeIngestError(
                f"Failed to resolve live stream URL: {url_proc.stderr.strip()}"
            )
        stream_url = url_proc.stdout.strip().splitlines()[0]

        dur = max(5.0, float(live_duration_sec))
        ff_cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            stream_url,
            "-t",
            str(dur),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(target_mp4),
        ]
        ff_proc = run(ff_cmd)
        if ff_proc.returncode != 0:
            raise YouTubeIngestError(
                f"Live stream capture failed (exit {ff_proc.returncode}): {ff_proc.stderr.strip()}"
            )

    if not target_mp4.exists():
        raise YouTubeIngestError(f"Expected output MP4 was not created: {target_mp4}")

    return YouTubeIngestResult(
        match_id=resolved_id,
        video_path=target_mp4,
        source_url=meta.webpage_url,
        is_live=meta.is_live,
        title=meta.title,
        duration_sec=meta.duration_sec if not meta.is_live else float(live_duration_sec),
    )
