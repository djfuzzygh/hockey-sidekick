"""Tests for YouTube VOD and live-stream ingest."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hockey_sidekick.youtube_ingest import (
    YouTubeIngestError,
    download_youtube_match,
    is_youtube_url,
    probe_youtube_video,
)


def test_is_youtube_url() -> None:
    assert is_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert is_youtube_url("https://youtube.com/live/abc123")
    assert not is_youtube_url("https://vimeo.com/12345")
    assert not is_youtube_url("not-a-url")


def test_download_youtube_vod_with_mock_runner(tmp_path: Path) -> None:
    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if "--dump-single-json" in cmd:
            payload = {
                "id": "match123",
                "title": "Club Final Q1-Q4",
                "is_live": False,
                "duration": 3600.0,
                "uploader": "HockeyTV",
                "webpage_url": "https://www.youtube.com/watch?v=match123",
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        if "-o" in cmd:
            out_path = Path(cmd[cmd.index("-o") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"FAKE_MP4_VOD")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected cmd")

    res = download_youtube_match(
        "https://www.youtube.com/watch?v=match123",
        output_dir=tmp_path / "inbox",
        runner=fake_runner,
    )
    assert res.match_id == "yt_match123"
    assert res.is_live is False
    assert res.video_path.exists()
    assert res.video_path.read_bytes() == b"FAKE_MP4_VOD"


def test_download_youtube_live_with_mock_runner(tmp_path: Path) -> None:
    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if "--dump-single-json" in cmd:
            payload = {
                "id": "live999",
                "title": "Live Pitch 1",
                "is_live": True,
                "duration": None,
                "uploader": "ClubStream",
                "webpage_url": "https://www.youtube.com/live/live999",
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        if "-g" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="https://manifest.example.com/live.m3u8\n", stderr="")
        # ffmpeg capture call
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"FAKE_MP4_LIVE")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = download_youtube_match(
        "https://www.youtube.com/live/live999",
        output_dir=tmp_path / "inbox",
        match_id="saturday_live",
        live_duration_sec=90.0,
        live_from_start=True,
        runner=fake_runner,
    )
    assert res.match_id == "saturday_live"
    assert res.is_live is True
    assert res.duration_sec == 90.0
    assert res.video_path.read_bytes() == b"FAKE_MP4_LIVE"


def test_probe_rejects_non_youtube_url() -> None:
    with pytest.raises(YouTubeIngestError):
        probe_youtube_video("https://example.com/video.mp4")
