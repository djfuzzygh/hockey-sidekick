"""Tests for built-in HTTP server, 1-click YouTube API, and static Range serving."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from hockey_sidekick.server import JobManager, make_request_handler
from hockey_sidekick.youtube_ingest import YouTubeIngestResult


def _create_tiny_mp4(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 5.0, (320, 180))
    for i in range(6):
        frame = np.full((180, 320, 3), 35, dtype=np.uint8)
        cv2.circle(frame, (40 + i * 20, 90), 5, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_server_health_and_youtube_job_flow(tmp_path: Path, monkeypatch) -> None:
    jm = JobManager(
        runs_root=tmp_path / "runs",
        deliverables_root=tmp_path / "deliverables",
        inbox_dir=tmp_path / "inbox",
    )

    def fake_download(url: str, output_dir: Path, **kwargs) -> YouTubeIngestResult:
        mp4 = _create_tiny_mp4(Path(output_dir) / "yt_test_01.mp4")
        return YouTubeIngestResult(
            match_id="yt_test_01",
            video_path=mp4,
            source_url=url,
            is_live=False,
            title="Test YouTube Match",
            duration_sec=1.2,
        )

    monkeypatch.setattr("hockey_sidekick.server.download_youtube_match", fake_download)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_request_handler(jm))
    port = httpd.server_port
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Health check
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode())["ok"] is True

        # 2. Root HTML served
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html_body = resp.read().decode()
            assert "Start Processing" in html_body

        # 3. Invalid URL returns 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/youtube",
            data=json.dumps({"url": "https://not-youtube.example.com/v"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_bad)
            assert False, "Expected HTTP 400"
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # 4. Valid YouTube URL starts job and finishes
        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/youtube",
            data=json.dumps({"url": "https://www.youtube.com/watch?v=test01", "profile": "halftime_fast"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok) as resp:
            assert resp.status == 202
            job = json.loads(resp.read().decode())
            job_id = job["job_id"]

        final_job = None
        for _ in range(40):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/jobs/{job_id}") as resp:
                final_job = json.loads(resp.read().decode())
                if final_job["status"] in ("done", "error"):
                    break
            time.sleep(0.15)

        assert final_job is not None
        assert final_job["status"] == "done", final_job
        assert final_job["match_id"] == "yt_test_01"
        assert final_job["result_url"] == "/yt_test_01/index.html"
    finally:
        httpd.shutdown()
        httpd.server_close()
