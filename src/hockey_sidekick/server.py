"""Built-in local HTTP server for 1-click YouTube ingest, live job status, and iPad gallery serving."""

from __future__ import annotations

import json
import mimetypes
import threading
import uuid
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from hockey_sidekick.agents import MatchPipelineOrchestrator
from hockey_sidekick.ui_templates import write_root_gallery_html
from hockey_sidekick.watch_daemon import WatchFolderDaemon
from hockey_sidekick.youtube_ingest import (
    YouTubeIngestError,
    download_youtube_match,
    is_youtube_url,
)


@dataclass
class IngestJob:
    job_id: str
    url: str
    profile: str
    live_duration_sec: float
    status: str = "queued"  # queued | downloading | processing | done | error
    message: str = "Queued"
    match_id: str | None = None
    result_url: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class JobManager:
    """Tracks background YouTube download + pipeline processing jobs."""

    def __init__(
        self,
        runs_root: str | Path = "runs",
        deliverables_root: str | Path = "deliverables/ipad_ready",
        inbox_dir: str | Path = "watch_inbox",
    ) -> None:
        self.runs_root = Path(runs_root)
        self.deliverables_root = Path(deliverables_root)
        self.inbox_dir = Path(inbox_dir)
        self.deliverables_root.mkdir(parents=True, exist_ok=True)
        write_root_gallery_html(self.deliverables_root)
        self._jobs: dict[str, IngestJob] = {}
        self._lock = threading.Lock()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(j) for j in reversed(list(self._jobs.values()))]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return asdict(job) if job else None

    def start_youtube_job(
        self,
        url: str,
        profile: str = "halftime_fast",
        live_duration_sec: float = 120.0,
        match_id: str | None = None,
        live_from_start: bool = False,
        daemon_thread: bool = True,
    ) -> IngestJob:
        if not is_youtube_url(url):
            raise YouTubeIngestError(f"Invalid YouTube URL: {url!r}")

        job_id = uuid.uuid4().hex[:10]
        job = IngestJob(
            job_id=job_id,
            url=url.strip(),
            profile=profile if profile in ("halftime_fast", "postmatch_full") else "halftime_fast",
            live_duration_sec=max(10.0, float(live_duration_sec)),
            match_id=match_id,
        )
        with self._lock:
            self._jobs[job_id] = job

        t = threading.Thread(
            target=self._run_youtube_job,
            args=(job_id, live_from_start),
            daemon=daemon_thread,
        )
        t.start()
        return job

    def _update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for k, v in kwargs.items():
                setattr(job, k, v)

    def _run_youtube_job(self, job_id: str, live_from_start: bool) -> None:
        job = self._jobs[job_id]
        try:
            self._update(job_id, status="downloading", message="Downloading video from YouTube...")
            yt_res = download_youtube_match(
                url=job.url,
                output_dir=self.inbox_dir,
                match_id=job.match_id,
                live_duration_sec=job.live_duration_sec,
                live_from_start=live_from_start,
            )
            self._update(
                job_id,
                status="processing",
                match_id=yt_res.match_id,
                message=f"Processing {yt_res.title} ({job.profile})...",
            )
            orchestrator = MatchPipelineOrchestrator(
                runs_root=self.runs_root,
                deliverables_root=self.deliverables_root,
            )
            result = orchestrator.run(
                match_id=yt_res.match_id,
                profile=job.profile,
                video_path=yt_res.video_path,
            )
            self._update(
                job_id,
                status="done",
                match_id=result.match_id,
                result_url=f"/{result.match_id}/index.html",
                message=f"Ready: {len(result.exported_clips)} clip(s) exported.",
            )
        except Exception as exc:
            self._update(
                job_id,
                status="error",
                error=str(exc),
                message=f"Failed: {exc}",
            )


def make_request_handler(
    job_manager: JobManager,
) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP request handler bound to job_manager."""
    root_dir = job_manager.deliverables_root.resolve()

    class SidekickHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "mode": "hockey_sidekick_server"})
                return

            if path == "/api/jobs":
                self._send_json(HTTPStatus.OK, {"jobs": job_manager.list_jobs()})
                return

            if path.startswith("/api/jobs/"):
                job_id = path[len("/api/jobs/") :].strip("/")
                job = job_manager.get_job(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                else:
                    self._send_json(HTTPStatus.OK, job)
                return

            # Static file serving from deliverables/ipad_ready
            rel = path.lstrip("/")
            if not rel:
                rel = "index.html"
            target = (root_dir / rel).resolve()
            if not str(target).startswith(str(root_dir)):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if target.is_dir():
                target = target / "index.html"
            if not target.exists() or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            ctype = ctype or "application/octet-stream"
            file_size = target.stat().st_size

            # Support Range requests for MP4 scrubbing in Safari / iPad
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                spec = range_header[6:].split(",")[0].strip()
                start_s, _, end_s = spec.partition("-")
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else file_size - 1
                end = min(end, file_size - 1)
                if start > end or start >= file_size:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self._send_cors_headers()
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with target.open("rb") as fh:
                    fh.seek(start)
                    self.wfile.write(fh.read(length))
                return

            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            with target.open("rb") as fh:
                while chunk := fh.read(65536):
                    self.wfile.write(chunk)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/youtube":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            url = str(data.get("url", "")).strip()
            profile = str(data.get("profile", "halftime_fast"))
            live_sec = float(data.get("live_duration_sec", 120.0))
            match_id = data.get("match_id")
            live_from_start = bool(data.get("live_from_start", False))

            try:
                job = job_manager.start_youtube_job(
                    url=url,
                    profile=profile,
                    live_duration_sec=live_sec,
                    match_id=str(match_id) if match_id else None,
                    live_from_start=live_from_start,
                )
                self._send_json(HTTPStatus.ACCEPTED, asdict(job))
            except YouTubeIngestError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return SidekickHandler


def run_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    inbox_dir: str | Path = "watch_inbox",
    runs_root: str | Path = "runs",
    deliverables_root: str | Path = "deliverables/ipad_ready",
    profile: str = "halftime_fast",
    calibration_path: str | Path | None = None,
    enable_watch: bool = True,
) -> None:
    """Start the Hockey Sidekick web UI + API server (and optional watch_inbox daemon)."""
    job_manager = JobManager(
        runs_root=runs_root,
        deliverables_root=deliverables_root,
        inbox_dir=inbox_dir,
    )
    if enable_watch:
        daemon = WatchFolderDaemon(
            inbox_dir=inbox_dir,
            runs_root=runs_root,
            deliverables_root=deliverables_root,
            profile=profile,
            calibration_path=calibration_path,
        )
        t = threading.Thread(target=daemon.watch_forever, daemon=True)
        t.start()

    server = ThreadingHTTPServer((host, port), make_request_handler(job_manager))
    print(f"Hockey Sidekick UI running at http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
