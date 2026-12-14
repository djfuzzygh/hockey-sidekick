"""Watch-folder daemon polling watch_inbox/ with file-size stabilization debounce."""

from __future__ import annotations

import time
from pathlib import Path

from hockey_sidekick.agents import MatchPipelineOrchestrator, PipelineResult

VIDEO_EXTS = {".mp4", ".mov", ".mkv"}
EVENT_EXTS = {".jsonl"}
AUDIO_EXTS = {".wav", ".m4a", ".mp3"}


class WatchFolderDaemon:
    """Polls watch_inbox/ for incoming media/events/audio and triggers the orchestrator."""

    def __init__(
        self,
        inbox_dir: str | Path = "watch_inbox",
        runs_root: str | Path = "runs",
        deliverables_root: str | Path = "deliverables/ipad_ready",
        profile: str = "halftime_fast",
        calibration_path: str | Path | None = None,
        stabilize_sec: float = 1.0,
    ) -> None:
        self.inbox_dir = Path(inbox_dir)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.calibration_path = Path(calibration_path) if calibration_path else None
        self.stabilize_sec = stabilize_sec
        self.orchestrator = MatchPipelineOrchestrator(
            runs_root=runs_root,
            deliverables_root=deliverables_root,
        )
        self._processed: set[Path] = set()
        self._size_snapshots: dict[Path, tuple[int, float]] = {}

    def _is_stable(self, path: Path, now: float) -> bool:
        try:
            size = path.stat().st_size
        except OSError:
            return False
        prev = self._size_snapshots.get(path)
        if prev is None or prev[0] != size:
            self._size_snapshots[path] = (size, now)
            return False
        return (now - prev[1]) >= self.stabilize_sec

    def scan_once(self) -> list[PipelineResult]:
        """Scan inbox once; process any stabilized video or standalone event log."""
        now = time.monotonic()
        results: list[PipelineResult] = []
        files = sorted(p for p in self.inbox_dir.iterdir() if p.is_file() and not p.name.startswith("."))

        videos = [p for p in files if p.suffix.lower() in VIDEO_EXTS and p not in self._processed]
        events = [p for p in files if p.suffix.lower() in EVENT_EXTS]
        audios = [p for p in files if p.suffix.lower() in AUDIO_EXTS]

        for vid in videos:
            if not self._is_stable(vid, now):
                continue
            match_id = vid.stem
            matching_events = next((e for e in events if e.stem == match_id), None)
            matching_audios = [a for a in audios if a.stem.startswith(match_id)]
            res = self.orchestrator.run(
                match_id=match_id,
                profile=self.profile,
                video_path=vid,
                events_path=matching_events,
                calibration_path=self.calibration_path,
                voice_notes=matching_audios,
            )
            self._processed.add(vid)
            results.append(res)

        # Also support standalone event logs without video
        for ev_file in events:
            if ev_file in self._processed:
                continue
            if any(v.stem == ev_file.stem for v in files if v.suffix.lower() in VIDEO_EXTS):
                continue
            if not self._is_stable(ev_file, now):
                continue
            res = self.orchestrator.run(
                match_id=ev_file.stem,
                profile=self.profile,
                events_path=ev_file,
                calibration_path=self.calibration_path,
            )
            self._processed.add(ev_file)
            results.append(res)

        return results

    def watch_forever(self, poll_interval_sec: float = 1.0, max_polls: int | None = None) -> None:
        polls = 0
        while True:
            self.scan_once()
            polls += 1
            if max_polls is not None and polls >= max_polls:
                break
            time.sleep(poll_interval_sec)
