"""Gate 4 tests: watch daemon, agent orchestrator, halftime budget cutoff, and iPad output."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from hockey_sidekick.agents import MatchPipelineOrchestrator
from hockey_sidekick.demo_data import generate_demo_match
from hockey_sidekick.schemas import write_jsonl
from hockey_sidekick.tracker_pipeline import process_video_to_frames
from hockey_sidekick.watch_daemon import WatchFolderDaemon


def _create_synthetic_video(path: Path, num_frames: int = 12, fps: float = 5.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 180))
    for i in range(num_frames):
        frame = np.full((180, 320, 3), 40, dtype=np.uint8)
        # Moving white dot (ball) and player box
        cx = 30 + i * 20
        cv2.circle(frame, (cx % 300, 90), 4, (255, 255, 255), -1)
        cv2.rectangle(frame, (cx % 280, 110), ((cx % 280) + 18, 150), (220, 120, 30), -1)
        writer.write(frame)
    writer.release()
    return path


def test_halftime_fast_budget_cutoff_and_missing_calibration(tmp_path: Path) -> None:
    demo = generate_demo_match(seed=42, duration_sec_per_quarter=15.0, fps=2.0, match_id="ht_cutoff_test")
    orch = MatchPipelineOrchestrator(
        runs_root=tmp_path / "runs",
        deliverables_root=tmp_path / "deliverables",
    )

    # Zero-second budget forces immediate cutoff before secondary clip rendering
    res = orch.run(
        match_id="ht_cutoff_test",
        profile="halftime_fast",
        calibration_path=None,  # Missing calibration fallback
        time_budget_override_sec=0.0,
        frames_override=demo.frames,
        events_override=demo.events,
        low_conf_override=demo.low_confidence_windows,
    )

    assert res.manifest.calibration_valid is False
    assert "missing" in res.manifest.calibration_status
    assert res.budget_cutoff_reached is True
    assert res.exported_clips == []
    assert res.index_html_path.exists()
    assert (res.deliverable_dir / "coaching_brief.md").exists()
    assert (res.deliverable_dir / "coaching_brief.json").exists()
    assert "Time-budget ceiling reached" in res.brief.markdown_text


def test_orchestrator_ipad_ready_deliverables(tmp_path: Path) -> None:
    demo = generate_demo_match(seed=42, duration_sec_per_quarter=12.0, fps=2.0, match_id="ipad_test")
    orch = MatchPipelineOrchestrator(
        runs_root=tmp_path / "runs",
        deliverables_root=tmp_path / "deliverables",
    )
    res = orch.run(
        match_id="ipad_test",
        profile="halftime_fast",
        frames_override=demo.frames,
        events_override=demo.events,
        low_conf_override=demo.low_confidence_windows,
    )

    assert res.budget_cutoff_reached is False
    assert len(res.exported_clips) == 3
    for clip in res.exported_clips:
        assert clip.exists()
        assert clip.stat().st_size > 5000

    html_text = res.index_html_path.read_text(encoding="utf-8")
    assert "ipad_test" in html_text
    assert res.exported_clips[0].name in html_text


def test_tracker_pipeline_and_watch_daemon(tmp_path: Path) -> None:
    inbox = tmp_path / "watch_inbox"
    vid_path = _create_synthetic_video(inbox / "match_watch_01.mp4", num_frames=10, fps=5.0)
    demo = generate_demo_match(seed=7, duration_sec_per_quarter=5.0, fps=2.0, match_id="match_watch_01")
    write_jsonl(inbox / "match_watch_01.jsonl", demo.events[:4])

    # Direct tracker pipeline check
    tracked, low_conf = process_video_to_frames(vid_path, homography=None, frame_stride=2)
    assert len(tracked) == 5
    assert len(low_conf) >= 1

    # Watch daemon debounce: first scan snapshots size, second scan after stabilize_sec processes
    daemon = WatchFolderDaemon(
        inbox_dir=inbox,
        runs_root=tmp_path / "runs",
        deliverables_root=tmp_path / "deliverables",
        profile="halftime_fast",
        stabilize_sec=0.05,
    )
    first = daemon.scan_once()
    assert first == []
    time.sleep(0.08)
    second = daemon.scan_once()
    assert len(second) == 1
    assert second[0].match_id == "match_watch_01"
    assert second[0].index_html_path.exists()
