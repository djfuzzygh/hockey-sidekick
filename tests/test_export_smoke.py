"""Gate 3 tests: 1080p frame rendering, H.264 MP4 export smoke check, and headless viewer."""

from __future__ import annotations

from pathlib import Path

import cv2

from hockey_sidekick.demo_data import generate_demo_match
from hockey_sidekick.exporter import RenderOptions, export_clip_mp4, render_frame_bgr
from hockey_sidekick.viewer import ReplayViewer


def test_render_frame_1080p_and_export_mp4(tmp_path: Path) -> None:
    demo = generate_demo_match(seed=42, duration_sec_per_quarter=10.0, fps=2.0)
    sample_frames = demo.frames[:12]

    # Single frame render check
    frame_img = render_frame_bgr(
        frame=sample_frames[0],
        history=sample_frames[:1],
        events=demo.events,
        opts=RenderOptions(show_space_control=True),
    )
    assert frame_img.shape == (1080, 1920, 3)

    # Export real 1920x1080 H.264 MP4
    out_mp4 = tmp_path / "smoke_1080p.mp4"
    result = export_clip_mp4(
        frames=sample_frames,
        output_path=out_mp4,
        events=demo.events,
        fps=5.0,
    )
    assert result.exists()
    assert result.stat().st_size > 5000

    cap = cv2.VideoCapture(str(result))
    assert cap.isOpened()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    assert width == 1920
    assert height == 1080
    assert frame_count >= 10


def test_headless_replay_viewer_smoke() -> None:
    demo = generate_demo_match(seed=42, duration_sec_per_quarter=8.0, fps=2.0)
    viewer = ReplayViewer(frames=demo.frames[:10], events=demo.events, headless=True)
    viewer.toggle_layer("4")
    viewer.jump_to_next_event()
    ticks = viewer.run(max_ticks=3)
    assert ticks == 3
