"""Gate 1 tests: FIH 91.4m x 55.0m pitch geometry, circle checks, and schema serialization."""

from __future__ import annotations

from pathlib import Path

from hockey_sidekick.demo_data import generate_demo_match
from hockey_sidekick.pitch import FIHPitch
from hockey_sidekick.schemas import MatchEvent, TrackingFrame, read_jsonl, write_jsonl


def test_fih_pitch_dimensions_and_config() -> None:
    pitch = FIHPitch.from_json()
    assert pitch.length_m == 91.4
    assert pitch.width_m == 55.0
    assert pitch.center_line_x_m == 45.7
    assert pitch.line_23m_left_x_m == 22.9
    assert pitch.line_23m_right_x_m == 68.5
    assert pitch.shooting_circle_radius_m == 14.63
    assert pitch.left_penalty_spot == (6.4, 27.5)
    assert pitch.right_penalty_spot == (85.0, 27.5)


def test_shooting_circle_geometry() -> None:
    pitch = FIHPitch()
    # Left circle: straight top at X=14.63 for Y in [25.67, 29.33]
    assert pitch.is_in_left_circle(6.4, 27.5)
    assert pitch.is_in_left_circle(14.63, 27.5)
    assert not pitch.is_in_left_circle(14.65, 27.5)
    # Left circle arc from top post (0, 25.67)
    assert pitch.is_in_left_circle(0.0, 25.67 - 14.62)
    assert not pitch.is_in_left_circle(0.0, 25.67 - 14.65)
    assert pitch.is_in_any_circle(5.0, 27.5)

    # Right circle: straight top at X = 91.4 - 14.63 = 76.77
    assert pitch.is_in_right_circle(85.0, 27.5)
    assert pitch.is_in_right_circle(76.77, 27.5)
    assert not pitch.is_in_right_circle(76.75, 27.5)
    assert pitch.is_in_any_circle(85.0, 27.5)
    assert not pitch.is_in_any_circle(45.7, 27.5)


def test_zone_classification_and_pixel_roundtrip() -> None:
    pitch = FIHPitch()
    assert pitch.classify_zone(-0.1, 27.5) == "OUT_OF_BOUNDS"
    assert pitch.classify_zone(85.0, 27.5, "right") == "CIRCLE_ATT"
    assert pitch.classify_zone(6.4, 27.5, "right") == "CIRCLE_DEF"
    assert pitch.classify_zone(72.0, 10.0, "right") == "ATT_23M"
    assert pitch.classify_zone(55.0, 27.5, "right") == "ATT_BUILD"
    assert pitch.classify_zone(35.0, 27.5, "right") == "DEF_OUTLET"
    assert pitch.classify_zone(10.0, 5.0, "right") == "DEF_DEEP"

    # Left-attacking mirror
    assert pitch.classify_zone(6.4, 27.5, "left") == "CIRCLE_ATT"
    assert pitch.classify_zone(85.0, 27.5, "left") == "CIRCLE_DEF"

    # Pixel round-trip
    u, v = pitch.meters_to_pixels(45.7, 27.5, 1920, 1080, padding_px=80)
    rx, ry = pitch.pixels_to_meters(u, v, 1920, 1080, padding_px=80)
    assert abs(rx - 45.7) < 0.2
    assert abs(ry - 27.5) < 0.2


def test_demo_match_and_jsonl_roundtrip(tmp_path: Path) -> None:
    demo = generate_demo_match(seed=42, duration_sec_per_quarter=20.0, fps=2.0)
    assert len(demo.frames) == 160
    assert any(e.event_type == "SUBSTITUTION" for e in demo.events)
    assert any(e.event_type == "CIRCLE_ENTRY" for e in demo.events)
    assert any(e.event_type == "PENALTY_CORNER" for e in demo.events)
    assert len(demo.low_confidence_windows) >= 3

    sources = {f.ball.source for f in demo.frames}
    assert "DETECTED" in sources
    assert "OCCLUDED" in sources
    assert "LOST" in sources
    assert "INTERPOLATED" in sources

    frames_path = tmp_path / "frames.jsonl"
    events_path = tmp_path / "events.jsonl"
    write_jsonl(frames_path, demo.frames)
    write_jsonl(events_path, demo.events)

    loaded_frames = read_jsonl(frames_path, TrackingFrame)
    loaded_events = read_jsonl(events_path, MatchEvent)
    assert len(loaded_frames) == len(demo.frames)
    assert len(loaded_events) == len(demo.events)
    assert loaded_frames[0].ball.source == demo.frames[0].ball.source
