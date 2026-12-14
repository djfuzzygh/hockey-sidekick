"""Gate 2 tests: live event logger, voice breadcrumbs, lineup segmentation, and analytics."""

from __future__ import annotations

from pathlib import Path

from hockey_sidekick.analytics import (
    compute_ball_heatmap,
    compute_frame_team_metrics,
    compute_space_control_grid,
    generate_coaching_brief,
    rank_moments,
    segment_metrics_by_lineup,
)
from hockey_sidekick.demo_data import generate_demo_match
from hockey_sidekick.event_logger import EventLogger, MatchClockController


def test_clock_and_hotkey_logger(tmp_path: Path) -> None:
    clock = MatchClockController(quarter_duration_sec=900.0)
    clock.set_clock("Q1", "04:30")
    assert clock.quarter == "Q1"
    assert clock.clock_mmss == "04:30"

    jsonl_path = tmp_path / "events.jsonl"
    csv_path = tmp_path / "events.csv"
    logger = EventLogger(jsonl_path=jsonl_path, csv_path=csv_path, clock=clock)

    ev1 = logger.log_hotkey("C", team="HOME", x_m=83.0, y_m=27.5, notes="Circle entry")
    assert ev1.event_type == "CIRCLE_ENTRY"
    assert ev1.zone == "CIRCLE_ATT"
    assert ev1.source == "LIVE_TAP"

    ev2 = logger.log_hotkey("P", team="HOME", x_m=85.0, y_m=27.5)
    assert ev2.event_type == "PENALTY_CORNER"
    assert ev2.phase == "SET_PIECE_PC"

    # Voice breadcrumb with custom transcriber
    audio = tmp_path / "note_01.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    ev3 = logger.attach_voice_breadcrumb(
        audio,
        transcriber=lambda p: f"Switch weak side faster ({p.name})",
    )
    assert ev3.source == "VOICE_BREADCRUMB"
    assert ev3.audio_ref == str(audio)
    assert "Switch weak side faster" in ev3.notes

    loaded = logger.load_events()
    assert len(loaded) == 3
    assert csv_path.exists()
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 4  # header + 3 rows


def test_analytics_on_pitch_only_and_lineup_segmentation() -> None:
    demo = generate_demo_match(seed=42, duration_sec_per_quarter=20.0, fps=2.0)

    # Frame metrics ignore bench players (on_pitch == False) and GK
    m0 = compute_frame_team_metrics(demo.frames[0], team="HOME")
    assert m0["defensive_line_x_m"] is not None
    assert m0["pressing_line_x_m"] is not None
    assert m0["hull_area_m2"] is not None and m0["hull_area_m2"] > 0.0
    assert m0["median_spacing_m"] is not None and m0["median_spacing_m"] > 0.0

    # Lineup segmentation splits across SUBSTITUTION events
    segments = segment_metrics_by_lineup(demo.frames, demo.events)
    assert len(segments) >= 2
    assert len(segments[0].home_active_ids) == 11
    # HOME_12 replaced HOME_10 in Q2
    assert "HOME_10" in segments[0].home_active_ids
    assert "HOME_12" in segments[-1].home_active_ids
    assert "HOME_10" not in segments[-1].home_active_ids

    # Space control & heatmap
    sc = compute_space_control_grid(demo.frames[0])
    assert sc.shape == (11, 18)
    assert float(sc.min()) >= -1.0 and float(sc.max()) <= 1.0

    hm = compute_ball_heatmap(demo.frames)
    assert hm.shape == (11, 18)
    assert float(hm.max()) == 1.0


def test_moment_ranking_and_coaching_brief() -> None:
    demo = generate_demo_match(seed=42, duration_sec_per_quarter=30.0, fps=2.0)
    moments = rank_moments(
        events=demo.events,
        frames=demo.frames,
        max_clips=3,
        pre_event_sec=8.0,
        post_event_sec=4.0,
        priority_events=["CIRCLE_ENTRY", "PENALTY_CORNER", "TURNOVER_WON"],
    )
    assert len(moments) == 3
    for m in moments:
        assert m["clip_start_sec"] <= m["timestamp_sec"] <= m["clip_end_sec"]

    brief = generate_coaching_brief(
        match_id=demo.match_id,
        profile="halftime_fast",
        frames=demo.frames,
        events=demo.events,
        low_confidence_windows=demo.low_confidence_windows,
        max_clips=3,
    )
    assert brief.match_id == demo.match_id
    assert "Coaching Brief" in brief.markdown_text
    assert len(brief.top_moments) == 3
    assert len(brief.low_confidence_notes) >= 3
