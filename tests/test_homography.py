"""Gate 4 tests: homography calibration, persistence, bounds, and drift checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from hockey_sidekick.homography import (
    CalibrationError,
    PitchHomography,
    check_calibration_drift,
)


def test_homography_fit_save_load_and_roundtrip(tmp_path: Path) -> None:
    pixel_pts = [(100, 100), (1820, 100), (1820, 980), (100, 980)]
    pitch_pts = [(0.0, 0.0), (91.4, 0.0), (91.4, 55.0), (0.0, 55.0)]

    homog = PitchHomography.fit("pitch1_cam", pixel_pts, pitch_pts)
    assert homog.valid is True
    assert homog.reprojection_error_m < 0.05

    x_m, y_m, in_b = homog.pixel_to_pitch(960, 540)
    assert in_b is True
    assert abs(x_m - 45.7) < 0.2
    assert abs(y_m - 27.5) < 0.2

    u, v = homog.pitch_to_pixel(45.7, 27.5)
    assert abs(u - 960.0) < 1.0
    assert abs(v - 540.0) < 1.0

    saved = homog.save(tmp_path / "pitch1_cam.json")
    loaded = PitchHomography.load(saved)
    assert loaded.venue_camera == "pitch1_cam"
    lx, ly, _ = loaded.pixel_to_pitch(960, 540)
    assert abs(lx - x_m) < 1e-6
    assert abs(ly - y_m) < 1e-6


def test_homography_fails_loudly_on_bad_points() -> None:
    # Fewer than 4 points
    with pytest.raises(CalibrationError):
        PitchHomography.fit("bad", [(0, 0), (10, 0), (10, 10)], [(0, 0), (91.4, 0), (91.4, 55.0)])

    # Out of pitch bounds
    with pytest.raises(CalibrationError):
        PitchHomography.fit(
            "oob",
            [(0, 0), (100, 0), (100, 100), (0, 100)],
            [(0, 0), (150.0, 0), (150.0, 55.0), (0, 55.0)],
        )

    # Collinear points (degenerate)
    with pytest.raises(CalibrationError):
        PitchHomography.fit(
            "collinear",
            [(0, 0), (10, 0), (20, 0), (30, 0)],
            [(0, 0), (10, 0), (20, 0), (30, 0)],
        )


def test_calibration_drift_detection() -> None:
    px = [(100, 100), (1820, 100), (1820, 980), (100, 980)]
    pt = [(0.0, 0.0), (91.4, 0.0), (91.4, 55.0), (0.0, 55.0)]
    ref = PitchHomography.fit("cam", px, pt)

    # Shifted camera by 250 pixels
    shifted_px = [(u + 250, v) for u, v in px]
    cur = PitchHomography.fit("cam", shifted_px, pt)
    stable, drift_m = check_calibration_drift(cur, ref, max_drift_m=2.0)
    assert stable is False
    assert drift_m > 2.0
