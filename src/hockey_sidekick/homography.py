"""Pixel <-> FIH pitch homography calibration, persistence, and drift checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from hockey_sidekick.pitch import FIHPitch


class CalibrationError(ValueError):
    """Raised when homography calibration is invalid, degenerate, or missing."""


@dataclass
class PitchHomography:
    """Cached pixel (u, v) <-> pitch (x_m, y_m) homography with sanity validation."""

    venue_camera: str
    pixel_points: list[list[float]]
    pitch_points: list[list[float]]
    matrix_h: np.ndarray  # 3x3 pixel -> pitch
    reprojection_error_m: float
    valid: bool
    status: str

    @classmethod
    def fit(
        cls,
        venue_camera: str,
        pixel_points: Sequence[Sequence[float]],
        pitch_points: Sequence[Sequence[float]],
        max_reprojection_error_m: float = 2.5,
        pitch: FIHPitch | None = None,
    ) -> PitchHomography:
        if len(pixel_points) < 4 or len(pitch_points) < 4:
            raise CalibrationError("At least 4 corresponding point pairs are required.")
        if len(pixel_points) != len(pitch_points):
            raise CalibrationError("pixel_points and pitch_points must have equal length.")

        p = pitch or FIHPitch()
        src = np.asarray(pixel_points, dtype=np.float64)
        dst = np.asarray(pitch_points, dtype=np.float64)

        for x_m, y_m in dst:
            if not p.is_in_bounds(float(x_m), float(y_m), margin_m=2.0):
                raise CalibrationError(
                    f"Pitch calibration point ({x_m}, {y_m}) is outside FIH pitch bounds."
                )

        matrix_h, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if matrix_h is None or matrix_h.shape != (3, 3):
            raise CalibrationError("cv2.findHomography failed to compute a valid 3x3 matrix.")

        det = float(np.linalg.det(matrix_h))
        cond = float(np.linalg.cond(matrix_h))
        if abs(det) < 1e-10 or cond > 1e8:
            raise CalibrationError(
                f"Degenerate homography matrix (det={det:.3e}, cond={cond:.3e})."
            )

        # Compute reprojection error in meters
        projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix_h).reshape(-1, 2)
        errors = np.linalg.norm(projected - dst, axis=1)
        mean_err = float(np.mean(errors))

        if mean_err > max_reprojection_error_m:
            raise CalibrationError(
                f"Calibration reprojection error {mean_err:.3f}m exceeds limit {max_reprojection_error_m:.3f}m."
            )

        return cls(
            venue_camera=venue_camera,
            pixel_points=[[float(u), float(v)] for u, v in src],
            pitch_points=[[float(x), float(y)] for x, y in dst],
            matrix_h=matrix_h,
            reprojection_error_m=round(mean_err, 4),
            valid=True,
            status="ok",
        )

    def pixel_to_pitch(
        self,
        u: float,
        v: float,
        pitch: FIHPitch | None = None,
        margin_m: float = 3.0,
    ) -> tuple[float, float, bool]:
        """Project pixel (u, v) to (x_m, y_m, in_bounds)."""
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, self.matrix_h)[0, 0]
        x_m, y_m = float(out[0]), float(out[1])
        p = pitch or FIHPitch()
        in_bounds = p.is_in_bounds(x_m, y_m, margin_m=margin_m)
        return (x_m, y_m, in_bounds)

    def pitch_to_pixel(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project pitch (x_m, y_m) back to pixel (u, v)."""
        inv_h = np.linalg.inv(self.matrix_h)
        pt = np.array([[[float(x_m), float(y_m)]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, inv_h)[0, 0]
        return (float(out[0]), float(out[1]))

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "venue_camera": self.venue_camera,
            "pixel_points": self.pixel_points,
            "pitch_points": self.pitch_points,
            "matrix_h": self.matrix_h.tolist(),
            "reprojection_error_m": self.reprojection_error_m,
            "valid": self.valid,
            "status": self.status,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> PitchHomography:
        target = Path(path)
        if not target.exists():
            raise CalibrationError(f"Calibration file not found: {target}")
        data = json.loads(target.read_text(encoding="utf-8"))
        matrix_h = np.asarray(data["matrix_h"], dtype=np.float64)
        if matrix_h.shape != (3, 3):
            raise CalibrationError(f"Invalid matrix_h shape in {target}")
        return cls(
            venue_camera=str(data.get("venue_camera", target.stem)),
            pixel_points=list(data.get("pixel_points", [])),
            pitch_points=list(data.get("pitch_points", [])),
            matrix_h=matrix_h,
            reprojection_error_m=float(data.get("reprojection_error_m", 0.0)),
            valid=bool(data.get("valid", True)),
            status=str(data.get("status", "ok")),
        )


def check_calibration_drift(
    current: PitchHomography,
    reference: PitchHomography,
    sample_pixels: Sequence[tuple[float, float]] = ((320.0, 240.0), (1600.0, 240.0), (960.0, 540.0)),
    max_drift_m: float = 2.0,
) -> tuple[bool, float]:
    """Return (is_stable, max_observed_drift_m) between two calibrations."""
    drifts: list[float] = []
    for u, v in sample_pixels:
        x1, y1, _ = current.pixel_to_pitch(u, v)
        x2, y2, _ = reference.pixel_to_pitch(u, v)
        drifts.append(float(np.hypot(x1 - x2, y1 - y2)))
    max_d = max(drifts) if drifts else 0.0
    return (max_d <= max_drift_m, round(max_d, 4))
