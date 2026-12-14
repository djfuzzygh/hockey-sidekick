"""FIH standard 91.4m x 55.0m field hockey pitch geometry and coordinate transforms."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "pitch_fih_standard.json"
)

AttackingDirection = Literal["right", "left"]


@dataclass(frozen=True)
class FIHPitch:
    """Exact FIH 91.4m x 55.0m pitch dimensions and geometry queries."""

    length_m: float = 91.4
    width_m: float = 55.0
    center_line_x_m: float = 45.7
    mid_width_y_m: float = 27.5
    line_23m_left_x_m: float = 22.9
    line_23m_right_x_m: float = 68.5
    shooting_circle_radius_m: float = 14.63
    goal_width_m: float = 3.66
    goal_depth_m: float = 1.2
    goal_y_min_m: float = 25.67
    goal_y_max_m: float = 29.33
    penalty_spot_distance_m: float = 6.4

    @classmethod
    def from_json(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> FIHPitch:
        target = Path(path)
        if not target.exists():
            return cls()
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls(
            length_m=float(data.get("pitch_length_m", 91.4)),
            width_m=float(data.get("pitch_width_m", 55.0)),
            center_line_x_m=float(data.get("center_line_x_m", 45.7)),
            mid_width_y_m=float(data.get("mid_width_y_m", 27.5)),
            line_23m_left_x_m=float(data.get("line_23m_left_x_m", 22.9)),
            line_23m_right_x_m=float(data.get("line_23m_right_x_m", 68.5)),
            shooting_circle_radius_m=float(data.get("shooting_circle_radius_m", 14.63)),
            goal_width_m=float(data.get("goal_width_m", 3.66)),
            goal_depth_m=float(data.get("goal_depth_m", 1.2)),
            goal_y_min_m=float(data.get("goal_y_min_m", 25.67)),
            goal_y_max_m=float(data.get("goal_y_max_m", 29.33)),
            penalty_spot_distance_m=float(data.get("penalty_spot_distance_m", 6.4)),
        )

    @property
    def left_penalty_spot(self) -> tuple[float, float]:
        return (self.penalty_spot_distance_m, self.mid_width_y_m)

    @property
    def right_penalty_spot(self) -> tuple[float, float]:
        return (self.length_m - self.penalty_spot_distance_m, self.mid_width_y_m)

    def is_in_bounds(self, x_m: float, y_m: float, margin_m: float = 0.0) -> bool:
        return (
            -margin_m <= x_m <= self.length_m + margin_m
            and -margin_m <= y_m <= self.width_m + margin_m
        )

    def is_in_left_circle(self, x_m: float, y_m: float) -> bool:
        """Return True if (x_m, y_m) lies inside or on the left FIH shooting circle."""
        if x_m < 0.0 or y_m < 0.0 or y_m > self.width_m:
            return False
        r = self.shooting_circle_radius_m + 1e-9
        if self.goal_y_min_m <= y_m <= self.goal_y_max_m:
            return x_m <= r
        post_y = self.goal_y_min_m if y_m < self.goal_y_min_m else self.goal_y_max_m
        return math.hypot(x_m - 0.0, y_m - post_y) <= r

    def is_in_right_circle(self, x_m: float, y_m: float) -> bool:
        """Return True if (x_m, y_m) lies inside or on the right FIH shooting circle."""
        if x_m > self.length_m or y_m < 0.0 or y_m > self.width_m:
            return False
        r = self.shooting_circle_radius_m + 1e-9
        if self.goal_y_min_m <= y_m <= self.goal_y_max_m:
            return (self.length_m - x_m) <= r
        post_y = self.goal_y_min_m if y_m < self.goal_y_min_m else self.goal_y_max_m
        return math.hypot(self.length_m - x_m, y_m - post_y) <= r

    def is_in_any_circle(self, x_m: float, y_m: float) -> bool:
        return self.is_in_left_circle(x_m, y_m) or self.is_in_right_circle(x_m, y_m)

    def classify_zone(
        self,
        x_m: float,
        y_m: float,
        attacking_direction: AttackingDirection = "right",
    ) -> str:
        """Classify (x_m, y_m) into FIH tactical zones relative to attacking_direction."""
        if not self.is_in_bounds(x_m, y_m):
            return "OUT_OF_BOUNDS"

        if attacking_direction == "right":
            if self.is_in_right_circle(x_m, y_m):
                return "CIRCLE_ATT"
            if self.is_in_left_circle(x_m, y_m):
                return "CIRCLE_DEF"
            if x_m >= self.line_23m_right_x_m:
                return "ATT_23M"
            if x_m >= self.center_line_x_m:
                return "ATT_BUILD"
            if x_m >= self.line_23m_left_x_m:
                return "DEF_OUTLET"
            return "DEF_DEEP"

        # attacking_direction == "left"
        if self.is_in_left_circle(x_m, y_m):
            return "CIRCLE_ATT"
        if self.is_in_right_circle(x_m, y_m):
            return "CIRCLE_DEF"
        if x_m <= self.line_23m_left_x_m:
            return "ATT_23M"
        if x_m <= self.center_line_x_m:
            return "ATT_BUILD"
        if x_m <= self.line_23m_right_x_m:
            return "DEF_OUTLET"
        return "DEF_DEEP"

    def meters_to_pixels(
        self,
        x_m: float,
        y_m: float,
        canvas_width_px: int,
        canvas_height_px: int,
        padding_px: int = 80,
    ) -> tuple[int, int]:
        """Map pitch meters (X in [0, 91.4], Y in [0, 55.0]) to pixel (u, v)."""
        usable_w = max(1, canvas_width_px - 2 * padding_px)
        usable_h = max(1, canvas_height_px - 2 * padding_px)
        scale = min(usable_w / self.length_m, usable_h / self.width_m)
        draw_w = self.length_m * scale
        draw_h = self.width_m * scale
        origin_x = (canvas_width_px - draw_w) / 2.0
        origin_y = (canvas_height_px - draw_h) / 2.0
        u = int(round(origin_x + x_m * scale))
        v = int(round(origin_y + y_m * scale))
        return (u, v)

    def pixels_to_meters(
        self,
        u: float,
        v: float,
        canvas_width_px: int,
        canvas_height_px: int,
        padding_px: int = 80,
    ) -> tuple[float, float]:
        """Map canvas pixel (u, v) back to pitch meters (x_m, y_m)."""
        usable_w = max(1, canvas_width_px - 2 * padding_px)
        usable_h = max(1, canvas_height_px - 2 * padding_px)
        scale = min(usable_w / self.length_m, usable_h / self.width_m)
        draw_w = self.length_m * scale
        draw_h = self.width_m * scale
        origin_x = (canvas_width_px - draw_w) / 2.0
        origin_y = (canvas_height_px - draw_h) / 2.0
        x_m = (u - origin_x) / scale
        y_m = (v - origin_y) / scale
        return (x_m, y_m)

    def pitch_rect_pixels(
        self,
        canvas_width_px: int,
        canvas_height_px: int,
        padding_px: int = 80,
    ) -> tuple[int, int, int, int, float]:
        """Return (origin_x, origin_y, draw_w, draw_h, px_per_meter)."""
        usable_w = max(1, canvas_width_px - 2 * padding_px)
        usable_h = max(1, canvas_height_px - 2 * padding_px)
        scale = min(usable_w / self.length_m, usable_h / self.width_m)
        draw_w = int(round(self.length_m * scale))
        draw_h = int(round(self.width_m * scale))
        origin_x = int(round((canvas_width_px - draw_w) / 2.0))
        origin_y = int(round((canvas_height_px - draw_h) / 2.0))
        return (origin_x, origin_y, draw_w, draw_h, scale)
