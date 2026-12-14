"""Spatial, lineup-segmented, and tactical analytics for field hockey."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from hockey_sidekick.pitch import FIHPitch
from hockey_sidekick.schemas import (
    CoachingBrief,
    LowConfidenceWindow,
    MatchEvent,
    PlayerTrack,
    TeamSide,
    TrackingFrame,
)

DEFAULT_EVENT_WEIGHTS: dict[str, float] = {
    "PENALTY_CORNER": 5.0,
    "SHOT": 4.5,
    "CIRCLE_ENTRY": 4.0,
    "TURNOVER_WON": 3.5,
    "PRESS_TRIGGER": 3.0,
    "ENTRY_23M": 2.2,
    "TURNOVER_LOST": 2.0,
    "COACH_CUE": 1.8,
    "CARD": 1.5,
    "SUBSTITUTION": 0.5,
}


@dataclass
class LineupSegmentMetrics:
    unit_id: int
    start_sec: float
    end_sec: float
    home_active_ids: list[str]
    away_active_ids: list[str]
    home_defensive_line_x_m: float | None
    home_pressing_line_x_m: float | None
    home_spread_length_m: float | None
    home_spread_width_m: float | None
    home_hull_area_m2: float | None
    home_median_spacing_m: float | None


def _active_outfield_coords(
    players: list[PlayerTrack],
    team: TeamSide,
    include_gk: bool = False,
) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    for p in players:
        if not p.on_pitch or p.team != team:
            continue
        if not include_gk and p.role.upper() == "GK":
            continue
        if p.x_m is None or p.y_m is None:
            continue
        pts.append((p.x_m, p.y_m))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def compute_frame_team_metrics(
    frame: TrackingFrame,
    team: TeamSide = "HOME",
    attacking_direction: str = "right",
) -> dict[str, float | None]:
    """Compute defensive line, pressing line, spread, hull area, and median spacing."""
    coords = _active_outfield_coords(frame.players, team=team, include_gk=False)
    if len(coords) == 0:
        return {
            "defensive_line_x_m": None,
            "pressing_line_x_m": None,
            "spread_length_m": None,
            "spread_width_m": None,
            "hull_area_m2": None,
            "median_spacing_m": None,
        }

    xs = coords[:, 0]
    ys = coords[:, 1]
    if attacking_direction == "right":
        def_line = float(np.min(xs))
        press_line = float(np.max(xs))
    else:
        def_line = float(np.max(xs))
        press_line = float(np.min(xs))

    spread_len = float(np.max(xs) - np.min(xs))
    spread_w = float(np.max(ys) - np.min(ys))

    hull_area: float | None = 0.0
    if len(coords) >= 3:
        try:
            hull = ConvexHull(coords)
            # In 2D scipy ConvexHull, `volume` is area and `area` is perimeter.
            hull_area = float(hull.volume)
        except QhullError:
            hull_area = 0.0

    median_spacing: float | None = None
    if len(coords) >= 2:
        diff = coords[:, None, :] - coords[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        tri = dists[np.triu_indices(len(coords), k=1)]
        if len(tri) > 0:
            median_spacing = float(np.median(tri))

    return {
        "defensive_line_x_m": round(def_line, 2),
        "pressing_line_x_m": round(press_line, 2),
        "spread_length_m": round(spread_len, 2),
        "spread_width_m": round(spread_w, 2),
        "hull_area_m2": round(hull_area, 2) if hull_area is not None else None,
        "median_spacing_m": round(median_spacing, 2) if median_spacing is not None else None,
    }


def segment_metrics_by_lineup(
    frames: list[TrackingFrame],
    events: list[MatchEvent],
) -> list[LineupSegmentMetrics]:
    """Segment spatial metrics across SUBSTITUTION boundaries so rotations aren't blurred."""
    if not frames:
        return []

    sub_times = sorted(e.timestamp_sec for e in events if e.event_type == "SUBSTITUTION")
    boundaries = [frames[0].timestamp_sec] + [
        t for t in sub_times if frames[0].timestamp_sec < t < frames[-1].timestamp_sec
    ] + [frames[-1].timestamp_sec + 1e-6]

    segments: list[LineupSegmentMetrics] = []
    for idx in range(len(boundaries) - 1):
        t0, t1 = boundaries[idx], boundaries[idx + 1]
        seg_frames = [f for f in frames if t0 <= f.timestamp_sec < t1]
        if not seg_frames:
            continue

        def_lines: list[float] = []
        press_lines: list[float] = []
        lengths: list[float] = []
        widths: list[float] = []
        hulls: list[float] = []
        spacings: list[float] = []

        for f in seg_frames:
            m = compute_frame_team_metrics(f, team="HOME")
            if m["defensive_line_x_m"] is not None:
                def_lines.append(m["defensive_line_x_m"])
            if m["pressing_line_x_m"] is not None:
                press_lines.append(m["pressing_line_x_m"])
            if m["spread_length_m"] is not None:
                lengths.append(m["spread_length_m"])
            if m["spread_width_m"] is not None:
                widths.append(m["spread_width_m"])
            if m["hull_area_m2"] is not None:
                hulls.append(m["hull_area_m2"])
            if m["median_spacing_m"] is not None:
                spacings.append(m["median_spacing_m"])

        mid_frame = seg_frames[len(seg_frames) // 2]
        home_active = sorted(
            p.track_id for p in mid_frame.players if p.team == "HOME" and p.on_pitch
        )
        away_active = sorted(
            p.track_id for p in mid_frame.players if p.team == "AWAY" and p.on_pitch
        )

        segments.append(
            LineupSegmentMetrics(
                unit_id=idx + 1,
                start_sec=round(seg_frames[0].timestamp_sec, 2),
                end_sec=round(seg_frames[-1].timestamp_sec, 2),
                home_active_ids=home_active,
                away_active_ids=away_active,
                home_defensive_line_x_m=round(float(np.mean(def_lines)), 2) if def_lines else None,
                home_pressing_line_x_m=round(float(np.mean(press_lines)), 2) if press_lines else None,
                home_spread_length_m=round(float(np.mean(lengths)), 2) if lengths else None,
                home_spread_width_m=round(float(np.mean(widths)), 2) if widths else None,
                home_hull_area_m2=round(float(np.mean(hulls)), 2) if hulls else None,
                home_median_spacing_m=round(float(np.mean(spacings)), 2) if spacings else None,
            )
        )
    return segments


def compute_space_control_grid(
    frame: TrackingFrame,
    pitch: FIHPitch | None = None,
    nx: int = 18,
    ny: int = 11,
) -> np.ndarray:
    """Return (ny, nx) grid in [-1.0, 1.0] where +1 is HOME control and -1 is AWAY."""
    p = pitch or FIHPitch()
    xs = np.linspace(p.length_m / (2 * nx), p.length_m * (1 - 1 / (2 * nx)), nx)
    ys = np.linspace(p.width_m / (2 * ny), p.width_m * (1 - 1 / (2 * ny)), ny)
    gx, gy = np.meshgrid(xs, ys)
    grid_pts = np.stack([gx, gy], axis=-1)  # (ny, nx, 2)

    home_pts = _active_outfield_coords(frame.players, "HOME", include_gk=True)
    away_pts = _active_outfield_coords(frame.players, "AWAY", include_gk=True)

    if len(home_pts) == 0 and len(away_pts) == 0:
        return np.zeros((ny, nx), dtype=np.float32)

    if len(home_pts) > 0:
        hd = np.min(np.linalg.norm(grid_pts[:, :, None, :] - home_pts[None, None, :, :], axis=-1), axis=-1)
    else:
        hd = np.full((ny, nx), 999.0)

    if len(away_pts) > 0:
        ad = np.min(np.linalg.norm(grid_pts[:, :, None, :] - away_pts[None, None, :, :], axis=-1), axis=-1)
    else:
        ad = np.full((ny, nx), 999.0)

    # Smooth ownership score in [-1, 1]
    control = np.tanh((ad - hd) / 4.0)
    return control.astype(np.float32)


def compute_ball_heatmap(
    frames: list[TrackingFrame],
    pitch: FIHPitch | None = None,
    nx: int = 18,
    ny: int = 11,
) -> np.ndarray:
    """Return normalized (ny, nx) spatial density heatmap of valid ball positions."""
    p = pitch or FIHPitch()
    grid = np.zeros((ny, nx), dtype=np.float32)
    for f in frames:
        if f.ball.source == "LOST" or f.ball.x_m is None or f.ball.y_m is None:
            continue
        ix = min(nx - 1, max(0, int((f.ball.x_m / p.length_m) * nx)))
        iy = min(ny - 1, max(0, int((f.ball.y_m / p.width_m) * ny)))
        grid[iy, ix] += 1.0
    max_val = float(np.max(grid))
    if max_val > 0.0:
        grid /= max_val
    return grid


def aggregate_events(events: list[MatchEvent]) -> dict[str, Any]:
    """Aggregate events by type, quarter, zone, and play phase."""
    by_type = Counter(e.event_type for e in events)
    by_quarter: dict[str, dict[str, int]] = {}
    by_phase = Counter(e.phase for e in events)
    by_zone = Counter(e.zone or "UNMAPPED" for e in events)

    for e in events:
        q_bucket = by_quarter.setdefault(e.quarter, {})
        q_bucket[e.event_type] = q_bucket.get(e.event_type, 0) + 1

    return {
        "total_events": len(events),
        "by_type": dict(by_type),
        "by_quarter": by_quarter,
        "by_phase": dict(by_phase),
        "by_zone": dict(by_zone),
    }


def rank_moments(
    events: list[MatchEvent],
    frames: list[TrackingFrame],
    max_clips: int = 3,
    pre_event_sec: float = 8.0,
    post_event_sec: float = 4.0,
    priority_events: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank top moments and attach outcome-anchored clip windows."""
    if not events or max_clips <= 0:
        return []

    max_t = frames[-1].timestamp_sec if frames else max(e.timestamp_sec for e in events) + post_event_sec
    priority_set = set(priority_events or [])

    scored: list[tuple[float, MatchEvent]] = []
    for ev in events:
        base = DEFAULT_EVENT_WEIGHTS.get(ev.event_type, 1.0)
        if ev.event_type in priority_set:
            base += 1.5
        if ev.source == "VOICE_BREADCRUMB":
            base += 0.8
        score = round(base * max(0.3, ev.confidence), 3)
        scored.append((score, ev))

    scored.sort(key=lambda item: (-item[0], item[1].timestamp_sec))

    selected: list[dict[str, Any]] = []
    for score, ev in scored:
        start_s = max(0.0, round(ev.timestamp_sec - pre_event_sec, 2))
        end_s = min(max_t, round(ev.timestamp_sec + post_event_sec, 2))
        # Deduplicate heavily overlapping windows
        if any(abs(ev.timestamp_sec - m["timestamp_sec"]) < 5.0 for m in selected):
            continue
        selected.append(
            {
                "event_id": ev.event_id,
                "event_type": ev.event_type,
                "team": ev.team,
                "quarter": ev.quarter,
                "clock_mmss": ev.clock_mmss,
                "timestamp_sec": ev.timestamp_sec,
                "clip_start_sec": start_s,
                "clip_end_sec": end_s,
                "score": score,
                "phase": ev.phase,
                "zone": ev.zone,
                "notes": ev.notes,
            }
        )
        if len(selected) >= max_clips:
            break

    return selected


def generate_coaching_brief(
    match_id: str,
    profile: str,
    frames: list[TrackingFrame],
    events: list[MatchEvent],
    low_confidence_windows: list[LowConfidenceWindow],
    max_clips: int = 3,
    pre_event_sec: float = 8.0,
    post_event_sec: float = 4.0,
    priority_events: list[str] | None = None,
    budget_cutoff_reached: bool = False,
) -> CoachingBrief:
    """Generate a concise, coach-readable Markdown + structured CoachingBrief."""
    quarters = sorted({f.quarter for f in frames} | {e.quarter for e in events})
    agg = aggregate_events(events)
    segments = segment_metrics_by_lineup(frames, events)
    top_moments = rank_moments(
        events=events,
        frames=frames,
        max_clips=max_clips,
        pre_event_sec=pre_event_sec,
        post_event_sec=post_event_sec,
        priority_events=priority_events,
    )

    by_type = agg["by_type"]
    circle_entries = by_type.get("CIRCLE_ENTRY", 0)
    pcs = by_type.get("PENALTY_CORNER", 0)
    turnovers_won = by_type.get("TURNOVER_WON", 0)
    press_triggers = by_type.get("PRESS_TRIGGER", 0)

    headline = (
        f"{match_id} ({profile}): {circle_entries} circle entries, "
        f"{pcs} penalty corners, {turnovers_won} turnovers won across {', '.join(quarters) or 'N/A'}."
    )

    observations: list[str] = []
    if segments:
        first_seg = segments[0]
        last_seg = segments[-1]
        observations.append(
            f"Lineup segmentation: {len(segments)} active unit(s) tracked across substitutions."
        )
        if first_seg.home_defensive_line_x_m is not None:
            observations.append(
                f"Unit 1 avg defensive line at {first_seg.home_defensive_line_x_m}m "
                f"and pressing line at {first_seg.home_pressing_line_x_m}m "
                f"(median spacing {first_seg.home_median_spacing_m}m)."
            )
        if len(segments) > 1 and last_seg.home_median_spacing_m is not None:
            observations.append(
                f"Post-rotation Unit {last_seg.unit_id} median spacing: {last_seg.home_median_spacing_m}m."
            )
    if press_triggers > 0:
        observations.append(
            f"High press logged {press_triggers} trigger(s) yielding {turnovers_won} turnover(s) won."
        )
    if budget_cutoff_reached:
        observations.append(
            "Time-budget ceiling reached: secondary rendering stopped early to publish priority clips."
        )

    low_conf_notes = [
        f"{w.quarter} ({w.start_sec:.1f}s–{w.end_sec:.1f}s): {w.reason} [{', '.join(w.affected_entities)}]"
        for w in low_confidence_windows
    ]

    action_cues: list[str] = []
    if circle_entries > 0 and pcs == 0:
        action_cues.append("Convert circle entries into foot-touches/PC outcomes on baseline.")
    else:
        action_cues.append("Maintain weak-side transfer width before attacking the right channel.")
    if turnovers_won >= 2:
        action_cues.append("Keep front-screen press lock on opponent outlet; counter immediately.")

    key_metrics: dict[str, Any] = {
        "event_counts": by_type,
        "by_quarter": agg["by_quarter"],
        "by_phase": agg["by_phase"],
        "lineup_segments": [
            {
                "unit_id": s.unit_id,
                "start_sec": s.start_sec,
                "end_sec": s.end_sec,
                "defensive_line_x_m": s.home_defensive_line_x_m,
                "pressing_line_x_m": s.home_pressing_line_x_m,
                "median_spacing_m": s.home_median_spacing_m,
                "hull_area_m2": s.home_hull_area_m2,
            }
            for s in segments
        ],
    }

    md_lines = [
        f"# Coaching Brief — {match_id}",
        f"**Profile:** `{profile}` | **Quarters:** {', '.join(quarters) or 'N/A'}",
        "",
        f"## Headline",
        headline,
        "",
        "## Tactical Observations",
        *[f"- {obs}" for obs in observations],
        "",
        "## Top Moments",
        *[
            f"- **{m['quarter']} {m['clock_mmss']}** `{m['event_type']}` ({m['team']}) "
            f"[{m['clip_start_sec']:.1f}s–{m['clip_end_sec']:.1f}s]: {m['notes']}"
            for m in top_moments
        ],
        "",
        "## Action Cues",
        *[f"- {cue}" for cue in action_cues],
    ]
    if low_conf_notes:
        md_lines.extend(["", "## Spatial Uncertainty / Low-Confidence Windows", *[f"- {n}" for n in low_conf_notes]])

    return CoachingBrief(
        match_id=match_id,
        profile=profile,
        generated_at=datetime.now(timezone.utc).isoformat(),
        quarters_covered=quarters,
        headline_summary=headline,
        tactical_observations=observations,
        key_metrics=key_metrics,
        top_moments=top_moments,
        low_confidence_notes=low_conf_notes,
        action_cues=action_cues,
        budget_cutoff_reached=budget_cutoff_reached,
        markdown_text="\n".join(md_lines) + "\n",
    )
