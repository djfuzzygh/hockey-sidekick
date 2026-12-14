"""Deterministic 1080p FIH pitch frame renderer and H.264 MP4 clip exporter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from hockey_sidekick.analytics import (
    compute_ball_heatmap,
    compute_frame_team_metrics,
    compute_space_control_grid,
)
from hockey_sidekick.pitch import FIHPitch
from hockey_sidekick.schemas import MatchEvent, TrackingFrame

WIDTH_1080P = 1920
HEIGHT_1080P = 1080


@dataclass
class RenderOptions:
    width: int = WIDTH_1080P
    height: int = HEIGHT_1080P
    padding_px: int = 90
    show_trails: bool = True
    show_def_line: bool = True
    show_hull: bool = True
    show_heatmap: bool = False
    show_space_control: bool = False
    trail_length: int = 12


def _draw_fih_pitch(
    canvas: np.ndarray,
    pitch: FIHPitch,
    opts: RenderOptions,
) -> None:
    """Draw FIH 91.4m x 55.0m pitch markings onto BGR canvas."""
    ox, oy, dw, dh, scale = pitch.pitch_rect_pixels(
        opts.width, opts.height, opts.padding_px
    )
    # Outer apron and turf
    canvas[:] = (22, 34, 28)
    cv2.rectangle(canvas, (ox - 18, oy - 18), (ox + dw + 18, oy + dh + 18), (28, 88, 52), -1)
    cv2.rectangle(canvas, (ox, oy), (ox + dw, oy + dh), (34, 118, 66), -1)

    white = (245, 245, 245)
    line_px = 2

    # Perimeter
    cv2.rectangle(canvas, (ox, oy), (ox + dw, oy + dh), white, line_px)

    # Center line and 23m lines
    for x_m in (pitch.line_23m_left_x_m, pitch.center_line_x_m, pitch.line_23m_right_x_m):
        u, _ = pitch.meters_to_pixels(x_m, 0.0, opts.width, opts.height, opts.padding_px)
        cv2.line(canvas, (u, oy), (u, oy + dh), white, line_px)

    # Goals (left & right)
    gy1 = pitch.meters_to_pixels(0.0, pitch.goal_y_min_m, opts.width, opts.height, opts.padding_px)[1]
    gy2 = pitch.meters_to_pixels(0.0, pitch.goal_y_max_m, opts.width, opts.height, opts.padding_px)[1]
    gd_px = max(6, int(round(pitch.goal_depth_m * scale)))
    cv2.rectangle(canvas, (ox - gd_px, gy1), (ox, gy2), white, line_px)
    cv2.rectangle(canvas, (ox + dw, gy1), (ox + dw + gd_px, gy2), white, line_px)

    # Penalty spots
    for sx, sy in (pitch.left_penalty_spot, pitch.right_penalty_spot):
        su, sv = pitch.meters_to_pixels(sx, sy, opts.width, opts.height, opts.padding_px)
        cv2.circle(canvas, (su, sv), 5, white, -1)

    # Shooting circles (14.63m radius arcs + 3.66m straight top)
    r_px = int(round(pitch.shooting_circle_radius_m * scale))
    # Left circle
    cv2.ellipse(canvas, (ox, gy1), (r_px, r_px), 0, 270, 360, white, line_px)
    cv2.ellipse(canvas, (ox, gy2), (r_px, r_px), 0, 0, 90, white, line_px)
    cv2.line(canvas, (ox + r_px, gy1), (ox + r_px, gy2), white, line_px)

    # Right circle
    rx = ox + dw
    cv2.ellipse(canvas, (rx, gy1), (r_px, r_px), 0, 180, 270, white, line_px)
    cv2.ellipse(canvas, (rx, gy2), (r_px, r_px), 0, 90, 180, white, line_px)
    cv2.line(canvas, (rx - r_px, gy1), (rx - r_px, gy2), white, line_px)


def _draw_grid_overlay(
    canvas: np.ndarray,
    grid: np.ndarray,
    pitch: FIHPitch,
    opts: RenderOptions,
    mode: str,
) -> None:
    ox, oy, dw, dh, _ = pitch.pitch_rect_pixels(opts.width, opts.height, opts.padding_px)
    ny, nx = grid.shape
    cell_w = dw / nx
    cell_h = dh / ny
    overlay = canvas.copy()
    for iy in range(ny):
        for ix in range(nx):
            val = float(grid[iy, ix])
            x1 = int(round(ox + ix * cell_w))
            y1 = int(round(oy + iy * cell_h))
            x2 = int(round(ox + (ix + 1) * cell_w))
            y2 = int(round(oy + (iy + 1) * cell_h))
            if mode == "heatmap":
                if val <= 0.02:
                    continue
                color = (0, int(140 * val), int(255 * val))
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            else:
                if abs(val) < 0.08:
                    continue
                if val > 0:
                    color = (int(220 * val), int(120 * val), 30)  # HOME blue-ish
                else:
                    color = (40, int(70 * abs(val)), int(220 * abs(val)))  # AWAY red-ish
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0.0, dst=canvas)


def render_frame_bgr(
    frame: TrackingFrame,
    history: Sequence[TrackingFrame] = (),
    events: Sequence[MatchEvent] = (),
    pitch: FIHPitch | None = None,
    opts: RenderOptions | None = None,
    precomputed_heatmap: np.ndarray | None = None,
    title: str = "Hockey Sidekick",
) -> np.ndarray:
    """Render a single 1080p BGR frame with honest uncertainty visualization."""
    p = pitch or FIHPitch()
    o = opts or RenderOptions()
    canvas = np.zeros((o.height, o.width, 3), dtype=np.uint8)
    _draw_fih_pitch(canvas, p, o)

    ox, oy, dw, dh, _ = p.pitch_rect_pixels(o.width, o.height, o.padding_px)

    if o.show_space_control:
        sc = compute_space_control_grid(frame, pitch=p)
        _draw_grid_overlay(canvas, sc, p, o, mode="space_control")

    if o.show_heatmap and precomputed_heatmap is not None:
        _draw_grid_overlay(canvas, precomputed_heatmap, p, o, mode="heatmap")

    # Team hull & defensive line (HOME on-pitch outfield)
    if o.show_def_line:
        metrics = compute_frame_team_metrics(frame, team="HOME")
        def_x = metrics.get("defensive_line_x_m")
        if def_x is not None:
            du, _ = p.meters_to_pixels(def_x, 0.0, o.width, o.height, o.padding_px)
            for y_seg in range(oy, oy + dh, 18):
                cv2.line(canvas, (du, y_seg), (du, min(oy + dh, y_seg + 9)), (255, 220, 90), 2)

    if o.show_hull:
        pts_px = []
        for pl in frame.players:
            if pl.on_pitch and pl.team == "HOME" and pl.role.upper() != "GK" and pl.x_m is not None and pl.y_m is not None:
                pts_px.append(p.meters_to_pixels(pl.x_m, pl.y_m, o.width, o.height, o.padding_px))
        if len(pts_px) >= 3:
            try:
                arr = np.asarray(pts_px, dtype=np.int32)
                hull = ConvexHull(arr)
                hull_pts = arr[hull.vertices].reshape((-1, 1, 2))
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [hull_pts], (220, 140, 40))
                cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0.0, dst=canvas)
                cv2.polylines(canvas, [hull_pts], True, (240, 180, 80), 2)
            except QhullError:
                pass

    # Ball trail
    if o.show_trails and history:
        recent = list(history)[-o.trail_length :]
        trail_pts: list[tuple[int, int]] = []
        for hf in recent:
            if hf.ball.source != "LOST" and hf.ball.x_m is not None and hf.ball.y_m is not None:
                trail_pts.append(p.meters_to_pixels(hf.ball.x_m, hf.ball.y_m, o.width, o.height, o.padding_px))
        for idx in range(1, len(trail_pts)):
            cv2.line(canvas, trail_pts[idx - 1], trail_pts[idx], (0, 235, 255), 2)

    # Players (only on_pitch == True)
    for pl in frame.players:
        if not pl.on_pitch or pl.x_m is None or pl.y_m is None:
            continue
        pu, pv = p.meters_to_pixels(pl.x_m, pl.y_m, o.width, o.height, o.padding_px)
        base_color = (235, 135, 35) if pl.team == "HOME" else (60, 65, 230)
        uncertain = pl.source in ("INTERPOLATED", "OCCLUDED", "LOST") or pl.confidence < 0.65

        if uncertain:
            # Hollow/faded uncertainty ring
            cv2.circle(canvas, (pu, pv), 20, (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (pu, pv), 14, base_color, 2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(canvas, (pu, pv), 14, base_color, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (pu, pv), 14, (250, 250, 250), 2, lineType=cv2.LINE_AA)

        label = str(pl.jersey_number) if pl.jersey_number is not None else pl.track_id[-2:]
        cv2.putText(
            canvas,
            label,
            (pu - 9, pv + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Ball marker
    if frame.ball.source != "LOST" and frame.ball.x_m is not None and frame.ball.y_m is not None:
        bu, bv = p.meters_to_pixels(frame.ball.x_m, frame.ball.y_m, o.width, o.height, o.padding_px)
        if frame.ball.source in ("INTERPOLATED", "OCCLUDED") or frame.ball.confidence < 0.65:
            cv2.circle(canvas, (bu, bv), 14, (0, 215, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (bu, bv), 7, (0, 255, 255), 2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(canvas, (bu, bv), 8, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (bu, bv), 8, (20, 20, 20), 2, lineType=cv2.LINE_AA)

    # HUD Top Banner
    cv2.rectangle(canvas, (0, 0), (o.width, 54), (16, 22, 20), -1)
    hud_left = f"{title}  |  {frame.quarter}  {frame.clock_mmss}  |  Phase: {frame.play_phase}"
    cv2.putText(canvas, hud_left, (28, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 248, 245), 2, cv2.LINE_AA)

    ball_status = f"Ball: {frame.ball.source} ({frame.ball.confidence:.2f})"
    ball_color = (120, 240, 160) if frame.ball.source == "DETECTED" else (0, 200, 255)
    cv2.putText(canvas, ball_status, (o.width - 420, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ball_color, 2, cv2.LINE_AA)

    # Active event callouts within +/- 2.5s
    active_evs = [e for e in events if abs(e.timestamp_sec - frame.timestamp_sec) <= 2.5]
    if active_evs:
        ev = active_evs[-1]
        banner = f"{ev.event_type} ({ev.team}) - {ev.notes}".strip(" -")
        cv2.rectangle(canvas, (28, o.height - 58), (o.width - 28, o.height - 16), (25, 42, 34), -1)
        cv2.putText(canvas, banner[:110], (44, o.height - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 230, 120), 2, cv2.LINE_AA)

    return canvas


def export_clip_mp4(
    frames: Sequence[TrackingFrame],
    output_path: str | Path,
    events: Sequence[MatchEvent] = (),
    fps: float = 10.0,
    opts: RenderOptions | None = None,
    title: str = "Hockey Sidekick",
) -> Path:
    """Encode TrackingFrames to a 1080p H.264 (libx264, yuv420p) MP4 file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    o = opts or RenderOptions()
    pitch = FIHPitch()
    heatmap = compute_ball_heatmap(list(frames), pitch=pitch) if o.show_heatmap and frames else None

    writer = imageio.get_writer(
        str(target),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-preset", "ultrafast", "-crf", "23"],
    )
    try:
        for idx, frame in enumerate(frames):
            hist_start = max(0, idx - o.trail_length)
            bgr = render_frame_bgr(
                frame=frame,
                history=frames[hist_start:idx],
                events=events,
                pitch=pitch,
                opts=o,
                precomputed_heatmap=heatmap,
                title=title,
            )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            writer.append_data(rgb)
    finally:
        writer.close()

    return target


def export_event_clip(
    frames: Sequence[TrackingFrame],
    event: MatchEvent,
    output_path: str | Path,
    events: Sequence[MatchEvent] = (),
    pre_event_sec: float = 8.0,
    post_event_sec: float = 4.0,
    fps: float = 10.0,
    opts: RenderOptions | None = None,
    title: str = "Hockey Sidekick",
) -> Path:
    """Slice outcome-anchored clip window [t - pre, t + post] and export 1080p MP4."""
    t_start = max(0.0, event.timestamp_sec - pre_event_sec)
    t_end = event.timestamp_sec + post_event_sec
    clip_frames = [f for f in frames if t_start <= f.timestamp_sec <= t_end]
    if not clip_frames and frames:
        clip_frames = [frames[0]]
    return export_clip_mp4(
        frames=clip_frames,
        output_path=output_path,
        events=events,
        fps=fps,
        opts=opts,
        title=f"{title} | {event.event_type}",
    )
