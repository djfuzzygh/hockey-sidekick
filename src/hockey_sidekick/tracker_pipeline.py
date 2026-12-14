"""Pluggable video-to-TrackingFrame pipeline with occlusion, interpolation, and lost tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from hockey_sidekick.homography import PitchHomography
from hockey_sidekick.pitch import FIHPitch
from hockey_sidekick.schemas import (
    BallState,
    LowConfidenceWindow,
    MatchPhase,
    PlayerTrack,
    PlayPhase,
    TeamSide,
    TrackingFrame,
)


@dataclass
class RawDetection:
    entity_type: str  # "PLAYER" or "BALL"
    bbox_xyxy: tuple[float, float, float, float]
    center_uv: tuple[float, float]
    confidence: float
    team: TeamSide = "HOME"


class TrackerBackend(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        ...


class OpenCVBlobTracker:
    """Offline OpenCV motion/contour fallback detector requiring no external weights."""

    def __init__(self) -> None:
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=32, detectShadows=False
        )

    def detect(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        fg_mask = self._bg_sub.apply(frame_bgr)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[RawDetection] = []
        h, w = frame_bgr.shape[:2]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 12 or area > (h * w * 0.15):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cu = x + bw / 2.0
            cv_foot = y + bh * 0.9
            if area < 90:
                detections.append(
                    RawDetection(
                        entity_type="BALL",
                        bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                        center_uv=(float(cu), float(y + bh / 2.0)),
                        confidence=0.72,
                    )
                )
            else:
                team: TeamSide = "HOME" if cu < w * 0.5 else "AWAY"
                detections.append(
                    RawDetection(
                        entity_type="PLAYER",
                        bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                        center_uv=(float(cu), float(cv_foot)),
                        confidence=0.78,
                        team=team,
                    )
                )
        return detections


class UltralyticsTracker:
    """Optional Ultralytics YOLO backend when `[vision]` extra is installed."""

    def __init__(self, model_path: str = "yolov8n.pt") -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Install with `pip install hockey-sidekick[vision]`."
            ) from exc
        self.model = YOLO(model_path)

    def detect(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        results = self.model(frame_bgr, verbose=False)
        detections: list[RawDetection] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                cu = (x1 + x2) / 2.0
                if cls_id == 32:  # sports ball
                    detections.append(
                        RawDetection("BALL", (x1, y1, x2, y2), (cu, (y1 + y2) / 2.0), conf)
                    )
                elif cls_id == 0:  # person
                    detections.append(
                        RawDetection("PLAYER", (x1, y1, x2, y2), (cu, y2), conf)
                    )
        return detections


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _format_mmss(sec_in_quarter: float) -> str:
    total = max(0, int(sec_in_quarter))
    return f"{total // 60:02d}:{total % 60:02d}"


def process_video_to_frames(
    video_path: str | Path,
    homography: PitchHomography | None = None,
    frame_stride: int = 1,
    max_frames: int | None = None,
    tracker_backend: TrackerBackend | None = None,
    quarter_duration_sec: float = 900.0,
) -> tuple[list[TrackingFrame], list[LowConfidenceWindow]]:
    """Run strided tracking over video, marking OCCLUDED, INTERPOLATED, and LOST honestly."""
    target = Path(video_path)
    if not target.exists():
        raise FileNotFoundError(f"Video file not found: {target}")

    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {target}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0.0:
        fps = 25.0
    stride = max(1, int(frame_stride))
    backend = tracker_backend or OpenCVBlobTracker()
    pitch = FIHPitch()

    frames: list[TrackingFrame] = []
    raw_idx = 0
    sampled_idx = 0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if raw_idx % stride != 0:
                raw_idx += 1
                continue
            if max_frames is not None and sampled_idx >= max_frames:
                break

            h_px, w_px = frame_bgr.shape[:2]
            t_sec = raw_idx / fps
            q_num = min(4, int(t_sec // quarter_duration_sec) + 1)
            quarter = f"Q{q_num}"
            match_phase: MatchPhase = quarter  # type: ignore[assignment]
            clock_mmss = _format_mmss(t_sec - (q_num - 1) * quarter_duration_sec)

            dets = backend.detect(frame_bgr)
            ball_dets = [d for d in dets if d.entity_type == "BALL"]
            player_dets = [d for d in dets if d.entity_type == "PLAYER"]

            # Project ball
            if ball_dets:
                best_ball = max(ball_dets, key=lambda d: d.confidence)
                if homography and homography.valid:
                    bx, by, in_b = homography.pixel_to_pitch(best_ball.center_uv[0], best_ball.center_uv[1], pitch=pitch)
                    b_conf = best_ball.confidence if in_b else 0.35
                else:
                    bx = (best_ball.center_uv[0] / max(1, w_px)) * pitch.length_m
                    by = (best_ball.center_uv[1] / max(1, h_px)) * pitch.width_m
                    b_conf = 0.45  # Uncalibrated fallback
                ball = BallState(
                    x_m=round(max(0.0, min(pitch.length_m, bx)), 3),
                    y_m=round(max(0.0, min(pitch.width_m, by)), 3),
                    confidence=round(b_conf, 3),
                    source="DETECTED" if (homography and homography.valid) else "AGENT_CANDIDATE",
                )
            else:
                ball = BallState(x_m=None, y_m=None, confidence=0.0, source="LOST")

            # Project players and detect overlapping occlusions
            players: list[PlayerTrack] = []
            for p_idx, pd in enumerate(player_dets):
                occluded = any(
                    i != p_idx and _bbox_iou(pd.bbox_xyxy, other.bbox_xyxy) > 0.25
                    for i, other in enumerate(player_dets)
                )
                if homography and homography.valid:
                    px, py, in_b = homography.pixel_to_pitch(pd.center_uv[0], pd.center_uv[1], pitch=pitch)
                    p_conf = pd.confidence if in_b else 0.35
                else:
                    px = (pd.center_uv[0] / max(1, w_px)) * pitch.length_m
                    py = (pd.center_uv[1] / max(1, h_px)) * pitch.width_m
                    p_conf = 0.45

                if occluded:
                    p_conf = min(p_conf, 0.45)

                players.append(
                    PlayerTrack(
                        track_id=f"{pd.team}_{p_idx+1:02d}",
                        team=pd.team,
                        jersey_number=p_idx + 1,
                        role="OUTFIELD",
                        x_m=round(max(0.0, min(pitch.length_m, px)), 3),
                        y_m=round(max(0.0, min(pitch.width_m, py)), 3),
                        on_pitch=True,
                        confidence=round(p_conf, 3),
                        source="OCCLUDED" if occluded else ("DETECTED" if (homography and homography.valid) else "AGENT_CANDIDATE"),
                    )
                )

            play_phase: PlayPhase = "BUILD_UP"
            if ball.x_m is not None:
                if ball.x_m >= 76.0:
                    play_phase = "CIRCLE_ATTACK"
                elif ball.x_m <= 23.0:
                    play_phase = "OUTLET"

            frames.append(
                TrackingFrame(
                    frame_idx=sampled_idx,
                    timestamp_sec=round(t_sec, 3),
                    quarter=quarter,
                    clock_mmss=clock_mmss,
                    match_phase=match_phase,
                    ball=ball,
                    players=players,
                    play_phase=play_phase,
                )
            )
            raw_idx += 1
            sampled_idx += 1
    finally:
        cap.release()

    # Short-gap linear interpolation for LOST ball (<= 5 sampled frames)
    _interpolate_short_ball_gaps(frames, max_gap=5)
    low_conf = _extract_low_confidence_windows(frames)
    return (frames, low_conf)


def _interpolate_short_ball_gaps(frames: list[TrackingFrame], max_gap: int = 5) -> None:
    n = len(frames)
    i = 0
    while i < n:
        if frames[i].ball.source != "LOST":
            i += 1
            continue
        gap_start = i
        while i < n and frames[i].ball.source == "LOST":
            i += 1
        gap_end = i  # first non-LOST after gap
        gap_len = gap_end - gap_start
        if gap_start > 0 and gap_end < n and gap_len <= max_gap:
            b0 = frames[gap_start - 1].ball
            b1 = frames[gap_end].ball
            if b0.x_m is not None and b0.y_m is not None and b1.x_m is not None and b1.y_m is not None:
                for k in range(gap_len):
                    alpha = (k + 1) / (gap_len + 1)
                    frames[gap_start + k].ball = BallState(
                        x_m=round(b0.x_m + alpha * (b1.x_m - b0.x_m), 3),
                        y_m=round(b0.y_m + alpha * (b1.y_m - b0.y_m), 3),
                        confidence=0.55,
                        source="INTERPOLATED",
                    )


def _extract_low_confidence_windows(frames: list[TrackingFrame]) -> list[LowConfidenceWindow]:
    windows: list[LowConfidenceWindow] = []
    if not frames:
        return windows

    in_win = False
    win_start = 0.0
    win_q = "Q1"
    confs: list[float] = []
    reasons: set[str] = set()

    for f in frames:
        ball_bad = f.ball.source in ("LOST", "OCCLUDED", "INTERPOLATED") or f.ball.confidence < 0.6
        occ_players = [p.track_id for p in f.players if p.source == "OCCLUDED"]
        if ball_bad or occ_players:
            if not in_win:
                in_win = True
                win_start = f.timestamp_sec
                win_q = f.quarter
                confs = []
                reasons = set()
            confs.append(f.ball.confidence)
            if ball_bad:
                reasons.add(f"Ball {f.ball.source.lower()}")
            if occ_players:
                reasons.add("Player occlusion")
        else:
            if in_win:
                windows.append(
                    LowConfidenceWindow(
                        window_id=f"lcw_{len(windows)+1:03d}",
                        start_sec=round(win_start, 2),
                        end_sec=round(f.timestamp_sec, 2),
                        quarter=win_q,
                        reason="; ".join(sorted(reasons)),
                        affected_entities=["BALL"],
                        mean_confidence=round(sum(confs) / max(1, len(confs)), 3),
                    )
                )
                in_win = False

    if in_win:
        windows.append(
            LowConfidenceWindow(
                window_id=f"lcw_{len(windows)+1:03d}",
                start_sec=round(win_start, 2),
                end_sec=round(frames[-1].timestamp_sec, 2),
                quarter=win_q,
                reason="; ".join(sorted(reasons)),
                affected_entities=["BALL"],
                mean_confidence=round(sum(confs) / max(1, len(confs)), 3),
            )
        )
    return windows
