"""Deterministic synthetic 4-quarter field hockey match generator."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from hockey_sidekick.pitch import FIHPitch
from hockey_sidekick.schemas import (
    BallState,
    LowConfidenceWindow,
    MatchEvent,
    MatchPhase,
    PlayerTrack,
    PlayPhase,
    Provenance,
    TeamSide,
    TrackingFrame,
)


@dataclass
class DemoMatchData:
    match_id: str
    fps: float
    duration_sec: float
    frames: list[TrackingFrame]
    events: list[MatchEvent]
    low_confidence_windows: list[LowConfidenceWindow]


def _format_mmss(sec_in_quarter: float) -> str:
    total = max(0, int(sec_in_quarter))
    return f"{total // 60:02d}:{total % 60:02d}"


def _build_squad(team: TeamSide, pitch: FIHPitch) -> list[dict[str, object]]:
    roles_11 = [
        ("GK", 0.04 if team == "HOME" else 0.96, 0.50),
        ("DEF", 0.22 if team == "HOME" else 0.78, 0.22),
        ("DEF", 0.22 if team == "HOME" else 0.78, 0.42),
        ("DEF", 0.22 if team == "HOME" else 0.78, 0.58),
        ("DEF", 0.22 if team == "HOME" else 0.78, 0.78),
        ("MID", 0.44 if team == "HOME" else 0.56, 0.25),
        ("MID", 0.46 if team == "HOME" else 0.54, 0.50),
        ("MID", 0.44 if team == "HOME" else 0.56, 0.75),
        ("FWD", 0.66 if team == "HOME" else 0.34, 0.25),
        ("FWD", 0.68 if team == "HOME" else 0.32, 0.50),
        ("FWD", 0.66 if team == "HOME" else 0.34, 0.75),
    ]
    squad: list[dict[str, object]] = []
    for idx, (role, rx, ry) in enumerate(roles_11, start=1):
        squad.append(
            {
                "track_id": f"{team}_{idx:02d}",
                "team": team,
                "jersey_number": idx,
                "role": role,
                "base_x": rx * pitch.length_m,
                "base_y": ry * pitch.width_m,
                "on_pitch": True,
            }
        )
    # 5 bench players (16-player matchday squad)
    for b_idx in range(12, 17):
        squad.append(
            {
                "track_id": f"{team}_{b_idx:02d}",
                "team": team,
                "jersey_number": b_idx,
                "role": "MID" if b_idx < 15 else "FWD",
                "base_x": 45.7 + (-4.0 if team == "HOME" else 4.0),
                "base_y": 2.0,
                "on_pitch": False,
            }
        )
    return squad


def generate_demo_match(
    seed: int = 42,
    duration_sec_per_quarter: float = 60.0,
    fps: float = 5.0,
    match_id: str = "demo_match_001",
) -> DemoMatchData:
    """Generate a deterministic 4-quarter synthetic match with substitutions and uncertainty."""
    rng = random.Random(seed)
    pitch = FIHPitch()
    home_squad = _build_squad("HOME", pitch)
    away_squad = _build_squad("AWAY", pitch)

    total_duration = duration_sec_per_quarter * 4.0
    total_frames = max(4, int(round(total_duration * fps)))
    dt = 1.0 / fps

    frames: list[TrackingFrame] = []
    events: list[MatchEvent] = []
    low_conf_windows: list[LowConfidenceWindow] = []

    # Define deterministic tactical windows
    sub_q2_time = duration_sec_per_quarter * 1.35
    sub_q3_time = duration_sec_per_quarter * 2.45
    sub_q2_done = False
    sub_q3_done = False

    # Low-confidence stretches:
    # 1) Ball occluded in Q1 around 42%..50% of Q1
    # 2) Player cluster occluded in Q2 around 55%..65% of Q2
    # 3) Ball lost/interpolated in Q4 around 30%..38% of Q4
    q1_occ_start = duration_sec_per_quarter * 0.42
    q1_occ_end = duration_sec_per_quarter * 0.50
    q2_occ_start = duration_sec_per_quarter * 1.55
    q2_occ_end = duration_sec_per_quarter * 1.65
    q4_lost_start = duration_sec_per_quarter * 3.30
    q4_lost_end = duration_sec_per_quarter * 3.38

    low_conf_windows.append(
        LowConfidenceWindow(
            window_id="lcw_q1_ball_occluded",
            start_sec=round(q1_occ_start, 2),
            end_sec=round(q1_occ_end, 2),
            quarter="Q1",
            reason="Circle congestion occluded ball",
            affected_entities=["BALL"],
            mean_confidence=0.35,
        )
    )
    low_conf_windows.append(
        LowConfidenceWindow(
            window_id="lcw_q2_cluster_occluded",
            start_sec=round(q2_occ_start, 2),
            end_sec=round(q2_occ_end, 2),
            quarter="Q2",
            reason="Overlapping midfield press cluster",
            affected_entities=["HOME_06", "HOME_07", "AWAY_06"],
            mean_confidence=0.42,
        )
    )
    low_conf_windows.append(
        LowConfidenceWindow(
            window_id="lcw_q4_ball_lost",
            start_sec=round(q4_lost_start, 2),
            end_sec=round(q4_lost_end, 2),
            quarter="Q4",
            reason="Fast aerial pass lost in frame",
            affected_entities=["BALL"],
            mean_confidence=0.18,
        )
    )

    # Pre-seeded key tactical events across Q1-Q4
    scripted_events: list[tuple[float, str, TeamSide, PlayPhase, float, float, str]] = [
        (duration_sec_per_quarter * 0.20, "PRESS_TRIGGER", "HOME", "HIGH_PRESS", 61.0, 20.0, "High press lock on right channel"),
        (duration_sec_per_quarter * 0.25, "TURNOVER_WON", "HOME", "TRANSITION", 64.5, 22.0, "Intercepted outlet pass"),
        (duration_sec_per_quarter * 0.35, "ENTRY_23M", "HOME", "CIRCLE_ATTACK", 71.0, 24.5, "Baseline carry into 23m"),
        (duration_sec_per_quarter * 0.40, "CIRCLE_ENTRY", "HOME", "CIRCLE_ATTACK", 82.0, 26.0, "D-entry top-right"),
        (duration_sec_per_quarter * 0.44, "PENALTY_CORNER", "HOME", "SET_PIECE_PC", 85.0, 27.5, "Foot inside circle - PC won"),
        (duration_sec_per_quarter * 0.48, "SHOT", "HOME", "SET_PIECE_PC", 86.5, 27.2, "Drag flick low left"),
        (duration_sec_per_quarter * 1.15, "TURNOVER_LOST", "HOME", "OUTLET", 26.0, 34.0, "Pressured turnover in left back"),
        (duration_sec_per_quarter * 1.25, "CIRCLE_ENTRY", "AWAY", "CIRCLE_ATTACK", 10.5, 29.0, "Away counter into left circle"),
        (duration_sec_per_quarter * 1.60, "TURNOVER_WON", "HOME", "HIGH_PRESS", 58.0, 28.0, "Midfield trap turnover"),
        (duration_sec_per_quarter * 1.75, "CIRCLE_ENTRY", "HOME", "CIRCLE_ATTACK", 80.5, 29.5, "Slip pass into circle"),
        (duration_sec_per_quarter * 2.20, "COACH_CUE", "HOME", "BUILD_UP", 45.7, 27.5, "Hold width on weak-side transfer"),
        (duration_sec_per_quarter * 2.65, "PENALTY_CORNER", "HOME", "SET_PIECE_PC", 84.5, 26.8, "Baseline deflection PC"),
        (duration_sec_per_quarter * 3.18, "PRESS_TRIGGER", "HOME", "HIGH_PRESS", 65.0, 18.0, "Q4 press trigger"),
        (duration_sec_per_quarter * 3.55, "CIRCLE_ENTRY", "HOME", "CIRCLE_ATTACK", 83.0, 27.0, "Late Q4 circle entry"),
        (duration_sec_per_quarter * 3.60, "SHOT", "HOME", "CIRCLE_ATTACK", 87.2, 27.8, "Deflection on goal"),
    ]
    scripted_idx = 0

    for frame_idx in range(total_frames):
        t = frame_idx * dt
        q_num = min(4, int(t // duration_sec_per_quarter) + 1)
        quarter = f"Q{q_num}"
        match_phase: MatchPhase = quarter  # type: ignore[assignment]
        sec_in_q = t - (q_num - 1) * duration_sec_per_quarter
        clock_mmss = _format_mmss(sec_in_q)

        # Rolling substitutions
        if not sub_q2_done and t >= sub_q2_time:
            sub_q2_done = True
            home_squad[9]["on_pitch"] = False
            home_squad[11]["on_pitch"] = True
            home_squad[11]["base_x"] = home_squad[9]["base_x"]
            home_squad[11]["base_y"] = home_squad[9]["base_y"]
            events.append(
                MatchEvent(
                    event_id=f"evt_sub_{len(events)+1:03d}",
                    timestamp_sec=round(t, 2),
                    quarter=quarter,
                    clock_mmss=clock_mmss,
                    event_type="SUBSTITUTION",
                    team="HOME",
                    phase="BUILD_UP",
                    source="LIVE_TAP",
                    confidence=1.0,
                    x_m=45.7,
                    y_m=1.5,
                    zone=pitch.classify_zone(45.7, 1.5),
                    player_id="HOME_12",
                    notes="HOME_12 on for HOME_10",
                )
            )
        if not sub_q3_done and t >= sub_q3_time:
            sub_q3_done = True
            away_squad[6]["on_pitch"] = False
            away_squad[12]["on_pitch"] = True
            away_squad[12]["base_x"] = away_squad[6]["base_x"]
            away_squad[12]["base_y"] = away_squad[6]["base_y"]
            events.append(
                MatchEvent(
                    event_id=f"evt_sub_{len(events)+1:03d}",
                    timestamp_sec=round(t, 2),
                    quarter=quarter,
                    clock_mmss=clock_mmss,
                    event_type="SUBSTITUTION",
                    team="AWAY",
                    phase="BUILD_UP",
                    source="LIVE_TAP",
                    confidence=1.0,
                    x_m=47.7,
                    y_m=1.5,
                    zone=pitch.classify_zone(47.7, 1.5),
                    player_id="AWAY_13",
                    notes="AWAY_13 on for AWAY_07",
                )
            )

        # Emit scripted events whose timestamp <= t
        while scripted_idx < len(scripted_events) and scripted_events[scripted_idx][0] <= t:
            ev_t, ev_type, ev_team, ev_phase, ev_x, ev_y, ev_notes = scripted_events[scripted_idx]
            events.append(
                MatchEvent(
                    event_id=f"evt_{len(events)+1:03d}",
                    timestamp_sec=round(ev_t, 2),
                    quarter=quarter,
                    clock_mmss=_format_mmss(ev_t - (q_num - 1) * duration_sec_per_quarter),
                    event_type=ev_type,  # type: ignore[arg-type]
                    team=ev_team,
                    phase=ev_phase,
                    source="LIVE_TAP",
                    confidence=0.95,
                    x_m=ev_x,
                    y_m=ev_y,
                    zone=pitch.classify_zone(ev_x, ev_y),
                    notes=ev_notes,
                )
            )
            scripted_idx += 1

        # Smooth ball trajectory across pitch
        wave = math.sin(t * 0.18)
        ball_x = 45.7 + 36.0 * wave + rng.uniform(-0.4, 0.4)
        ball_y = 27.5 + 16.0 * math.cos(t * 0.27) + rng.uniform(-0.4, 0.4)
        ball_x = max(1.0, min(pitch.length_m - 1.0, ball_x))
        ball_y = max(1.0, min(pitch.width_m - 1.0, ball_y))

        # Determine play phase from ball X
        if ball_x >= 76.0:
            play_phase: PlayPhase = "CIRCLE_ATTACK"
        elif ball_x >= 55.0:
            play_phase = "HIGH_PRESS" if wave > 0 else "BUILD_UP"
        elif ball_x <= 25.0:
            play_phase = "OUTLET"
        else:
            play_phase = "BUILD_UP"

        # Ball provenance
        if q1_occ_start <= t <= q1_occ_end:
            ball = BallState(
                x_m=round(ball_x, 3),
                y_m=round(ball_y, 3),
                confidence=0.35,
                source="OCCLUDED",
                speed_mps=4.2,
            )
        elif q4_lost_start <= t <= q4_lost_end:
            ball = BallState(
                x_m=None,
                y_m=None,
                confidence=0.0,
                source="LOST",
                speed_mps=None,
            )
        elif (q1_occ_end < t <= q1_occ_end + 1.0) or (q4_lost_end < t <= q4_lost_end + 1.0):
            ball = BallState(
                x_m=round(ball_x, 3),
                y_m=round(ball_y, 3),
                confidence=0.58,
                source="INTERPOLATED",
                speed_mps=5.5,
            )
        else:
            ball = BallState(
                x_m=round(ball_x, 3),
                y_m=round(ball_y, 3),
                confidence=round(rng.uniform(0.86, 0.98), 3),
                source="DETECTED",
                speed_mps=round(abs(6.0 * math.cos(t * 0.18)), 2),
            )

        # Shift teams dynamically with ball_x
        shift_x = (ball_x - 45.7) * 0.35
        players: list[PlayerTrack] = []
        for squad in (home_squad, away_squad):
            for p in squad:
                on_pitch = bool(p["on_pitch"])
                tid = str(p["track_id"])
                if not on_pitch:
                    players.append(
                        PlayerTrack(
                            track_id=tid,
                            team=p["team"],  # type: ignore[arg-type]
                            jersey_number=int(p["jersey_number"]),  # type: ignore[arg-type]
                            role=str(p["role"]),
                            x_m=None,
                            y_m=None,
                            on_pitch=False,
                            confidence=1.0,
                            source="DETECTED",
                        )
                    )
                    continue

                base_x = float(p["base_x"])  # type: ignore[arg-type]
                base_y = float(p["base_y"])  # type: ignore[arg-type]
                role = str(p["role"])
                role_scale = 0.25 if role == "GK" else 1.0
                px = base_x + shift_x * role_scale + 2.2 * math.sin(t * 0.35 + int(p["jersey_number"]))  # type: ignore[arg-type]
                py = base_y + 2.5 * math.cos(t * 0.28 + int(p["jersey_number"]))  # type: ignore[arg-type]
                px = max(0.8, min(pitch.length_m - 0.8, px))
                py = max(0.8, min(pitch.width_m - 0.8, py))

                prov: Provenance = "DETECTED"
                conf = round(rng.uniform(0.85, 0.99), 3)
                if q2_occ_start <= t <= q2_occ_end and tid in {"HOME_06", "HOME_07", "AWAY_06"}:
                    prov = "OCCLUDED"
                    conf = 0.42
                elif q2_occ_end < t <= q2_occ_end + 1.0 and tid in {"HOME_06", "HOME_07", "AWAY_06"}:
                    prov = "INTERPOLATED"
                    conf = 0.61

                players.append(
                    PlayerTrack(
                        track_id=tid,
                        team=p["team"],  # type: ignore[arg-type]
                        jersey_number=int(p["jersey_number"]),  # type: ignore[arg-type]
                        role=role,
                        x_m=round(px, 3),
                        y_m=round(py, 3),
                        on_pitch=True,
                        confidence=conf,
                        source=prov,
                        vx_mps=round(rng.uniform(-2.0, 2.0), 2),
                        vy_mps=round(rng.uniform(-1.5, 1.5), 2),
                    )
                )

        frames.append(
            TrackingFrame(
                frame_idx=frame_idx,
                timestamp_sec=round(t, 3),
                quarter=quarter,
                clock_mmss=clock_mmss,
                match_phase=match_phase,
                ball=ball,
                players=players,
                play_phase=play_phase,
            )
        )

    return DemoMatchData(
        match_id=match_id,
        fps=fps,
        duration_sec=total_duration,
        frames=frames,
        events=events,
        low_confidence_windows=low_conf_windows,
    )
