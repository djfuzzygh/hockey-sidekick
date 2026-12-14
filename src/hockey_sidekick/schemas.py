"""Strongly-typed domain schemas and JSON/JSONL serialization helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

Provenance = Literal[
    "DETECTED",
    "INTERPOLATED",
    "OCCLUDED",
    "LOST",
    "LIVE_TAP",
    "VOICE_BREADCRUMB",
    "AGENT_CANDIDATE",
    "MANUAL_EDIT",
]

MatchPhase = Literal[
    "PRE_MATCH",
    "Q1",
    "BREAK_Q1",
    "Q2",
    "HALFTIME",
    "Q3",
    "BREAK_Q3",
    "Q4",
    "FULL_TIME",
]

PlayPhase = Literal[
    "OUTLET",
    "BUILD_UP",
    "HIGH_PRESS",
    "CIRCLE_ATTACK",
    "SET_PIECE_PC",
    "TRANSITION",
]

EventType = Literal[
    "TURNOVER_WON",
    "TURNOVER_LOST",
    "PRESS_TRIGGER",
    "ENTRY_23M",
    "CIRCLE_ENTRY",
    "PENALTY_CORNER",
    "SHOT",
    "CARD",
    "SUBSTITUTION",
    "COACH_CUE",
]

TeamSide = Literal["HOME", "AWAY"]

T = TypeVar("T", bound="SerializableDataclass")


class SerializableDataclass:
    """Mixin providing dict and JSON serialization for dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        return cls(**data)


@dataclass
class BallState(SerializableDataclass):
    x_m: float | None
    y_m: float | None
    confidence: float
    source: Provenance
    speed_mps: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BallState:
        return cls(
            x_m=data.get("x_m"),
            y_m=data.get("y_m"),
            confidence=float(data.get("confidence", 0.0)),
            source=data["source"],
            speed_mps=data.get("speed_mps"),
        )


@dataclass
class PlayerTrack(SerializableDataclass):
    track_id: str
    team: TeamSide
    jersey_number: int | None
    role: str
    x_m: float | None
    y_m: float | None
    on_pitch: bool
    confidence: float
    source: Provenance
    vx_mps: float | None = None
    vy_mps: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlayerTrack:
        return cls(
            track_id=str(data["track_id"]),
            team=data["team"],
            jersey_number=data.get("jersey_number"),
            role=str(data.get("role", "OUTFIELD")),
            x_m=data.get("x_m"),
            y_m=data.get("y_m"),
            on_pitch=bool(data.get("on_pitch", True)),
            confidence=float(data.get("confidence", 0.0)),
            source=data["source"],
            vx_mps=data.get("vx_mps"),
            vy_mps=data.get("vy_mps"),
        )


@dataclass
class TrackingFrame(SerializableDataclass):
    frame_idx: int
    timestamp_sec: float
    quarter: str
    clock_mmss: str
    match_phase: MatchPhase
    ball: BallState
    players: list[PlayerTrack] = field(default_factory=list)
    play_phase: PlayPhase = "BUILD_UP"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackingFrame:
        return cls(
            frame_idx=int(data["frame_idx"]),
            timestamp_sec=float(data["timestamp_sec"]),
            quarter=str(data["quarter"]),
            clock_mmss=str(data["clock_mmss"]),
            match_phase=data["match_phase"],
            ball=BallState.from_dict(data["ball"]),
            players=[PlayerTrack.from_dict(p) for p in data.get("players", [])],
            play_phase=data.get("play_phase", "BUILD_UP"),
        )


@dataclass
class MatchEvent(SerializableDataclass):
    event_id: str
    timestamp_sec: float
    quarter: str
    clock_mmss: str
    event_type: EventType
    team: TeamSide
    phase: PlayPhase
    source: Provenance
    confidence: float
    x_m: float | None = None
    y_m: float | None = None
    zone: str | None = None
    player_id: str | None = None
    notes: str = ""
    audio_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MatchEvent:
        return cls(
            event_id=str(data["event_id"]),
            timestamp_sec=float(data["timestamp_sec"]),
            quarter=str(data["quarter"]),
            clock_mmss=str(data["clock_mmss"]),
            event_type=data["event_type"],
            team=data["team"],
            phase=data.get("phase", "BUILD_UP"),
            source=data["source"],
            confidence=float(data.get("confidence", 1.0)),
            x_m=data.get("x_m"),
            y_m=data.get("y_m"),
            zone=data.get("zone"),
            player_id=data.get("player_id"),
            notes=str(data.get("notes", "")),
            audio_ref=data.get("audio_ref"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class LowConfidenceWindow(SerializableDataclass):
    window_id: str
    start_sec: float
    end_sec: float
    quarter: str
    reason: str
    affected_entities: list[str] = field(default_factory=list)
    mean_confidence: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LowConfidenceWindow:
        return cls(
            window_id=str(data["window_id"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            quarter=str(data["quarter"]),
            reason=str(data["reason"]),
            affected_entities=list(data.get("affected_entities", [])),
            mean_confidence=float(data.get("mean_confidence", 0.0)),
        )


@dataclass
class SegmentManifest(SerializableDataclass):
    match_id: str
    profile: str
    video_path: str | None
    events_path: str | None
    calibration_path: str | None
    duration_sec: float
    fps: float
    quarters: dict[str, dict[str, float]] = field(default_factory=dict)
    voice_breadcrumbs: list[dict[str, Any]] = field(default_factory=list)
    calibration_valid: bool = False
    calibration_status: str = "uninitialized"
    low_confidence_windows: list[LowConfidenceWindow] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SegmentManifest:
        return cls(
            match_id=str(data["match_id"]),
            profile=str(data["profile"]),
            video_path=data.get("video_path"),
            events_path=data.get("events_path"),
            calibration_path=data.get("calibration_path"),
            duration_sec=float(data.get("duration_sec", 0.0)),
            fps=float(data.get("fps", 25.0)),
            quarters=dict(data.get("quarters", {})),
            voice_breadcrumbs=list(data.get("voice_breadcrumbs", [])),
            calibration_valid=bool(data.get("calibration_valid", False)),
            calibration_status=str(data.get("calibration_status", "uninitialized")),
            low_confidence_windows=[
                LowConfidenceWindow.from_dict(w)
                for w in data.get("low_confidence_windows", [])
            ],
        )


@dataclass
class CoachingBrief(SerializableDataclass):
    match_id: str
    profile: str
    generated_at: str
    quarters_covered: list[str]
    headline_summary: str
    tactical_observations: list[str]
    key_metrics: dict[str, Any]
    top_moments: list[dict[str, Any]]
    low_confidence_notes: list[str]
    action_cues: list[str]
    budget_cutoff_reached: bool = False
    markdown_text: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoachingBrief:
        return cls(
            match_id=str(data["match_id"]),
            profile=str(data["profile"]),
            generated_at=str(data["generated_at"]),
            quarters_covered=list(data.get("quarters_covered", [])),
            headline_summary=str(data.get("headline_summary", "")),
            tactical_observations=list(data.get("tactical_observations", [])),
            key_metrics=dict(data.get("key_metrics", {})),
            top_moments=list(data.get("top_moments", [])),
            low_confidence_notes=list(data.get("low_confidence_notes", [])),
            action_cues=list(data.get("action_cues", [])),
            budget_cutoff_reached=bool(data.get("budget_cutoff_reached", False)),
            markdown_text=str(data.get("markdown_text", "")),
        )


def write_jsonl(path: str | Path, items: list[SerializableDataclass]) -> Path:
    """Write a list of SerializableDataclass objects to a JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(item.to_json() + "\n")
    return target


def read_jsonl(path: str | Path, cls: type[T]) -> list[T]:
    """Read a JSONL file into a list of typed dataclasses."""
    target = Path(path)
    if not target.exists():
        return []
    results: list[T] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            results.append(cls.from_dict(json.loads(stripped)))
    return results
