"""Live match clock controller, hotkey logger, and voice breadcrumb alignment."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable

from hockey_sidekick.pitch import FIHPitch
from hockey_sidekick.schemas import (
    EventType,
    MatchEvent,
    MatchPhase,
    PlayPhase,
    Provenance,
    TeamSide,
    read_jsonl,
)

HOTKEY_EVENT_MAP: dict[str, EventType] = {
    "C": "CIRCLE_ENTRY",
    "P": "PENALTY_CORNER",
    "T": "TURNOVER_WON",
    "L": "TURNOVER_LOST",
    "H": "PRESS_TRIGGER",
    "S": "SUBSTITUTION",
    "G": "SHOT",
    "M": "COACH_CUE",
}

EVENT_DEFAULT_PHASE: dict[EventType, PlayPhase] = {
    "CIRCLE_ENTRY": "CIRCLE_ATTACK",
    "PENALTY_CORNER": "SET_PIECE_PC",
    "TURNOVER_WON": "TRANSITION",
    "TURNOVER_LOST": "TRANSITION",
    "PRESS_TRIGGER": "HIGH_PRESS",
    "SUBSTITUTION": "BUILD_UP",
    "SHOT": "CIRCLE_ATTACK",
    "COACH_CUE": "BUILD_UP",
    "ENTRY_23M": "CIRCLE_ATTACK",
    "CARD": "TRANSITION",
}

TranscriberFn = Callable[[Path], str]


def default_offline_transcriber(audio_path: Path) -> str:
    """Offline fallback transcriber returning a clean breadcrumb reference."""
    return f"Voice note ({audio_path.name})"


class MatchClockController:
    """Tracks match quarters, phase states, and MM:SS clock."""

    QUARTER_ORDER: tuple[MatchPhase, ...] = (
        "PRE_MATCH",
        "Q1",
        "BREAK_Q1",
        "Q2",
        "HALFTIME",
        "Q3",
        "BREAK_Q3",
        "Q4",
        "FULL_TIME",
    )

    def __init__(self, quarter_duration_sec: float = 900.0) -> None:
        self.quarter_duration_sec = quarter_duration_sec
        self._phase_idx: int = 1  # Start ready in Q1
        self._accumulated_q_sec: float = 0.0
        self._running: bool = False
        self._started_monotonic: float | None = None

    @property
    def match_phase(self) -> MatchPhase:
        return self.QUARTER_ORDER[self._phase_idx]

    @property
    def quarter(self) -> str:
        phase = self.match_phase
        if phase in ("Q1", "Q2", "Q3", "Q4"):
            return phase
        if phase == "BREAK_Q1":
            return "Q1"
        if phase == "HALFTIME":
            return "Q2"
        if phase == "BREAK_Q3":
            return "Q3"
        if phase == "FULL_TIME":
            return "Q4"
        return "Q1"

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._started_monotonic = time.monotonic()

    def pause(self) -> None:
        if self._running and self._started_monotonic is not None:
            self._accumulated_q_sec += time.monotonic() - self._started_monotonic
            self._running = False
            self._started_monotonic = None

    def quarter_elapsed_sec(self) -> float:
        if self._running and self._started_monotonic is not None:
            return self._accumulated_q_sec + (time.monotonic() - self._started_monotonic)
        return self._accumulated_q_sec

    def match_elapsed_sec(self) -> float:
        q_idx = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}.get(self.quarter, 0)
        return q_idx * self.quarter_duration_sec + self.quarter_elapsed_sec()

    @property
    def clock_mmss(self) -> str:
        total = max(0, int(self.quarter_elapsed_sec()))
        return f"{total // 60:02d}:{total % 60:02d}"

    def advance_quarter(self) -> MatchPhase:
        was_running = self._running
        self.pause()
        if self._phase_idx < len(self.QUARTER_ORDER) - 1:
            self._phase_idx += 1
        if self.match_phase in ("Q1", "Q2", "Q3", "Q4"):
            self._accumulated_q_sec = 0.0
            if was_running:
                self.start()
        return self.match_phase

    def set_clock(self, quarter: str, mmss: str) -> None:
        """Set clock explicitly to a quarter ('Q1'..'Q4') and 'MM:SS'."""
        q_upper = quarter.strip().upper()
        if q_upper in self.QUARTER_ORDER:
            self._phase_idx = self.QUARTER_ORDER.index(q_upper)  # type: ignore[arg-type]
        parts = mmss.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid MM:SS clock format: {mmss!r}")
        mins, secs = int(parts[0]), int(parts[1])
        self._accumulated_q_sec = max(0.0, float(mins * 60 + secs))
        if self._running:
            self._started_monotonic = time.monotonic()


class EventLogger:
    """Append-only JSONL and CSV match event logger."""

    CSV_FIELDS = [
        "event_id",
        "timestamp_sec",
        "quarter",
        "clock_mmss",
        "event_type",
        "team",
        "phase",
        "source",
        "confidence",
        "x_m",
        "y_m",
        "zone",
        "player_id",
        "notes",
        "audio_ref",
    ]

    def __init__(
        self,
        jsonl_path: str | Path,
        csv_path: str | Path | None = None,
        clock: MatchClockController | None = None,
        pitch: FIHPitch | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.csv_path = Path(csv_path) if csv_path else self.jsonl_path.with_suffix(".csv")
        self.clock = clock or MatchClockController()
        self.pitch = pitch or FIHPitch()
        self._counter = len(read_jsonl(self.jsonl_path, MatchEvent))

        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.CSV_FIELDS)
                writer.writeheader()

    def _append_event(self, event: MatchEvent) -> MatchEvent:
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(event.to_json() + "\n")
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.CSV_FIELDS)
            writer.writerow(
                {
                    "event_id": event.event_id,
                    "timestamp_sec": event.timestamp_sec,
                    "quarter": event.quarter,
                    "clock_mmss": event.clock_mmss,
                    "event_type": event.event_type,
                    "team": event.team,
                    "phase": event.phase,
                    "source": event.source,
                    "confidence": event.confidence,
                    "x_m": event.x_m if event.x_m is not None else "",
                    "y_m": event.y_m if event.y_m is not None else "",
                    "zone": event.zone or "",
                    "player_id": event.player_id or "",
                    "notes": event.notes,
                    "audio_ref": event.audio_ref or "",
                }
            )
        return event

    def log_event(
        self,
        event_type: EventType,
        team: TeamSide = "HOME",
        x_m: float | None = None,
        y_m: float | None = None,
        phase: PlayPhase | None = None,
        source: Provenance = "LIVE_TAP",
        confidence: float = 0.95,
        player_id: str | None = None,
        notes: str = "",
        audio_ref: str | None = None,
        timestamp_sec: float | None = None,
        quarter: str | None = None,
        clock_mmss: str | None = None,
    ) -> MatchEvent:
        self._counter += 1
        ts = (
            round(timestamp_sec, 3)
            if timestamp_sec is not None
            else round(self.clock.match_elapsed_sec(), 3)
        )
        q = quarter or self.clock.quarter
        clk = clock_mmss or self.clock.clock_mmss
        zone = (
            self.pitch.classify_zone(x_m, y_m)
            if (x_m is not None and y_m is not None)
            else None
        )
        resolved_phase = phase or EVENT_DEFAULT_PHASE.get(event_type, "BUILD_UP")
        ev = MatchEvent(
            event_id=f"evt_{self._counter:04d}",
            timestamp_sec=ts,
            quarter=q,
            clock_mmss=clk,
            event_type=event_type,
            team=team,
            phase=resolved_phase,
            source=source,
            confidence=confidence,
            x_m=x_m,
            y_m=y_m,
            zone=zone,
            player_id=player_id,
            notes=notes,
            audio_ref=audio_ref,
        )
        return self._append_event(ev)

    def log_hotkey(
        self,
        key: str,
        team: TeamSide = "HOME",
        x_m: float | None = None,
        y_m: float | None = None,
        player_id: str | None = None,
        notes: str = "",
    ) -> MatchEvent:
        norm = key.strip().upper()
        if norm not in HOTKEY_EVENT_MAP:
            raise KeyError(
                f"Unknown hotkey {key!r}. Valid keys: {', '.join(sorted(HOTKEY_EVENT_MAP))}"
            )
        return self.log_event(
            event_type=HOTKEY_EVENT_MAP[norm],
            team=team,
            x_m=x_m,
            y_m=y_m,
            player_id=player_id,
            notes=notes,
            source="LIVE_TAP",
        )

    def attach_voice_breadcrumb(
        self,
        audio_path: str | Path,
        timestamp_sec: float | None = None,
        transcriber: TranscriberFn | None = None,
        team: TeamSide = "HOME",
        x_m: float | None = None,
        y_m: float | None = None,
        notes: str = "",
    ) -> MatchEvent:
        """Align a solo audio note to the match clock with pluggable transcription."""
        audio = Path(audio_path)
        fn = transcriber or default_offline_transcriber
        transcript = fn(audio)
        combined_notes = f"{notes} | {transcript}".strip(" |") if notes else transcript
        return self.log_event(
            event_type="COACH_CUE",
            team=team,
            x_m=x_m,
            y_m=y_m,
            phase="BUILD_UP",
            source="VOICE_BREADCRUMB",
            confidence=0.90,
            notes=combined_notes,
            audio_ref=str(audio),
            timestamp_sec=timestamp_sec,
        )

    def load_events(self) -> list[MatchEvent]:
        return read_jsonl(self.jsonl_path, MatchEvent)
