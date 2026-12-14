"""Modular pipeline agents and MatchPipelineOrchestrator for half-time & post-match."""

from __future__ import annotations

import html
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from hockey_sidekick.analytics import generate_coaching_brief
from hockey_sidekick.demo_data import generate_demo_match
from hockey_sidekick.exporter import RenderOptions, export_event_clip
from hockey_sidekick.homography import CalibrationError, PitchHomography
from hockey_sidekick.schemas import (
    CoachingBrief,
    LowConfidenceWindow,
    MatchEvent,
    SegmentManifest,
    TrackingFrame,
    read_jsonl,
    write_jsonl,
)
from hockey_sidekick.tracker_pipeline import process_video_to_frames

DEFAULT_PROFILES_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "pipeline_profiles.json"
)


def load_pipeline_profile(
    profile_name: str,
    config_path: str | Path = DEFAULT_PROFILES_PATH,
) -> dict[str, Any]:
    target = Path(config_path)
    if target.exists():
        data = json.loads(target.read_text(encoding="utf-8"))
        if profile_name in data:
            return dict(data[profile_name])
    if profile_name == "halftime_fast":
        return {
            "name": "halftime_fast",
            "time_budget_sec": 240,
            "frame_stride": 4,
            "max_clips": 3,
            "pre_event_sec": 8.0,
            "post_event_sec": 4.0,
            "enable_heatmap": False,
            "enable_space_control": False,
            "priority_events": ["CIRCLE_ENTRY", "TURNOVER_WON", "PRESS_TRIGGER", "PENALTY_CORNER"],
        }
    return {
        "name": "postmatch_full",
        "time_budget_sec": 3600,
        "frame_stride": 1,
        "max_clips": 12,
        "pre_event_sec": 10.0,
        "post_event_sec": 5.0,
        "enable_heatmap": True,
        "enable_space_control": True,
        "priority_events": ["PENALTY_CORNER", "SHOT", "CIRCLE_ENTRY", "TURNOVER_WON", "PRESS_TRIGGER"],
    }


@dataclass
class PipelineResult:
    match_id: str
    profile: str
    run_dir: Path
    deliverable_dir: Path
    manifest: SegmentManifest
    brief: CoachingBrief
    exported_clips: list[Path]
    index_html_path: Path
    budget_cutoff_reached: bool


class IngestSegmentAgent:
    """Inspects media metadata, maps quarters Q1-Q4, aligns voice breadcrumbs."""

    def run(
        self,
        match_id: str,
        profile: str,
        run_dir: Path,
        video_path: Path | None = None,
        events_path: Path | None = None,
        calibration_path: Path | None = None,
        voice_notes: list[Path] | None = None,
    ) -> SegmentManifest:
        run_dir.mkdir(parents=True, exist_ok=True)
        duration_sec = 0.0
        fps = 25.0

        if video_path and video_path.exists():
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if fps <= 0:
                    fps = 25.0
                frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                duration_sec = round(frame_count / fps, 3) if frame_count > 0 else 0.0
                cap.release()

        q_len = duration_sec / 4.0 if duration_sec > 0 else 900.0
        quarters = {
            "Q1": {"start_sec": 0.0, "end_sec": round(q_len, 2)},
            "Q2": {"start_sec": round(q_len, 2), "end_sec": round(2 * q_len, 2)},
            "Q3": {"start_sec": round(2 * q_len, 2), "end_sec": round(3 * q_len, 2)},
            "Q4": {"start_sec": round(3 * q_len, 2), "end_sec": round(4 * q_len, 2)},
        }

        breadcrumbs = [
            {"audio_ref": str(vp), "filename": vp.name, "aligned_quarter": "Q1"}
            for vp in (voice_notes or [])
        ]

        manifest = SegmentManifest(
            match_id=match_id,
            profile=profile,
            video_path=str(video_path) if video_path else None,
            events_path=str(events_path) if events_path else None,
            calibration_path=str(calibration_path) if calibration_path else None,
            duration_sec=duration_sec,
            fps=fps,
            quarters=quarters,
            voice_breadcrumbs=breadcrumbs,
        )
        (run_dir / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
        )
        return manifest


class CalibrationTrackingAgent:
    """Loads venue calibration, runs strided tracking, and logs low-confidence windows."""

    def run(
        self,
        manifest: SegmentManifest,
        profile_cfg: dict[str, Any],
        run_dir: Path,
        frames_override: list[TrackingFrame] | None = None,
        low_conf_override: list[LowConfidenceWindow] | None = None,
    ) -> tuple[list[TrackingFrame], list[LowConfidenceWindow]]:
        homography: PitchHomography | None = None
        if manifest.calibration_path:
            cal_path = Path(manifest.calibration_path)
            try:
                homography = PitchHomography.load(cal_path)
                manifest.calibration_valid = homography.valid
                manifest.calibration_status = homography.status
            except (CalibrationError, OSError, ValueError, KeyError) as exc:
                manifest.calibration_valid = False
                manifest.calibration_status = f"invalid_fallback: {exc}"
                homography = None
        else:
            manifest.calibration_valid = False
            manifest.calibration_status = "missing_fallback"

        if frames_override is not None:
            frames = list(frames_override)
            low_conf = list(low_conf_override or [])
        elif manifest.video_path and Path(manifest.video_path).exists():
            stride = int(profile_cfg.get("frame_stride", 1))
            max_frames = 300 if manifest.profile == "halftime_fast" else None
            frames, low_conf = process_video_to_frames(
                video_path=manifest.video_path,
                homography=homography,
                frame_stride=stride,
                max_frames=max_frames,
            )
        else:
            demo = generate_demo_match(seed=42, duration_sec_per_quarter=20.0, fps=2.0, match_id=manifest.match_id)
            frames = demo.frames
            low_conf = demo.low_confidence_windows

        if not manifest.calibration_valid:
            low_conf.append(
                LowConfidenceWindow(
                    window_id="lcw_uncalibrated",
                    start_sec=frames[0].timestamp_sec if frames else 0.0,
                    end_sec=frames[-1].timestamp_sec if frames else 0.0,
                    quarter="ALL",
                    reason=f"Calibration fallback ({manifest.calibration_status})",
                    affected_entities=["ALL"],
                    mean_confidence=0.45,
                )
            )

        manifest.low_confidence_windows = low_conf
        write_jsonl(run_dir / "frames.jsonl", frames)
        (run_dir / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
        )
        return (frames, low_conf)


class TacticalAnalystAgent:
    """Merges live taps, voice breadcrumbs, and spatial metrics into a CoachingBrief."""

    def run(
        self,
        manifest: SegmentManifest,
        profile_cfg: dict[str, Any],
        frames: list[TrackingFrame],
        events: list[MatchEvent],
        low_conf: list[LowConfidenceWindow],
        run_dir: Path,
        budget_cutoff_reached: bool = False,
    ) -> CoachingBrief:
        brief = generate_coaching_brief(
            match_id=manifest.match_id,
            profile=manifest.profile,
            frames=frames,
            events=events,
            low_confidence_windows=low_conf,
            max_clips=int(profile_cfg.get("max_clips", 3)),
            pre_event_sec=float(profile_cfg.get("pre_event_sec", 8.0)),
            post_event_sec=float(profile_cfg.get("post_event_sec", 4.0)),
            priority_events=list(profile_cfg.get("priority_events", [])),
            budget_cutoff_reached=budget_cutoff_reached,
        )
        (run_dir / "brief.json").write_text(
            json.dumps(brief.to_dict(), indent=2), encoding="utf-8"
        )
        (run_dir / "brief.md").write_text(brief.markdown_text, encoding="utf-8")
        return brief


class ReplayPackagingAgent:
    """Exports clips to deliverables/ipad_ready/<match_id>/ with time-budget cutoff and index.html."""

    def run(
        self,
        manifest: SegmentManifest,
        profile_cfg: dict[str, Any],
        frames: list[TrackingFrame],
        events: list[MatchEvent],
        brief: CoachingBrief,
        deliverable_dir: Path,
        pipeline_start_monotonic: float,
    ) -> tuple[list[Path], Path, bool]:
        deliverable_dir.mkdir(parents=True, exist_ok=True)
        time_budget_sec = float(profile_cfg.get("time_budget_sec", 240.0))
        pre_s = float(profile_cfg.get("pre_event_sec", 8.0))
        post_s = float(profile_cfg.get("post_event_sec", 4.0))
        opts = RenderOptions(
            show_heatmap=bool(profile_cfg.get("enable_heatmap", False)),
            show_space_control=bool(profile_cfg.get("enable_space_control", False)),
        )

        event_by_id = {e.event_id: e for e in events}
        exported_clips: list[Path] = []
        budget_cutoff_reached = False

        for idx, moment in enumerate(brief.top_moments, start=1):
            elapsed = time.monotonic() - pipeline_start_monotonic
            if elapsed >= time_budget_sec:
                budget_cutoff_reached = True
                break
            ev = event_by_id.get(moment["event_id"])
            if ev is None:
                continue
            clip_name = f"clip_{idx:02d}_{ev.event_type.lower()}_{ev.quarter}.mp4"
            clip_path = deliverable_dir / clip_name
            export_event_clip(
                frames=frames,
                event=ev,
                output_path=clip_path,
                events=events,
                pre_event_sec=pre_s,
                post_event_sec=post_s,
                fps=5.0 if manifest.profile == "halftime_fast" else 10.0,
                opts=opts,
                title=manifest.match_id,
            )
            exported_clips.append(clip_path)

        if budget_cutoff_reached:
            brief.budget_cutoff_reached = True
            if "Time-budget ceiling reached" not in brief.markdown_text:
                brief.markdown_text += (
                    "\n> **Notice:** Time-budget ceiling reached; "
                    "completed priority clips published immediately.\n"
                )

        brief_md_path = deliverable_dir / "coaching_brief.md"
        brief_json_path = deliverable_dir / "coaching_brief.json"
        brief_md_path.write_text(brief.markdown_text, encoding="utf-8")
        brief_json_path.write_text(json.dumps(brief.to_dict(), indent=2), encoding="utf-8")

        index_html = self._build_ipad_index_html(manifest, brief, exported_clips)
        index_path = deliverable_dir / "index.html"
        index_path.write_text(index_html, encoding="utf-8")

        return (exported_clips, index_path, budget_cutoff_reached)

    def _build_ipad_index_html(
        self,
        manifest: SegmentManifest,
        brief: CoachingBrief,
        clips: list[Path],
    ) -> str:
        clip_cards = []
        for c in clips:
            safe_name = html.escape(c.name)
            clip_cards.append(
                f"""
                <div class="card">
                  <h3>{safe_name}</h3>
                  <video controls playsinline preload="metadata" src="{safe_name}"></video>
                  <p><a href="{safe_name}" download>Download MP4</a></p>
                </div>
                """
            )
        if not clip_cards:
            clip_cards.append("<p>No video clips exported (budget cutoff or no moments).</p>")

        obs_items = "".join(f"<li>{html.escape(o)}</li>" for o in brief.tactical_observations)
        cue_items = "".join(f"<li>{html.escape(c)}</li>" for c in brief.action_cues)
        low_conf_items = "".join(f"<li>{html.escape(n)}</li>" for n in brief.low_confidence_notes)

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Hockey Sidekick — {html.escape(manifest.match_id)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 20px; background: #0f1714; color: #eef5f1; }}
    h1, h2, h3 {{ color: #7ce6a5; }}
    .meta {{ color: #9db8aa; margin-bottom: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-top: 16px; }}
    .card {{ background: #182620; border: 1px solid #2b4237; border-radius: 10px; padding: 14px; }}
    video {{ width: 100%; border-radius: 6px; background: #000; }}
    a {{ color: #7ce6a5; }}
  </style>
</head>
<body>
  <h1>Hockey Sidekick — {html.escape(manifest.match_id)}</h1>
  <div class="meta">Profile: <strong>{html.escape(manifest.profile)}</strong> | Calibration: {html.escape(manifest.calibration_status)}</div>
  <div class="card">
    <h2>Headline</h2>
    <p>{html.escape(brief.headline_summary)}</p>
    <h3>Tactical Observations</h3>
    <ul>{obs_items}</ul>
    <h3>Action Cues</h3>
    <ul>{cue_items}</ul>
    {"<h3>Spatial Uncertainty Notes</h3><ul>" + low_conf_items + "</ul>" if low_conf_items else ""}
    <p><a href="coaching_brief.md">Markdown Brief</a> | <a href="coaching_brief.json">JSON Brief</a></p>
  </div>
  <h2>iPad-Ready 1080p Clips</h2>
  <div class="grid">
    {"".join(clip_cards)}
  </div>
</body>
</html>
"""


class MatchPipelineOrchestrator:
    """Coordinates Ingest, Calibration/Tracking, Tactical Analysis, and iPad Packaging."""

    def __init__(
        self,
        runs_root: str | Path = "runs",
        deliverables_root: str | Path = "deliverables/ipad_ready",
    ) -> None:
        self.runs_root = Path(runs_root)
        self.deliverables_root = Path(deliverables_root)
        self.ingest_agent = IngestSegmentAgent()
        self.tracking_agent = CalibrationTrackingAgent()
        self.analyst_agent = TacticalAnalystAgent()
        self.packager_agent = ReplayPackagingAgent()

    def run(
        self,
        match_id: str,
        profile: str = "halftime_fast",
        video_path: str | Path | None = None,
        events_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        voice_notes: list[Path] | None = None,
        time_budget_override_sec: float | None = None,
        frames_override: list[TrackingFrame] | None = None,
        events_override: list[MatchEvent] | None = None,
        low_conf_override: list[LowConfidenceWindow] | None = None,
    ) -> PipelineResult:
        t0 = time.monotonic()
        profile_cfg = load_pipeline_profile(profile)
        if time_budget_override_sec is not None:
            profile_cfg["time_budget_sec"] = time_budget_override_sec

        run_dir = self.runs_root / match_id
        deliverable_dir = self.deliverables_root / match_id

        v_path = Path(video_path) if video_path else None
        e_path = Path(events_path) if events_path else None
        c_path = Path(calibration_path) if calibration_path else None

        manifest = self.ingest_agent.run(
            match_id=match_id,
            profile=profile,
            run_dir=run_dir,
            video_path=v_path,
            events_path=e_path,
            calibration_path=c_path,
            voice_notes=voice_notes,
        )

        frames, low_conf = self.tracking_agent.run(
            manifest=manifest,
            profile_cfg=profile_cfg,
            run_dir=run_dir,
            frames_override=frames_override,
            low_conf_override=low_conf_override,
        )

        if events_override is not None:
            events = list(events_override)
        elif e_path and e_path.exists():
            events = read_jsonl(e_path, MatchEvent)
        else:
            demo = generate_demo_match(seed=42, duration_sec_per_quarter=20.0, fps=2.0, match_id=match_id)
            events = demo.events

        brief = self.analyst_agent.run(
            manifest=manifest,
            profile_cfg=profile_cfg,
            frames=frames,
            events=events,
            low_conf=low_conf,
            run_dir=run_dir,
        )

        clips, index_path, cutoff = self.packager_agent.run(
            manifest=manifest,
            profile_cfg=profile_cfg,
            frames=frames,
            events=events,
            brief=brief,
            deliverable_dir=deliverable_dir,
            pipeline_start_monotonic=t0,
        )

        return PipelineResult(
            match_id=match_id,
            profile=profile,
            run_dir=run_dir,
            deliverable_dir=deliverable_dir,
            manifest=manifest,
            brief=brief,
            exported_clips=clips,
            index_html_path=index_path,
            budget_cutoff_reached=cutoff,
        )
