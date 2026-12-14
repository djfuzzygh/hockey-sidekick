"""Command-line interface for Hockey Sidekick (`hockey-sidekick`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hockey_sidekick.agents import MatchPipelineOrchestrator
from hockey_sidekick.demo_data import generate_demo_match
from hockey_sidekick.event_logger import HOTKEY_EVENT_MAP, EventLogger, MatchClockController
from hockey_sidekick.exporter import RenderOptions, export_clip_mp4, export_event_clip
from hockey_sidekick.homography import PitchHomography
from hockey_sidekick.schemas import MatchEvent, TrackingFrame, read_jsonl, write_jsonl
from hockey_sidekick.viewer import ReplayViewer
from hockey_sidekick.watch_daemon import WatchFolderDaemon
from hockey_sidekick.youtube_ingest import download_youtube_match


def _parse_point_pairs(raw: list[str]) -> list[list[float]]:
    pts: list[list[float]] = []
    for item in raw:
        parts = item.split(",")
        if len(parts) != 2:
            raise ValueError(f"Expected 'x,y' pair, got {item!r}")
        pts.append([float(parts[0].strip()), float(parts[1].strip())])
    return pts


def cmd_demo(args: argparse.Namespace) -> int:
    demo = generate_demo_match(
        seed=args.seed,
        duration_sec_per_quarter=args.duration_per_quarter,
        fps=args.fps,
        match_id=args.match_id,
    )
    orchestrator = MatchPipelineOrchestrator(
        runs_root=args.runs_dir,
        deliverables_root=args.deliverables_dir,
    )
    run_dir = Path(args.runs_dir) / demo.match_id
    run_dir.mkdir(parents=True, exist_ok=True)
    events_path = run_dir / "events.jsonl"
    write_jsonl(events_path, demo.events)

    result = orchestrator.run(
        match_id=demo.match_id,
        profile=args.profile,
        events_path=events_path,
        frames_override=demo.frames,
        events_override=demo.events,
        low_conf_override=demo.low_confidence_windows,
    )
    print(f"[hockey-sidekick] Demo complete: {result.match_id}")
    print(f"  Brief:      {result.deliverable_dir / 'coaching_brief.md'}")
    print(f"  Gallery:    {result.index_html_path}")
    print(f"  Clips ({len(result.exported_clips)}): {[c.name for c in result.exported_clips]}")

    if not args.export_only:
        viewer = ReplayViewer(frames=demo.frames, events=demo.events)
        viewer.run()
    return 0


def cmd_live_tag(args: argparse.Namespace) -> int:
    clock = MatchClockController()
    clock.start()
    logger = EventLogger(jsonl_path=args.output, clock=clock)
    print("Hockey Sidekick Live Tagger (no live CV overhead)")
    print("Hotkeys:", ", ".join(f"{k}={v}" for k, v in sorted(HOTKEY_EVENT_MAP.items())))
    print("Commands: [key] [x,y] [notes] | 'next' (quarter) | 'voice <path>' | 'quit'")

    while True:
        try:
            line = input(f"[{clock.quarter} {clock.clock_mmss}] > ").strip()
        except EOFError:
            break
        if not line:
            continue
        low = line.lower()
        if low in ("quit", "exit", "q"):
            break
        if low == "next":
            phase = clock.advance_quarter()
            print(f"Advanced to {phase}")
            continue
        if low.startswith("voice "):
            audio_p = Path(line[6:].strip())
            ev = logger.attach_voice_breadcrumb(audio_p)
            print(f"Logged voice breadcrumb: {ev.event_id} @ {ev.quarter} {ev.clock_mmss}")
            continue

        parts = line.split(maxsplit=2)
        key = parts[0].upper()
        x_m = y_m = None
        notes = ""
        if len(parts) >= 2 and "," in parts[1]:
            try:
                xs, ys = parts[1].split(",", 1)
                x_m, y_m = float(xs), float(ys)
                notes = parts[2] if len(parts) > 2 else ""
            except ValueError:
                notes = " ".join(parts[1:])
        elif len(parts) >= 2:
            notes = " ".join(parts[1:])

        try:
            ev = logger.log_hotkey(key, team=args.team, x_m=x_m, y_m=y_m, notes=notes)
            print(f"Logged {ev.event_id}: {ev.event_type} ({ev.zone or 'no-xy'}) @ {ev.quarter} {ev.clock_mmss}")
        except KeyError as exc:
            print(exc)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    px_pts = _parse_point_pairs(args.pixel)
    pitch_pts = _parse_point_pairs(args.pitch)
    homog = PitchHomography.fit(
        venue_camera=args.venue_camera,
        pixel_points=px_pts,
        pitch_points=pitch_pts,
        max_reprojection_error_m=args.max_error_m,
    )
    out_path = Path(args.calibrations_dir) / f"{args.venue_camera}.json"
    homog.save(out_path)
    print(f"Saved calibration: {out_path} (reproj_err={homog.reprojection_error_m:.4f}m)")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    video_path = args.video
    if getattr(args, "youtube", None):
        yt_res = download_youtube_match(
            url=args.youtube,
            output_dir=Path(args.runs_dir) / args.match_id,
            match_id=args.match_id,
            live_duration_sec=args.live_duration_sec,
            live_from_start=args.live_from_start,
        )
        video_path = str(yt_res.video_path)

    orchestrator = MatchPipelineOrchestrator(
        runs_root=args.runs_dir,
        deliverables_root=args.deliverables_dir,
    )
    result = orchestrator.run(
        match_id=args.match_id,
        profile=args.profile,
        video_path=video_path,
        events_path=args.events,
        calibration_path=args.calibration,
        time_budget_override_sec=args.time_budget_sec,
    )
    print(json.dumps(
        {
            "match_id": result.match_id,
            "profile": result.profile,
            "calibration_status": result.manifest.calibration_status,
            "budget_cutoff_reached": result.budget_cutoff_reached,
            "clips": [str(p) for p in result.exported_clips],
            "index_html": str(result.index_html_path),
        },
        indent=2,
    ))
    return 0


def cmd_pull_youtube(args: argparse.Namespace) -> int:
    yt_res = download_youtube_match(
        url=args.url,
        output_dir=args.inbox_dir,
        match_id=args.match_id,
        max_height=args.max_height,
        live_duration_sec=args.live_duration_sec,
        live_from_start=args.live_from_start,
    )
    print(json.dumps(
        {
            "match_id": yt_res.match_id,
            "video_path": str(yt_res.video_path),
            "source_url": yt_res.source_url,
            "is_live": yt_res.is_live,
            "title": yt_res.title,
        },
        indent=2,
    ))
    if args.process:
        orchestrator = MatchPipelineOrchestrator(
            runs_root=args.runs_dir,
            deliverables_root=args.deliverables_dir,
        )
        result = orchestrator.run(
            match_id=yt_res.match_id,
            profile=args.profile,
            video_path=yt_res.video_path,
            events_path=args.events,
            calibration_path=args.calibration,
        )
        print(f"Processed YouTube match -> {result.index_html_path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from hockey_sidekick.server import run_server

    run_server(
        host=args.host,
        port=args.port,
        inbox_dir=args.inbox,
        runs_root=args.runs_dir,
        deliverables_root=args.deliverables_dir,
        profile=args.profile,
        calibration_path=args.calibration,
        enable_watch=not args.no_watch,
    )
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    daemon = WatchFolderDaemon(
        inbox_dir=args.inbox,
        runs_root=args.runs_dir,
        deliverables_root=args.deliverables_dir,
        profile=args.profile,
        calibration_path=args.calibration,
        stabilize_sec=args.stabilize_sec,
    )
    print(f"Watching {args.inbox} (profile={args.profile})...")
    daemon.watch_forever(poll_interval_sec=args.poll_interval, max_polls=args.max_polls)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    frames = read_jsonl(args.frames, TrackingFrame)
    events = read_jsonl(args.events, MatchEvent) if args.events else []
    if not frames:
        print(f"No tracking frames found in {args.frames}", file=sys.stderr)
        return 1

    opts = RenderOptions(
        show_heatmap=args.heatmap,
        show_space_control=args.space_control,
    )
    if args.event_id:
        ev = next((e for e in events if e.event_id == args.event_id), None)
        if ev is None:
            print(f"Event {args.event_id!r} not found", file=sys.stderr)
            return 1
        out = export_event_clip(
            frames=frames,
            event=ev,
            output_path=args.output,
            events=events,
            pre_event_sec=args.pre_sec,
            post_event_sec=args.post_sec,
            fps=args.fps,
            opts=opts,
        )
    else:
        t0 = args.start_sec if args.start_sec is not None else frames[0].timestamp_sec
        t1 = args.end_sec if args.end_sec is not None else frames[-1].timestamp_sec
        subset = [f for f in frames if t0 <= f.timestamp_sec <= t1]
        out = export_clip_mp4(frames=subset, output_path=args.output, events=events, fps=args.fps, opts=opts)
    print(f"Exported 1080p MP4: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hockey-sidekick", description="Hockey Sidekick CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Generate deterministic demo match and export iPad deliverables")
    p_demo.add_argument("--match-id", default="demo_match_001")
    p_demo.add_argument("--profile", default="halftime_fast", choices=["halftime_fast", "postmatch_full"])
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--duration-per-quarter", type=float, default=20.0)
    p_demo.add_argument("--fps", type=float, default=2.0)
    p_demo.add_argument("--runs-dir", default="runs")
    p_demo.add_argument("--deliverables-dir", default="deliverables/ipad_ready")
    p_demo.add_argument("--export-only", action="store_true")
    p_demo.set_defaults(func=cmd_demo)

    p_tag = sub.add_parser("live-tag", help="Interactive solo touchline event & voice-breadcrumb logger")
    p_tag.add_argument("--output", default="runs/live_match/events.jsonl")
    p_tag.add_argument("--team", default="HOME", choices=["HOME", "AWAY"])
    p_tag.set_defaults(func=cmd_live_tag)

    p_cal = sub.add_parser("calibrate", help="Fit and save 4+ point venue-camera homography")
    p_cal.add_argument("--venue-camera", required=True)
    p_cal.add_argument("--pixel", action="append", required=True, help="Pixel u,v pair (repeat >=4x)")
    p_cal.add_argument("--pitch", action="append", required=True, help="Pitch x_m,y_m pair (repeat >=4x)")
    p_cal.add_argument("--max-error-m", type=float, default=2.5)
    p_cal.add_argument("--calibrations-dir", default="calibrations")
    p_cal.set_defaults(func=cmd_calibrate)

    p_proc = sub.add_parser("process", help="Run halftime_fast or postmatch_full pipeline")
    p_proc.add_argument("--match-id", required=True)
    p_proc.add_argument("--profile", default="halftime_fast", choices=["halftime_fast", "postmatch_full"])
    p_proc.add_argument("--video", default=None)
    p_proc.add_argument("--youtube", default=None, help="YouTube VOD or live-stream URL")
    p_proc.add_argument("--live-duration-sec", type=float, default=120.0)
    p_proc.add_argument("--live-from-start", action="store_true")
    p_proc.add_argument("--events", default=None)
    p_proc.add_argument("--calibration", default=None)
    p_proc.add_argument("--time-budget-sec", type=float, default=None)
    p_proc.add_argument("--runs-dir", default="runs")
    p_proc.add_argument("--deliverables-dir", default="deliverables/ipad_ready")
    p_proc.set_defaults(func=cmd_process)

    p_yt = sub.add_parser("pull-youtube", help="Pull a YouTube VOD or live-stream segment into watch_inbox/")
    p_yt.add_argument("url", help="YouTube video or live stream URL")
    p_yt.add_argument("--match-id", default=None)
    p_yt.add_argument("--inbox-dir", default="watch_inbox")
    p_yt.add_argument("--max-height", type=int, default=1080)
    p_yt.add_argument("--live-duration-sec", type=float, default=120.0, help="Seconds to capture if URL is live")
    p_yt.add_argument("--live-from-start", action="store_true")
    p_yt.add_argument("--process", action="store_true", help="Immediately run pipeline after download")
    p_yt.add_argument("--profile", default="halftime_fast", choices=["halftime_fast", "postmatch_full"])
    p_yt.add_argument("--events", default=None)
    p_yt.add_argument("--calibration", default=None)
    p_yt.add_argument("--runs-dir", default="runs")
    p_yt.add_argument("--deliverables-dir", default="deliverables/ipad_ready")
    p_yt.set_defaults(func=cmd_pull_youtube)

    p_watch = sub.add_parser("watch", help="Run watch_inbox/ polling daemon")
    p_watch.add_argument("--inbox", default="watch_inbox")
    p_watch.add_argument("--profile", default="halftime_fast", choices=["halftime_fast", "postmatch_full"])
    p_watch.add_argument("--calibration", default=None)
    p_watch.add_argument("--stabilize-sec", type=float, default=1.0)
    p_watch.add_argument("--poll-interval", type=float, default=1.0)
    p_watch.add_argument("--max-polls", type=int, default=None)
    p_watch.add_argument("--runs-dir", default="runs")
    p_watch.add_argument("--deliverables-dir", default="deliverables/ipad_ready")
    p_watch.set_defaults(func=cmd_watch)

    p_srv = sub.add_parser("serve", help="Run local web UI + 1-click YouTube ingest server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--inbox", default="watch_inbox")
    p_srv.add_argument("--profile", default="halftime_fast", choices=["halftime_fast", "postmatch_full"])
    p_srv.add_argument("--calibration", default=None)
    p_srv.add_argument("--runs-dir", default="runs")
    p_srv.add_argument("--deliverables-dir", default="deliverables/ipad_ready")
    p_srv.add_argument("--no-watch", action="store_true")
    p_srv.set_defaults(func=cmd_serve)

    p_exp = sub.add_parser("export", help="Export time-range or event-anchored 1080p MP4 clip")
    p_exp.add_argument("--frames", required=True)
    p_exp.add_argument("--events", default=None)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--event-id", default=None)
    p_exp.add_argument("--start-sec", type=float, default=None)
    p_exp.add_argument("--end-sec", type=float, default=None)
    p_exp.add_argument("--pre-sec", type=float, default=8.0)
    p_exp.add_argument("--post-sec", type=float, default=4.0)
    p_exp.add_argument("--fps", type=float, default=10.0)
    p_exp.add_argument("--heatmap", action="store_true")
    p_exp.add_argument("--space-control", action="store_true")
    p_exp.set_defaults(func=cmd_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
