# Hockey Sidekick (`hockey-sidekick`)

Local-first Python application for field hockey technical teams and solo coaches operating **without GPS or wearable tracking data**.

## Key Capabilities
- **Solo-First & iPad-Ready:** Outputs `1920×1080` (`libx264`, `yuv420p`) MP4 clips, Markdown/JSON coaching briefs, and an offline `index.html` gallery into `deliverables/ipad_ready/<match_id>/`.
- **Two-Speed Workflow:**
  - **Live Touchline (`live-tag`):** Minimal-distraction hotkeys (`C`, `P`, `T`, `L`, `H`, `S`, `G`, `M`), optional FIH pitch coordinates, and timestamped voice breadcrumbs (`VOICE_BREADCRUMB`).
  - **Half-Time Fast-Track (`halftime_fast`):** Configurable time-budget ceiling (default `240s`), strided tracking, and priority moment exports (`CIRCLE_ENTRY`, `TURNOVER_WON`, `PRESS_TRIGGER`, `PENALTY_CORNER`).
  - **Post-Match Full (`postmatch_full`):** Full-cadence processing, ball density heatmaps, grid space control, and up to 12 clips.
- **Honest Spatial Truth:** Every track and ball state carries explicit provenance (`DETECTED`, `INTERPOLATED`, `OCCLUDED`, `LOST`, `LIVE_TAP`, `VOICE_BREADCRUMB`, `AGENT_CANDIDATE`, `MANUAL_EDIT`) and logs uncertainty in `low_confidence_windows`.

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```
Optional YOLO vision backend:
```bash
pip install -e ".[vision]"
```

## CLI Workflows
- **Demo (end-to-end offline smoke run):**
  ```bash
  hockey-sidekick demo --export-only
  ```
- **Solo Touchline Live Tagging:**
  ```bash
  hockey-sidekick live-tag --output runs/match_01/events.jsonl
  ```
- **Venue-Camera Homography Calibration (4+ points):**
  ```bash
  hockey-sidekick calibrate --venue-camera pitch1_stand \
    --pixel 100,100 --pitch 0,0 \
    --pixel 1820,100 --pitch 91.4,0 \
    --pixel 1820,980 --pitch 91.4,55.0 \
    --pixel 100,980 --pitch 0,55.0
  ```
- **Process Match Footage (`halftime_fast` or `postmatch_full`):**
  ```bash
  hockey-sidekick process --match-id match_01 --profile halftime_fast \
    --video path/to/half1.mp4 --events runs/match_01/events.jsonl \
    --calibration calibrations/pitch1_stand.json
  ```
- **Watch Folder Daemon:**
  ```bash
  hockey-sidekick watch --inbox watch_inbox --profile halftime_fast
  ```
- **Export Specific Event or Time Window:**
  ```bash
  hockey-sidekick export --frames runs/demo_match_001/frames.jsonl \
    --events runs/demo_match_001/events.jsonl --event-id evt_001 \
    --output deliverables/ipad_ready/custom_clip.mp4
  ```
