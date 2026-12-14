"""Sleek, touchline-first HTML UI templates for Hockey Sidekick iPad & Vercel galleries."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from hockey_sidekick.schemas import CoachingBrief, SegmentManifest

_BASE_CSS = """
:root {
  --bg: #0b120f;
  --surface: #121c17;
  --surface-2: #18251f;
  --surface-hover: #1e2f27;
  --border: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.16);
  --text: #edf5f0;
  --text-muted: #98aea2;
  --accent: #38d388;
  --accent-dim: rgba(56, 211, 136, 0.14);
  --warn: #f4b942;
  --warn-dim: rgba(244, 185, 66, 0.14);
  --radius: 12px;
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: radial-gradient(circle at 15% 0%, #13241c 0%, var(--bg) 52%);
  color: var(--text);
  font-family: var(--font-sans);
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.container { max-width: 1360px; margin: 0 auto; padding: 20px 24px 48px; }
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-bottom: 18px;
  margin-bottom: 22px;
  border-bottom: 1px solid var(--border);
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand-mark {
  width: 36px; height: 36px; border-radius: 9px;
  background: linear-gradient(135deg, #27b46e, #157347);
  display: grid; place-items: center;
  font-weight: 800; font-size: 15px; color: #07130d;
  letter-spacing: -0.03em;
}
.brand-title { font-size: 1.25rem; font-weight: 700; letter-spacing: -0.02em; margin: 0; }
.brand-sub { font-size: 0.85rem; color: var(--text-muted); margin: 2px 0 0; }
.pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; border-radius: 999px;
  font-size: 0.75rem; font-weight: 600; font-family: var(--font-mono);
  background: var(--surface-2); border: 1px solid var(--border); color: var(--text-muted);
}
.pill.ok { background: var(--accent-dim); color: var(--accent); border-color: rgba(56, 211, 136, 0.28); }
.pill.warn { background: var(--warn-dim); color: var(--warn); border-color: rgba(244, 185, 66, 0.28); }
.btn {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 8px 14px; border-radius: 8px; border: 1px solid var(--border-strong);
  background: var(--surface-2); color: var(--text);
  font-size: 0.85rem; font-weight: 600; cursor: pointer;
  transition: background 0.15s ease, transform 0.1s ease;
}
.btn:hover { background: var(--surface-hover); text-decoration: none; }
.btn:active { transform: translateY(1px); }
.btn.primary { background: var(--accent); color: #07160f; border-color: transparent; }
.btn.primary:hover { background: #4be299; }
"""


def render_match_review_html(
    manifest: SegmentManifest,
    brief: CoachingBrief,
    clips: list[Path],
) -> str:
    """Render the iPad-ready match review room HTML."""
    match_id = html.escape(manifest.match_id)
    profile = html.escape(manifest.profile)
    cal_status = html.escape(manifest.calibration_status)
    quarters = ", ".join(brief.quarters_covered) if brief.quarters_covered else "N/A"

    event_counts: dict[str, int] = dict(brief.key_metrics.get("event_counts", {}))
    circle_entries = int(event_counts.get("CIRCLE_ENTRY", 0))
    pcs = int(event_counts.get("PENALTY_CORNER", 0))
    turnovers_won = int(event_counts.get("TURNOVER_WON", 0))
    press_triggers = int(event_counts.get("PRESS_TRIGGER", 0))

    # Pair exported clips with top_moments metadata where available
    clip_items: list[dict[str, Any]] = []
    for idx, c in enumerate(clips):
        moment = brief.top_moments[idx] if idx < len(brief.top_moments) else {}
        clip_items.append(
            {
                "filename": c.name,
                "label": moment.get("event_type", c.stem),
                "quarter": moment.get("quarter", ""),
                "clock": moment.get("clock_mmss", ""),
                "team": moment.get("team", ""),
                "window": (
                    f"{moment['clip_start_sec']:.1f}s–{moment['clip_end_sec']:.1f}s"
                    if "clip_start_sec" in moment and "clip_end_sec" in moment
                    else ""
                ),
                "notes": moment.get("notes", ""),
            }
        )

    clips_json = json.dumps(clip_items, ensure_ascii=False)
    first_src = html.escape(clip_items[0]["filename"]) if clip_items else ""

    playlist_html = ""
    for idx, item in enumerate(clip_items):
        active_cls = " active" if idx == 0 else ""
        meta_bits = " • ".join(
            bit for bit in (item["quarter"], item["clock"], item["team"], item["window"]) if bit
        )
        playlist_html += f"""
        <button type="button" class="moment-btn{active_cls}" data-idx="{idx}" onclick="selectClip({idx})">
          <div class="moment-top">
            <span class="moment-title">{idx + 1}. {html.escape(str(item['label']))}</span>
            <span class="moment-meta">{html.escape(meta_bits)}</span>
          </div>
          <div class="moment-note">{html.escape(str(item['notes']) or item['filename'])}</div>
        </button>"""
    if not playlist_html:
        playlist_html = '<div class="empty-state">No MP4 clips exported for this run.</div>'

    obs_html = "".join(f"<li>{html.escape(o)}</li>" for o in brief.tactical_observations) or "<li>No observations logged.</li>"
    cues_html = "".join(f"<li>{html.escape(c)}</li>" for c in brief.action_cues) or "<li>No action cues logged.</li>"
    low_conf_html = "".join(f"<li>{html.escape(n)}</li>" for n in brief.low_confidence_notes) or "<li>No low-confidence windows flagged.</li>"

    lineup_rows = ""
    for seg in brief.key_metrics.get("lineup_segments", []):
        lineup_rows += f"""
        <tr>
          <td>Unit {seg.get('unit_id', '-')}</td>
          <td>{seg.get('start_sec', 0):.1f}s–{seg.get('end_sec', 0):.1f}s</td>
          <td>{seg.get('defensive_line_x_m', '-')}m</td>
          <td>{seg.get('pressing_line_x_m', '-')}m</td>
          <td>{seg.get('median_spacing_m', '-')}m</td>
        </tr>"""
    if not lineup_rows:
        lineup_rows = '<tr><td colspan="5">No lineup segments available.</td></tr>'

    cal_pill_cls = "ok" if manifest.calibration_valid else "warn"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="description" content="Hockey Sidekick tactical review and 1080p highlights for {match_id}" />
  <title>{match_id} — Hockey Sidekick</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet" />
  <style>
{_BASE_CSS}
.nav-actions {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
.layout {{
  display: grid;
  grid-template-columns: minmax(0, 1.65fr) minmax(300px, 1fr);
  gap: 20px;
  align-items: start;
}}
@media (max-width: 980px) {{
  .layout {{ grid-template-columns: 1fr; }}
}}
.panel {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
}}
.theater-video-wrap {{ background: #000; position: relative; aspect-ratio: 16 / 9; }}
.theater-video-wrap video {{ width: 100%; height: 100%; display: block; object-fit: contain; }}
.theater-bar {{
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px; padding: 12px 16px;
  background: var(--surface-2); border-top: 1px solid var(--border);
}}
.speed-group {{ display: inline-flex; gap: 4px; }}
.speed-btn {{
  padding: 5px 9px; border-radius: 6px; border: 1px solid var(--border);
  background: transparent; color: var(--text-muted);
  font-family: var(--font-mono); font-size: 0.78rem; cursor: pointer;
}}
.speed-btn.active {{ background: var(--accent-dim); color: var(--accent); border-color: rgba(56, 211, 136, 0.35); }}
.playlist {{ padding: 12px; display: flex; flex-direction: column; gap: 8px; }}
.moment-btn {{
  width: 100%; text-align: left; padding: 12px 14px; border-radius: 9px;
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
  cursor: pointer; transition: background 0.15s ease, border-color 0.15s ease;
}}
.moment-btn:hover {{ background: var(--surface-hover); }}
.moment-btn.active {{ border-color: var(--accent); background: rgba(56, 211, 136, 0.08); }}
.moment-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px; margin-bottom: 4px; }}
.moment-title {{ font-weight: 600; font-size: 0.92rem; }}
.moment-meta {{ font-family: var(--font-mono); font-size: 0.75rem; color: var(--accent); }}
.moment-note {{ font-size: 0.83rem; color: var(--text-muted); }}
.sidebar-body {{ padding: 18px; display: flex; flex-direction: column; gap: 18px; }}
.headline-box {{ font-size: 0.96rem; font-weight: 500; margin: 0; color: var(--text); }}
.stats-grid {{
  display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;
}}
.stat-tile {{
  background: var(--surface-2); border: 1px solid var(--border);
  border-radius: 9px; padding: 10px 12px;
}}
.stat-val {{ font-family: var(--font-mono); font-size: 1.35rem; font-weight: 700; color: var(--accent); }}
.stat-lbl {{ font-size: 0.74rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.tabs {{ display: flex; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }}
.tab-btn {{
  padding: 6px 12px; border-radius: 7px; border: 1px solid transparent;
  background: transparent; color: var(--text-muted);
  font-size: 0.83rem; font-weight: 600; cursor: pointer;
}}
.tab-btn.active {{ background: var(--surface-2); color: var(--text); border-color: var(--border); }}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; }}
.tab-panel h3 {{ font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); margin: 0 0 8px; }}
.tab-panel ul {{ margin: 0 0 14px; padding-left: 18px; font-size: 0.88rem; }}
.tab-panel li {{ margin-bottom: 6px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; font-family: var(--font-mono); }}
th, td {{ padding: 7px 6px; text-align: left; border-bottom: 1px solid var(--border); }}
th {{ color: var(--text-muted); font-weight: 600; }}
.empty-state {{ padding: 18px; text-align: center; color: var(--text-muted); font-size: 0.9rem; }}
  </style>
</head>
<body>
  <div class="container">
    <header class="topbar">
      <div class="brand">
        <a href="../index.html" class="btn" aria-label="Back to matches">&larr; Matches</a>
        <div>
          <h1 class="brand-title">{match_id}</h1>
          <p class="brand-sub">Quarters: {html.escape(quarters)} &bull; Profile: <code>{profile}</code></p>
        </div>
      </div>
      <div class="nav-actions">
        <span class="pill {cal_pill_cls}">Calibration: {cal_status}</span>
        <a class="btn" href="coaching_brief.md" download>Brief (.md)</a>
        <a class="btn" href="coaching_brief.json" download>Data (.json)</a>
      </div>
    </header>

    <main class="layout">
      <section class="panel" aria-label="Highlight Clip Theater">
        <div class="theater-video-wrap">
          {f'<video id="player" controls playsinline preload="metadata" src="{first_src}"></video>' if first_src else '<div class="empty-state">No video clips available.</div>'}
        </div>
        <div class="theater-bar">
          <div style="display:flex;align-items:center;gap:8px;">
            <button type="button" class="btn" onclick="stepClip(-1)">Prev</button>
            <button type="button" class="btn" onclick="stepClip(1)">Next</button>
            <span id="clipCounter" class="pill">Clip 1 / {len(clip_items)}</span>
          </div>
          <div style="display:flex;align-items:center;gap:10px;">
            <div class="speed-group" aria-label="Playback speed">
              <button type="button" class="speed-btn" onclick="setSpeed(0.5, this)">0.5x</button>
              <button type="button" class="speed-btn active" onclick="setSpeed(1, this)">1x</button>
              <button type="button" class="speed-btn" onclick="setSpeed(1.5, this)">1.5x</button>
              <button type="button" class="speed-btn" onclick="setSpeed(2, this)">2x</button>
            </div>
            {f'<a id="downloadBtn" class="btn primary" href="{first_src}" download>Download MP4</a>' if first_src else ''}
          </div>
        </div>
        <div class="playlist" id="playlist">
          {playlist_html}
        </div>
      </section>

      <aside class="panel" aria-label="Tactical Brief">
        <div class="sidebar-body">
          <p class="headline-box">{html.escape(brief.headline_summary)}</p>
          <div class="stats-grid">
            <div class="stat-tile"><div class="stat-val">{circle_entries}</div><div class="stat-lbl">Circle Entries</div></div>
            <div class="stat-tile"><div class="stat-val">{pcs}</div><div class="stat-lbl">Penalty Corners</div></div>
            <div class="stat-tile"><div class="stat-val">{turnovers_won}</div><div class="stat-lbl">Turnovers Won</div></div>
            <div class="stat-tile"><div class="stat-val">{press_triggers}</div><div class="stat-lbl">Press Triggers</div></div>
          </div>

          <div class="tabs" role="tablist">
            <button type="button" class="tab-btn active" onclick="openTab('tab-cues', this)">Cues &amp; Notes</button>
            <button type="button" class="tab-btn" onclick="openTab('tab-units', this)">Lineup Units</button>
            <button type="button" class="tab-btn" onclick="openTab('tab-uncert', this)">Uncertainty</button>
          </div>

          <div id="tab-cues" class="tab-panel active">
            <h3>Action Cues</h3>
            <ul>{cues_html}</ul>
            <h3>Tactical Observations</h3>
            <ul>{obs_html}</ul>
          </div>

          <div id="tab-units" class="tab-panel">
            <h3>Lineup-Segmented Spacing</h3>
            <table>
              <thead><tr><th>Unit</th><th>Window</th><th>Def</th><th>Press</th><th>Spacing</th></tr></thead>
              <tbody>{lineup_rows}</tbody>
            </table>
          </div>

          <div id="tab-uncert" class="tab-panel">
            <h3>Honest Spatial Truth Log</h3>
            <ul>{low_conf_html}</ul>
          </div>
        </div>
      </aside>
    </main>
  </div>

  <script>
    const CLIPS = {clips_json};
    let currentIdx = 0;

    function selectClip(idx) {{
      if (!CLIPS.length) return;
      currentIdx = (idx + CLIPS.length) % CLIPS.length;
      const item = CLIPS[currentIdx];
      const video = document.getElementById("player");
      if (video) {{
        const rate = video.playbackRate || 1;
        video.src = item.filename;
        video.playbackRate = rate;
        video.play().catch(() => {{}});
      }}
      const dl = document.getElementById("downloadBtn");
      if (dl) dl.href = item.filename;
      const counter = document.getElementById("clipCounter");
      if (counter) counter.textContent = `Clip ${{currentIdx + 1}} / ${{CLIPS.length}}`;
      document.querySelectorAll(".moment-btn").forEach((el, i) => {{
        el.classList.toggle("active", i === currentIdx);
      }});
    }}

    function stepClip(delta) {{
      selectClip(currentIdx + delta);
    }}

    function setSpeed(rate, btn) {{
      const video = document.getElementById("player");
      if (video) video.playbackRate = rate;
      document.querySelectorAll(".speed-btn").forEach(b => b.classList.remove("active"));
      if (btn) btn.classList.add("active");
    }}

    function openTab(tabId, btn) {{
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      const target = document.getElementById(tabId);
      if (target) target.classList.add("active");
      if (btn) btn.classList.add("active");
    }}
  </script>
</body>
</html>
"""


def render_root_gallery_html(deliverables_root: str | Path) -> str:
    """Scan deliverables_root/<match_id>/ and render the root match gallery HTML."""
    root = Path(deliverables_root)
    matches: list[dict[str, Any]] = []

    if root.exists():
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or not (entry / "index.html").exists():
                continue
            brief_path = entry / "coaching_brief.json"
            profile = "halftime_fast"
            headline = "Tap to view 1080p highlights and coaching brief."
            quarters = ""
            clip_count = len(list(entry.glob("*.mp4")))
            if brief_path.exists():
                try:
                    data = json.loads(brief_path.read_text(encoding="utf-8"))
                    profile = str(data.get("profile", profile))
                    headline = str(data.get("headline_summary", headline))
                    qs = data.get("quarters_covered", [])
                    quarters = ", ".join(str(q) for q in qs)
                except (OSError, ValueError):
                    pass
            matches.append(
                {
                    "match_id": entry.name,
                    "profile": profile,
                    "headline": headline,
                    "quarters": quarters or "N/A",
                    "clip_count": clip_count,
                }
            )

    cards_html = ""
    for m in matches:
        mid = html.escape(m["match_id"])
        cards_html += f"""
        <a class="match-card" data-search="{mid.lower()} {html.escape(m['profile']).lower()}" href="{mid}/index.html">
          <div class="match-top">
            <h2 class="match-name">{mid}</h2>
            <span class="pill ok">{html.escape(m['profile'])}</span>
          </div>
          <p class="match-headline">{html.escape(m['headline'])}</p>
          <div class="match-foot">
            <span class="pill">{m['clip_count']} MP4 clip(s)</span>
            <span class="pill">Quarters: {html.escape(m['quarters'])}</span>
          </div>
        </a>"""

    if not cards_html:
        cards_html = '<div class="empty-box">No processed matches yet. Drop video into <code>watch_inbox/</code> or run <code>hockey-sidekick demo --export-only</code>.</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="description" content="Hockey Sidekick iPad-ready 1080p tactical clips and coaching briefs." />
  <title>Hockey Sidekick — Match Deliverables</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet" />
  <style>
{_BASE_CSS}
.search-wrap {{ min-width: 240px; flex: 0 1 320px; }}
.search-input {{
  width: 100%; padding: 9px 14px; border-radius: 9px;
  border: 1px solid var(--border-strong); background: var(--surface);
  color: var(--text); font-size: 0.9rem; outline: none;
}}
.search-input:focus {{ border-color: var(--accent); }}
.match-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
  gap: 16px;
}}
.match-card {{
  display: flex; flex-direction: column; justify-content: space-between; gap: 12px;
  padding: 18px; border-radius: var(--radius);
  background: var(--surface); border: 1px solid var(--border); color: var(--text);
  transition: transform 0.14s ease, border-color 0.14s ease, background 0.14s ease;
}}
.match-card:hover {{
  transform: translateY(-2px); border-color: rgba(56, 211, 136, 0.45);
  background: var(--surface-2); text-decoration: none;
}}
.match-top {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; }}
.match-name {{ margin: 0; font-size: 1.1rem; font-weight: 700; letter-spacing: -0.01em; }}
.match-headline {{ margin: 0; font-size: 0.88rem; color: var(--text-muted); }}
.match-foot {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.empty-box {{
  padding: 32px; text-align: center; border-radius: var(--radius);
  background: var(--surface); border: 1px dashed var(--border-strong); color: var(--text-muted);
}}
.yt-bar {{
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px 18px; margin-bottom: 20px;
  display: flex; flex-direction: column; gap: 12px;
}}
.yt-row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
.yt-input {{
  flex: 1 1 280px; padding: 9px 12px; border-radius: 8px;
  border: 1px solid var(--border-strong); background: var(--surface-2);
  color: var(--text); font-size: 0.88rem; outline: none;
}}
.yt-input:focus {{ border-color: var(--accent); }}
.yt-select {{
  padding: 9px 10px; border-radius: 8px;
  border: 1px solid var(--border-strong); background: var(--surface-2);
  color: var(--text); font-size: 0.85rem;
}}
.yt-cmd {{
  font-family: var(--font-mono); font-size: 0.78rem; color: var(--accent);
  background: #080d0b; border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 12px; overflow-x: auto; white-space: nowrap; flex: 1 1 320px;
}}
  </style>
</head>
<body>
  <div class="container">
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark">HS</div>
        <div>
          <h1 class="brand-title">Hockey Sidekick</h1>
          <p class="brand-sub">iPad-ready 1080p tactical clips &amp; coaching briefs (no GPS/wearables)</p>
        </div>
      </div>
      <div class="search-wrap">
        <input id="matchSearch" class="search-input" type="search" placeholder="Filter matches or profile..." oninput="filterMatches(this.value)" />
      </div>
    </header>

    <section class="yt-bar" aria-label="Pull from YouTube">
      <div class="yt-row" style="justify-content:space-between;">
        <div>
          <strong style="font-size:0.98rem;">Add Match from YouTube (Live Stream or Old Match)</strong>
          <span class="brand-sub" style="margin-left:8px;">Paste a YouTube link and click Start Processing</span>
        </div>
        <span id="serverBadge" class="pill">Checking worker...</span>
      </div>
      <div class="yt-row">
        <input id="ytUrl" class="yt-input" type="url" placeholder="https://www.youtube.com/watch?v=... or /live/..." />
        <select id="ytProfile" class="yt-select">
          <option value="halftime_fast">halftime_fast</option>
          <option value="postmatch_full">postmatch_full</option>
        </select>
        <input id="ytLiveSec" class="yt-input" style="flex:0 1 130px;" type="number" min="10" step="10" value="120" title="Live capture seconds (for live streams)" />
        <button type="button" class="btn primary" id="ytStartBtn" onclick="startYouTubeJob()">Start Processing</button>
      </div>
      <div id="ytStatusRow" class="yt-row" style="display:none; justify-content:space-between;">
        <span id="ytStatusText" class="brand-sub" style="margin:0;"></span>
        <a id="ytResultLink" class="btn" style="display:none;" href="#">Open Match &rarr;</a>
      </div>
      <details style="font-size:0.8rem; color:var(--text-muted);">
        <summary style="cursor:pointer;">Worker Connection Settings (for Vercel / remote iPad)</summary>
        <div class="yt-row" style="margin-top:8px;">
          <input id="workerBaseUrl" class="yt-input" type="url" placeholder="Leave blank on localhost:8080, or enter http://YOUR-SERVER:8080" oninput="saveWorkerUrl(this.value)" />
        </div>
      </details>
    </section>

    <main class="match-grid" id="matchGrid">
      {cards_html}
    </main>
  </div>

  <script>
    function getApiBase() {{
      const saved = (localStorage.getItem("hs_worker_url") || "").trim().replace(/\\/$/, "");
      if (saved) return saved;
      if (window.location.protocol === "file:") return "http://localhost:8080";
      return "";
    }}

    function saveWorkerUrl(val) {{
      localStorage.setItem("hs_worker_url", (val || "").trim());
      checkHealth();
    }}

    async function checkHealth() {{
      const badge = document.getElementById("serverBadge");
      const base = getApiBase();
      try {{
        const res = await fetch(`${{base}}/api/health`, {{ method: "GET" }});
        if (res.ok) {{
          badge.textContent = "Worker Ready";
          badge.className = "pill ok";
          return true;
        }}
      }} catch (_) {{}}
      badge.textContent = "Static Mode (open http://localhost:8080)";
      badge.className = "pill warn";
      return false;
    }}

    function filterMatches(query) {{
      const q = (query || "").trim().toLowerCase();
      document.querySelectorAll(".match-card").forEach(card => {{
        const hay = card.getAttribute("data-search") || "";
        card.style.display = !q || hay.includes(q) ? "flex" : "none";
      }});
    }}

    async function startYouTubeJob() {{
      const url = (document.getElementById("ytUrl").value || "").trim();
      const profile = document.getElementById("ytProfile").value;
      const liveSec = Number(document.getElementById("ytLiveSec").value || "120");
      const statusRow = document.getElementById("ytStatusRow");
      const statusText = document.getElementById("ytStatusText");
      const resultLink = document.getElementById("ytResultLink");
      const startBtn = document.getElementById("ytStartBtn");

      if (!url) {{
        statusRow.style.display = "flex";
        statusText.textContent = "Please paste a YouTube URL first.";
        return;
      }}

      statusRow.style.display = "flex";
      resultLink.style.display = "none";
      startBtn.disabled = true;
      statusText.textContent = "Starting YouTube download & processing...";

      const base = getApiBase();
      try {{
        const res = await fetch(`${{base}}/api/youtube`, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ url, profile, live_duration_sec: liveSec }})
        }});
        if (res.status === 404) {{
          throw new Error("Static site has no Python worker. Open http://localhost:8080 (with Docker running) or set your Worker URL below.");
        }}
        const data = await res.json();
        if (!res.ok) {{
          throw new Error(data.error || `HTTP ${{res.status}}`);
        }}
        pollJob(base, data.job_id);
      }} catch (err) {{
        startBtn.disabled = false;
        statusText.textContent = err.message.includes("Static site")
          ? err.message
          : `Could not reach worker (${{err.message}}). Open http://localhost:8080 with Docker running.`;
      }}
    }}

    async function pollJob(base, jobId) {{
      const statusText = document.getElementById("ytStatusText");
      const resultLink = document.getElementById("ytResultLink");
      const startBtn = document.getElementById("ytStartBtn");

      const timer = setInterval(async () => {{
        try {{
          const res = await fetch(`${{base}}/api/jobs/${{jobId}}`);
          const job = await res.json();
          statusText.textContent = job.message || job.status;
          if (job.status === "done") {{
            clearInterval(timer);
            startBtn.disabled = false;
            if (job.result_url) {{
              resultLink.href = job.result_url.replace(/^\\//, "");
              resultLink.style.display = "inline-flex";
            }}
          }} else if (job.status === "error") {{
            clearInterval(timer);
            startBtn.disabled = false;
          }}
        }} catch (_) {{}}
      }}, 1500);
    }}

    (function init() {{
      const input = document.getElementById("workerBaseUrl");
      if (input) input.value = localStorage.getItem("hs_worker_url") || "";
      checkHealth();
    }})();
  </script>
</body>
</html>
"""


def write_root_gallery_html(deliverables_root: str | Path) -> Path:
    root = Path(deliverables_root)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "index.html"
    out.write_text(render_root_gallery_html(root), encoding="utf-8")
    return out
