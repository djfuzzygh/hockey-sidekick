#!/usr/bin/env bash
set -euo pipefail

# Regenerate root deliverables/ipad_ready/index.html from all processed matches
# and optionally push to GitHub (triggering Vercel auto-deploy) or deploy via Vercel CLI.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DELIV_DIR="${ROOT_DIR}/deliverables/ipad_ready"

mkdir -p "${DELIV_DIR}"

python3 - "${DELIV_DIR}" <<'PY'
import html
import sys
from pathlib import Path

deliv_dir = Path(sys.argv[1])
matches = sorted(
    p.name for p in deliv_dir.iterdir()
    if p.is_dir() and (p / "index.html").exists()
)

items = "\n".join(
    f'      <li><a href="{html.escape(m)}/index.html">{html.escape(m)}</a></li>'
    for m in matches
) or "      <li>No matches processed yet.</li>"

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Hockey Sidekick — Match Deliverables</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 24px; background: #0f1714; color: #eef5f1; }}
    h1 {{ color: #7ce6a5; margin-bottom: 6px; }}
    .sub {{ color: #9db8aa; margin-bottom: 24px; }}
    .card {{ background: #182620; border: 1px solid #2b4237; border-radius: 10px; padding: 16px; max-width: 640px; }}
    a {{ color: #7ce6a5; text-decoration: none; font-weight: 600; }}
    a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <h1>Hockey Sidekick</h1>
  <div class="sub">iPad-ready 1080p tactical clips &amp; coaching briefs (no GPS/wearables).</div>
  <div class="card">
    <h2>Available Matches</h2>
    <ul>
{items}
    </ul>
  </div>
</body>
</html>
"""
(deliv_dir / "index.html").write_text(page, encoding="utf-8")
print(f"Updated {deliv_dir / 'index.html'} with {len(matches)} match(es).")
PY

if [[ "${1:-}" == "--git-push" ]]; then
  cd "${ROOT_DIR}"
  git add deliverables/ipad_ready
  if ! git diff --cached --quiet; then
    git commit -m "Publish updated iPad-ready match deliverables"
    git push origin main
    echo "Pushed deliverables to GitHub (Vercel will auto-deploy)."
  else
    echo "No new deliverables to push."
  fi
elif [[ "${1:-}" == "--vercel-cli" ]]; then
  cd "${ROOT_DIR}"
  vercel --prod --yes
fi
