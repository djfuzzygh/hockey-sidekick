#!/usr/bin/env bash
set -euo pipefail

# Regenerate root deliverables/ipad_ready/index.html from all processed matches
# and optionally push to GitHub (triggering Vercel auto-deploy) or deploy via Vercel CLI.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DELIV_DIR="${ROOT_DIR}/deliverables/ipad_ready"

mkdir -p "${DELIV_DIR}"

PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}" python3 - "${DELIV_DIR}" <<'PY'
import sys
from hockey_sidekick.ui_templates import write_root_gallery_html

out = write_root_gallery_html(sys.argv[1])
print(f"Updated {out}")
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
