#!/usr/bin/env bash
# Entry point for `npm run dev`: sets up the venv and model on first run, then starts the app.
# Extra args pass through: npm run dev -- --max-hands 1
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  echo "[dev] creating .venv"
  python3 -m venv .venv
fi

if ! .venv/bin/python -c "import handtracker" 2>/dev/null; then
  echo "[dev] installing dependencies"
  .venv/bin/pip install -q -r requirements.txt
  .venv/bin/pip install -q -e .
fi

if [ ! -f models/hand_landmarker.task ]; then
  echo "[dev] downloading hand model"
  ./scripts/download_model.sh
fi

exec .venv/bin/python -m handtracker "$@"
