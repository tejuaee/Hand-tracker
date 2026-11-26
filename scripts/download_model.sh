#!/usr/bin/env bash
# Downloads the MediaPipe HandLandmarker model into models/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
curl -sSfL -o models/hand_landmarker.task "$URL"
echo "Saved models/hand_landmarker.task"
