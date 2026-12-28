#!/usr/bin/env bash
set -euo pipefail

# Fetches a small SoccerNet-GSR-2024 validation smoke subset via random-access
# HTTP range reads (labels + strided frames only; does NOT download full zips).
ask-the-match dataset fetch-sample \
  --split valid \
  --num-clips "${NUM_CLIPS:-2}" \
  --frame-stride "${FRAME_STRIDE:-50}" \
  --max-frames "${MAX_FRAMES:-10}"
