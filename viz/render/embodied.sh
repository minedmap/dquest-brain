#!/usr/bin/env bash
# One command for Phase 2/3: brain render + flygym body replay (open loop) + split-screen composite.
#   viz/render/embodied.sh [parquet] [trial]
# defaults: results/p4_real/persist_real.parquet trial 0 (sugar GRNs ON 0-500 ms, then OFF)
# output:   viz/render/out/${OUTNAME:-embodied_split.mp4} (+ brain_<exp>_split.mp4, body_<exp>.mp4 next to it)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PARQUET="${1:-results/p4_real/persist_real.parquet}"
TRIAL="${2:-0}"
SPEED="${SPEED:-0.1}"; FPS="${FPS:-60}"
STEM="$(basename "$PARQUET" .parquet)"
EXP="${STEM}_trial${TRIAL}"
OUT="$ROOT/viz/render/out"
mkdir -p "$OUT"
cd "$ROOT"
[ -f "viz/web/public/data/meta.json" ] || .venv/bin/python viz/prepare_assets.py
.venv/bin/python viz/export_activity.py "$PARQUET" --mode trial --trial "$TRIAL" --name "$EXP"
# brain (left panel, 1100x1000) and body (right panel, 820x1000) share speed/fps -> frame k = same sim time
(cd viz/render && node render.mjs --exp "$EXP" --w 1100 --h 1000 --dist 1500 --speed "$SPEED" --fps "$FPS" \
   --out "out/brain_${EXP}_split.mp4")
.venv-fly/bin/python viz/embodied/replay_open_loop.py "$PARQUET" --trial "$TRIAL" --speed "$SPEED" --fps "$FPS" \
   --w 820 --h 1000 --out "$OUT/body_${EXP}.mp4"
.venv/bin/python viz/render/split.py "$OUT/brain_${EXP}_split.mp4" "$OUT/body_${EXP}.mp4" "$OUT/${OUTNAME:-embodied_split.mp4}" \
   --manifest "viz/web/public/data/activity/$EXP/manifest.json" --speed "$SPEED" --fps "$FPS"
