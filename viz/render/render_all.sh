#!/usr/bin/env bash
# Render every deliverable video (1920x1080, 60 fps) into viz/render/out/:
#   brain_only.mp4, embodied_split.mp4 (persist, open loop), embodied_groom_split.mp4 (JO grooming, open loop),
#   closed_loop_dust_split.mp4, closed_loop_forage_split.mp4, compare_real_vs_rewired.mp4
# ~1 h on 2 CPU cores with software WebGL. Set SKIP_SIM=1 to reuse existing closed-loop simulations.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
step() { echo "=== $(date +%T) $*"; }
step brain_only;        (cd viz/render && node render.mjs --out out/brain_only.mp4)
step embodied persist;  OUTNAME=embodied_split.mp4 viz/render/embodied.sh results/p4_real/persist_real.parquet 0
step embodied groom;    OUTNAME=embodied_groom_split.mp4 viz/render/embodied.sh viz/embodied/out/lif_groom_jo.parquet 0
step closed loop dust;  SCENARIO=dust RUN=$([ "${SKIP_SIM:-0}" = 1 ] && echo 0 || echo 1) viz/render/closed_loop.sh
step closed loop forage; SCENARIO=forage RUN=$([ "${SKIP_SIM:-0}" = 1 ] && echo 0 || echo "${FORAGE_RUN:-0}") viz/render/closed_loop.sh
step compare;           .venv/bin/python viz/render/compare.py
step done
for f in viz/render/out/{brain_only,embodied_split,embodied_groom_split,closed_loop_dust_split,closed_loop_forage_split,compare_real_vs_rewired}.mp4; do
  echo "$f $(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 "$f")"
done
