#!/usr/bin/env bash
# Closed-loop split screen: (re)uses viz/embodied/out/closed_loop_<scenario>.{parquet,json,mp4} from
# embodied/closed_loop.py, exports the spikes for the viewer (stimulus windows = chunks in which the sensory gate was
# on), renders the matching brain panel and composites viz/render/out/closed_loop_<scenario>_split.mp4 (60 fps).
#   SCENARIO=sugar|dust viz/render/closed_loop.sh      (RUN=1 to (re)run the closed loop first)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
SCENARIO="${SCENARIO:-sugar}"
CL=viz/embodied/out/closed_loop_$SCENARIO
SPEED="${SPEED:-0.25}"; FPS="${FPS:-60}"
if [ "${RUN:-0}" = 1 ] || [ ! -f "$CL.parquet" ]; then
  .venv-fly/bin/python viz/embodied/closed_loop.py --scenario "$SCENARIO" --speed "$SPEED" --fps "$FPS" --out "$CL"
fi
read -r T GROUP RATE <<<"$(.venv/bin/python -c "import json;d=json.load(open('$CL.json'));print(d['t_total_ms'],d['group'],d['rate_hz'])")"
# chunk k's sensing sets the input of chunk k+1 -> windows of contiguous "on" chunks, in ms
WINDOWS=$(.venv/bin/python - "$CL.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); ck = float(d['args']['chunk_ms'])
on = sorted(c['chunk'] for c in d['chunks'] if c['rate_hz'] > 0)   # chunks whose brain input was on
w = []
for k in on:
    if w and k == w[-1][1]: w[-1][1] = k + 1
    else: w.append([k, k + 1])
print(','.join(f'{a * ck:g}-{b * ck:g}' for a, b in w))
PY
)
echo "stimulus windows: $WINDOWS"
SPECS=(--stim-spec "$GROUP@$RATE@$WINDOWS")
if [ "$SCENARIO" = forage ]; then   # also show the visual (LC) input driven by the compound eyes
  LCW=$(.venv/bin/python - "$CL.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); ck = float(d['args']['chunk_ms'])
on = [c['chunk'] for c in d['chunks'] if max(c['lc_hz']) > 0]
w = []
for k in on:
    if w and k == w[-1][1]: w[-1][1] = k + 1
    else: w.append([k, k + 1])
print(','.join(f'{a * ck:g}-{b * ck:g}' for a, b in w))
PY
)
  SPECS+=(--stim-spec "ann:type_783=LC9|LC31a|LC31b|LCe04@@$LCW")
fi
.venv/bin/python viz/export_activity.py "$CL.parquet" --name "closed_loop_$SCENARIO" --t-total-ms "$T" "${SPECS[@]}"
(cd viz/render && node render.mjs --exp "closed_loop_$SCENARIO" --w 1100 --h 1000 --dist 1500 --speed "$SPEED" --fps "$FPS" \
   --out "out/brain_closed_loop_${SCENARIO}_split.mp4")
if [ "$SCENARIO" = forage ]; then
  TITLE='CLOSED LOOP every 20 ms: eyes -> LC9/LC31/LCe04 -> DNp09 (walk, brain-driven) | food contact -> sugar GRNs -> MN9 -> proboscis'
elif [ "$SCENARIO" = dust ]; then
  TITLE='CLOSED LOOP every 10 ms: dust on left antenna -> 146 JO neurons -> NumPy LIF (= Brian2) -> aDN1/aDN2 -> scripted foreleg sweep wipes dust'
else
  TITLE='CLOSED LOOP every 10 ms: legs in sugar zone -> sugar GRNs -> NumPy LIF (= Brian2) -> MN9 -> proboscis  |  walking = EXTERNAL drive'
fi
.venv/bin/python viz/render/split.py "viz/render/out/brain_closed_loop_${SCENARIO}_split.mp4" "$CL.mp4" \
  "viz/render/out/closed_loop_${SCENARIO}_split.mp4" --manifest "viz/web/public/data/activity/closed_loop_$SCENARIO/manifest.json" \
  --speed "$SPEED" --fps "$FPS" --title "$TITLE"
