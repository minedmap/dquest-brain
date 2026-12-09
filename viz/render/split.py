#!/usr/bin/env python3
"""Split-screen composite: brain render (left) | flygym body render (right), caption bar at the bottom with sim time
and stimulus state. Both inputs must come from the same experiment/trial with the same --speed/--fps (frame k of
both shows sim time k * speed / fps), which is how viz/render/embodied.sh makes them. Needs ffmpeg with the drawtext
filter (on macOS: brew install ffmpeg-full) and matplotlib, for its bundled DejaVu fonts.

usage: python3 split.py BRAIN.mp4 BODY.mp4 OUT.mp4 --manifest ../web/public/data/activity/<exp>/manifest.json
                        [--speed 0.1] [--fps 60] [--title "..."]
"""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

FONT_DIR = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
FONT = str(FONT_DIR / 'DejaVuSans.ttf')
FONT_B = str(FONT_DIR / 'DejaVuSans-Bold.ttf')
# Homebrew's default ffmpeg lacks drawtext; ffmpeg-full has it but is not put on PATH
FFMPEG_FULL = Path('/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg')
FFMPEG = str(FFMPEG_FULL) if FFMPEG_FULL.exists() else 'ffmpeg'


def esc(s: str) -> str:
    return s.replace('\\', '\\\\').replace(':', '\\:').replace("'", "’").replace('%', '\\%')


def probe(path: Path) -> tuple[int, int, int]:
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                          'stream=width,height,nb_read_frames', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)['streams'][0]
    return int(s['width']), int(s['height']), int(s['nb_read_frames'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('brain', type=Path)
    ap.add_argument('body', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--manifest', type=Path, required=True, help='activity manifest.json (stimulus windows)')
    ap.add_argument('--speed', type=float, default=0.1)
    ap.add_argument('--fps', type=int, default=60)
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--title', default='Brain: FlyWire 630 whole-brain LIF (Shiu et al. 2024)  |  '
                                        'Body: NeuroMechFly v2 / flygym 2.1.1 (MuJoCo)  |  open-loop replay, simplified decoder')
    a = ap.parse_args()
    m = json.loads(a.manifest.read_text())
    wb, hb, nb = probe(a.brain)
    wf, hf, nf = probe(a.body)
    if hb != hf:
        raise SystemExit(f'heights differ: brain {hb}, body {hf}')
    if nb != nf:
        print(f'warning: frame counts differ (brain {nb}, body {nf}); output stops at the shorter one')
    cap_h = a.height - hb
    if wb + wf != a.width or cap_h < 40:
        raise SystemExit(f'expected brain+body width {a.width} and height <= {a.height - 40}, got {wb}+{wf} x {hb}')
    ms_per_frame = a.speed / a.fps * 1000.0
    t_expr = f'n*{ms_per_frame:.6f}'
    y1 = hb + 14
    dt = [f"drawtext=fontfile={FONT_B}:fontsize=26:fontcolor=white:x=24:y={y1}:"
          f"text='t = %{{eif\\:{t_expr}\\:d}} ms (sim)'",
          f"drawtext=fontfile={FONT}:fontsize=17:fontcolor=0xB4BECD:x=24:y={y1 + 36}:text='{esc(a.title)}'",
          f"drawtext=fontfile={FONT}:fontsize=17:fontcolor=0x8B97AB:x=w-tw-24:y={y1 + 36}:"
          f"text='{esc(m['exp_name'])} | trial {m['trial']} | {a.speed}x speed'"]
    stim = m.get('stimulus', [])
    x_stim = 300
    if not stim:
        dt.append(f"drawtext=fontfile={FONT_B}:fontsize=24:fontcolor=0x8B97AB:x={x_stim}:y={y1 + 2}:text='no stimulus'")
    def group_label(g: str, n: int) -> str:
        if g in ('sugar', 'bitter'):
            return f'{g} GRNs ({n})'
        if g.startswith('JON'):
            return f'JO neurons, left antenna ({n})'
        if g.startswith('ann:type_783=LC'):
            return f'LC visual neurons, eye-driven ({n})'
        return f'{g} ({n})'

    ons = []
    gorder = list(dict.fromkeys(x['group'] for x in stim))   # one caption slot per input group (windows may overlap)
    for s in stim:
        label = group_label(s['group'], len(s['indices'])) + (f" Poisson {s['rate_hz']:.0f} Hz" if s.get('rate_hz') else '')
        xs = x_stim + 760 * gorder.index(s['group'])
        end = s['off_ms'] + (1e-6 if s['off_ms'] >= m['t_total_ms'] else -1e-6)  # trial-end windows include the end
        on = f"between({t_expr},{s['on_ms']},{end})"
        ons.append(on)
        dt.append(f"drawtext=fontfile={FONT_B}:fontsize=24:fontcolor=0xFDE047:x={xs}:y={y1 + 2}:"
                  f"text='{esc(f'ON  |  {label}' if len(gorder) > 1 else f'stimulus ON  |  {label}')}':enable='{on}'")
    if stim:  # one OFF caption, shown when no window is active
        groups = list(dict.fromkeys(x['group'] for x in stim))
        names = ' + '.join(group_label(g, 0).split(' (')[0] for g in groups)
        when = f"{stim[0]['on_ms']:.0f}-{stim[0]['off_ms']:.0f} ms" if len(stim) == 1 else 'sensory-gated windows'
        dt.append(f"drawtext=fontfile={FONT_B}:fontsize=24:fontcolor=0x8B97AB:x={x_stim}:y={y1 + 2}:"
                  f"text='{esc(f'stimulus OFF  ({names}: {when})')}':enable='not({'+'.join(ons)})'")
    vf = (f"[0:v][1:v]hstack=inputs=2:shortest=1,pad={a.width}:{a.height}:0:0:color=0x05070b,"
          f"drawbox=x=0:y={hb}:w={a.width}:h=2:color=0x1f2937:t=fill," + ','.join(dt) + '[v]')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-i', str(a.brain), '-i', str(a.body),
           '-filter_complex', vf, '-map', '[v]', '-r', str(a.fps), '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(a.out)]
    subprocess.run(cmd, check=True)
    w, h, n = probe(a.out)
    print(f'wrote {a.out}: {w}x{h}, {n} frames @ {a.fps} fps')


if __name__ == '__main__':
    main()
