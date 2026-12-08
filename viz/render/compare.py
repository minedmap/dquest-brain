#!/usr/bin/env python3
"""Real vs rewired connectome, synchronized side by side -> viz/render/out/compare_real_vs_rewired.mp4 (1920x1080, 60 fps).

Both brains get the same stimulus protocol (persistence experiment: sugar GRNs ON 0-500 ms, then OFF; persist_sim.py)
and are rendered by the same deterministic viewer render mode with the same camera path (cineSpread fixed), so frame k
of both panels is the same sim time. The bottom bar overlays both PSTHs (5 ms bins) with a moving playhead and the
"time to silence after stimulus off" readout = last spike of any neuron after stimulus offset, per trial.

usage: .venv/bin/python viz/render/compare.py [--real results/p4_real/persist_real.parquet]
                                              [--rewired results/p4_rw1/persist_rw1.parquet] [--trial 0]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'viz' / 'render' / 'out'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def silence(df: pd.DataFrame, off_s: float) -> dict:
    per = []
    for tr in sorted(df.trial.unique()):
        t = df[(df.trial == tr) & (df.t >= off_s)].t
        per.append(1000 * (t.max() - off_s) if len(t) else 0.0)
    return dict(per_trial_ms=[round(x, 1) for x in per], mean_ms=round(float(np.mean(per)), 1),
                sd_ms=round(float(np.std(per)), 1), n_trials=len(per))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--real', type=Path, default=ROOT / 'results/p4_real/persist_real.parquet')
    ap.add_argument('--rewired', type=Path, default=ROOT / 'results/p4_rw1/persist_rw1.parquet')
    ap.add_argument('--trial', type=int, default=0)
    ap.add_argument('--off-ms', type=float, default=500.0)
    ap.add_argument('--speed', type=float, default=0.1)
    ap.add_argument('--fps', type=int, default=60)
    ap.add_argument('--skip-render', action='store_true', help='reuse existing panel renders')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / '.venv' / 'bin' / 'python')
    names = []
    for p in (a.real, a.rewired):
        name = f'{p.stem}_trial{a.trial}'
        subprocess.run([py, str(ROOT / 'viz/export_activity.py'), str(p), '--mode', 'trial', '--trial', str(a.trial),
                        '--name', name], check=True)
        names.append(name)
    stats = {}
    psth = {}
    for key, p in (('real', a.real), ('rewired', a.rewired)):
        df = pd.read_parquet(p, columns=['t', 'trial', 'flywire_id'])
        stats[key] = silence(df, a.off_ms / 1000)
        tr = df[df.trial == a.trial]
        stats[key]['trial_ms'] = silence(tr, a.off_ms / 1000)['mean_ms']
        stats[key]['source'] = str(p.relative_to(ROOT))
        psth[key] = np.histogram(tr.t * 1000, bins=np.arange(0, 1001, 5))[0] / 5.0  # spikes per ms
    print(json.dumps(stats, indent=1))

    # bottom bar: both PSTHs, stimulus window, last-spike markers
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    W, H = 1920, 200
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor='#05070b')
    ax = fig.add_axes([0.045, 0.2, 0.62, 0.72], facecolor='#05070b')
    t = np.arange(0, 1000, 5) + 2.5
    ax.axvspan(0, a.off_ms, color='#fde047', alpha=0.08, lw=0)
    for key, col, lab in (('real', '#fb923c', 'real connectome'), ('rewired', '#60a5fa', 'rewired (seed 1)')):
        ax.plot(t, psth[key], color=col, lw=1.8, label=lab)
        ax.axvline(a.off_ms + stats[key]['trial_ms'], color=col, lw=1, ls='--')
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, max(psth['real'].max(), psth['rewired'].max()) * 1.1)
    for s in ax.spines.values():
        s.set_color('#3b4252')
    ax.tick_params(colors='#9aa4b5', labelsize=9)
    ax.set_xlabel('sim time (ms)  |  shaded = sugar GRNs ON  |  dashed = last spike', color='#9aa4b5', fontsize=9)
    ax.set_ylabel('spikes / ms', color='#9aa4b5', fontsize=9)
    ax.legend(loc='upper right', fontsize=9, facecolor='#0b0f17', edgecolor='#3b4252', labelcolor='#dbe4f3')
    txt = (f"Time to silence after stimulus off\n(last spike of any neuron − {a.off_ms:.0f} ms)\n"
           f"  real:     trial {a.trial}: {stats['real']['trial_ms']:.1f} ms | {stats['real']['n_trials']} trials: "
           f"{stats['real']['mean_ms']:.1f} ± {stats['real']['sd_ms']:.1f} ms\n"
           f"  rewired:  trial {a.trial}: {stats['rewired']['trial_ms']:.1f} ms | {stats['rewired']['n_trials']} trials: "
           f"{stats['rewired']['mean_ms']:.1f} ± {stats['rewired']['sd_ms']:.1f} ms\n"
           f"Same stimulus and LIF model; rewiring shuffles\npostsynaptic targets (keeps in/out degree and sign).")
    fig.text(0.68, 0.5, txt, color='#dbe4f3', fontsize=10, va='center', family='DejaVu Sans Mono')
    bar = OUT / 'compare_bar.png'
    fig.savefig(bar, facecolor=fig.get_facecolor())
    bb = ax.get_window_extent()
    x0, x1 = bb.x0, bb.x1
    y0, y1 = H - bb.y1, H - bb.y0
    plt.close(fig)

    panels = []
    for name, title in zip(names, ['REAL connectome', 'REWIRED connectome (seed 1)']):
        out = OUT / f'compare_{name}.mp4'
        panels.append(out)
        if a.skip_render and out.exists():
            continue
        subprocess.run(['node', 'render.mjs', '--exp', name, '--w', '960', '--h', '880', '--dist', '1600',
                        '--speed', str(a.speed), '--fps', str(a.fps), '--out', str(out),
                        '--extra', f'title={title}&legend=0&cineSpread=120'], cwd=ROOT / 'viz/render', check=True)
    ms_per_frame = a.speed / a.fps * 1000.0
    ph_h = int(round(y1 - y0))
    # playhead: a 2-px white bar overlaid at x(n) (drawbox expressions have no time variable: there 't' = thickness)
    vf = (f"[0:v][1:v]hstack=inputs=2:shortest=1[top];[2:v]loop=-1:size=1:start=0,setpts=N/FRAME_RATE/TB[bar];"
          f"[top][bar]vstack=inputs=2:shortest=1[stack];color=white@0.9:s=2x{ph_h}:r={a.fps}[ph];"
          f"[stack][ph]overlay=x='{x0:.1f}+n*{ms_per_frame:.6f}/1000*{x1 - x0:.1f}':y={880 + y0:.0f}:eval=frame:shortest=1,"
          f"drawbox=x=958:y=0:w=4:h=880:color=0x1f2937:t=fill[v]")
    final = OUT / 'compare_real_vs_rewired.mp4'
    n_frames = min(int(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                                       'stream=nb_read_frames', '-of', 'csv=p=0', str(x)], capture_output=True, text=True,
                                      check=True).stdout.strip()) for x in panels)
    subprocess.run(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(panels[0]), '-i', str(panels[1]),
                    '-framerate', str(a.fps), '-i', str(bar), '-filter_complex', vf, '-map', '[v]', '-r', str(a.fps),
                    '-frames:v', str(n_frames), '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(final)], check=True)
    (OUT / 'compare_real_vs_rewired.json').write_text(json.dumps(stats, indent=1))
    print('wrote', final)


if __name__ == '__main__':
    main()
