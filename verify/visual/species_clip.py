"""H5 three-panel clip: worm | larva | adult, one real-connectome trial each (200 Hz input, 150 ms silent baseline).
Node positions: worm = OpenWorm c302 3D cell positions (pinned asset, side view x-y); larva = spring layout of the
connectome graph (labelled 'not anatomical'); adult = viewer neuron positions (frontal x-y). Dot colour = spiked in
the last 5 ms. The per-frame drawn active counts are logged and re-checked against the parquet."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import ROOT, log
from ..groups import species_graph
from ..hyp import PRE_MS, adult, species
from ..sims.lif import link_into, run_conditions
from . import clips as C

ASSET = Path(__file__).parent / 'assets' / 'worm_pos_c302_d542a44.json'


def positions(sp: str):
    if sp == 'adult':
        p = np.fromfile(ROOT / 'viz/web/public/data/neurons_pos.bin', dtype=np.float32).reshape(-1, 3)
        return p[:, [0, 1]] * np.array([1, -1]), 'FlyWire neuron positions (frontal)', True
    names = species_graph(sp)[0]
    if sp == 'worm':
        pos = json.loads(ASSET.read_text())
        xy = np.array([[pos[n][1], pos[n][2]] if n in pos else [np.nan, np.nan] for n in names], float)
        miss = np.isnan(xy[:, 0])
        if miss.any():   # cells without a c302 position: placed on a ring outside the body, counted in the caption
            ang = np.linspace(0, 2 * np.pi, miss.sum(), endpoint=False)
            xy[miss] = np.c_[np.cos(ang) * 50 + 0, np.sin(ang) * 50 - 330]
        return xy, f'OpenWorm c302 cell positions (side view){f"; {miss.sum()} without position on ring" if miss.any() else ""}', True
    import networkx as nx
    _, pre, post, w, _, _, _ = species_graph(sp)
    G = nx.Graph(); G.add_nodes_from(range(len(names))); G.add_edges_from(zip(pre.tolist(), post.tolist()))
    p = nx.spring_layout(G, seed=0, iterations=60)
    return np.array([p[i] for i in range(len(names))]), '해부학적 위치 아님 (not anatomical): spring layout', False


def species_clip(hid, clip, run_dir: Path, out: Path, watchdog=None) -> dict:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fams = {f.name for f in fm.fontManager.ttflist}
    for c in ['Noto Sans CJK KR', 'Noto Sans CJK JP']:
        if c in fams:
            plt.rcParams['font.family'] = c; break
    T = clip['sim_ms'] + PRE_MS
    conds = [species('clip.H5.worm', 'worm', 0, False, T, 1, 777, on=PRE_MS, off=PRE_MS + 500),
             species('clip.H5.larva', 'larva', 0, False, T, 1, 777, on=PRE_MS, off=PRE_MS + 500),
             adult('clip.H5.adult', [('sugar', 200, PRE_MS, PRE_MS + 500)], T, 1, 777)]
    res = run_conditions(conds, procs=2, watchdog=watchdog)
    panels = []
    for sp, c in zip(['worm', 'larva', 'adult'], conds):
        pq = run_dir / 'raw' / f'clip_H5_{sp}.parquet'; link_into(res[c['name']]['path'], pq)
        xy, note, anat = positions(sp)
        df = pd.read_parquet(pq)
        if sp == 'adult':
            pos = pd.Series(np.arange(len(c['ids'])), index=c['ids'])
            df['i'] = pos.reindex(df.flywire_id.to_numpy()).to_numpy()
        else:
            df['i'] = df.flywire_id.astype(int)
        inp = set(int(i) for i in c['stimuli'][0][0])
        panels.append(dict(sp=sp, pq=pq, xy=xy, note=note, anat=anat, df=df, N=len(xy), inp=inp))
    title = {'worm': '선충 C. elegans (Cook 2019, 부호 없음)', 'larva': '초파리 유충 (Winding 2023, 부호 없음)',
             'adult': '초파리 성체 (FlyWire 630, 부호 있음)'}
    frames_dir = run_dir / 'clips' / '_tmp' / 'H5_frames'
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    n_frames = int(np.floor(T / 1000.0 / clip['speed'] * C.FPS)) + 1
    log_rows = []
    fig = plt.figure(figsize=(C.W / 100, C.H / 100), dpi=100, facecolor='#05070b')
    axes = [fig.add_axes([k / 3 + 0.005, 0.12, 1 / 3 - 0.01, 0.78]) for k in range(3)]
    log(f'clip {clip["name"]}: {n_frames} frames (matplotlib)')
    for n in range(n_frames):
        t = n / C.FPS * clip['speed'] * 1000.0
        rec = dict(n=n, t=t)
        for ax, p in zip(axes, panels):
            ax.clear(); ax.set_facecolor('#05070b'); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            d = p['df']; w = d[(d.t * 1000 <= t) & (d.t * 1000 > t - 5)]
            act = np.unique(w.i.to_numpy())
            xy = p['xy']
            sub = slice(None) if p['N'] < 5000 else slice(None, None, 8)
            ax.scatter(xy[sub, 0], xy[sub, 1], s=2 if p['N'] > 5000 else 6, c='#2b3445', linewidths=0)
            inp = np.array(sorted(p['inp']))
            ax.scatter(xy[inp, 0], xy[inp, 1], s=10 if p['N'] < 5000 else 6, facecolors='none', edgecolors='#7c8aa5',
                       linewidths=0.6)
            if len(act):
                ax.scatter(xy[act, 0], xy[act, 1], s=26 if p['N'] < 5000 else 8, c='#fde047', linewidths=0)
            ax.set_title(title[p['sp']], color='white', fontsize=13)
            ax.text(0.5, -0.04, p['note'], transform=ax.transAxes, ha='center', va='top', color='#f59e0b' if not p['anat']
                    else '#8b97ab', fontsize=9)
            ax.text(0.02, 0.98, f'active (5 ms): {len(act)} / {p["N"]}', transform=ax.transAxes, va='top', color='white',
                    fontsize=10)
            rec[p['sp']] = int(len(act))
        on = PRE_MS <= t < PRE_MS + 500
        state = f'baseline - no input (0-{PRE_MS:.0f} ms)' if t < PRE_MS else ('stimulus ON: input neurons Poisson 200 Hz'
                                                                                 if on else 'stimulus OFF')
        fig.texts.clear()
        fig.text(0.015, 0.04, f't = {t:.0f} ms (sim)', color='white', fontsize=16, weight='bold')
        fig.text(0.2, 0.04, state, color='#fde047' if on else '#8b97ab', fontsize=15, weight='bold')
        fig.text(0.015, 0.95, 'H5 종 간 비교: 같은 LIF 매개변수, 실제 커넥톰, 한 시행씩  |  노란 점 = 최근 5 ms 안에 발화  |  회색 원 = 입력 뉴런',
                 color='#b4becd', fontsize=11)
        fig.savefig(frames_dir / f'f{n:05d}.png', facecolor=fig.get_facecolor())
        rec['stim_on'] = bool(on)
        log_rows.append(rec)
    plt.close(fig)
    subprocess.run([C.FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-framerate', str(C.FPS), '-i',
                    str(frames_dir / 'f%05d.png'), '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags',
                    '+faststart', str(out)], check=True)
    # checks: drawn counts == recomputed from the parquet (independent pass over the raw spikes)
    bad = []
    for r in log_rows:
        for p in panels:
            d = pd.read_parquet(p['pq']) if 'raw' not in p else p['raw']
            p['raw'] = d
            ids = d.flywire_id.to_numpy()
            tt = d.t.to_numpy() * 1000
            m = (tt <= r['t']) & (tt > r['t'] - 5)
            exp_n = len(np.unique(ids[m]))
            if exp_n != r[p['sp']]:
                bad.append(dict(frame=r['n'], sp=p['sp'], drawn=r[p['sp']], parquet=exp_n))
    checks = [C.check_not_blank(out), dict(C.check_not_frozen(frames_dir), panel='all'),
              dict(check='viewer_state', panel='worm|larva|adult', passed=not bad, frames_checked=len(log_rows),
                   mismatches=len(bad), first_mismatches=bad[:5])]
    kf = C.keyframes(out, clip['name'], run_dir, [PRE_MS * 0.5, PRE_MS + 150, PRE_MS + 450, PRE_MS + 600], clip['speed'])
    shutil.rmtree(frames_dir, ignore_errors=True)
    return dict(name=clip['name'], path=str(out.relative_to(run_dir)), layout='three_panel', checks=checks, keyframes=kf,
                passed=all(c['passed'] for c in checks), positions={p['sp']: p['note'] for p in panels})
