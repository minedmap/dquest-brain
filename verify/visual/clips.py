"""Evidence clips (1280x720, 30 fps) and the automatic 'the picture must not lie' checks.

Brain panels: the repo's viewer in render mode (viz/render/render.mjs, ?render=1, window.__viz.renderFrame(n)), from a
one-trial LIF run of the clip condition with a 150 ms silent baseline before the stimulus (labelled in the clip).
Body panels: viz/embodied/replay_open_loop.py on the same spike file. H5: matplotlib panels (worm: OpenWorm c302 cell
positions; larva: spring layout, labelled 'not anatomical'; adult: viewer neuron positions).

Checks: not_blank, not_frozen, viewer_state (logged viewer state == values recomputed from the parquet),
roi_brightness (luminance around the projected centroid of the stimulated neurons rises during the stimulus).
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import MN9, PY_FLY, PY_MAIN, ROOT, log, slug
from ..hyp import PRE_MS, adult, species
from ..sims.lif import link_into, run_conditions

FPS, W, H = 30, 1280, 720
PANEL = 640
ACT_DIR = ROOT / 'viz/web/public/data/activity'
# fonts and ffmpeg as in viz/render/split.py: matplotlib's bundled DejaVu (Linux and macOS); on macOS Homebrew's
# default ffmpeg lacks drawtext, ffmpeg-full has it but is not on PATH
_FONT_DIR = Path(__import__('matplotlib').get_data_path()) / 'fonts' / 'ttf'
FONT = str(_FONT_DIR / 'DejaVuSans.ttf')
FONT_B = str(_FONT_DIR / 'DejaVuSans-Bold.ttf')
_FFMPEG_FULL = Path('/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg')
FFMPEG = str(_FFMPEG_FULL) if _FFMPEG_FULL.exists() else 'ffmpeg'
FFPROBE = str(_FFMPEG_FULL.with_name('ffprobe')) if _FFMPEG_FULL.exists() else 'ffprobe'
LABEL = {'sugar': 'sugar GRNs', 'bitter': 'bitter GRNs'}


def _run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f'{cmd[0]} {cmd[1] if len(cmd) > 1 else ""} failed ({r.returncode}): {r.stderr[-1500:]}{r.stdout[-800:]}')
    return r.stdout


def _shift(stims):
    return [(g, r, on + PRE_MS, off + PRE_MS) for g, r, on, off in stims]


def _png(path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert('L'), dtype=np.float32)


def _esc(s: str) -> str:
    return s.replace('\\', '\\\\').replace(':', '\\:').replace("'", '’').replace('%', '\\%')


# ------------------------------------------------------------------------------------------------ brain panels
def brain_panel(hid, clip, label, stims, rewire, run_dir, watchdog=None) -> dict:
    T = clip['sim_ms'] + PRE_MS
    name = f'clip.{hid}.{label}'
    cond = adult(name, _shift(stims), T, 1, 777, rewire=rewire)
    res = run_conditions([cond], procs=1, watchdog=watchdog)[name]
    pq = run_dir / 'raw' / f'clip_{slug(hid)}_{label}.parquet'
    link_into(res['path'], pq)
    exp = f'verify_{slug(hid)}_{label}'
    spec = [f'{g}@{r:g}@{on:g}-{off:g}' for g, r, on, off in _shift(stims)]
    _run([PY_MAIN, ROOT / 'viz/export_activity.py', pq, '--mode', 'trial', '--trial', '0', '--t-total-ms', f'{T:g}',
          '--name', exp, *sum([['--stim-spec', s] for s in spec], [])], cwd=ROOT)
    tmp = run_dir / 'clips' / '_tmp' / exp
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    out = tmp / 'brain.mp4'
    _run(['node', ROOT / 'viz/render/render.mjs', '--exp', exp, '--speed', str(clip['speed']), '--fps', str(FPS),
          '--w', str(PANEL), '--h', str(PANEL), '--out', out, '--frames-dir', tmp / 'frames', '--orbit', '4',
          '--extra', 'legend=0'], cwd=ROOT / 'viz/render', timeout=3600)
    return dict(label=label, parquet=pq, exp=exp, video=out, frames=tmp / 'frames', log=out.with_suffix('.json'),
                manifest=ACT_DIR / exp / 'manifest.json', stims=_shift(stims), t_total=T)


def body_panel(panel, clip, run_dir) -> Path:
    out = Path(panel['video']).parent / 'body.mp4'
    _run([PY_FLY, ROOT / 'viz/embodied/replay_open_loop.py', panel['parquet'], '--trial', '0', '--t-total-ms',
          f'{panel["t_total"]:g}', '--speed', str(clip['speed']), '--fps', str(FPS), '--w', str(PANEL), '--h', str(PANEL),
          '--out', out], cwd=ROOT, timeout=7200)
    return out


def compose(panels, body, clip, out: Path, captions: list):
    """Two 640x640 panels side by side + 80 px caption bar (time, baseline/stimulus state, panel labels)."""
    ms_per_frame = clip['speed'] / FPS * 1000.0
    t = f'n*{ms_per_frame:.6f}'
    st = panels[0]['stims']
    on0, off0 = min(s[2] for s in st), max(s[3] for s in st)
    y = PANEL + 12
    dt = [f"drawtext=fontfile={FONT_B}:fontsize=24:fontcolor=white:x=20:y={y}:text='t = %{{eif\\:{t}\\:d}} ms (sim)'",
          f"drawtext=fontfile={FONT_B}:fontsize=22:fontcolor=0x8B97AB:x=290:y={y + 2}:"
          f"text='{_esc(f'baseline - no input (0-{PRE_MS:.0f} ms)')}':enable='lt({t},{on0})'",
          f"drawtext=fontfile={FONT_B}:fontsize=22:fontcolor=0xFDE047:x=290:y={y + 2}:"
          f"text='{_esc(f'stimulus ON ({on0:.0f}-{off0:.0f} ms)')}':enable='between({t},{on0},{off0 - 1e-6})'",
          f"drawtext=fontfile={FONT_B}:fontsize=22:fontcolor=0x8B97AB:x=290:y={y + 2}:"
          f"text='stimulus OFF':enable='gte({t},{off0})'",
          f"drawtext=fontfile={FONT}:fontsize=16:fontcolor=0xB4BECD:x=20:y={y + 38}:text='{_esc(clip['title'])}'"]
    for k, c in enumerate(captions):   # bottom corners: the viewer HUD and the body overlay occupy the tops
        x = f'{k * PANEL + 14}' if (body is not None and k == 1) else f'{(k + 1) * PANEL - 14}-tw'
        dt.append(f"drawtext=fontfile={FONT_B}:fontsize=17:fontcolor=white:box=1:boxcolor=0x000000B0:boxborderw=6:"
                  f"x={x}:y={PANEL - 34}:text='{_esc(c)}'")
    vf = (f"[0:v][1:v]hstack=inputs=2:shortest=1,pad={W}:{H}:0:0:color=0x05070b,"
          f"drawbox=x={PANEL - 1}:y=0:w=2:h={PANEL}:color=0x1f2937:t=fill," + ','.join(dt) + '[v]')
    second = body if body is not None else panels[1]['video']
    _run([FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-i', panels[0]['video'], '-i', second,
          '-filter_complex', vf, '-map', '[v]', '-r', str(FPS), '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
          '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out])


# ------------------------------------------------------------------------------------------------ checks
def frames_of(video: Path, n_samples: int = 10) -> list:
    """Decode n evenly spaced frames (grayscale arrays)."""
    import tempfile
    info = json.loads(_run([FFPROBE, '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                            'stream=nb_read_frames,width,height', '-of', 'json', video]))['streams'][0]
    n = int(info['nb_read_frames'])
    picks = sorted(set(np.linspace(0, n - 1, n_samples).astype(int).tolist()))
    with tempfile.TemporaryDirectory() as d:
        sel = '+'.join(f'eq(n\\,{k})' for k in picks)
        _run([FFMPEG, '-v', 'error', '-i', video, '-vf', f"select='{sel}'", '-vsync', '0', f'{d}/k%03d.png'])
        out = [(_png(p)) for p in sorted(Path(d).glob('k*.png'))]
    return dict(n_frames=n, width=int(info['width']), height=int(info['height']), picks=picks, frames=out)


def check_not_blank(video: Path) -> dict:
    F = frames_of(video)
    s = [dict(frame=k, mean=float(f.mean()), std=float(f.std())) for k, f in zip(F['picks'], F['frames'])]
    ok = all(x['std'] > 3 and x['mean'] > 2 for x in s)
    dims = F['width'] == W and F['height'] == H
    return dict(check='not_blank', passed=bool(ok and dims), size=[F['width'], F['height']], n_frames=F['n_frames'],
                seconds=F['n_frames'] / FPS, samples=s)


def check_not_frozen(frame_dir: Path) -> dict:
    files = sorted(Path(frame_dir).glob('f*.png'))
    prev, same, diffs = None, 0, []
    for f in files:
        a = _png(f)
        if prev is not None:
            d = float(np.abs(a - prev).mean()); diffs.append(d); same += d == 0.0
        prev = a
    frac = same / max(1, len(diffs))
    return dict(check='not_frozen', passed=bool(len(files) > 10 and frac < 0.05), n_frames=len(files),
                identical_consecutive_frac=frac, mean_abs_diff=float(np.mean(diffs)) if diffs else 0.0)


def expected_state(pq: Path, t_total: float, stims, bin_ms: float = 1.0):
    """Recompute what the viewer must show at sim time t, from the parquet (export_activity binning: frame =
    floor(t_ms / bin); the viewer folds frames with start <= t; 'active' = last event in [t-5, t])."""
    df = pd.read_parquet(pq); df = df[df.trial == 0]
    ids = pd.read_csv(ROOT / 'Drosophila_brain_model/2023_03_23_completeness_630_final.csv', index_col=0).index
    pos = pd.Series(np.arange(len(ids)), index=ids)
    n_frames = int(np.ceil(t_total / bin_ms))
    frame = np.clip((df.t.to_numpy() * 1000.0 // bin_ms).astype(np.int64), 0, n_frames - 1)
    idx = pos.reindex(df.flywire_id.to_numpy()).to_numpy()
    mn9 = int(pos[MN9])
    ev = pd.DataFrame(dict(f=frame, i=idx))

    def at(t):
        tf = min(n_frames - 1, int(np.floor(t / bin_ms)))
        e = ev[ev.f <= tf]
        last = e.groupby('i').f.max() * bin_ms
        active = int(((t - last >= 0) & (t - last < 5)).sum())
        m = last.get(mn9)
        on = sorted({g for g, r, a, b in stims if a <= t and (t < b or (b >= t_total and t <= b))})
        return dict(active=active, mn9_since_ms=None if m is None else float(t - m), stim_on=on)
    return at


def check_viewer_state(panel: dict) -> dict:
    L = json.loads(Path(panel['log']).read_text())
    at = expected_state(panel['parquet'], panel['t_total'], panel['stims'])
    bad, n = [], 0
    for fr in L['frames']:
        e = at(fr['t']); n += 1
        got = dict(active=fr.get('active'), mn9_since_ms=fr.get('mn9_since_ms'), stim_on=sorted(fr.get('stim_on', [])))
        ok = got['active'] == e['active'] and got['stim_on'] == e['stim_on'] and (
            (got['mn9_since_ms'] is None and e['mn9_since_ms'] is None) or
            (got['mn9_since_ms'] is not None and e['mn9_since_ms'] is not None and abs(got['mn9_since_ms'] - e['mn9_since_ms']) < 1e-6))
        if not ok:
            bad.append(dict(frame=fr['n'], t=fr['t'], viewer=got, parquet=e))
    return dict(check='viewer_state', panel=panel['label'], passed=not bad and n > 0 and not L.get('errors'), frames_checked=n,
                mismatches=len(bad), first_mismatches=bad[:5], page_errors=L.get('errors', [])[:3])


def check_roi(panel: dict, radius: int = 28) -> dict:
    L = json.loads(Path(panel['log']).read_text())
    st = panel['stims']; on0, off0 = min(s[2] for s in st), max(s[3] for s in st)
    base, stim = [], []
    for fr in L['frames']:
        roi = fr.get('roi_px') or {}
        pts = [v for v in roi.values() if v]
        if not pts:
            continue
        img = _png(Path(panel['frames']) / f'f{fr["n"]:05d}.png')
        yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
        lum = []
        for x, y in pts:
            m = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
            if m.any():
                lum.append(float(img[m].mean()))
        if not lum:
            continue
        if fr['t'] < on0:
            base.append(np.mean(lum))
        elif on0 + 50 <= fr['t'] < off0:
            stim.append(np.mean(lum))
    b, s = (float(np.mean(base)) if base else float('nan')), (float(np.mean(stim)) if stim else float('nan'))
    return dict(check='roi_brightness', panel=panel['label'], passed=bool(base and stim and s > b), baseline_lum=b,
                stimulus_lum=s, ratio=s / b if base and b > 0 else float('nan'), n_baseline_frames=len(base),
                n_stimulus_frames=len(stim), radius_px=radius)


def keyframes(video: Path, clip_name: str, run_dir: Path, times_ms: list, speed: float) -> list:
    out = []
    for t in times_ms:
        n = int(round(t / 1000.0 / speed * FPS))
        p = run_dir / 'keyframes' / f'{clip_name}_t{int(t):04d}.png'
        _run([FFMPEG, '-y', '-v', 'error', '-i', video, '-vf', f"select='eq(n\\,{n})'", '-vsync', '0', '-frames:v', '1', p])
        out.append(dict(t_ms=t, path=str(p.relative_to(run_dir))))
    return out


# ------------------------------------------------------------------------------------------------ entry
def make_clip(hid: str, clip: dict, run_dir: Path, watchdog=None) -> dict:
    out = run_dir / 'clips' / f'{clip["name"]}.mp4'
    if clip['layout'] == 'three_panel':
        from .species_clip import species_clip
        return species_clip(hid, clip, run_dir, out, watchdog)
    log(f'clip {clip["name"]}: rendering brain panels')
    panels = [brain_panel(hid, clip, lab, st, rw, run_dir, watchdog) for lab, st, rw, _ in clip['panels']]
    body = None
    if clip['layout'] == 'brain_body':
        log(f'clip {clip["name"]}: body panel')
        body = body_panel(panels[0], clip, run_dir)
        stl = ' + '.join(f'{LABEL.get(g, g)} {r:g} Hz' for g, r, _, _ in panels[0]['stims'])
        captions = [f'brain: {stl}', 'body: open-loop replay, simplified decoder']
        clip['title'] = 'FlyWire 630 LIF (Shiu et al. 2024) | NeuroMechFly v2 body | MN9 -> proboscis (decoder = approximation)'
    else:
        captions = []
        for p, (lab, st, rw, _) in zip(panels, clip['panels']):
            g = ' + '.join(f'{LABEL.get(x[0], x[0])} {x[1]:g} Hz' for x in st)
            captions.append(f'{g} | {"rewired seed " + str(rw) if rw else "real connectome"}')
        clip['title'] = 'FlyWire 630 LIF (Shiu et al. 2024) | same viewer settings both panels | one trial each'
    compose(panels, body, clip, out, captions)
    checks = [check_not_blank(out)]
    for p in panels:
        c = check_not_frozen(p['frames']); c['panel'] = p['label']; checks.append(c)
        checks.append(check_viewer_state(p))
        checks.append(check_roi(p))
    on0 = PRE_MS
    off0 = max(s[3] for s in panels[0]['stims'])
    kf = keyframes(out, clip['name'], run_dir, [on0 * 0.5, on0 + 150, (on0 + off0) / 2, min(off0 + 100, panels[0]['t_total'] - 5)],
                   clip['speed'])
    for p in panels:   # keep the composite clip, drop the PNG sequences and intermediate panel videos
        shutil.rmtree(Path(p['video']).parent, ignore_errors=True)
    return dict(name=clip['name'], path=str(out.relative_to(run_dir)), layout=clip['layout'], checks=checks,
                keyframes=kf, passed=all(c['passed'] for c in checks), panels=[p['exp'] for p in panels])
