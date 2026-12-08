#!/usr/bin/env python
"""Convert a spike parquet (results/*.parquet: columns t [s], trial, flywire_id[, exp_name]) into per-frame sparse
activity chunks that the viewer streams.

Modes
  trial  single-trial playback: each frame lists the neurons that spiked in that bin (value = spike count)
  mean   trial average: each frame lists every neuron that spiked in that bin in any trial, value = total spike
         count over trials (the viewer divides by n_trials, so it shows the trial-averaged firing)

Output  <out>/<name>/manifest.json + chunk_0000.bin ...; <out>/index.json lists every export.
Chunk layout (little endian): Uint32 n_frames | Uint32 offsets[n_frames + 1] | Uint32 neuron_index[nnz]
                              | Uint8 value[nnz]  (neuron_index = row in the 630 completeness CSV = Brian2 index)

Examples
  python viz/export_activity.py results/sugar_n30.parquet --mode trial --trial 0
  python viz/export_activity.py results/sugar_n30.parquet --mode mean --bin-ms 2
  python viz/export_activity.py results/p4_real/persist_real.parquet          # stimulus 0-500 ms inferred from name
  python viz/export_activity.py results/adu_r0.parquet --name unsigned_r0     # dense: ~10M spikes, ~115k neurons
  python viz/export_activity.py viz/embodied/out/closed_loop.parquet --t-total-ms 1600 --stim sugar \
      --rate-hz 150 --stim-windows 220-280,290-900                                 # closed-loop run
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / 'Drosophila_brain_model' / '2023_03_23_completeness_630_final.csv'
OUT_DEFAULT = ROOT / 'viz' / 'web' / 'public' / 'data' / 'activity'
MN9 = 720575940660219265


def stim_ids(path: Path, marker: str) -> list[int]:
    src = path.read_text()
    return [int(x) for x in re.findall(r'7205759\d+', src.split(marker)[1].split(']')[0])]


GROUPS = {'sugar': lambda: stim_ids(ROOT / 'exp01_sugar.py', 'sugar='),
          'bitter': lambda: stim_ids(ROOT / 'analyze_exp02.py', 'BITTER = [')}


def group_ids(name: str) -> list[int]:
    if name in GROUPS:
        return GROUPS[name]()
    sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))
    from stim_screen import resolve  # Shiu et al. notebook groups (JON_*) and annotation groups
    return resolve(name)


def infer_stim(name: str, t_total: float) -> list[dict]:
    """Stimulus protocol of the repo's experiments, from the file name (override with --stim/--stim-on/--stim-off)."""
    n = name.lower()
    if m := re.search(r'mix_s(\d+)_b(\d+)', n):
        out = []
        if int(m[1]): out.append(dict(group='sugar', rate_hz=float(m[1]), on_ms=0.0, off_ms=t_total))
        if int(m[2]): out.append(dict(group='bitter', rate_hz=float(m[2]), on_ms=0.0, off_ms=t_total))
        return out
    if n.startswith('persist') or n.startswith('adu') or 'unsigned' in n:   # persist_sim.py / report_exp04: T_ON 0.5 s
        return [dict(group='sugar', rate_hz=None, on_ms=0.0, off_ms=500.0)]
    if n.startswith('bitter'):
        return [dict(group='bitter', rate_hz=None, on_ms=0.0, off_ms=t_total)]
    if n.startswith('sugar'):
        return [dict(group='sugar', rate_hz=150.0 if 'gpu' not in n else None, on_ms=0.0, off_ms=t_total)]
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('parquet', type=Path)
    ap.add_argument('--mode', choices=['trial', 'mean'], default='trial')
    ap.add_argument('--trial', type=int, default=0, help='trial for --mode trial (default 0)')
    ap.add_argument('--bin-ms', type=float, default=1.0, choices=[1.0, 2.0])
    ap.add_argument('--t-total-ms', type=float, default=1000.0)
    ap.add_argument('--chunk-ms', type=float, default=100.0, help='frames per streamed chunk, in ms (default 100)')
    ap.add_argument('--name', help='export name (default <file stem>_trial<k> or <file stem>_mean)')
    ap.add_argument('--stim', help='override stimulus group: sugar | bitter | none')
    ap.add_argument('--stim-on-ms', type=float)
    ap.add_argument('--stim-off-ms', type=float)
    ap.add_argument('--rate-hz', type=float)
    ap.add_argument('--stim-windows', help='several stimulus windows for --stim, e.g. "220-280,290-900" (ms); '
                                           'used for the closed-loop run, where contact switches the input')
    ap.add_argument('--stim-spec', action='append', default=[],
                    help='repeatable GROUP@RATE@WINDOWS (e.g. "sugar@150@680-1980"); several input groups')
    ap.add_argument('--raster', type=int, default=200, help='neurons shown in the mini raster (default 200)')
    ap.add_argument('--out', type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()

    ids = pd.read_csv(COMP, index_col=0).index.to_numpy(np.int64)
    fly2i = pd.Series(np.arange(len(ids), dtype=np.int64), index=ids)
    df = pd.read_parquet(a.parquet, columns=['t', 'trial', 'flywire_id'])
    trials = np.sort(df['trial'].unique())
    if a.mode == 'trial':
        if a.trial not in set(trials):
            raise SystemExit(f'trial {a.trial} not in {trials.tolist()}')
        df = df[df['trial'] == a.trial]
    n_trials = 1 if a.mode == 'trial' else len(trials)
    stem = a.parquet.stem
    name = a.name or (f'{stem}_trial{a.trial}' if a.mode == 'trial' else f'{stem}_mean')

    idx = fly2i.reindex(df['flywire_id'].to_numpy()).to_numpy()
    if np.isnan(idx).any():
        raise SystemExit(f'{np.isnan(idx).sum()} spikes from neurons not in the 630 model')
    idx = idx.astype(np.int64)
    t_ms = df['t'].to_numpy(np.float64) * 1000.0
    n_frames = int(np.ceil(a.t_total_ms / a.bin_ms))
    frame = np.clip((t_ms // a.bin_ms).astype(np.int64), 0, n_frames - 1)

    # (frame, neuron) -> spike count, sorted by frame then neuron
    key = frame * len(ids) + idx
    uk, cnt = np.unique(key, return_counts=True)
    f_of, n_of = uk // len(ids), (uk % len(ids)).astype(np.uint32)
    val = np.minimum(cnt, 255).astype(np.uint8)
    per_frame = np.bincount(f_of, minlength=n_frames)
    psth = np.bincount(frame, minlength=n_frames)  # spikes per frame (all trials)

    out = a.out / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('chunk_*.bin'):
        old.unlink()
    cf = max(1, int(round(a.chunk_ms / a.bin_ms)))
    starts = np.concatenate([[0], np.cumsum(per_frame)])
    chunks = []
    for k, f0 in enumerate(range(0, n_frames, cf)):
        f1 = min(n_frames, f0 + cf)
        s, e = starts[f0], starts[f1]
        offs = (starts[f0:f1 + 1] - s).astype('<u4')
        buf = (np.array([f1 - f0], '<u4').tobytes() + offs.tobytes() + n_of[s:e].astype('<u4').tobytes()
               + val[s:e].tobytes())
        fn = f'chunk_{k:04d}.bin'
        (out / fn).write_bytes(buf)
        chunks.append(dict(file=fn, frame0=int(f0), n_frames=int(f1 - f0), nnz=int(e - s), bytes=len(buf)))

    # stimulus protocol
    stim = infer_stim(stem, a.t_total_ms)
    proto = a.parquet.with_suffix('.json')  # written by viz/embodied/run_lif.py
    if proto.exists() and {'group', 'on_ms', 'off_ms'} <= set(pj := json.loads(proto.read_text())):
        stim = [dict(group=pj['group'], rate_hz=pj['rate_hz'], on_ms=pj['on_ms'], off_ms=pj['off_ms'])]
    if a.stim:
        stim = [] if a.stim == 'none' else [dict(group=a.stim, rate_hz=None, on_ms=0.0, off_ms=a.t_total_ms)]
    if a.stim_windows:
        grp = a.stim if a.stim and a.stim != 'none' else 'sugar'
        stim = [dict(group=grp, rate_hz=a.rate_hz, on_ms=float(w.split('-')[0]), off_ms=float(w.split('-')[1]))
                for w in a.stim_windows.split(',') if w]
    if a.stim_spec:
        stim = []
        for spec in a.stim_spec:
            grp, rate, wins = spec.rsplit('@', 2)
            stim += [dict(group=grp, rate_hz=float(rate) if rate else None, on_ms=float(w.split('-')[0]),
                          off_ms=float(w.split('-')[1]), from_spec=True) for w in wins.split(',') if w]
    for s in stim:
        if s.pop('from_spec', False):
            s['indices'] = [int(fly2i[x]) for x in group_ids(s['group'])]
            continue
        if a.stim_windows:
            s['indices'] = [int(fly2i[x]) for x in group_ids(s['group'])]
            continue
        if a.stim_on_ms is not None: s['on_ms'] = a.stim_on_ms
        if a.stim_off_ms is not None: s['off_ms'] = a.stim_off_ms
        if a.rate_hz is not None: s['rate_hz'] = a.rate_hz
        s['indices'] = [int(fly2i[x]) for x in group_ids(s['group'])]

    # mini raster: stimulated neurons + MN9 + most active, ordered by mean first-spike latency
    tot = np.bincount(idx, minlength=len(ids))
    first = pd.Series(t_ms).groupby(idx).min()
    stim_set = {i for s in stim for i in s['indices']}
    must = [i for i in sorted(stim_set) if tot[i] > 0] + [int(fly2i[MN9])]
    rest = [int(i) for i in np.argsort(-tot) if tot[i] > 0 and int(i) not in must][:max(0, a.raster - len(must))]
    sel = list(dict.fromkeys(must + rest))
    sel.sort(key=lambda i: (i not in stim_set, first.get(i, np.inf)))

    manifest = dict(
        name=name, source=str(a.parquet.relative_to(ROOT)) if a.parquet.is_absolute() else str(a.parquet),
        exp_name=stem, mode=a.mode, trial=int(a.trial) if a.mode == 'trial' else None,
        n_trials=int(n_trials), trials_in_file=int(len(trials)), bin_ms=a.bin_ms, n_frames=n_frames,
        t_total_ms=a.t_total_ms, chunk_frames=cf, chunks=chunks, psth=psth.tolist(),
        total_spikes=int(len(df)), active_neurons=int((tot > 0).sum()), max_value=int(val.max()) if len(val) else 0,
        stimulus=stim, raster=dict(indices=sel, mn9=int(fly2i[MN9])))
    (out / 'manifest.json').write_text(json.dumps(manifest, separators=(',', ':')))

    index_p = a.out / 'index.json'
    index = json.loads(index_p.read_text()) if index_p.exists() else []
    index = [e for e in index if e['name'] != name] + [dict(
        name=name, mode=a.mode, n_trials=int(n_trials), exp_name=stem, total_spikes=int(len(df)),
        active_neurons=manifest['active_neurons'], bytes=int(sum(c['bytes'] for c in chunks)))]
    index_p.write_text(json.dumps(sorted(index, key=lambda e: e['name']), indent=1))
    print(f'{name}: {len(df)} spikes, {manifest["active_neurons"]} active neurons, {n_frames} frames x {a.bin_ms} ms, '
          f'{len(chunks)} chunks, {sum(c["bytes"] for c in chunks) / 1e6:.2f} MB -> {out}')


if __name__ == '__main__':
    main()
