#!/usr/bin/env python
"""Run an experiment on the NumPy LIF (lif.py; spike-for-spike identical to Brian2 for identical inputs, see
validate_lif.py) and write a spike parquet in the results/ format (t [s], trial, flywire_id, exp_name), so
export_activity.py, the viewer and replay_open_loop.py can use it like the Brian2 outputs.

usage: .venv/bin/python viz/embodied/run_lif.py --group JON_all --rate 220 --on 0 --off 600 --t 1000 --trials 3 \
           --name groom_jo
Writes viz/embodied/out/lif_<name>.parquet and lif_<name>.json (protocol).
Groups: see stim_groups.py / stim_screen.py (sugar, bitter, JON_CE, JON_F, JON_D_m, JON_all, ann:..., A+B).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stim_groups as G  # noqa: E402
from stim_screen import resolve  # noqa: E402

_lif = None


def _trial(job):
    global _lif
    from lif import ShiuLIF
    if _lif is None:
        _lif = ShiuLIF()
    trial, idx, rate, on_ms, off_ms, t_ms, seed = job
    dt = _lif.p['dt']
    _lif.set_poisson(idx, 0.0)
    _lif.rng = np.random.default_rng(seed)
    _lif.reset()
    rows = []
    for n in range(int(round(t_ms / dt))):
        on = on_ms <= n * dt < off_ms
        _lif.poi_rate[:] = rate if on else 0.0
        for i in _lif.step():
            rows.append((n * dt / 1000.0, trial, int(i)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--group', required=True)
    ap.add_argument('--rate', type=float, required=True)
    ap.add_argument('--on', type=float, default=0.0)
    ap.add_argument('--off', type=float, default=None, help='stimulus off time (ms); default: end of trial')
    ap.add_argument('--t', type=float, default=1000.0)
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--name', required=True)
    a = ap.parse_args()
    off = a.t if a.off is None else a.off
    roots = resolve(a.group)
    idx = G.to_idx(roots)
    t0 = time.time()
    jobs = [(k, idx, a.rate, a.on, off, a.t, a.seed * 1000 + k) for k in range(a.trials)]
    with Pool(min(a.procs, a.trials)) as pool:
        rows = [r for rr in pool.map(_trial, jobs) for r in rr]
    ids = G.model_ids()
    df = pd.DataFrame(rows, columns=['t', 'trial', 'idx'])
    df['flywire_id'] = ids[df.idx.to_numpy()]
    out = HERE / 'out' / f'lif_{a.name}'
    out.parent.mkdir(exist_ok=True)
    df[['t', 'trial', 'flywire_id']].assign(exp_name=f'lif_{a.name}').to_parquet(f'{out}.parquet')
    Path(f'{out}.json').write_text(json.dumps(dict(group=a.group, n_stim=len(idx), rate_hz=a.rate, on_ms=a.on, off_ms=off,
                                                   t_ms=a.t, trials=a.trials, seed=a.seed, model='lif.ShiuLIF (NumPy)')))
    print(f'{out}.parquet: {len(df)} spikes, {df.idx.nunique()} neurons, {a.trials} trials, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
