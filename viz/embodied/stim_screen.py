#!/usr/bin/env python
"""Stimulus screen on the validated NumPy LIF (lif.py): drive a sensory group with Poisson input and report which
descending neurons (FlyWire super_class 'descending') respond, plus named readouts.

Conditions are GROUP@RATE[@T_MS], where GROUP is
  * a named group from stim_groups.repo_group: sugar, bitter, JON_CE, JON_F, JON_D_m, JON_all
  * ann:<column>=<regex>[:left|right]  -- annotation-defined, e.g. ann:type_783=ORN_DM1 or ann:cell_class=olfactory
  * several groups joined with '+'

usage: .venv/bin/python viz/embodied/stim_screen.py --cond JON_all@220 --cond JON_CE@140 --trials 5 --out out/screen_jo
Writes <out>.json (all per-neuron mean rates > 0 per condition, DN table) and <out>.md (summary).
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


def resolve(group: str) -> list[int]:
    roots: list[int] = []
    for g in group.split('+'):
        if g.startswith('ann:'):
            spec = g[4:]
            side = None
            if spec.endswith(':left') or spec.endswith(':right'):
                spec, side = spec.rsplit(':', 1)
            col, pat = spec.split('=', 1)
            roots += G.annotation_group(col, pat, side)
        else:
            roots += G.repo_group(g)
    return list(dict.fromkeys(roots))


_lif = None


def _worker(job):
    """job = (cond_index, trial, stim_idx, rate, t_ms, seed) -> spike counts per neuron."""
    global _lif
    from lif import ShiuLIF
    if _lif is None:
        _lif = ShiuLIF()
    k, trial, idx, rate, t_ms, seed = job
    _lif.set_poisson(idx, rate)
    _lif.rng = np.random.default_rng(seed)
    _lif.reset()
    counts = np.zeros(_lif.N, np.int32)
    for _, s in _lif.run(int(round(t_ms / _lif.p['dt']))):
        counts[s] += 1
    return k, trial, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cond', action='append', required=True)
    ap.add_argument('--trials', type=int, default=5)
    ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--min-rate', type=float, default=2.0, help='DN reported if mean rate >= this (Hz) anywhere')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    ann = G.annotations()
    conds = []
    for c in a.cond:
        parts = c.split('@')
        grp, rate = parts[0], float(parts[1])
        t_ms = float(parts[2]) if len(parts) > 2 else 1000.0
        roots = resolve(grp)
        conds.append(dict(name=c, group=grp, rate_hz=rate, t_ms=t_ms, n_stim=len(roots), idx=G.to_idx(roots)))
        print(f'{c}: {len(roots)} neurons', flush=True)
    jobs = [(k, t, c['idx'], c['rate_hz'], c['t_ms'], 1000 * k + t) for k, c in enumerate(conds) for t in range(a.trials)]
    t0 = time.time()
    rates = [np.zeros(len(ann)) for _ in conds]
    with Pool(a.procs) as pool:
        for k, t, counts in pool.imap_unordered(_worker, jobs):
            rates[k] += counts / (conds[k]['t_ms'] / 1000.0) / a.trials
            print(f'  {conds[k]["name"]} trial {t} done ({time.time() - t0:.0f} s)', flush=True)

    # descending neurons that respond in any condition
    dn = ann[ann.super_class == 'descending']
    dn_idx = dn.index.to_numpy()
    resp = np.zeros(len(dn_idx), bool)
    for r in rates:
        resp |= r[dn_idx] >= a.min_rate
    dn_rows = []
    for i in dn_idx[resp]:
        row = ann.loc[i]
        dn_rows.append(dict(root_630=str(int(row.root_630)), idx=int(i), type_783=row.type_783, type_630=row.type_630,
                            hemibrain_type=row.hemibrain_type, side=row.side,
                            **{c['name']: round(float(r[i]), 1) for c, r in zip(conds, rates)}))
    dn_rows.sort(key=lambda d: -max(d[c['name']] for c in conds))
    named = {}
    for name, root in G.NAMED.items():
        for j, r in enumerate(G.with_partner(root)):
            i = G.to_idx([r])[0]
            named[f'{name}{"" if j == 0 else "_partner"}'] = dict(
                root_630=str(r), type_783=ann.loc[i].type_783, side=ann.loc[i].side,
                **{c['name']: round(float(rr[i]), 1) for c, rr in zip(conds, rates)})
    dec = pd.read_csv(HERE / 'decoder_neurons.csv')
    dec_rates = {ch: {c['name']: round(float(np.mean([rr[i] for i in g.model_index])), 1) for c, rr in zip(conds, rates)}
                 for ch, g in dec[dec.in_model].groupby('channel')}
    summary = [dict(name=c['name'], n_stim=c['n_stim'], rate_hz=c['rate_hz'], t_ms=c['t_ms'],
                    active_neurons=int((r > 0).sum()), active_dns=int((r[dn_idx] > 0).sum()),
                    dns_ge_min=int((r[dn_idx] >= a.min_rate).sum())) for c, r in zip(conds, rates)]
    out = dict(trials=a.trials, min_rate=a.min_rate, conditions=summary, named=named, decoder_channels_mean_hz=dec_rates,
               responding_dns=dn_rows,
               rates={c['name']: {str(int(i)): round(float(r[i]), 2) for i in np.flatnonzero(r > 0)} for c, r in zip(conds, rates)},
               seconds=round(time.time() - t0, 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f'{a.out}.json').write_text(json.dumps(out))
    md = [f'# Stimulus screen ({a.trials} trials each, NumPy LIF validated against Brian2)', '',
          pd.DataFrame(summary).to_markdown(index=False), '', '## Named neurons (Hz)', '',
          pd.DataFrame(named).T.to_markdown(), '', '## Decoder channels (mean Hz per neuron)', '',
          pd.DataFrame(dec_rates).T.to_markdown(), '', f'## Descending neurons with >= {a.min_rate} Hz', '',
          pd.DataFrame(dn_rows).to_markdown(index=False) if dn_rows else 'none']
    Path(f'{a.out}.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md[:12]))
    print(f'{len(dn_rows)} responding DNs; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
