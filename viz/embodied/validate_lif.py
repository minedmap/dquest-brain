#!/usr/bin/env python
"""Check the NumPy LIF (lif.py) against the Brian2 model before using it in closed loop.

Runs the sugar experiment of exp01_sugar.py (21 sugar GRNs, Poisson 150 Hz, 1 s, n trials) with lif.ShiuLIF and
compares per-neuron mean firing rates with Brian2's results/sugar_n30.parquet (30 trials):
Pearson correlation over neurons active in either model, active-neuron overlap, MN9 rate.
Pass criterion (stated before running): Pearson r >= 0.95 on rates.
Writes viz/embodied/out/lif_validation.json and .png.

usage: .venv/bin/python viz/embodied/validate_lif.py [n_trials=30]
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lif import ROOT, ShiuLIF  # noqa: E402

MN9 = 720575940660219265
n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 30
src = (ROOT / 'exp01_sugar.py').read_text()
sugar = [int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0])]

t0 = time.time()
m = ShiuLIF(seed=0)
fly2i = {f: i for i, f in enumerate(m.ids)}
m.set_poisson([fly2i[x] for x in sugar], 150.0)
counts = np.zeros(m.N)
for k in range(n_trials):
    m.rng = np.random.default_rng(1000 + k)
    m.reset()
    for _, s in m.run(10000):
        counts[s] += 1
    print(f'trial {k + 1}/{n_trials}  {time.time() - t0:.0f} s', flush=True)
r_np = counts / n_trials  # Hz (1 s trials)

b = pd.read_parquet(ROOT / 'results' / 'sugar_n30.parquet')
nb = b.trial.nunique()
r_b = np.zeros(m.N)
cnt = b.groupby('flywire_id').size()
r_b[[fly2i[f] for f in cnt.index]] = cnt.to_numpy() / nb

act = (r_np > 0) | (r_b > 0)
pear = float(np.corrcoef(r_np[act], r_b[act])[0, 1])
nonstim = act.copy(); nonstim[[fly2i[x] for x in sugar]] = False
pear_ns = float(np.corrcoef(r_np[nonstim], r_b[nonstim])[0, 1])
res = dict(n_trials_numpy=n_trials, n_trials_brian2=int(nb), pearson_r=round(pear, 4),
           pearson_r_excluding_stimulated=round(pear_ns, 4),
           active_numpy=int((r_np > 0).sum()), active_brian2=int((r_b > 0).sum()), active_both=int(((r_np > 0) & (r_b > 0)).sum()),
           mn9_numpy_hz=round(float(r_np[fly2i[MN9]]), 2), mn9_brian2_hz=round(float(r_b[fly2i[MN9]]), 2),
           mean_abs_diff_hz=round(float(np.abs(r_np[act] - r_b[act]).mean()), 3), pass_criterion='pearson_r >= 0.95',
           passed=bool(pear >= 0.95), seconds=round(time.time() - t0, 1))
out = HERE / 'out'
out.mkdir(exist_ok=True)
(out / 'lif_validation.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=120)
    ax.scatter(r_b[act], r_np[act], s=6, alpha=0.6)
    lim = max(r_b.max(), r_np.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', lw=0.8)
    ax.set_xlabel(f'Brian2 rate (Hz, {nb} trials)')
    ax.set_ylabel(f'NumPy LIF rate (Hz, {n_trials} trials)')
    ax.set_title(f'sugar 150 Hz: r = {pear:.3f}, n = {int(act.sum())} neurons')
    fig.tight_layout()
    fig.savefig(out / 'lif_validation.png')
except Exception as e:  # plotting is optional
    print('plot skipped:', e)
