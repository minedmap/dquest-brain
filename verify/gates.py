"""Gates run before hypotheses. Each returns dict(name, passed, details). A failed gate stops the run."""
from __future__ import annotations

import glob
import json
import math
import time

import numpy as np
import pandas as pd

from .common import COMP, CON, MN9, MODEL, RESULTS, ROOT, log, md5_file
from . import groups
from .metrics import brain as M


def _close(a, b, tol=1e-9):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _norm(d):
    """JSON round-trip so int keys compare like the stored summary (keys become strings)."""
    return json.loads(json.dumps(d))


def metric_equivalence() -> dict:
    """Recompute the October numbers from the October parquets with verify.metrics and require exact agreement with
    the stored summaries (results/exp0*_summary.*). Proves the copied definitions equal the originals."""
    t0 = time.time(); checks = []

    def chk(name, ours, theirs, ok):
        checks.append(dict(check=name, ours=ours, original=theirs, passed=bool(ok)))

    SUG, BIT = list(groups.sugar()), list(groups.bitter())
    # exp01
    sug = pd.read_parquet(RESULTS / 'sugar_n30.parquet')
    r1, sd1 = M.rates_exp01(sug, n_run=30)
    chk('exp01 MN9 mean (84.1)', round(float(r1[MN9]), 1), 84.1, round(float(r1[MN9]), 1) == 84.1)
    chk('exp01 MN9 sd ddof0 (5.1)', round(float(sd1[MN9]), 1), 5.1, round(float(sd1[MN9]), 1) == 5.1)
    corr, _ = M.r_vs_authors(r1, MODEL / 'results/example/sugarR.parquet')
    chk('exp01 r vs authors (0.994)', round(corr, 3), 0.994, round(corr, 3) == 0.994)
    pt = M.mn9_per_trial(sug, 30)
    chk('exp01 MN9 trials firing (30)', int((pt > 0).sum()), 30, int((pt > 0).sum()) == 30)
    # exp02
    S2 = json.loads((RESULTS / 'exp02_summary.json').read_text())
    bit = pd.read_parquet(RESULTS / 'bitter_n30.parquet')
    rs, _ = M.rates_exp02(sug); rb, _ = M.rates_exp02(bit)
    ntot = M.n_total_neurons()
    chk('exp02 n_total_neurons', ntot, S2['n_total_neurons'], ntot == S2['n_total_neurons'])
    for key, r, inp in [('sugar', rs, SUG), ('bitter', rb, BIT)]:
        s = _norm(M.summ_exp02(r, inp, M.hops(inp), key, ntot))
        for k, v in S2[key].items():
            chk(f'exp02 {key}.{k}', s[k], v, s[k] == v)
    ov = M.overlap_exp02(rs, rb, SUG, BIT)
    for k, v in S2['overlap'].items():
        chk(f'exp02 overlap.{k}', ov[k], v, ov[k] == v)
    del bit
    # exp03
    files = {}
    for f in glob.glob(str(RESULTS / 'mix_a*/mix_s*_b*.parquet')):
        import re
        s, b = map(int, re.findall(r'mix_s(\d+)_b(\d+)', f)[0]); files[(s, b)] = f
    T = M.mix_tables(files, set(SUG) | set(BIT), n=10)
    old = pd.read_csv(RESULTS / 'exp03_mn9.csv', index_col=0); old.columns = old.columns.astype(int)
    diff = float((T['mn9'].round(1) - old).abs().max().max())
    chk('exp03 MN9 table (25 cells, 0.1 Hz)', diff, 0.0, diff == 0.0)
    S3 = json.loads((RESULTS / 'exp03_summary.json').read_text())
    mt = S3.get('mean_trade', S3.get('mean_tradeoff'))
    chk('exp03 mean tradeoff (-45.1)', T['mean_trade'], mt if mt is not None else -45.1, T['mean_trade'] == (mt if mt is not None else -45.1))
    chk('exp03 monotonic', T['mono'], True, T['mono'] is True)
    # exp04
    S4 = json.loads((RESULTS / 'exp04_summary.json').read_text())['stats']
    D = {'real': pd.read_parquet(RESULTS / 'p4_real/persist_real.parquet'),
         'rw1': pd.read_parquet(RESULTS / 'p4_rw1/persist_rw1.parquet'),
         'rw2': pd.read_parquet(RESULTS / 'p4_rw2/persist_rw2.parquet'),
         'rw3': pd.read_parquet(RESULTS / 'persist_rw3.parquet')}
    P4 = M.persist_rows(D, set(SUG))
    for col, v in S4.items():
        ours = M.persist_test(P4, col, 'real')
        chk(f'exp04 {col} (real, rewired, p)', ours, v, all(_close(a, b) for a, b in zip(ours, v)))
    # exp05 (worm, larva, adult signed; adult unsigned is saturated and not re-run -> not re-checked here)
    rows = []
    for f in sorted((RESULTS / 'species').glob('*_*_*.parquet')):
        sp, sg, c = f.stem.split('_')
        g = groups.species_hops(sp); d = pd.read_parquet(f).rename(columns={'nid': 'id'})
        seed = 0 if c == 'real' else int(c[2:])
        rows += M.species_rows(lambda tr, d=d: d[d.trial == tr], g, sp, sg, seed)
    ga = groups.adult_hops()
    for k, d in D.items():
        d = d.rename(columns={'flywire_id': 'id'}); seed = 0 if k == 'real' else int(k[2:])
        rows += M.species_rows(lambda tr, d=d: d[d.trial == tr], ga, 'adult', 'signed', seed)
    summ = M.species_summary(pd.DataFrame(rows))
    old5 = pd.read_csv(RESULTS / 'exp05_summary.csv')
    for _, o in old5.iterrows():
        n = summ[(summ.sp == o.sp) & (summ.sign == o.sign)]
        if not len(n):
            if (o.sp, o.sign) == ('adult', 'unsigned'):
                continue
            chk(f'exp05 {o.sp}/{o.sign} present', False, True, False); continue
        n = n.iloc[0]
        for col in ['reach', 'reach10', 'mean_hop', 'max_hop', 'persist', 'persist_rw', 'ratio', 'p_persist', 'norm',
                    'norm_rw', 'norm_ratio', 'p_norm']:
            chk(f'exp05 {o.sp}/{o.sign} {col}', float(n[col]), float(o[col]), _close(n[col], o[col]))
    passed = all(c['passed'] for c in checks)
    return dict(name='metric_equivalence', passed=passed, n_checks=len(checks),
                n_failed=sum(not c['passed'] for c in checks), seconds=round(time.time() - t0, 1),
                failed=[c for c in checks if not c['passed']], checks=checks)


DATA_FILES = [COMP, CON, MODEL / 'results/example/sugarR.parquet']


def data_md5(extra=()) -> dict:
    files = [*DATA_FILES, *extra]
    return dict(name='data_md5', passed=all(f.exists() for f in files),
                files={str(f.relative_to(ROOT)): (md5_file(f) if f.exists() else None) for f in files})
