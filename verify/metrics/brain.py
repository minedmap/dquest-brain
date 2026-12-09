"""Brain metrics, copied VERBATIM from the original analysis scripts (which cannot be imported: they are top-level
scripts that write into report/ and results/). Each function names its source; the equivalence gate
(gates.metric_equivalence) recomputes the October numbers from the October parquets with these functions and requires
them to match the stored summaries exactly.

Only plumbing differs: hard-coded trial counts (n = 10 / 30) and windows become parameters with the original values as
defaults, and inputs are passed in instead of read from fixed paths.
"""
from __future__ import annotations

import sys
from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from ..common import COMP, CON, MN9, MODEL

sys.path.insert(0, str(MODEL))
import utils as utl  # noqa: E402  Drosophila_brain_model/utils.py (library module, safe to import)


# ---------------------------------------------------------------- exp01 (report_exp01.py lines 34-38, 140-146)
def rates_exp01(df: pd.DataFrame, n_run: int, t_run: float = 1.0):
    """report_exp01.py: r, sd = utl.get_rate(df, t_run=T, n_run=N) -> mean and std (np.std, ddof=0) per neuron."""
    d = df.copy()
    d['exp_name'] = 'x'
    r, sd = utl.get_rate(d, t_run=t_run, n_run=n_run)
    return r['x'], sd['x']


def r_vs_authors(r: pd.Series, ref_parquet, t_run: float = 1.0):
    """report_exp01.py: ref = dfr.groupby('flywire_id').size() / (nr * T);
    j = concat([r, ref], axis=1).fillna(0); corr = corrcoef(j.ours, j.ref) — includes the 21 input neurons."""
    dfr = pd.read_parquet(ref_parquet)
    nr = dfr['trial'].nunique()
    ref = dfr.groupby('flywire_id').size() / (nr * t_run)
    j = pd.concat([r.rename('ours'), ref.rename('ref')], axis=1).fillna(0)
    return float(np.corrcoef(j.ours, j.ref)[0, 1]), float(ref.get(MN9, 0))


def mn9_per_trial(df: pd.DataFrame, n_run: int, t_run: float = 1.0) -> pd.Series:
    """report_exp01.py figure 5: pt = df[df.flywire_id == MN9].groupby('trial').size().reindex(range(N), fill_value=0) / T"""
    return df[df.flywire_id == MN9].groupby('trial').size().reindex(range(n_run), fill_value=0) / t_run


# ---------------------------------------------------------------- exp02 (analyze_exp02.py lines 20-53)
def rates_exp02(df: pd.DataFrame, n: int | None = None):
    """analyze_exp02.py rates(): per-trial counts, mean and std (pandas, ddof=1). n defaults to df.trial.nunique()."""
    n = df.trial.nunique() if n is None else n
    per = df.groupby(['flywire_id', 'trial']).size().unstack(fill_value=0).reindex(columns=range(n), fill_value=0)
    return per.mean(1), per.std(1)


_ADJ = None


def adjacency():
    """analyze_exp02.py: adj = con.groupby(con.columns[0])[con.columns[1]].apply(list) (Presynaptic_ID -> Postsynaptic_ID)."""
    global _ADJ
    if _ADJ is None:
        con = pd.read_parquet(CON)
        pre, post = con.columns[0], con.columns[1]
        _ADJ = con.groupby(pre)[post].apply(list).to_dict()
    return _ADJ


def hops(seeds, adj=None):
    """analyze_exp02.py hops(): BFS over the unsigned, unweighted connectome from the stimulated set."""
    adj = adjacency() if adj is None else adj
    d = {s: 0 for s in seeds}
    q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in d:
                d[v] = d[u] + 1
                q.append(v)
    return d


def n_total_neurons() -> int:
    return pd.read_csv(COMP).shape[0]  # analyze_exp02.py NTOT


def summ_exp02(r: pd.Series, inp, h: dict, name: str, ntot: int | None = None) -> dict:
    """analyze_exp02.py summ()."""
    ntot = n_total_neurons() if ntot is None else ntot
    dn = r.drop(inp, errors='ignore'); dn = dn[dn > 0]
    hh = pd.Series({i: h.get(i, -1) for i in dn.index})
    act10 = dn[dn >= 10]
    return dict(name=name, active=int(len(dn)), act10=int(len(act10)), pct_brain=round(100 * len(dn) / ntot, 3),
                hop_dist={int(k): int(v) for k, v in hh.value_counts().sort_index().items()},
                hop_dist10={int(k): int(v) for k, v in hh[act10.index].value_counts().sort_index().items()},
                mean_hop10=round(float(hh[act10.index].mean()), 2), max_hop=int(hh.max()),
                mn9=round(float(r.get(MN9, 0)), 1), total_rate=round(float(dn.sum()), 0))


def overlap_exp02(rs: pd.Series, rb: pd.Series, sugar, bitter) -> dict:
    """analyze_exp02.py overlap / Jaccard on downstream neurons that fired at least once."""
    ds, db = set(rs.drop(sugar, errors='ignore').index), set(rb.drop(bitter, errors='ignore').index)
    ds10 = set(rs.drop(sugar, errors='ignore')[lambda x: x >= 10].index)
    db10 = set(rb.drop(bitter, errors='ignore')[lambda x: x >= 10].index)
    return dict(both=len(ds & db), sugar_only=len(ds - db), bitter_only=len(db - ds), both10=len(ds10 & db10),
                jaccard=round(len(ds & db) / len(ds | db), 3))


# ---------------------------------------------------------------- exp03 (report_exp03.py lines 25-40, 88-92)
LV = [0, 50, 100, 150, 200]


def mix_tables(files: dict, inp, n: int = 10):
    """report_exp03.py: MN9 mean/sd per (s, b) cell (per-trial counts, n trials), downstream counts, tradeoff,
    suppression; files maps (s, b) -> parquet path or DataFrame. Also returns the per-trial MN9 values."""
    mn9 = pd.DataFrame(np.nan, index=LV, columns=LV); mn9sd = mn9.copy()
    nact = mn9.copy(); tot = mn9.copy(); rates = {}; trials = {}
    for (s, b), f in files.items():
        d = f if isinstance(f, pd.DataFrame) else pd.read_parquet(f)
        per = d.groupby(['flywire_id', 'trial']).size().unstack(fill_value=0).reindex(columns=range(n), fill_value=0)
        r = per.mean(1); rates[(s, b)] = r
        v = per.loc[MN9] if MN9 in per.index else pd.Series(0, index=range(n))
        mn9.loc[s, b] = v.mean(); mn9sd.loc[s, b] = v.std(); trials[(s, b)] = v.to_numpy(float)
        dn = r.drop(list(inp), errors='ignore'); nact.loc[s, b] = (dn > 0).sum(); tot.loc[s, b] = dn.sum()
    mn9.loc[0, 0] = 0; mn9sd.loc[0, 0] = 0; nact.loc[0, 0] = 0; tot.loc[0, 0] = 0
    pred = pd.DataFrame({b: [mn9.loc[s, 0] + mn9.loc[0, b] for s in LV] for b in LV}, index=LV)
    trade = mn9 - pred
    supp = pd.DataFrame({b: [100 * (1 - mn9.loc[s, b] / mn9.loc[s, 0]) if mn9.loc[s, 0] > 0 else np.nan for s in LV]
                         for b in LV}, index=LV)
    mono = all(bool((np.diff(mn9.loc[s].dropna().values) <= 1).all()) for s in LV[1:])
    mean_trade = round(float(np.nanmean(trade.loc[LV[1:], LV[1:]].values)), 1)
    return dict(mn9=mn9, mn9sd=mn9sd, nact=nact, tot=tot, pred=pred, trade=trade, supp=supp, mono=mono,
                mean_trade=mean_trade, trials=trials, rates=rates)


# ---------------------------------------------------------------- exp04 (report_exp04.py lines 27-45)
def persist_rows(D: dict, inputs, n_trials: int = 10, t_on: float = 0.5) -> pd.DataFrame:
    """report_exp04.py per-trial metrics; D maps condition -> spikes DataFrame (t [s], trial, flywire_id)."""
    rows = []
    for cond, d in D.items():
        d = d[~d.flywire_id.isin(inputs)]
        for tr in range(n_trials):
            x = d[d.trial == tr]; on = x[(x.t >= .3) & (x.t < t_on)]; post = x[x.t >= t_on]
            last = post.t.max() - t_on if len(post) else 0.0
            t90 = (np.percentile(post.t, 90) - t_on) if len(post) else 0.0
            rows.append(dict(cond=cond, trial=tr, n_active=x[x.t < t_on].flywire_id.nunique(), on_rate=len(on) / .2,
                             post_spikes=len(post), persist_ms=1000 * last, t90_ms=1000 * t90,
                             norm_post=len(post) / max(len(on) / .2, 1e-9) * 1000))
    return pd.DataFrame(rows)


def persist_test(M: pd.DataFrame, col: str, real_label: str):
    """report_exp04.py test(): one-sided Mann-Whitney real > rewired, all rewired trials pooled."""
    a, b = M[M.cond == real_label][col], M[M.cond != real_label][col]
    if len(a) == 0 or len(b) == 0:
        return float('nan'), float('nan'), float('nan')
    return float(a.mean()), float(b.mean()), float(mannwhitneyu(a, b, alternative='greater').pvalue)


# ---------------------------------------------------------------- exp05 (report_exp05.py lines 15-24, 56-85)
def bfs_exp05(adj, seeds):
    d = {s: 0 for s in seeds}; q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in d:
                d[v] = d[u] + 1; q.append(v)
    return d


def species_rows(x_by_trial, g: dict, sp: str, sg: str, seed: int, n_trials: int = 10, t_on: float = 0.5) -> list:
    """report_exp05.py per-trial rows; x_by_trial(tr) -> spikes DataFrame (t, trial, id) with inputs NOT yet removed."""
    rows = []
    for tr in range(n_trials):
        x = x_by_trial(tr)
        x = x[~x.id.isin(g['inp'])]
        stim = x[x.t < t_on]; post = x[x.t >= t_on]
        r = stim.groupby('id').size() / t_on
        act = r.index; act10 = r[r >= 10].index
        on = x[(x.t >= .3) & (x.t < t_on)]
        hops_ = [g['hop'].get(i, np.nan) for i in act10]
        rows.append(dict(sp=sp, sign=sg, seed=seed, real=seed == 0, trial=tr, N=g['N'],
                         reach=100 * len(act) / g['N'], reach10=100 * len(act10) / g['N'], n_act=len(act),
                         mean_hop=np.nanmean(hops_) if hops_ else np.nan,
                         max_hop=np.nanmax([g['hop'].get(i, np.nan) for i in act]) if len(act) else np.nan,
                         persist=1000 * (post.t.max() - t_on) if len(post) else 0.0,
                         norm_post=len(post) / max(len(on) / .2, 1e-9) * 1000))
    return rows


def species_summary(M: pd.DataFrame) -> pd.DataFrame:
    """report_exp05.py summ table (per species x sign)."""
    summ = []
    for (sp, sg), m in M.groupby(['sp', 'sign']):
        re_, rw = m[m.real], m[~m.real]

        def pv(c):
            try:
                return float(mannwhitneyu(re_[c], rw[c], alternative='greater').pvalue)
            except Exception:
                return float('nan')
        summ.append(dict(sp=sp, sign=sg, N=int(m.N.iloc[0]), n_rw=int(rw.seed.nunique()),
                         reach=re_.reach.mean(), reach10=re_.reach10.mean(), n_act=re_.n_act.mean(),
                         mean_hop=re_.mean_hop.mean(), max_hop=re_.max_hop.mean(),
                         persist=re_.persist.mean(), persist_sd=re_.persist.std(),
                         persist_rw=rw.persist.mean() if len(rw) else np.nan,
                         ratio=re_.persist.mean() / rw.persist.mean() if len(rw) and rw.persist.mean() > 0 else np.nan,
                         p_persist=pv('persist'), norm=re_.norm_post.mean(),
                         norm_rw=rw.norm_post.mean() if len(rw) else np.nan,
                         norm_ratio=re_.norm_post.mean() / rw.norm_post.mean() if len(rw) and rw.norm_post.mean() > 0 else np.nan,
                         p_norm=pv('norm_post')))
    return pd.DataFrame(summ)
