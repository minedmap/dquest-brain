"""Statistics used by the pre-registered criteria: one-sided Mann-Whitney, bootstrap CIs, Spearman, Holm."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def mannwhitney_greater(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float('nan')
    return float(st.mannwhitneyu(a, b, alternative='greater').pvalue)


def spearman_less(x, y):
    """Spearman rho and one-sided p for rho < 0 (scipy alternative='less'). Constant y -> rho nan, p 1."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.all(y == y[0]) or np.all(x == x[0]):
        return float('nan'), 1.0
    r = st.spearmanr(x, y, alternative='less')
    return float(r.statistic), float(r.pvalue)


def holm(pvals, alpha: float = 0.05):
    """Holm step-down. Returns (adjusted p list, reject list)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj.tolist(), (adj < alpha).tolist()


def bootstrap_ci(stat_fn, samples: list, n_boot: int = 10000, seed: int = 0, level: float = 0.95):
    """Resample each array in `samples` independently with replacement; stat_fn(*means_or_arrays) on index arrays.
    stat_fn receives a list of (n_boot, n_i) resampled arrays and returns n_boot statistics."""
    rng = np.random.default_rng(seed)
    res = [np.asarray(s, float)[rng.integers(0, len(s), (n_boot, len(s)))] for s in samples]
    vals = np.asarray(stat_fn(res), float)
    lo, hi = np.nanpercentile(vals, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def ratio_ci(real, rewired, n_boot: int = 10000, seed: int = 0):
    """95 % bootstrap CI of mean(real) / mean(rewired), trials resampled within each group."""
    def f(r):
        a, b = r[0].mean(1), r[1].mean(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(b > 0, a / b, np.nan)
    return bootstrap_ci(f, [real, rewired], n_boot, seed)
