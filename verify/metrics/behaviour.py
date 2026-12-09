"""Behaviour readouts from LOGGED joint angles (verify/sims/embodied.py), never from pixels.

Extension magnitude e(t) = |q(c_head-c_rostrum-pitch) - neutral (0)|. Threshold = max e over the no-stimulus baseline
trials + 0.15 rad (spec). A trial is 'extended' if e > threshold for >= 30 consecutive ms inside the stimulus window;
'retracted' if e < threshold at some time within 200 ms after stimulus off.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def extension(df: pd.DataFrame) -> pd.Series:
    return df['q_rostrum'].abs()


def threshold(base: pd.DataFrame, above: float = 0.15) -> dict:
    e = extension(base)
    return dict(baseline_max_rad=float(e.max()), threshold_rad=float(e.max() + above), n_baseline_trials=int(base.trial.nunique()))


def _longest_run_ms(mask: np.ndarray, dt_ms: float) -> float:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best * dt_ms


def per_trial(df: pd.DataFrame, thr: float, on_ms: float, off_ms: float, min_ms: float = 30.0,
              retract_ms: float | None = 200.0) -> pd.DataFrame:
    rows = []
    for (cond, tr), d in df.groupby(['cond', 'trial']):
        d = d.sort_values('t_ms'); t = d.t_ms.to_numpy(); e = extension(d).to_numpy()
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        w = (t >= on_ms) & (t < off_ms)
        run = _longest_run_ms(e[w] > thr, dt)
        r = dict(cond=cond, trial=int(tr), peak_rad=float(e[w].max()) if w.any() else np.nan, longest_above_ms=run,
                 extended=bool(run >= min_ms))
        if retract_ms is not None:
            post = (t >= off_ms) & (t <= off_ms + retract_ms)
            below = np.nonzero(post & (e < thr))[0]
            r['retracted'] = bool(len(below) > 0)
            r['retract_latency_ms'] = float(t[below[0]] - off_ms) if len(below) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
