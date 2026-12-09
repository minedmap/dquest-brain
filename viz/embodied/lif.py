"""Event-driven NumPy re-implementation of the Shiu et al. (2024) whole-brain LIF model (Drosophila_brain_model/model.py),
for closed-loop use where Brian2 is too slow (2 CPU cores here). Same parameters and the same per-timestep order as
Brian2's default schedule (groups -> thresholds -> synapses -> resets):

  groups      not_refractory = steps since last spike >= rfc steps; exact (linear) integration of
              dv/dt = (v_0 - v + g)/t_mbr,  dg/dt = -g/tau  for non-refractory neurons
  thresholds  spike = (v > v_th) & not_refractory
  synapses    spikes emitted t_dly earlier: g_post += w (w = Excitatory x Connectivity * w_syn);
              PoissonInput: v += w_syn * f_poi with probability rate * dt (targets have rfc = 0).
              Both writes are dropped for refractory neurons (incl. those spiking this step): Brian2 makes
              "(unless refractory)" variables conditionally written
  resets      v = v_rst, g = 0 for spiking neurons

It must pass validate_lif.py (same stimulus as results/sugar_n30.parquet; per-neuron firing-rate correlation)
before it is used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'Drosophila_brain_model'
COMP = MODEL / '2023_03_23_completeness_630_final.csv'
CON = MODEL / '2023_03_23_connectivity_630_final.parquet'

# Drosophila_brain_model/model.py default_params (mV, ms)
P = dict(v_0=-52.0, v_rst=-52.0, v_th=-45.0, t_mbr=20.0, tau=5.0, t_rfc=2.2, t_dly=1.8, w_syn=0.275, f_poi=250.0,
         dt=0.1)


class ShiuLIF:
    def __init__(self, seed: int = 0, params: dict | None = None, comp: Path = COMP, con: Path = CON,
                 edges: tuple | None = None):
        """Default: the Shiu et al. 630 model files. `edges=(ids, pre, post, w)` builds the same LIF on any edge list
        (rows in their original order; w = signed synapse count), e.g. a rewired or unsigned variant or another
        species' connectome; the synapse row order then matches Brian2's syn.connect(i=pre, j=post)."""
        p = dict(P, **(params or {}))
        self.p = p
        if edges is None:
            ids = pd.read_csv(comp, index_col=0).index.to_numpy(np.int64)
            df = pd.read_parquet(con, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory x Connectivity'])
            pre = df['Presynaptic_Index'].to_numpy(np.int64)
            post = df['Postsynaptic_Index'].to_numpy(np.int64)
            w = df['Excitatory x Connectivity'].to_numpy(np.float64)
            del df
        else:
            ids, pre, post, w = edges
            pre, post, w = np.asarray(pre, np.int64), np.asarray(post, np.int64), np.asarray(w, np.float64)
        self.ids, self.N = np.asarray(ids), len(ids)
        order = np.argsort(pre, kind='stable')
        self.post = post[order]
        self.w = w[order] * p['w_syn']
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(pre, minlength=self.N))])
        dt = p['dt']
        self.ag = np.exp(-dt / p['tau'])
        self.av = np.exp(-dt / p['t_mbr'])
        self.avg = p['tau'] / (p['tau'] - p['t_mbr']) * (self.ag - self.av)   # g -> v coupling over one step
        self.delay = int(round(p['t_dly'] / dt))
        self.rfc_default = int(round(p['t_rfc'] / dt))
        self.w_poi = p['w_syn'] * p['f_poi']
        self.rng = np.random.default_rng(seed)
        self.poi_idx = np.zeros(0, np.int64)
        self.poi_rate = np.zeros(0)
        self.reset()

    def reset(self) -> None:
        p = self.p
        self.v = np.full(self.N, p['v_0'])
        self.g = np.zeros(self.N)
        self.last = np.full(self.N, -10**9, np.int64)
        self.rfc = np.full(self.N, self.rfc_default, np.int64)
        self.rfc[self.poi_idx] = 0
        # neurons that have received any input since reset; all others sit exactly at rest (v = v_0, g = 0), which is
        # a fixed point of the exact update, so skipping them is bit-identical and makes a step O(touched), not O(N)
        self.touched = np.zeros(self.N, bool)
        self.tidx = np.zeros(0, np.int64)
        # ring buffer: spikes written at step n are read back (delivered) at step n + delay
        self.queue: list[np.ndarray] = [np.zeros(0, np.int64) for _ in range(self.delay)]
        self.n = 0

    def _touch(self, ix: np.ndarray) -> None:
        new = ix[~self.touched[ix]]
        if len(new):
            self.touched[new] = True
            self.tidx = np.union1d(self.tidx, new)

    def set_poisson(self, indices, rates_hz) -> None:
        """Set (or change, mid-run) the Poisson input: model indices and rate(s) in Hz. Targets get rfc = 0."""
        idx = np.asarray(indices, np.int64)
        self.rfc[self.poi_idx] = self.rfc_default
        self.poi_idx = idx
        self.poi_rate = np.broadcast_to(np.asarray(rates_hz, float), idx.shape).copy()
        self.rfc[idx] = 0

    def step(self, kick: np.ndarray | None = None) -> np.ndarray:
        """Advance one dt. `kick`: optional neuron indices that get a Poisson-sized input this step (deterministic
        input for testing against Brian2)."""
        p, n = self.p, self.n
        v, g, last, rfc = self.v, self.g, self.last, self.rfc
        # groups: not_refractory is evaluated first (as Brian2's state updater does), then exact integration of the
        # non-refractory neurons; refractory neurons are frozen. Only touched neurons can differ from rest.
        T = self.tidx
        Ta = T[(n - last[T]) >= rfc[T]]
        v[Ta] = p['v_0'] + (v[Ta] - p['v_0']) * self.av + g[Ta] * self.avg
        g[Ta] *= self.ag
        # thresholds (same not_refractory); ascending order, as np.flatnonzero over all neurons
        spk = Ta[v[Ta] > p['v_th']]
        last[spk] = n

        # Brian2: the threshold marks spiking neurons refractory, and variables flagged "(unless refractory)" (v, g)
        # are conditionally written: synaptic and Poisson input to a refractory neuron is discarded
        def not_ref(ix):
            return (last[ix] != n) & ((n - last[ix]) >= rfc[ix])

        # synapses: deliver spikes emitted `delay` steps ago (per-target sums in arrival order, as before)
        slot = n % self.delay
        arriving = self.queue[slot]
        if len(arriving):
            starts, ends = self.indptr[arriving], self.indptr[arriving + 1]
            sel = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)]) if len(arriving) > 1 \
                else np.arange(starts[0], ends[0])
            if len(sel):
                up, inv = np.unique(self.post[sel], return_inverse=True)
                g[up] += np.bincount(inv, weights=self.w[sel]) * not_ref(up)
                self._touch(up)
        self.queue[slot] = spk
        if len(self.poi_idx):
            hit = self.rng.random(len(self.poi_idx)) < self.poi_rate * p['dt'] * 1e-3
            tgt = self.poi_idx[hit]
            v[tgt[not_ref(tgt)]] += self.w_poi
            self._touch(tgt)
        if kick is not None and len(kick):
            kick = np.asarray(kick, np.int64)
            np.add.at(v, kick[not_ref(kick)], self.w_poi)
            self._touch(kick)
        # resets
        v[spk] = p['v_rst']
        g[spk] = 0.0
        self.n += 1
        return spk

    def run(self, n_steps: int) -> list[tuple[int, np.ndarray]]:
        out = []
        for _ in range(n_steps):
            s = self.step()
            if len(s):
                out.append((self.n - 1, s))
        return out
