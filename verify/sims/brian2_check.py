"""Brian2 cross-check: the same connectome and the same input spike times (SpikeGeneratorGroup kicks of
w_syn * f_poi into v) into Brian2 (numpy target, model.default_params, network built as model.create_model /
species_sim.run) and into the NumPy LIF; spike trains must be identical, spike for spike.
Recreates the check used for validate_lif.py (identical-input comparison)."""
from __future__ import annotations

import sys
import time

import numpy as np

from ..common import MODEL, ROOT


def crosscheck(conn: dict, stim_idx: list, rate_hz: float, t_ms: float, on_ms: float = 0.0, off_ms: float | None = None,
               seed: int = 7) -> dict:
    sys.path.insert(0, str(ROOT / 'viz' / 'embodied')); sys.path.insert(0, str(MODEL))
    from lif import ShiuLIF
    from .lif import edges_for
    off_ms = t_ms if off_ms is None else off_ms
    dt = 0.1
    T = int(round(t_ms / dt))
    rng = np.random.default_rng(seed)
    stim_idx = [int(i) for i in stim_idx]
    ev = [(k, i) for k in range(T) if on_ms <= k * dt < off_ms for i in stim_idx if rng.random() < rate_hz * dt * 1e-3]
    return crosscheck_events(conn, stim_idx, ev, t_ms)


def crosscheck_events(conn: dict, stim_idx: list, ev: list, t_ms: float) -> dict:
    """ev: [(step, model index)] input events; both simulators get exactly these kicks."""
    sys.path.insert(0, str(ROOT / 'viz' / 'embodied')); sys.path.insert(0, str(MODEL))
    from lif import ShiuLIF
    from .lif import edges_for
    ids, pre, post, w = edges_for(conn)
    dt = 0.1
    T = int(round(t_ms / dt))
    stim_idx = [int(i) for i in stim_idx]
    # NumPy LIF
    m = ShiuLIF(edges=(ids, pre, post, w)); m.set_poisson(stim_idx, 0.0); m.reset()
    kicks = [[] for _ in range(T)]
    for k, i in ev:
        kicks[k].append(i)
    t0 = time.time(); np_sp = []
    for k in range(T):
        s = m.step(np.array(kicks[k], np.int64)); np_sp += [(k, int(x)) for x in s]
    t_np = time.time() - t0
    del m
    # Brian2
    from brian2 import (NeuronGroup, Network, SpikeGeneratorGroup, SpikeMonitor, Synapses, mV, ms, prefs,
                        start_scope)
    prefs.codegen.target = 'numpy'
    import model as M
    P = dict(M.default_params)
    start_scope()
    neu = NeuronGroup(len(ids), model=P['eqs'], method='linear', threshold=P['eq_th'], reset=P['eq_rst'],
                      refractory='rfc', namespace=P)
    neu.v = P['v_0']; neu.g = 0; neu.rfc = P['t_rfc']
    syn = Synapses(neu, neu, 'w : volt', on_pre='g += w', delay=P['t_dly'])
    syn.connect(i=pre, j=post); syn.w = w * P['w_syn']
    mon = SpikeMonitor(neu)
    for i in stim_idx:
        neu[i].rfc = 0 * ms
    objs = [neu, syn, mon]
    if ev:
        kick_w = float(P['w_syn'] * P['f_poi'] / mV)
        gen = SpikeGeneratorGroup(len(stim_idx), [stim_idx.index(i) for _, i in ev], [k * dt for k, _ in ev] * ms)
        kick = Synapses(gen, neu, on_pre=f'v_post += {kick_w}*mV'); kick.connect(i=list(range(len(stim_idx))), j=stim_idx)
        objs += [gen, kick]
    net = Network(*objs)
    t0 = time.time(); net.run(T * dt * ms); t_b2 = time.time() - t0
    b_sp = sorted((int(round(float(tt / ms) / dt)), int(i)) for i, tt in zip(mon.i, mon.t))
    A, B = set(np_sp), set(b_sp)
    return dict(input_events=len(ev), numpy_spikes=len(np_sp), brian2_spikes=len(b_sp), identical=len(A & B),
                only_numpy=len(A - B), only_brian2=len(B - A), passed=(A == B) and len(A) > 0,
                first_differences=sorted(A ^ B)[:10], seconds_numpy=round(t_np, 1), seconds_brian2=round(t_b2, 1))
