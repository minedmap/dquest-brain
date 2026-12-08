#!/usr/bin/env python
"""Live mode: run the validated NumPy LIF (viz/embodied/lif.py; spike-identical to Brian2 for identical inputs) and
stream its spikes to the viewer (viz/web/live.html) over WebSocket, in real time or as fast as this CPU allows.

Messages server -> client
  binary  Float64 t0_ms | Uint32 n_frames | Uint32 offsets[n_frames+1] | Uint32 neuron[nnz]   (1 ms frames, same
          layout as the exported activity chunks after the time header)
  text    {"type": "hello", n, dt_ms, chunk_ms} | {"type": "status", t_ms, rtf, touched, stims} |
          {"type": "inspect", ...} | {"type": "reset"} | {"type": "error", msg}
Messages client -> server (JSON text)
  {"cmd": "stim", "indices": [...] | "group": "sugar"|"bitter"|"JON_all"|... | "neuropil": "AL_L",
   "rate": 150, "duration_ms": 500 (0 = until stopped), "name": "..."}
  {"cmd": "stop"}  {"cmd": "reset"}  {"cmd": "speed", "value": 1.0 (sim/wall cap, 0 = unlimited)}
  {"cmd": "inspect", "idx": i}

Neuropil stimulation drives the 40 neurons with the most presynaptic sites in that neuropil (FlyWire 783
per_neuron_neuropil_count_pre, Zenodo 10676866, mapped to 630 by supervoxel).

usage: .venv/bin/python viz/live/server.py [--port 8787] [--speed 1.0]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import websockets

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))
import stim_groups as G  # noqa: E402
from lif import ShiuLIF  # noqa: E402
from stim_screen import resolve  # noqa: E402

NP_PRE = ROOT / 'viz/data/raw/zenodo_10676866/per_neuron_neuropil_count_pre_783.feather'


class LiveBrain:
    def __init__(self, chunk_ms: float = 10.0, speed: float = 1.0):
        self.m = ShiuLIF(seed=int(time.time()) % 100000)
        self.dt = self.m.p['dt']
        self.chunk_steps = int(round(chunk_ms / self.dt))
        self.frame_steps = int(round(1.0 / self.dt))
        self.speed = speed
        self.stims: dict[int, dict] = {}
        self.next_id = 1
        self.recent: deque[tuple[float, np.ndarray]] = deque()   # (t_ms, spiking indices) for the last second
        self.ann = G.annotations()
        ids = G.model_ids()
        self.root = ids
        # inputs per neuron (CSC view of the model's connectivity) for the inspector
        order = np.argsort(self.m.post, kind='stable')
        self.in_post = self.m.post[order]
        self.in_pre = np.repeat(np.arange(self.m.N), np.diff(self.m.indptr))[order]
        self.in_w = self.m.w[order] / self.m.p['w_syn']   # signed synapse counts
        self.in_ptr = np.concatenate([[0], np.cumsum(np.bincount(self.in_post, minlength=self.m.N))])
        self._np = None
        self.rtf = 0.0

    # ---------------------------------------------------------------- stimulation
    def neuropil_neurons(self, name: str, top: int = 40) -> list[int]:
        if self._np is None:
            d = pd.read_feather(NP_PRE)
            m7 = self.ann.dropna(subset=['root_783'])
            r783_to_idx = dict(zip(m7.root_783.astype('int64'), m7.index))
            d['idx'] = d.pre_pt_root_id.map(r783_to_idx)
            self._np = d.dropna(subset=['idx'])
        sel = self._np[self._np.neuropil == name].sort_values('count', ascending=False).head(top)
        return sel.idx.astype(int).tolist()

    def add_stim(self, msg: dict) -> dict:
        if 'indices' in msg:
            idx = [int(i) for i in msg['indices']]
        elif 'group' in msg:
            idx = G.to_idx(resolve(msg['group']))
        elif 'neuropil' in msg:
            idx = self.neuropil_neurons(msg['neuropil'])
        else:
            raise ValueError('stim needs indices, group or neuropil')
        if not idx:
            raise ValueError('no neurons selected')
        dur = float(msg.get('duration_ms', 500))
        t = self.m.n * self.dt
        s = dict(id=self.next_id, name=msg.get('name') or msg.get('group') or msg.get('neuropil') or f'{len(idx)} neurons',
                 idx=np.array(idx, np.int64), rate=float(msg.get('rate', 150)), until=t + dur if dur > 0 else None)
        self.stims[self.next_id] = s
        self.next_id += 1
        self.apply_stims()
        return s

    def apply_stims(self):
        rates: dict[int, float] = {}
        for s in self.stims.values():
            for i in s['idx'].tolist():
                rates[i] = max(rates.get(i, 0.0), s['rate'])
        idx = np.array(sorted(rates), np.int64)
        self.m.set_poisson(idx, np.array([rates[i] for i in idx.tolist()]) if len(idx) else 0.0)

    # ---------------------------------------------------------------- simulation
    def chunk(self) -> bytes:
        t0 = self.m.n * self.dt
        expired = [k for k, s in self.stims.items() if s['until'] is not None and t0 >= s['until']]
        for k in expired:
            del self.stims[k]
        if expired:
            self.apply_stims()
        n_frames = self.chunk_steps // self.frame_steps
        frames: list[list[np.ndarray]] = [[] for _ in range(n_frames)]
        for k in range(self.chunk_steps):
            s = self.m.step()
            if len(s):
                frames[k // self.frame_steps].append(s)
                self.recent.append((t0 + k * self.dt, s))
        while self.recent and self.recent[0][0] < t0 - 1000:
            self.recent.popleft()
        flat = [np.unique(np.concatenate(f)) if f else np.zeros(0, np.int64) for f in frames]
        offs = np.concatenate([[0], np.cumsum([len(f) for f in flat])]).astype('<u4')
        body = np.concatenate(flat).astype('<u4') if offs[-1] else np.zeros(0, '<u4')
        return np.array([t0], '<f8').tobytes() + np.array([n_frames], '<u4').tobytes() + offs.tobytes() + body.tobytes()

    def status(self) -> dict:
        return dict(type='status', t_ms=round(self.m.n * self.dt, 1), rtf=round(self.rtf, 3), speed_cap=self.speed,
                    touched=int(len(self.m.tidx)),
                    stims=[dict(id=s['id'], name=s['name'], n=int(len(s['idx'])), rate=s['rate'],
                                until=None if s['until'] is None else round(s['until'], 1)) for s in self.stims.values()])

    def inspect(self, i: int) -> dict:
        a = self.ann.loc[i]
        val = lambda x: None if (x is None or (isinstance(x, float) and np.isnan(x))) else x
        s, e = self.m.indptr[i], self.m.indptr[i + 1]
        out_post, out_w = self.m.post[s:e], self.m.w[s:e] / self.m.p['w_syn']
        oi = np.argsort(-np.abs(out_w))[:10]
        s2, e2 = self.in_ptr[i], self.in_ptr[i + 1]
        in_pre, in_w = self.in_pre[s2:e2], self.in_w[s2:e2]
        ii = np.argsort(-np.abs(in_w))[:10]
        part = lambda j, w: dict(idx=int(j), root_id=str(self.root[j]), type=val(self.ann.loc[j].type_783),
                                 super_class=val(self.ann.loc[j].super_class), w=int(round(w)))
        spikes = [round(t, 1) for t, sp in self.recent if i in set(sp.tolist())]
        return dict(type='inspect', idx=i, root_id=str(self.root[i]), type_783=val(a.type_783), type_630=val(a.type_630),
                    super_class=val(a.super_class), cell_class=val(a.cell_class), nt=val(a.top_nt), side=val(a.side),
                    n_in=int(e2 - s2), n_out=int(e - s), syn_in=int(np.abs(in_w).sum()), syn_out=int(np.abs(out_w).sum()),
                    top_in=[part(in_pre[k], in_w[k]) for k in ii], top_out=[part(out_post[k], out_w[k]) for k in oi],
                    spikes_ms=spikes, t_ms=round(self.m.n * self.dt, 1))


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8787)
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--speed', type=float, default=1.0, help='sim/wall speed cap (0 = as fast as possible)')
    ap.add_argument('--chunk-ms', type=float, default=10.0)
    a = ap.parse_args()
    brain = LiveBrain(a.chunk_ms, a.speed)
    clients: set = set()
    print(f'LIF ready: {brain.m.N} neurons; ws://{a.host}:{a.port}', flush=True)

    async def handler(ws):
        clients.add(ws)
        await ws.send(json.dumps(dict(type='hello', n=int(brain.m.N), dt_ms=brain.dt, chunk_ms=a.chunk_ms,
                                      t_ms=brain.m.n * brain.dt)))
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                    cmd = msg.get('cmd')
                    if cmd == 'stim':
                        s = brain.add_stim(msg)
                        await ws.send(json.dumps(dict(type='stimmed', id=s['id'], name=s['name'], n=int(len(s['idx'])))))
                    elif cmd == 'stop':
                        brain.stims.clear(); brain.apply_stims()
                    elif cmd == 'reset':
                        brain.stims.clear(); brain.m.set_poisson([], 0.0); brain.m.reset(); brain.recent.clear()
                        for c in list(clients):
                            await c.send(json.dumps(dict(type='reset')))
                    elif cmd == 'speed':
                        brain.speed = float(msg['value'])
                    elif cmd == 'inspect':
                        await ws.send(json.dumps(brain.inspect(int(msg['idx']))))
                except Exception as e:  # report to the client, keep serving
                    await ws.send(json.dumps(dict(type='error', msg=str(e))))
        finally:
            clients.discard(ws)

    async def run():
        last_status, hist = 0.0, deque()
        while True:
            if not clients:
                await asyncio.sleep(0.05)
                continue
            w0 = time.perf_counter()
            payload = brain.chunk()
            sim_ms = a.chunk_ms
            for c in list(clients):
                try:
                    await c.send(payload)
                except websockets.ConnectionClosed:
                    clients.discard(c)
            # cap: never faster than speed x real time; always yield so client commands are handled between chunks
            ahead = sim_ms / brain.speed / 1000 - (time.perf_counter() - w0) if brain.speed > 0 else 0.0
            await asyncio.sleep(max(ahead, 0.0))
            hist.append((time.perf_counter() - w0, sim_ms))
            while len(hist) > 50:
                hist.popleft()
            brain.rtf = sum(s for _, s in hist) / 1000 / max(1e-9, sum(w for w, _ in hist))
            if time.perf_counter() - last_status > 0.25:
                last_status = time.perf_counter()
                st = json.dumps(brain.status())
                for c in list(clients):
                    try:
                        await c.send(st)
                    except websockets.ConnectionClosed:
                        clients.discard(c)

    async with websockets.serve(handler, a.host, a.port, max_size=2 ** 24):
        await run()


if __name__ == '__main__':
    asyncio.run(main())
