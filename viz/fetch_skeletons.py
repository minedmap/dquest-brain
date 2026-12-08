#!/usr/bin/env python
"""Real morphology for the key neurons of the two showcase circuits, for viz/web.

Selection (by path strength = product of synapse counts along the path, FlyWire 630 connectivity of the model):
  * sugar:  21 sugar GRNs (exp01_sugar.py) -> interneurons -> MN9: top interneurons by summed strength of
            GRN->m->MN9 paths, and the GRNs contributing most to them
  * groom:  146 left JO neurons (Shiu et al. 2024 figures.ipynb) -> aDN2 (direct) and -> interneurons -> aDN1;
            plus aBN1 (Shiu et al.), aDN1, aDN2
Skeletons: FlyWire materialization-630 precomputed skeletons, the source used by fafbseg.flywire.get_skeletons
(https://flyem.mrc-lmb.cam.ac.uk/flyconnectome/flywire_skeletons_630/<root_id>, neuroglancer precomputed, nm), cached
in viz/data/raw/skeletons_630/. Each tree is re-rooted at the node nearest the annotated soma (or its root if the soma
is outside the volume), unbranched chains are thinned (every --keep-every node), and every vertex stores its path
distance from the soma along the arbor (µm), which the viewer uses to run a pulse out from the soma on each spike.

Outputs (viz/web/public/data): skeletons.bin  Float32 [S, 2, 5]  per line segment: (x, y, z, arbor distance µm,
                                                                     neuron slot) for both ends
                               skeletons.json neurons (slot -> model index, root ID, role, FlyWire type, ...)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))
import stim_groups as G  # noqa: E402

RAW = ROOT / 'viz' / 'data' / 'raw' / 'skeletons_630'
URL = 'https://flyem.mrc-lmb.cam.ac.uk/flyconnectome/flywire_skeletons_630/{}'
OUT = ROOT / 'viz' / 'web' / 'public' / 'data'
CON = ROOT / 'Drosophila_brain_model' / '2023_03_23_connectivity_630_final.parquet'
VOXEL_NM = np.array([4.0, 4.0, 40.0])


def two_hop(con: pd.DataFrame, src: list[int], tgt: int, n_mid: int, n_src: int):
    """Top interneurons m (src -> m -> tgt, excitatory first hop) and top sources by path strength."""
    a = con[con.pre.isin(src)]
    b = con[con.post == tgt][['pre', 'w']].rename(columns={'pre': 'mid', 'w': 'w2'})
    p = a.rename(columns={'post': 'mid', 'w': 'w1'}).merge(b, on='mid')
    p = p[~p.mid.isin(src)]
    p['s'] = p.w1.clip(lower=0) * p.w2.abs()
    mids = p.groupby('mid').s.sum().sort_values(ascending=False).head(n_mid).index.tolist()
    srcs = p[p.mid.isin(mids)].groupby('pre').s.sum().sort_values(ascending=False).head(n_src).index.tolist()
    return mids, srcs


def fetch(root: int) -> bytes:
    p = RAW / str(root)
    if not p.exists():
        req = urllib.request.Request(URL.format(root), headers={'User-Agent': 'dquest-brain-viz/1.0'})
        with urllib.request.urlopen(req, timeout=60) as r:
            p.write_bytes(r.read())
    return p.read_bytes()


def parse(b: bytes):
    nv, ne = np.frombuffer(b[:8], '<u4')
    v = np.frombuffer(b[8:8 + nv * 12], '<f4').reshape(-1, 3).astype(np.float64)
    e = np.frombuffer(b[8 + nv * 12:8 + nv * 12 + ne * 8], '<u4').reshape(-1, 2).astype(np.int64)
    return v, e


def arbor(v: np.ndarray, e: np.ndarray, root: int, keep_every: int):
    """Path distance from `root` for every vertex, and the thinned edge list (pairs of kept vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order
    n = len(v)
    L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    A = coo_matrix((np.r_[L, L], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    order, parent = breadth_first_order(A, root, directed=False, return_predecessors=True)
    dist = np.zeros(n)
    for i in order[1:]:
        dist[i] = dist[parent[i]] + np.linalg.norm(v[i] - v[parent[i]])
    deg = np.bincount(e.ravel(), minlength=n)
    depth = np.zeros(n, np.int64)
    for i in order[1:]:
        depth[i] = depth[parent[i]] + 1
    keep = (deg != 2) | (depth % keep_every == 0)
    keep[root] = True
    # connect every kept vertex to its nearest kept ancestor
    up = np.full(n, -1)
    for i in order[1:]:
        p = parent[i]
        up[i] = p if keep[p] else up[p]
    kept = np.flatnonzero(keep)
    seg = np.array([(up[i], i) for i in kept if up[i] >= 0], np.int64).reshape(-1, 2)
    return dist, seg, int(len(order))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--keep-every', type=int, default=4)
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = json.loads((a.out / 'meta.json').read_text())
    center = np.array(meta['center_nm'])
    to_view = lambda p: np.stack([(p[:, 0] - center[0]), -(p[:, 1] - center[1]), -(p[:, 2] - center[2])], 1) / 1000.0
    ann = G.annotations()
    ids = G.model_ids()
    pos = {int(r): i for i, r in enumerate(ids)}
    con = pd.read_parquet(CON, columns=['Presynaptic_ID', 'Postsynaptic_ID', 'Excitatory x Connectivity'])
    con.columns = ['pre', 'post', 'w']

    sugar = G.repo_group('sugar')
    jon = G.repo_group('JON_all')
    mn9, adn1, adn2, abn1 = (G.NAMED[k] for k in ('MN9', 'aDN1', 'aDN2', 'aBN1'))
    s_mid, s_src = two_hop(con, sugar, mn9, n_mid=12, n_src=8)
    j_mid, j_src = two_hop(con, jon, adn1, n_mid=8, n_src=8)
    d2 = con[(con.pre.isin(jon)) & (con.post == adn2)].sort_values('w', ascending=False).pre.head(8).tolist()
    chosen = []  # (root, role, circuit)
    add = lambda rs, role, circ: chosen.extend((int(r), role, circ) for r in rs)
    add(s_src, 'sensory', 'sugar'); add(s_mid, 'interneuron', 'sugar'); add([mn9], 'motor', 'sugar')
    add(list(dict.fromkeys(j_src + d2)), 'sensory', 'groom'); add(j_mid, 'interneuron', 'groom')
    add([abn1], 'interneuron', 'groom'); add([adn1, adn2], 'descending', 'groom')
    seen, uniq = set(), []
    for c in chosen:
        if c[0] not in seen:
            seen.add(c[0]); uniq.append(c)
    print(f'{len(uniq)} neurons: sugar {sum(c[2] == "sugar" for c in uniq)}, groom {sum(c[2] == "groom" for c in uniq)}')

    segs, neurons = [], []
    for slot, (root, role, circ) in enumerate(uniq):
        try:
            v, e = parse(fetch(root))
        except Exception as ex:  # report, never fake
            print(f'  {root}: no skeleton ({ex})'); continue
        row = ann.loc[pos[root]]
        a6 = pd.read_csv(G.A630, sep='\t', usecols=['root_id', 'soma_x', 'soma_y', 'soma_z'], low_memory=False) \
            if slot == 0 else a6
        srow = a6[a6.root_id == root]
        soma = srow[['soma_x', 'soma_y', 'soma_z']].to_numpy(float)[0] * VOXEL_NM if len(srow) else np.full(3, np.nan)
        if np.isfinite(soma).all():
            r0 = int(np.argmin(np.linalg.norm(v - soma, axis=1)))
            soma_d = float(np.linalg.norm(v[r0] - soma)) / 1000
        else:
            deg = np.bincount(e.ravel(), minlength=len(v))
            r0, soma_d = int(np.flatnonzero(deg == 1)[0]) if (deg == 1).any() else 0, None
        dist, seg, reach = arbor(v, e, r0, a.keep_every)
        P = to_view(v)
        s = np.zeros((len(seg), 2, 5), np.float32)
        s[:, :, :3] = P[seg]
        s[:, :, 3] = dist[seg] / 1000.0
        s[:, :, 4] = len(neurons)
        segs.append(s)
        neurons.append(dict(slot=len(neurons), root_id=str(root), idx=pos[root], role=role, circuit=circ,
                            type=row.type_783 if isinstance(row.type_783, str) else None, side=row.side,
                            super_class=row.super_class, n_vertices=int(len(v)), n_segments=int(len(seg)),
                            max_arbor_um=round(float(dist.max() / 1000), 1),
                            soma_to_root_um=None if soma_d is None else round(soma_d, 2),
                            soma_known=soma_d is not None))
        print(f'  {slot:2d} {root} {role:11s} {str(row.type_783):10s} {len(v):6d} verts -> {len(seg):6d} segs, '
              f'arbor {dist.max() / 1000:6.0f} µm')
    S = np.concatenate(segs).astype('<f4')
    S.tofile(a.out / 'skeletons.bin')
    (a.out / 'skeletons.json').write_text(json.dumps(dict(
        source='FlyWire 630 precomputed skeletons (fafbseg.flywire.get_skeletons source): ' + URL.format('<root_id>'),
        selection='top paths sugar GRNs -> MN9 and left JO neurons -> aDN1/aDN2 by path strength',
        keep_every=a.keep_every, n_segments=int(len(S)), neurons=neurons)))
    print(f'skeletons.bin: {len(S)} segments from {len(neurons)} neurons, {S.nbytes / 1e6:.1f} MB, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
