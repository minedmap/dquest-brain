#!/usr/bin/env python
"""Build the data files of the exhibit page (exhibit/index.html) into exhibit/data/.

Inputs:
  * Drosophila_brain_model/2023_03_23_completeness_630_final.csv, ..._connectivity_630_final.parquet (submodule)
  * viz/web/public/data/neurons_pos.bin, neurons_meta.bin, meta.json   (run viz/prepare_assets.py first)
  * viz/embodied/decoder_neurons.csv, viz/embodied/stim_groups.py      (JON groups from Shiu et al. figures.ipynb)

Outputs (exhibit/data/):
  conn_head.b64.txt    gzip of [out-degree Int32 N][sign Uint8 N (1 = excitatory)][escape idx Int32 k][escape count Uint16 k]
  conn_post_a/b.b64.txt  gzip of the postsynaptic indices, rows sorted by pre and ascending post, varint deltas
                       (first entry of a row absolute); split in two halves
  conn_count.b64.txt   gzip of the synapse counts, Uint8 (255 = see escape list)
  neurons.b64.txt      position Int16 [N,3] (0.1 um), super_class Uint8 [N], neurotransmitter Uint8 [N]
  model.json           manifest, stimulus groups, MN9, decoder neurons, palettes
The artifact host serves text but not raw binary, so every binary is base64 text of gzip bytes.

usage: .venv/bin/python exhibit/build_data.py
"""
import base64
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))
import stim_groups as G  # noqa: E402

MODEL = ROOT / 'Drosophila_brain_model'
CON = MODEL / '2023_03_23_connectivity_630_final.parquet'
COMP = MODEL / '2023_03_23_completeness_630_final.csv'
ASSETS = ROOT / 'viz' / 'web' / 'public' / 'data'
OUT = ROOT / 'exhibit' / 'data'


def varint(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint64)
    nb = np.ones(len(a), np.int64)
    for k in (7, 14, 21):
        nb += (a >= (1 << k))
    res = np.zeros(int(nb.sum()), np.uint8)
    pos = np.concatenate([[0], np.cumsum(nb)[:-1]])
    x = a.copy()
    for k in range(4):
        m = nb > k
        res[pos[m] + k] = (x[m] & 0x7f).astype(np.uint8) | ((nb[m] > k + 1).astype(np.uint8) << 7)
        x[m] >>= 7
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(COMP, index_col=0).index.to_numpy(np.int64)
    N = len(ids)
    df = pd.read_parquet(CON, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory', 'Connectivity'])
    pre = df.Presynaptic_Index.to_numpy()
    post = df.Postsynaptic_Index.to_numpy()
    c = df.Connectivity.to_numpy()
    ex = df.Excitatory.to_numpy()
    del df
    # the sign is a property of the presynaptic neuron (checked: no neuron has mixed signs)
    sign = np.zeros(N, np.uint8)
    sign[pre[ex > 0]] = 1
    assert not np.any(sign[pre[ex < 0]]), 'mixed signs per presynaptic neuron'
    o = np.lexsort((post, pre))
    pre, post, c = pre[o], post[o], c[o]
    deg = np.bincount(pre, minlength=N).astype(np.int32)
    indptr = np.concatenate([[0], np.cumsum(deg)])
    first = np.zeros(len(pre), bool)
    first[indptr[:-1][deg > 0]] = True
    d = post.copy()
    nf = np.flatnonzero(~first)
    d[nf] = post[nf] - post[nf - 1]
    assert (d >= 0).all()
    vd = varint(d)
    cb = np.minimum(c, 255).astype(np.uint8)
    esc = np.flatnonzero(c >= 255).astype(np.int32)
    escv = c[esc].astype(np.uint16)
    head = np.concatenate([deg.view(np.uint8), sign, esc.view(np.uint8), escv.view(np.uint8)]).tobytes()
    gz = lambda b: gzip.compress(b, 9, mtime=0)
    post_z = gz(vd.tobytes())
    half = len(post_z) // 2

    pos = np.fromfile(ASSETS / 'neurons_pos.bin', np.float32).reshape(N, 3)
    meta = np.fromfile(ASSETS / 'neurons_meta.bin', np.uint8).reshape(N, 4)
    q = np.round(pos * 10).astype(np.int16)
    neurons = np.concatenate([q.view(np.uint8).ravel(), meta[:, 0].copy(), meta[:, 2].copy()]).tobytes()

    parts = {'conn_head.b64.txt': gz(head), 'conn_post_a.b64.txt': post_z[:half], 'conn_post_b.b64.txt': post_z[half:],
             'conn_count.b64.txt': gz(cb.tobytes()), 'neurons.b64.txt': neurons}
    sizes = {}
    for name, b in parts.items():
        t = base64.b64encode(b)
        (OUT / name).write_bytes(t)
        sizes[name] = len(t)

    M = json.loads((ASSETS / 'meta.json').read_text())
    fly2i = {int(x): i for i, x in enumerate(ids)}
    groups = {k['name']: k['indices'] for k in M['key_neurons']}
    dec = pd.read_csv(ROOT / 'viz/embodied/decoder_neurons.csv')
    decoder = {ch: {s: [int(fly2i[int(r)]) for r in gg.root_630] for s, gg in g.groupby('side')}
               for ch, g in dec[dec.in_model].groupby('channel')}
    jon = dict(CE=G.to_idx(G.repo_group('JON_CE')), F=G.to_idx(G.repo_group('JON_F')), Dm=G.to_idx(G.repo_group('JON_D_m')))
    out = dict(manifest=dict(N=int(N), E=int(len(pre)), n_esc=int(len(esc)), post_bytes=int(len(vd)), sizes=sizes),
               super_classes=M['super_classes'], super_colors=M['super_colors'], super_counts=M['super_counts'],
               nts=M['nts'], bounds=M['bounds'], sugar=groups['Sugar GRNs'], bitter=groups['Bitter GRNs'],
               jo=groups['JO neurons (antenna)'], jon=jon, mn9=groups['MN9 (proboscis motor neuron)'][0],
               decoder=decoder, aBN1=fly2i[G.NAMED['aBN1']])
    (OUT / 'model.json').write_text(json.dumps(out))
    print(f'{N} neurons, {len(pre)} edges -> {OUT} ({sum(sizes.values()) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
