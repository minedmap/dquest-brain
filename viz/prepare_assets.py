#!/usr/bin/env python
"""Build web-ready assets for the 3D connectome viewer (viz/web).

Inputs (downloaded once into viz/data/raw/, pinned by commit / version + sha256):
  * Model neuron list: Drosophila_brain_model/2023_03_23_completeness_630_final.csv (index = FlyWire 630 root IDs,
    row order = Brian2 neuron index).
  * Model connectivity: Drosophila_brain_model/2023_03_23_connectivity_630_final.parquet (one row per connected pair).
  * Neuron positions + classes: FlyWire annotations (Schlegel et al. 2024), the 630-era dump in
    github.com/flyconnectome/flywire_annotations @ 2ee6c7c (2023-07-14), whose root_id column is materialization 630.
    Soma position where annotated, else the annotation's representative point `pos` (both in 4x4x40 nm voxels).
  * Brain outline: navis-flybrains 0.6.3 `FLYWIRE_whole_brain.ply` (FlyWire space, nm).
  * Neuropils: fafbseg 3.2.3 `JFRC2NP.surf.fw.zip` (JFRC2 neuropils transformed to FlyWire space, nm),
    the meshes behind fafbseg.flywire.get_neuropil_volumes().

Outputs (default viz/web/public/data/):
  neurons_pos.bin   Float32 [N,3]  position in µm, centred on the brain-mesh bounding box, Y up (dorsal), Z anterior
  neurons_meta.bin  Uint8   [N,4]  super_class idx, cell_class idx, neurotransmitter idx, flags
                                   (flags: 1 = position missing/invalid -> placed near same-class neurons,
                                           2 = no annotation at all -> placed at synaptic-partner centroid)
  neurons_type.bin  Uint16  [N]    index into meta.cell_types ('' = none)
  root_ids.bin      BigUint64 [N]  FlyWire 630 root IDs (same order as the model)
  edges.bin         Float32 [E,4]  pre index, post index, signed synapse count, flags
                                   (flags: 1 = top-N by synapse count, 2 = on a shortest path sugar GRNs -> MN9,
                                           4 = on a shortest path bitter GRNs -> MN9,
                                           8 = on a shortest path JO neurons -> aDN1/aDN2); path edges come first
  brain.glb         decimated whole-brain shell + neuropil meshes, same transform as the neurons
  meta.json         counts, palettes, class names, key neurons, transform, sources, placement report
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'Drosophila_brain_model'
COMP = MODEL / '2023_03_23_completeness_630_final.csv'
CON = MODEL / '2023_03_23_connectivity_630_final.parquet'
RAW = ROOT / 'viz' / 'data' / 'raw'
OUT_DEFAULT = ROOT / 'viz' / 'web' / 'public' / 'data'

MN9 = 720575940660219265
VOXEL_NM = np.array([4.0, 4.0, 40.0])
UA = {'User-Agent': 'dquest-brain-viz/1.0'}

ANNOT_COMMIT = '2ee6c7c75f90f661d3848869e762b4587427a798'
ANNOT = dict(
    url=f'https://raw.githubusercontent.com/flyconnectome/flywire_annotations/{ANNOT_COMMIT}/supplemental_files/'
        'Supplemental_file1_annotations.tsv',
    path=RAW / 'flywire_annotations_630' / 'Supplemental_file1_annotations_2ee6c7c.tsv',
    sha256='55c99c61eecf8db6cc36f1a684b35e4c4208afbab02197d753ccc8dc2a6e2e76')
WHEELS = {  # package, version, members to extract
    'flybrains': ('0.6.3', ['flybrains/meshes/FLYWIRE_whole_brain.ply']),
    'fafbseg': ('3.2.3', ['fafbseg/data/JFRC2NP.surf.fw.zip']),
}

SUPER_CLASSES = ['sensory', 'ascending', 'central', 'optic', 'visual_projection', 'visual_centrifugal',
                 'descending', 'motor', 'endocrine', 'unknown']
SUPER_COLORS = {'sensory': '#22d3ee', 'ascending': '#60a5fa', 'central': '#d6d3d1', 'optic': '#8f9fb8',
                'visual_projection': '#b9a7f5', 'visual_centrifugal': '#e9a3f0', 'descending': '#fb923c',
                'motor': '#ef4444', 'endocrine': '#4ade80', 'unknown': '#6b7280'}
NTS = ['acetylcholine', 'glutamate', 'gaba', 'dopamine', 'serotonin', 'octopamine', 'unknown']
NT_COLORS = {'acetylcholine': '#f59e0b', 'glutamate': '#34d399', 'gaba': '#60a5fa', 'dopamine': '#c084fc',
             'serotonin': '#f472b6', 'octopamine': '#2dd4bf', 'unknown': '#6b7280'}
# neuropil display groups (JFRC2 names); 'on' = visible by default in the viewer
NEUROPIL_GROUPS = [
    ('Antennal lobe', '#38bdf8', True, r'^AL_'),
    ('Mushroom body', '#facc15', True, r'^MB_'),
    ('Lateral horn', '#a3e635', True, r'^LH_'),
    ('Central complex', '#f472b6', True, r'^(FB|EB|PB|NO)$'),
    ('SEZ (GNG, PRW, FLA, SAD)', '#fb7185', True, r'^(GNG|PRW|FLA_.|SAD|CAN_.|AMMC_.)$'),
    ('Optic lobe', '#94a3b8', False, r'^(ME|LO|LOP|LA|AME)_'),
    ('Other neuropils', '#a8a29e', False, r'.*'),
]


def log(*a):
    print(*a, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expect_sha: str | None = None) -> Path:
    if dest.exists() and (expect_sha is None or sha256(dest) == expect_sha):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f'  downloading {url}')
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        data = r.read()
    tmp = dest.with_suffix(dest.suffix + '.part')
    tmp.write_bytes(data)
    if expect_sha and sha256(tmp) != expect_sha:
        tmp.unlink()
        sys.exit(f'sha256 mismatch for {url}')
    tmp.rename(dest)
    return dest


def fetch_wheel_members(pkg: str, version: str, members: list[str]) -> dict[str, Path]:
    """Extract data files from a pinned PyPI wheel (sha256 checked against PyPI) without installing the package."""
    outdir = RAW / f'{pkg}-{version}'
    out = {m: outdir / m for m in members}
    if all(p.exists() for p in out.values()):
        return out
    with urllib.request.urlopen(urllib.request.Request(f'https://pypi.org/pypi/{pkg}/{version}/json', headers=UA)) as r:
        info = json.load(r)
    whl = next(u for u in info['urls'] if u['filename'].endswith('.whl'))
    log(f'  downloading {whl["filename"]} ({whl["size"] / 1e6:.1f} MB)')
    with urllib.request.urlopen(urllib.request.Request(whl['url'], headers=UA), timeout=300) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != whl['digests']['sha256']:
        sys.exit(f'sha256 mismatch for {whl["filename"]}')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m, p in out.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(m))
    return out


def stim_ids(path: Path, marker: str) -> list[int]:
    """Read a FlyWire ID list from an experiment script (same regex the report scripts use)."""
    src = path.read_text()
    return [int(x) for x in re.findall(r'7205759\d+', src.split(marker)[1].split(']')[0])]


def palette(names: list[str], fixed: dict[str, str] | None = None) -> list[str]:
    """Deterministic distinct colours (golden-angle hues) for categorical names, overridden by `fixed`."""
    import colorsys
    out = []
    for k, n in enumerate(names):
        if fixed and n in fixed:
            out.append(fixed[n]); continue
        r, g, b = colorsys.hls_to_rgb((k * 0.618034) % 1.0, 0.68, 0.62)
        out.append('#%02x%02x%02x' % (int(r * 255), int(g * 255), int(b * 255)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=OUT_DEFAULT)
    ap.add_argument('--top-edges', type=int, default=200_000, help='top-N connections by synapse count (default 200k)')
    ap.add_argument('--shell-faces', type=int, default=24_000, help='target face count of the decimated brain shell')
    ap.add_argument('--seed', type=int, default=0, help='RNG seed for the jitter of unplaced neurons')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    # ---------------------------------------------------------------- sources
    log('[1/6] sources')
    download(ANNOT['url'], ANNOT['path'], ANNOT['sha256'])
    files = {}
    for pkg, (ver, members) in WHEELS.items():
        files.update(fetch_wheel_members(pkg, ver, members))
    shell_ply = files['flybrains/meshes/FLYWIRE_whole_brain.ply']
    np_zip = files['fafbseg/data/JFRC2NP.surf.fw.zip']

    import trimesh
    shell = trimesh.load(shell_ply, process=False)
    lo_nm, hi_nm = shell.bounds
    center_nm = (lo_nm + hi_nm) / 2

    def to_view(p_nm: np.ndarray) -> np.ndarray:
        """FlyWire nm (x right->fly's right, y ventral, z posterior) -> viewer µm (Y dorsal, Z anterior).
        (x, -y, -z) is a 180° rotation about X, so no mirroring."""
        q = (np.asarray(p_nm, dtype=np.float64) - center_nm) / 1000.0
        return np.stack([q[..., 0], -q[..., 1], -q[..., 2]], axis=-1)

    # ---------------------------------------------------------------- neurons
    log('[2/6] neurons')
    comp = pd.read_csv(COMP, index_col=0)
    ids = comp.index.to_numpy(dtype=np.int64)
    N = len(ids)
    ann = pd.read_csv(ANNOT['path'], sep='\t', low_memory=False)
    ann = (ann.assign(_has_soma=ann.soma_x.notna()).sort_values('_has_soma', ascending=False)
              .drop_duplicates('root_id').set_index('root_id'))
    ann = ann.reindex(ids)                      # model order; rows of unannotated neurons are all-NaN
    annotated = ann['pos_x'].notna().to_numpy()

    soma = ann[['soma_x', 'soma_y', 'soma_z']].to_numpy(float) * VOXEL_NM
    pos = ann[['pos_x', 'pos_y', 'pos_z']].to_numpy(float) * VOXEL_NM
    margin = 20_000.0  # nm
    inside = lambda p: np.all((p >= lo_nm - margin) & (p <= hi_nm + margin), axis=1)
    use_soma = np.isfinite(soma).all(1) & inside(np.nan_to_num(soma, nan=-1e12))
    use_pos = ~use_soma & np.isfinite(pos).all(1) & inside(np.nan_to_num(pos, nan=-1e12))
    p_nm = np.where(use_soma[:, None], soma, pos)
    valid = use_soma | use_pos
    log(f'  model neurons {N}; annotated {annotated.sum()} ({annotated.mean():.2%}); soma {use_soma.sum()}, '
        f'pos-point {use_pos.sum()}, no valid position {(~valid).sum()} '
        f'(annotated but out of volume {(annotated & ~valid).sum()}, unannotated {(~annotated).sum()})')

    xyz = np.full((N, 3), np.nan)
    xyz[valid] = to_view(p_nm[valid])

    sup = ann['super_class'].fillna('unknown').replace({'not_a_neuron': 'unknown'}).to_numpy(object)
    cls = ann['cell_class'].fillna('').to_numpy(object)
    ctype = ann['cell_type'].fillna('').to_numpy(object)
    flags = np.zeros(N, np.uint8)
    JIT = 3.0  # µm, sd of the jitter of placed neurons

    # (1) annotated but no usable position -> near a random positioned neuron of the same type/class/super class
    for i in np.flatnonzero(annotated & ~valid):
        for key, arr in ((ctype[i], ctype), (cls[i], cls), (sup[i], sup)):
            if key == '':
                continue
            cand = np.flatnonzero(valid & (arr == key))
            if len(cand):
                xyz[i] = xyz[rng.choice(cand)] + rng.normal(0, JIT, 3)
                flags[i] |= 1
                break

    # (2) no annotation -> centroid of positioned synaptic partners, weighted by synapse count
    con = pd.read_parquet(CON, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Connectivity',
                                        'Excitatory x Connectivity'])
    pre = con['Presynaptic_Index'].to_numpy(np.int64)
    post = con['Postsynaptic_Index'].to_numpy(np.int64)
    nsyn = con['Connectivity'].to_numpy(np.float64)
    wsign = con['Excitatory x Connectivity'].to_numpy(np.float64)
    del con
    unplaced = np.flatnonzero(~np.isfinite(xyz).all(1))
    if len(unplaced):
        sel = np.isin(pre, unplaced) | np.isin(post, unplaced)
        sp, so, sw = pre[sel], post[sel], nsyn[sel]
        for i in unplaced:
            m_out, m_in = sp == i, so == i
            partners = np.concatenate([so[m_out], sp[m_in]])
            w = np.concatenate([sw[m_out], sw[m_in]])
            ok = np.isfinite(xyz[partners]).all(1)
            if ok.any():
                xyz[i] = np.average(xyz[partners[ok]], axis=0, weights=w[ok]) + rng.normal(0, JIT, 3)
            else:
                xyz[i] = xyz[rng.choice(np.flatnonzero(valid))] + rng.normal(0, JIT, 3)
            flags[i] |= 2
    placed_by_class = int((flags & 1).astype(bool).sum())
    placed_by_partners = int((flags & 2).astype(bool).sum())
    log(f'  placed near same-class neurons: {placed_by_class}; placed at partner centroid: {placed_by_partners}')
    assert np.isfinite(xyz).all()

    # categorical schemes
    sup_idx = np.array([SUPER_CLASSES.index(s) if s in SUPER_CLASSES else SUPER_CLASSES.index('unknown')
                        for s in sup], np.uint8)
    cell_classes = ['(none)'] + sorted(set(cls) - {''})
    cls_idx = np.array([cell_classes.index(c) if c else 0 for c in cls], np.uint8)
    nt = ann['top_nt'].fillna('unknown').to_numpy(object)
    nt_idx = np.array([NTS.index(x) if x in NTS else NTS.index('unknown') for x in nt], np.uint8)
    cell_types = [''] + sorted(set(ctype) - {''})
    ct_lookup = {c: k for k, c in enumerate(cell_types)}
    ct_idx = np.array([ct_lookup[c] for c in ctype], np.uint16)

    xyz.astype('<f4').tofile(a.out / 'neurons_pos.bin')
    np.stack([sup_idx, cls_idx, nt_idx, flags], 1).astype(np.uint8).tofile(a.out / 'neurons_meta.bin')
    ct_idx.astype('<u2').tofile(a.out / 'neurons_type.bin')
    ids.astype('<u8').tofile(a.out / 'root_ids.bin')

    # ---------------------------------------------------------------- meshes
    log('[3/6] brain meshes')
    import fast_simplification
    verts = to_view(shell.vertices)
    faces = np.asarray(shell.faces)
    red = max(0.0, 1.0 - a.shell_faces / len(faces))
    if red > 0:
        verts, faces = fast_simplification.simplify(verts.astype(np.float32), faces, target_reduction=red)
    shell_m = trimesh.Trimesh(verts, faces, process=True)
    trimesh.repair.fix_normals(shell_m)
    scene = trimesh.Scene()
    scene.add_geometry(shell_m, node_name='shell', geom_name='shell')
    neuropils = []
    with zipfile.ZipFile(np_zip) as z:
        for name in sorted(n for n in z.namelist() if n.endswith('.ply') and not n.startswith('__MACOSX')):
            m = trimesh.load(io.BytesIO(z.read(name)), file_type='ply', process=False)
            m = trimesh.Trimesh(to_view(m.vertices), np.asarray(m.faces), process=True)
            trimesh.repair.fix_normals(m)
            npn = Path(name).stem
            grp = next(k for k, (_, _, _, rx) in enumerate(NEUROPIL_GROUPS) if re.match(rx, npn))
            scene.add_geometry(m, node_name=f'np_{npn}', geom_name=f'np_{npn}')
            neuropils.append(dict(name=npn, group=grp, faces=int(len(m.faces))))
    glb = trimesh.exchange.gltf.export_glb(scene, include_normals=True)
    (a.out / 'brain.glb').write_bytes(glb)
    log(f'  shell {len(shell.faces)} -> {len(shell_m.faces)} faces; {len(neuropils)} neuropils; '
        f'brain.glb {len(glb) / 1e6:.2f} MB')

    # ---------------------------------------------------------------- edges
    log('[4/6] edges')
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    fly2i = {f: i for i, f in enumerate(ids)}
    sugar = stim_ids(ROOT / 'exp01_sugar.py', 'sugar=')
    bitter = stim_ids(ROOT / 'analyze_exp02.py', 'BITTER = [')
    sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))
    import stim_groups  # Shiu et al. 2024 figures.ipynb: JON lists, aDN1 / aDN2 root IDs
    jon = stim_groups.repo_group('JON_all')
    adn = [stim_groups.NAMED['aDN1'], stim_groups.NAMED['aDN2']]
    mn9 = fly2i[MN9]
    G = csr_matrix((np.ones(len(pre), np.float32), (pre, post)), shape=(N, N))
    d_to = dijkstra(G.T.tocsr(), directed=True, indices=mn9, unweighted=True)   # hops from v to MN9
    edge_flags = np.zeros(len(pre), np.uint8)
    paths = {}
    for bit, name, group in ((2, 'sugar', sugar), (4, 'bitter', bitter)):
        src = [fly2i[x] for x in group]
        d_from = dijkstra(G, directed=True, indices=src, unweighted=True, min_only=True)
        D = d_from[mn9]
        if not np.isfinite(D):
            log(f'  {name}: MN9 unreachable'); continue
        on = (d_from[pre] + 1 + d_to[post]) == D
        edge_flags[on] |= bit
        paths[name] = dict(hops=int(D), edges=int(on.sum()), neurons=int(len(np.union1d(pre[on], post[on]))))
        log(f'  {name} -> MN9: {int(D)} hops, {on.sum()} edges on shortest paths')
    # JO neurons -> aDN1/aDN2 (antennal grooming), flag 8
    d_from = dijkstra(G, directed=True, indices=[fly2i[x] for x in jon], unweighted=True, min_only=True)
    for tgt in adn:
        d_t = dijkstra(G.T.tocsr(), directed=True, indices=fly2i[tgt], unweighted=True)
        D = d_from[fly2i[tgt]]
        on = (d_from[pre] + 1 + d_t[post]) == D
        edge_flags[on] |= 8
        paths.setdefault('jo', dict(hops={}, edges=0))['hops'][str(tgt)] = int(D)
    paths['jo']['edges'] = int(((edge_flags & 8) > 0).sum())
    log(f"  JO -> aDN1/aDN2: hops {paths['jo']['hops']}, {paths['jo']['edges']} edges on shortest paths")
    top = np.argpartition(-nsyn, a.top_edges)[:a.top_edges] if a.top_edges < len(nsyn) else np.arange(len(nsyn))
    edge_flags[top] |= 1
    min_top = float(nsyn[top].min())
    sel = np.flatnonzero(edge_flags)
    is_path = (edge_flags[sel] & 14) > 0
    order = np.lexsort((-nsyn[sel], ~is_path))  # path edges first, then by synapse count
    sel = sel[order]
    E = np.stack([pre[sel], post[sel], wsign[sel], edge_flags[sel]], 1).astype('<f4')
    E.tofile(a.out / 'edges.bin')
    n_path = int(is_path.sum())
    log(f'  edges.bin: {len(E)} edges ({n_path} path, top-N min synapse count {min_top:.0f})')

    # ---------------------------------------------------------------- key neurons
    log('[5/6] key neurons')
    key = [dict(name='Sugar GRNs', role='stimulus', color='#fde047', indices=[fly2i[x] for x in sugar]),
           dict(name='Bitter GRNs', role='stimulus', color='#a78bfa', indices=[fly2i[x] for x in bitter]),
           dict(name='MN9 (proboscis motor neuron)', role='target', color='#ff3b30', indices=[mn9]),
           dict(name='JO neurons (antenna)', role='stimulus', color='#5eead4', indices=[fly2i[x] for x in jon])]
    # descending neurons read by the brain -> body decoder (viz/embodied/decoder_neurons.csv, built by decoder_ids.py)
    dec_csv = ROOT / 'viz' / 'embodied' / 'decoder_neurons.csv'
    if dec_csv.exists():
        dec = pd.read_csv(dec_csv, dtype={'root_630': 'int64'})
        dec = dec[dec.in_model & (dec.channel != 'proboscis')]
        names = {'walk_forward': 'P9/DNp09 (walk)', 'walk_backward': 'MDN (backward)', 'turn': 'DNa01/02 (steer)',
                 'groom': 'aDN1/aDN2 (groom)'}
        for ch, g in dec.groupby('channel', sort=False):
            key.append(dict(name=names.get(ch, ch), role='descending', color='#fb923c',
                            indices=[fly2i[int(r)] for r in g.root_630]))
    else:
        log('  (no viz/embodied/decoder_neurons.csv: no descending-neuron labels)')
    for k in key:
        k['root_ids'] = [str(ids[i]) for i in k['indices']]

    # ---------------------------------------------------------------- meta
    log('[6/6] meta.json')
    lo_v, hi_v = xyz.min(0), xyz.max(0)
    meta = dict(
        version=1, n_neurons=N, n_edges=int(len(E)), n_path_edges=n_path, top_edges=a.top_edges,
        top_edges_min_synapses=min_top, synaptic_delay_ms=1.8,
        units='µm', axes='X = FlyWire x (towards fly right), Y = dorsal, Z = anterior; origin = centre of brain mesh bbox',
        center_nm=center_nm.round(1).tolist(), bounds=[lo_v.round(2).tolist(), hi_v.round(2).tolist()],
        brain_bounds=[np.minimum(to_view(lo_nm), to_view(hi_nm)).round(2).tolist(),
                      np.maximum(to_view(lo_nm), to_view(hi_nm)).round(2).tolist()],
        super_classes=SUPER_CLASSES, super_colors=[SUPER_COLORS[s] for s in SUPER_CLASSES],
        super_counts=[int((sup_idx == k).sum()) for k in range(len(SUPER_CLASSES))],
        cell_classes=cell_classes, cell_class_colors=palette(cell_classes, {'(none)': '#6b7280'}),
        nts=NTS, nt_colors=[NT_COLORS[x] for x in NTS],
        cell_types=cell_types,
        placement=dict(annotated=int(annotated.sum()), soma=int(use_soma.sum()), pos_point=int(use_pos.sum()),
                       placed_by_class=placed_by_class, placed_by_partners=placed_by_partners,
                       match_rate=float(annotated.mean())),
        paths_to_mn9=paths,
        neuropil_groups=[dict(name=n, color=c, visible=v) for n, c, v, _ in NEUROPIL_GROUPS],
        neuropils=neuropils,
        key_neurons=key,
        sources=dict(
            annotations=f'flyconnectome/flywire_annotations@{ANNOT_COMMIT[:7]} Supplemental_file1_annotations.tsv '
                        '(FlyWire materialization 630; Schlegel et al. 2024, Dorkenwald et al. 2024)',
            model='philshiu/Drosophila_brain_model (Shiu et al. 2024), FlyWire snapshot 630',
            brain_mesh='navis-flybrains 0.6.3 FLYWIRE_whole_brain.ply',
            neuropils='fafbseg 3.2.3 JFRC2NP.surf.fw (JFRC2 neuropils in FlyWire space)'),
    )
    (a.out / 'meta.json').write_text(json.dumps(meta, separators=(',', ':')))
    log(f'done in {time.time() - t0:.0f} s -> {a.out}')


if __name__ == '__main__':
    main()
