"""H2b: main neuropil per model neuron = neuropil with the most synapses (pre + post counts, FlyWire 783 per-neuron
tables, Zenodo 10676866), mapped to the 630 model by supervoxel (viz/embodied/stim_groups.annotations)."""
from __future__ import annotations

import pandas as pd

from ..common import OUT, ROOT

Z = ROOT / 'viz/data/raw/zenodo_10676866'
CACHE = OUT / 'cache' / 'main_neuropil_630.parquet'


FILES = {'per_neuron_neuropil_count_pre_783.feather': '90fcdb42c1ba05ed92820840fa1e6ba0',
         'per_neuron_neuropil_count_post_783.feather': 'bb5999f10920ade803d9f37097a43a56'}


def fetch():
    """Download the two FlyWire 783 per-neuron neuropil tables (Zenodo 10676866, ~250 MB) once; md5-checked."""
    import hashlib
    import urllib.request
    Z.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        f = Z / name
        if f.exists():
            continue
        url = f'https://zenodo.org/api/records/10676866/files/{name}/content'
        tmp = f.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        h = hashlib.md5(tmp.read_bytes()).hexdigest()
        if h != md5:
            tmp.unlink()
            raise RuntimeError(f'{name}: md5 {h} != {md5}')
        tmp.replace(f)


def main_neuropil_table() -> pd.DataFrame:
    """Columns: root_630, root_783, main_neuropil, n_syn_main, n_syn_total. Cached (derived from the two feathers)."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    fetch()
    # 630 root -> 783 root through the shared supervoxel (same rule as stim_groups.annotations), but read as exact
    # int64: annotations() returns root_783 as float64 (NaNs), which corrupts 18-digit IDs (...265 -> ...264)
    import stim_groups as G
    a6 = pd.read_csv(G.A630, sep='\t', usecols=['supervoxel_id', 'root_id'], dtype='int64').drop_duplicates('root_id')
    a7 = pd.read_csv(G.A783, sep='\t', usecols=['supervoxel_id', 'root_id'], dtype='int64')
    sv = a6.rename(columns={'root_id': 'root_630'}).merge(a7.rename(columns={'root_id': 'root_783'}), on='supervoxel_id')
    model = set(G.model_ids().tolist())
    ann = sv[sv.root_630.isin(model)].drop_duplicates('root_630')[['root_630', 'root_783']]
    keep = set(ann.root_783.tolist())
    parts = []
    for f in ['per_neuron_neuropil_count_pre_783.feather', 'per_neuron_neuropil_count_post_783.feather']:
        d = pd.read_feather(Z / f)
        idc = [c for c in d.columns if c.endswith('root_id')][0]
        d = d[d[idc].isin(keep)].rename(columns={idc: 'root_783'})[['root_783', 'neuropil', 'count']]
        parts.append(d)
    c = pd.concat(parts).groupby(['root_783', 'neuropil'], as_index=False)['count'].sum()
    tot = c.groupby('root_783')['count'].sum().rename('n_syn_total')
    top = c.sort_values(['root_783', 'count', 'neuropil'], ascending=[True, False, True]).drop_duplicates('root_783')
    top = top.rename(columns={'neuropil': 'main_neuropil', 'count': 'n_syn_main'}).merge(tot, on='root_783')
    out = ann.merge(top, on='root_783', how='left')
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CACHE)
    return out


def integrative_fraction(responding_ids, integrative: list, table: pd.DataFrame) -> dict:
    t = table.set_index('root_630')
    ids = [i for i in responding_ids]
    known = [i for i in ids if i in t.index and isinstance(t.at[i, 'main_neuropil'], str)]
    mains = t.loc[known, 'main_neuropil'] if known else pd.Series(dtype=object)
    integ = mains[mains.isin(integrative)]
    return dict(n_responding=len(ids), n_known=len(known), n_unknown=len(ids) - len(known),
                integrative_n=int(len(integ)), integrative_frac=(len(integ) / len(known)) if known else float('nan'),
                by_neuropil={str(k): int(v) for k, v in mains.value_counts().items()},
                integrative_ids=[int(i) for i in integ.index])
