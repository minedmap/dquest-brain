"""Named stimulus groups (FlyWire 630 root IDs) and named readout neurons, from citable sources only.

* sugar / bitter: the repo's experiment scripts (exp01_sugar.py, analyze_exp02.py).
* JON_CE / JON_F / JON_D_m / JON_all, aDN1, aDN2, aBN1: Shiu et al. 2024, taken verbatim from the authors' notebook
  Drosophila_brain_model/figures.ipynb (Figure 5: neu_JON_CE, neu_JON_F, neu_JON_D_m, id_DN1_1, id_DN2_l, id_aBN1).
  The contralateral partner of each named neuron is the other neuron with the same FlyWire `cell_type` (783 release,
  mapped to 630 by supervoxel), i.e. an annotation lookup, not a guess.
* Annotation-defined groups (by FlyWire cell_type / cell_class) are built in `annotation_group()`.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / 'Drosophila_brain_model' / 'figures.ipynb'
COMP = ROOT / 'Drosophila_brain_model' / '2023_03_23_completeness_630_final.csv'
A630 = ROOT / 'viz/data/raw/flywire_annotations_630/Supplemental_file1_annotations_2ee6c7c.tsv'
A783 = ROOT / 'viz/data/raw/flywire_annotations_783/Supplemental_file1_neuron_annotations.tsv'


def _ids_in(src: str, marker: str) -> list[int]:
    i = src.index(marker)
    return [int(x) for x in re.findall(r'7205759\d+', src[i:src.index(']', i)])]


@lru_cache
def notebook_src() -> str:
    nb = json.loads(NB.read_text())
    return ''.join(''.join(c['source']) + '\n' for c in nb['cells'] if c['cell_type'] == 'code')


@lru_cache
def model_ids() -> np.ndarray:
    return pd.read_csv(COMP, index_col=0).index.to_numpy(np.int64)


@lru_cache
def annotations() -> pd.DataFrame:
    """630-model neurons with 630-dump annotation + FlyWire 783 cell_type (via supervoxel)."""
    a6 = pd.read_csv(A630, sep='\t', low_memory=False).drop_duplicates('root_id')
    a7 = pd.read_csv(A783, sep='\t', low_memory=False)
    sv = dict(zip(a6.supervoxel_id.astype('int64').tolist(), a6.root_id.astype('int64').tolist()))
    # object dtype: a plain list with None would become float64 and corrupt the 18-digit IDs
    a7['root_630'] = pd.Series([sv.get(int(x)) for x in a7.supervoxel_id], index=a7.index, dtype=object)
    a7 = a7.dropna(subset=['root_630']).drop_duplicates('root_630')
    a7['root_630'] = a7['root_630'].astype('int64')
    ids = model_ids()
    df = pd.DataFrame(dict(root_630=ids, idx=np.arange(len(ids))))
    df = df.merge(a6[['root_id', 'super_class', 'cell_class', 'cell_sub_class', 'cell_type', 'hemibrain_type', 'side',
                      'top_nt']].rename(columns={'root_id': 'root_630', 'cell_type': 'type_630'}), on='root_630', how='left')
    df = df.merge(a7[['root_630', 'root_id', 'cell_type', 'cell_sub_class']].rename(
        columns={'root_id': 'root_783', 'cell_type': 'type_783', 'cell_sub_class': 'sub_class_783'}).astype({'root_783': object}),
        on='root_630', how='left')
    # exact nullable integer: a float64 column (NaN for unmatched neurons) would corrupt the 18-digit IDs
    df['root_783'] = pd.array([None if pd.isna(x) else int(x) for x in df['root_783']], dtype='Int64')
    return df.set_index('idx')


def repo_group(name: str) -> list[int]:
    if name == 'sugar':
        src = (ROOT / 'exp01_sugar.py').read_text()
        return [int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0])]
    if name == 'bitter':
        src = (ROOT / 'analyze_exp02.py').read_text()
        return [int(x) for x in re.findall(r'7205759\d+', src.split('BITTER = [')[1].split(']')[0])]
    s = notebook_src()
    if name == 'JON_CE':
        return _ids_in(s, 'neu_JON_CE =')
    if name == 'JON_F':
        return _ids_in(s, 'neu_JON_F =')
    if name == 'JON_D_m':
        return _ids_in(s, 'neu_JON_D_m =')
    if name == 'JON_all':
        return repo_group('JON_CE') + repo_group('JON_F') + repo_group('JON_D_m')
    raise KeyError(name)


NAMED = {  # Shiu et al. 2024 figures.ipynb
    'aDN1': 720575940616185531,   # id_DN1_1
    'aDN2': 720575940629806974,   # id_DN2_l
    'aBN1': 720575940630907434,   # id_aBN1
    'MN9': 720575940660219265,
}


def with_partner(root: int) -> list[int]:
    """The neuron plus all others of the same FlyWire 783 cell_type (its bilateral partner)."""
    a = annotations()
    row = a[a.root_630 == root]
    t = row.type_783.iloc[0] if len(row) else None
    if not isinstance(t, str):
        return [root]
    return [root] + [int(r) for r in a[(a.type_783 == t) & (a.root_630 != root)].root_630]


def annotation_group(column: str, pattern: str, side: str | None = None) -> list[int]:
    """Model neurons whose annotation `column` matches regex `pattern` (optionally one side)."""
    a = annotations()
    sel = a[column].fillna('').astype(str).str.fullmatch(pattern)
    if side:
        sel &= a.side == side
    return a[sel].root_630.astype('int64').tolist()


def to_idx(roots: list[int]) -> list[int]:
    pos = {int(r): i for i, r in enumerate(model_ids())}
    missing = [r for r in roots if r not in pos]
    if missing:
        raise ValueError(f'{len(missing)} root IDs not in the 630 model, e.g. {missing[:3]}')
    return [pos[int(r)] for r in roots]
