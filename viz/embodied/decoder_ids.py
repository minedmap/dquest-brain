#!/usr/bin/env python
"""Look up the FlyWire 630 root IDs of the cell types used by the brain -> body decoder.

Authority: FlyWire's own `cell_type` column of the 783 annotation release (flyconnectome/flywire_annotations,
Schlegel et al. 2024), mapped to materialization 630 through the annotation's `supervoxel_id` (a supervoxel belongs
to the same neuron in both materializations; the 630-era dump lists the 630 root ID for the same supervoxel).
`hemibrain_type` is reported next to it, and disagreements between the two naming systems are flagged, not resolved
by guessing. Cell types that are not found are listed as missing.

Writes viz/embodied/decoder_neurons.csv and decoder_neurons.md (with mean firing rates per experiment if the spike
parquets in results/ exist). Run with the main .venv:  .venv/bin/python viz/embodied/decoder_ids.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'viz'))
from prepare_assets import ANNOT, download  # noqa: E402  (same pinned 630-era dump)

ANNOT_783_COMMIT = 'a83b2776d60d5764cef36b927f5f9679c16c47a2'
ANNOT_783 = dict(
    url=f'https://raw.githubusercontent.com/flyconnectome/flywire_annotations/{ANNOT_783_COMMIT}/supplemental_files/'
        'Supplemental_file1_neuron_annotations.tsv',
    path=ROOT / 'viz' / 'data' / 'raw' / 'flywire_annotations_783' / 'Supplemental_file1_neuron_annotations.tsv',
    sha256='b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd')
COMP = ROOT / 'Drosophila_brain_model' / '2023_03_23_completeness_630_final.csv'
OUT = Path(__file__).resolve().parent
MN9 = 720575940660219265

# channel, FlyWire cell_type(s) (783 `cell_type`), literature name, reference
CHANNELS = [
    ('proboscis', ['__MN9__'], 'MN9', 'Shiu et al. 2024 (root ID given there; FlyWire type of that neuron shown)'),
    ('walk_forward', ['DNp09'], 'P9 (DNp09)', 'Bidaye et al. 2020 (P9 drives forward walking with ipsilateral turning)'),
    ('walk_forward', ['oDN1'], 'oDN1', 'Bidaye et al. 2020 / Sapkal et al. 2024'),
    ('walk_backward', ['MDN'], 'MDN (moonwalker DN)', 'Bidaye et al. 2014; Sen et al. 2017'),
    ('turn', ['DNa01'], 'DNa01', 'Rayshubskiy et al. 2020; Yang et al. 2023 (steering)'),
    ('turn', ['DNa02'], 'DNa02', 'Rayshubskiy et al. 2020 (large rapid turns)'),
    # aDN1/aDN2 are not FlyWire cell-type names; Shiu et al. 2024 identified them by root ID in their notebook
    # (Drosophila_brain_model/figures.ipynb: id_DN1_1, id_DN2_l). Their FlyWire types are DNg62 and DNge078;
    # the same-type neuron on the other side is included.
    ('groom', ['DNg62'], 'aDN1 (antennal grooming DN)', 'Hampel et al. 2015; FlyWire ID from Shiu et al. 2024 figures.ipynb'),
    ('groom', ['DNge078'], 'aDN2 (antennal grooming DN)', 'Hampel et al. 2015; FlyWire ID from Shiu et al. 2024 figures.ipynb'),
    ('groom', ['aDN3'], 'aDN3', 'Hampel et al. 2015 (no FlyWire type, not in Shiu et al. notebook)'),
]
SHIU_NAMED = {'DNg62': 720575940616185531, 'DNge078': 720575940629806974}  # figures.ipynb id_DN1_1, id_DN2_l
EXPERIMENTS = {'sugar_n30': 'results/sugar_n30.parquet', 'bitter_n30': 'results/bitter_n30.parquet',
               'persist_real': 'results/p4_real/persist_real.parquet', 'unsigned_r0': 'results/adu_r0.parquet',
               'JON_all_220': 'viz/embodied/out/lif_JON_all_220.parquet'}


def main():
    download(ANNOT['url'], ANNOT['path'], ANNOT['sha256'])
    download(ANNOT_783['url'], ANNOT_783['path'], ANNOT_783['sha256'])
    a6 = pd.read_csv(ANNOT['path'], sep='\t', low_memory=False)
    a7 = pd.read_csv(ANNOT_783['path'], sep='\t', low_memory=False)
    model_ids = pd.read_csv(COMP, index_col=0).index.to_numpy(np.int64)
    idx_of = pd.Series(np.arange(len(model_ids)), index=model_ids)
    # exact int64 lookup (a float detour would corrupt 18-digit IDs)
    sv2r630 = dict(zip(a6['supervoxel_id'].to_numpy(np.int64).tolist(), a6['root_id'].to_numpy(np.int64).tolist()))
    a7['root_630'] = pd.Series([sv2r630.get(v) for v in a7['supervoxel_id'].to_numpy(np.int64).tolist()],
                               index=a7.index, dtype=object)

    rows, missing = [], []
    for ch, types, lit, ref in CHANNELS:
        if types == ['__MN9__']:
            r6 = a6[a6.root_id == MN9].iloc[0]
            r7 = a7[a7.root_630 == MN9]
            rows.append(dict(channel=ch, literature=lit, flywire_cell_type=r7.cell_type.iloc[0] if len(r7) else r6.cell_type,
                             hemibrain_type=(r7.hemibrain_type.iloc[0] if len(r7) else r6.hemibrain_type), side=r6.side,
                             root_783=int(r7.root_id.iloc[0]) if len(r7) else None, root_630=MN9, reference=ref))
            continue
        hit = a7[a7.cell_type.isin(types)]
        if hit.empty:
            missing.append(dict(channel=ch, literature=lit, searched=','.join(types), reference=ref))
            continue
        for _, r in hit.sort_values(['cell_type', 'side']).iterrows():
            rows.append(dict(channel=ch, literature=lit, flywire_cell_type=r.cell_type, hemibrain_type=r.hemibrain_type,
                             side=r.side, root_783=int(r.root_id),
                             root_630=r.root_630, reference=ref))
    df = pd.DataFrame(rows)
    df['root_630'] = df['root_630'].astype(object)
    for t, rid in SHIU_NAMED.items():
        assert rid in set(df[df.flywire_cell_type == t].root_630), f'Shiu ID {rid} is not FlyWire {t}'
    model_set = set(model_ids.tolist())
    df['in_model'] = [x in model_set for x in df.root_630]
    df['model_index'] = [int(idx_of[x]) if ok else -1 for x, ok in zip(df.root_630, df.in_model)]
    # naming conflicts: same hemibrain type under another FlyWire cell type (reported, not merged)
    conflicts = []
    for t in ['DNa01', 'DNa02', 'DNp09', 'MDN']:
        other = a7[(a7.hemibrain_type == t) & (a7.cell_type != t)]
        for _, r in other.iterrows():
            conflicts.append(f'hemibrain_type {t} is FlyWire cell_type {r.cell_type} (783 root {r.root_id}); not used')
    # mean rates (Hz) per experiment, all trials
    for name, rel in EXPERIMENTS.items():
        p = ROOT / rel
        if not p.exists():
            continue
        s = pd.read_parquet(p, columns=['t', 'trial', 'flywire_id'])
        n_tr = s.trial.nunique()
        cnt = s[s.flywire_id.isin([x for x in df.root_630 if x is not None])].groupby('flywire_id').size()
        t_s = 1.0  # all experiments here are 1 s trials
        df[f'rate_{name}_Hz'] = [round(cnt.get(x, 0) / n_tr / t_s, 1) for x in df.root_630]
    df.to_csv(OUT / 'decoder_neurons.csv', index=False)

    md = ['# Decoder neurons (FlyWire 630 root IDs)', '',
          'Generated by `viz/embodied/decoder_ids.py`. FlyWire `cell_type` (783 release) mapped to 630 by supervoxel.', '',
          df.drop(columns=['reference']).to_markdown(index=False), '', '## Not found (not guessed)', '']
    md += [f'- **{m["literature"]}** ({m["channel"]}): no FlyWire cell_type {m["searched"]} - {m["reference"]}'
           for m in missing] or ['- none']
    md += ['', '## Naming conflicts (reported, not used)', ''] + [f'- {c}' for c in conflicts] + ['', '## References', '']
    md += sorted({f'- {lit}: {ref}' for _, types, lit, ref in CHANNELS})
    (OUT / 'decoder_neurons.md').write_text('\n'.join(md) + '\n')
    print(df.drop(columns=['reference', 'root_783']).to_string(index=False))
    print('missing:', [m['literature'] for m in missing])
    print('\n'.join(conflicts))


if __name__ == '__main__':
    main()
