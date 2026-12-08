import os, sys, re, warnings, json
warnings.filterwarnings('ignore')
os.chdir(os.path.expanduser('~/dquest-brain/Drosophila_brain_model')); sys.path.insert(0, '.')
import numpy as np, pandas as pd
from collections import deque
R = '../results'
MN9 = 720575940660219265
src = open('../exp01_sugar.py').read()
SUGAR = [int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0])]
BITTER = [720575940621778381,720575940602353632,720575940617094208,720575940619197093,720575940626287336,720575940618600651,720575940627692048,720575940630195909,720575940646212996,720575940610483162,720575940645743412,720575940627578156,720575940622298631,720575940621008895,720575940629146711,720575940610259370,720575940610481370,720575940619028208,720575940614281266,720575940613061118,720575940604027168]

# merge bitter shards with trial offsets
parts = []
for k, a in enumerate([1, 2, 3]):
    d = pd.read_parquet(f'{R}/bitter_a{a}.parquet'); d['trial'] = d['trial'] + 10 * k; parts.append(d)
bit = pd.concat(parts); bit['exp_name'] = 'bitter_n30'; bit.to_parquet(f'{R}/bitter_n30.parquet')
sug = pd.read_parquet(f'{R}/sugar_n30.parquet')
assert bit.trial.nunique() == 30, bit.trial.nunique()

def rates(df):
    n = df.trial.nunique()
    per = df.groupby(['flywire_id', 'trial']).size().unstack(fill_value=0).reindex(columns=range(n), fill_value=0)
    return per.mean(1), per.std(1)
rs, ss = rates(sug); rb, sb = rates(bit)

con = pd.read_parquet('2023_03_23_connectivity_630_final.parquet')
pre, post = con.columns[0], con.columns[1]
adj = con.groupby(pre)[post].apply(list).to_dict()
NTOT = pd.read_csv('2023_03_23_completeness_630_final.csv').shape[0]
def hops(seeds):
    d = {s: 0 for s in seeds}; q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d
hs, hb = hops(SUGAR), hops(BITTER)

def summ(r, inp, h, name):
    dn = r.drop(inp, errors='ignore'); dn = dn[dn > 0]
    hh = pd.Series({i: h.get(i, -1) for i in dn.index})
    act10 = dn[dn >= 10]
    return dict(name=name, active=int(len(dn)), act10=int(len(act10)), pct_brain=round(100 * len(dn) / NTOT, 3),
                hop_dist={int(k): int(v) for k, v in hh.value_counts().sort_index().items()},
                hop_dist10={int(k): int(v) for k, v in hh[act10.index].value_counts().sort_index().items()},
                mean_hop10=round(float(hh[act10.index].mean()), 2), max_hop=int(hh.max()),
                mn9=round(float(r.get(MN9, 0)), 1), total_rate=round(float(dn.sum()), 0))
S, B = summ(rs, SUGAR, hs, 'sugar'), summ(rb, BITTER, hb, 'bitter')
ds, db = set(rs.drop(SUGAR, errors='ignore').index), set(rb.drop(BITTER, errors='ignore').index)
ds10 = set(rs.drop(SUGAR, errors='ignore')[lambda x: x >= 10].index); db10 = set(rb.drop(BITTER, errors='ignore')[lambda x: x >= 10].index)
ov = dict(both=len(ds & db), sugar_only=len(ds - db), bitter_only=len(db - ds), both10=len(ds10 & db10),
          jaccard=round(len(ds & db) / len(ds | db), 3))
out = dict(sugar=S, bitter=B, overlap=ov, n_total_neurons=NTOT)
json.dump(out, open(f'{R}/exp02_summary.json', 'w'), indent=1, ensure_ascii=False)
pd.concat([rs.rename('sugar'), ss.rename('sugar_sd'), rb.rename('bitter'), sb.rename('bitter_sd')], axis=1).fillna(0).to_csv(f'{R}/exp02_rates.csv')
print(json.dumps(out, indent=1, ensure_ascii=False))
