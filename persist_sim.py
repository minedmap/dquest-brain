"""Persistence experiment (hypothesis 4): stimulus ON for t_on, then OFF; record spikes to t_total.
argv: exp_name rewire_seed(0=real connectome) n_run rate_hz t_on_ms t_total_ms ids_comma [n_proc]
Rewire = shuffle postsynaptic targets across all synapses (keeps every neuron's in/out degree,
and weights/signs stay with the presynaptic neuron -> Dale's law kept).
Writes <outdir>/<exp_name>.parquet (t, trial, flywire_id, exp_name)
Works locally (cwd = model dir) and on Colab (/content/Drosophila_brain_model).
"""
import os, sys, time
D = '/content/Drosophila_brain_model' if os.path.exists('/content') else os.path.expanduser('~/dquest-brain/Drosophila_brain_model')
OUTDIR = '/content/out' if os.path.exists('/content') else os.path.expanduser('~/dquest-brain/results')
os.chdir(D); sys.path.insert(0, D)
import numpy as np, pandas as pd
from joblib import Parallel, delayed

exp, seed, n, rate, t_on, t_tot = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
ids = [int(x) for x in sys.argv[7].split(',')]
nproc = int(sys.argv[8]) if len(sys.argv) > 8 else -1
UNSIGNED = len(sys.argv) > 9 and sys.argv[9] == 'unsigned'
COMP = './2023_03_23_completeness_630_final.csv'; CON = './2023_03_23_connectivity_630_final.parquet'
os.makedirs(OUTDIR, exist_ok=True)
if seed or UNSIGNED:
    df = pd.read_parquet(CON)
    if UNSIGNED: df['Excitatory x Connectivity'] = df['Excitatory x Connectivity'].abs()
    if seed:
        rng = np.random.default_rng(seed)
        df['Postsynaptic_Index'] = rng.permutation(df['Postsynaptic_Index'].values)
    CON = f'/tmp/con_rewire_{seed}_{int(UNSIGNED)}.parquet'; df.to_parquet(CON)
    print('rewired seed', seed, 'unsigned', UNSIGNED, 'self-loops', int((df.Presynaptic_Index == df.Postsynaptic_Index).sum()), flush=True)

comp = pd.read_csv(COMP, index_col=0)
fly2i = {f: i for i, f in enumerate(comp.index)}; i2fly = {i: f for f, i in fly2i.items()}
exc = [fly2i[i] for i in ids]

def trial(k):
    from brian2 import Network, ms, Hz, prefs
    import model as M
    P = dict(M.default_params); P['r_poi'] = rate * Hz
    neu, syn, mon = M.create_model(COMP, CON, P)
    poi, neu = M.poi(neu, exc, [], P)
    net = Network(neu, syn, mon, *poi)
    net.run(t_on * ms)
    net.remove(*poi)
    net.run((t_tot - t_on) * ms)
    return {i: np.asarray(v / ms) / 1000 for i, v in mon.spike_trains().items() if len(v)}

t0 = time.time()
res = Parallel(n_jobs=nproc)(delayed(trial)(k) for k in range(n))
rows = [(t, k, i2fly[i]) for k, r in enumerate(res) for i, ts in r.items() for t in ts]
pd.DataFrame(rows, columns=['t', 'trial', 'flywire_id']).assign(exp_name=exp).to_parquet(f'{OUTDIR}/{exp}.parquet')
print('JOB', exp, round(time.time() - t0), 's', flush=True)
