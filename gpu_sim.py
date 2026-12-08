"""Run Shiu-model experiments on your own NVIDIA GPU with brian2cuda (replaces the old Colab workflow).

The network is compiled once, then the compiled program is rerun for every trial,
so each trial is an independent random realisation of the Poisson input.

Two protocols:
  * constant stimulus (like model.run_exp):  stimulus on for the whole --t-total
  * persistence (like persist_sim.py):       stimulus on for --t-on ms, then off until --t-total

usage:
  python gpu_sim.py <exp_name> --ids1 ID,ID,... [--rate1 HZ] [--ids2 ID,... --rate2 HZ]
                    [--n-run N] [--t-total MS] [--t-on MS] [--rewire-seed S] [--unsigned]
                    [--device cuda|cpp] [--out DIR]

Writes <out>/<exp_name>.parquet with columns (t, trial, flywire_id, exp_name), the same format
as model.run_exp and persist_sim.py. Use --device cpp to run the same code on CPU without a GPU.
"""
import argparse, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'Drosophila_brain_model')
COMP = os.path.join(MODEL_DIR, '2023_03_23_completeness_630_final.csv')
CON = os.path.join(MODEL_DIR, '2023_03_23_connectivity_630_final.parquet')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('exp_name')
ap.add_argument('--ids1', required=True, help='comma-separated FlyWire IDs stimulated at --rate1')
ap.add_argument('--rate1', type=float, default=150.0, help='Poisson rate for --ids1 in Hz (default 150)')
ap.add_argument('--ids2', default='', help='comma-separated FlyWire IDs stimulated at --rate2')
ap.add_argument('--rate2', type=float, default=0.0, help='Poisson rate for --ids2 in Hz')
ap.add_argument('--n-run', type=int, default=30, help='number of trials (default 30)')
ap.add_argument('--t-total', type=float, default=1000.0, help='simulated time per trial in ms (default 1000)')
ap.add_argument('--t-on', type=float, default=None, help='switch the stimulus off after this many ms (default: never)')
ap.add_argument('--rewire-seed', type=int, default=0, help='0 = real connectome; >0 = shuffle postsynaptic targets with this seed')
ap.add_argument('--unsigned', action='store_true', help='make all synapses excitatory')
ap.add_argument('--device', choices=['cuda', 'cpp'], default='cuda', help='cuda = NVIDIA GPU (default), cpp = CPU')
ap.add_argument('--out', default=os.path.join(HERE, 'results'), help='output folder (default results/)')
a = ap.parse_args()
t_on = a.t_total if a.t_on is None else a.t_on
if not 0 < t_on <= a.t_total:
    ap.error('--t-on must be > 0 and <= --t-total')

import numpy as np, pandas as pd
from brian2 import set_device, device, Network, ms, Hz

build_dir = os.path.join(HERE, 'build', a.exp_name)
if a.device == 'cuda':
    import brian2cuda  # noqa: F401  registers the cuda_standalone device
    set_device('cuda_standalone', build_on_run=False)
else:
    set_device('cpp_standalone', build_on_run=False)

sys.path.insert(0, MODEL_DIR)
import model as M

con_path = CON
if a.rewire_seed or a.unsigned:
    df = pd.read_parquet(CON)
    if a.unsigned:
        df['Excitatory x Connectivity'] = df['Excitatory x Connectivity'].abs()
    if a.rewire_seed:  # keeps every neuron's in/out degree; weights and signs stay with the presynaptic neuron
        df['Postsynaptic_Index'] = np.random.default_rng(a.rewire_seed).permutation(df['Postsynaptic_Index'].values)
    con_path = os.path.join(tempfile.gettempdir(), f'dquest_con_rw{a.rewire_seed}_u{int(a.unsigned)}.parquet')
    df.to_parquet(con_path)

comp = pd.read_csv(COMP, index_col=0)
fly2i = {f: i for i, f in enumerate(comp.index)}
i2fly = dict(enumerate(comp.index))
ids = lambda s: [fly2i[int(x)] for x in s.split(',') if x]
exc, exc2 = ids(a.ids1), ids(a.ids2)

P = dict(M.default_params)
P['r_poi'] = a.rate1 * Hz
P['r_poi2'] = a.rate2 * Hz
neu, syn, mon = M.create_model(COMP, con_path, P)
poi, neu = M.poi(neu, exc, exc2, P)
net = Network(neu, syn, mon, *poi)
net.run(t_on * ms)
if t_on < a.t_total:
    net.remove(*poi)
    net.run((a.t_total - t_on) * ms)

t0 = time.time()
device.build(directory=build_dir, run=False)
print(f'built for {a.device} in {time.time() - t0:.0f} s', flush=True)

rows = []
for k in range(a.n_run):
    t = time.time()
    device.run(results_directory=f'results_{k}')
    for i, ts in mon.spike_trains().items():
        rows.extend((float(x), k, i2fly[i]) for x in np.asarray(ts / ms) / 1000)
    print(f'trial {k + 1}/{a.n_run} {time.time() - t:.1f} s', flush=True)

os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, f'{a.exp_name}.parquet')
pd.DataFrame(rows, columns=['t', 'trial', 'flywire_id']).assign(exp_name=a.exp_name).to_parquet(path)
print('JOB', a.exp_name, round(time.time() - t0), 's ->', path, flush=True)
