"""Generic connectome LIF sim (Shiu 2024 params) for small connectomes (worm, larva).
Builds edge list per species -> runs real + rewired, signed (if known) / unsigned.
Protocol = exp4: Poisson 200Hz on input neurons 0-500ms, off, record to 1000ms, 10 trials.
Out: results/species/<species>_<cond>.parquet  (t, trial, nid)
"""
import os, sys, glob, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser('~/dquest-brain/Drosophila_brain_model'))
OUT = os.path.expanduser('~/dquest-brain/results/species'); os.makedirs(OUT, exist_ok=True)
SP = os.path.expanduser('~/dquest-brain/species')

def worm():
    from cect.readers.Cook2019HermReader import get_instance
    c = get_instance(); cells, conns = c.read_data()
    ch = [k for k in conns if k.syntype == 'Chemical']
    names = sorted({k.pre_cell for k in ch} | {k.post_cell for k in ch})
    idx = {n: i for i, n in enumerate(names)}
    # GABAergic neurons (Gendrel et al. 2016 / WormAtlas): inhibitory
    gaba = set([f'DD{i}' for i in range(1, 7)] + [f'VD{i}' for i in range(1, 14)] + ['RMEL', 'RMER', 'RMED', 'RMEV', 'AVL', 'DVB', 'RIS'])
    pre = np.array([idx[k.pre_cell] for k in ch]); post = np.array([idx[k.post_cell] for k in ch])
    w = np.array([float(k.number) for k in ch]); sign = np.array([-1.0 if k.pre_cell in gaba else 1.0 for k in ch])
    amph = ['ADF', 'ADL', 'ASE', 'ASG', 'ASH', 'ASI', 'ASJ', 'ASK', 'AWA', 'AWB', 'AWC']
    inp = [idx[n] for n in names if any(n.startswith(a) and len(n) == 4 and n[3] in 'LR' for a in amph)]
    return names, pre, post, w, sign, inp, True

def larva():
    D = f'{SP}/larva/Supplementary-Data-S1'
    m = pd.read_csv(f'{D}/all-all_connectivity_matrix.csv', index_col=0)
    m.columns = m.columns.astype(int); m.index = m.index.astype(int)
    names = list(m.index); idx = {n: i for i, n in enumerate(names)}
    A = m.values; pre, post = np.nonzero(A); w = A[pre, post].astype(float)
    ann = pd.read_csv(f'{D}/annotations.csv')
    g = ann[(ann.celltype == 'sensory') & (ann.additional_annotations.str.contains('gustatory-external', na=False))]
    ids = set()
    for c in ['left_id', 'right_id']:
        ids |= set(int(x) for x in g[c] if str(x).isdigit())
    inp = [idx[i] for i in ids if i in idx]
    return names, pre, post, w, np.ones_like(w), inp, False

def run(species, names, pre, post, w, sign, inp, seed, signed, n=10, rate=200, t_on=500, t_tot=1000):
    from brian2 import NeuronGroup, Synapses, SpikeMonitor, PoissonInput, Network, ms, mV, Hz, prefs, start_scope
    from model import default_params as P
    rng = np.random.default_rng(seed)
    po = rng.permutation(post) if seed else post
    W = w * (sign if signed else 1.0)
    res = []
    for k in range(n):
        start_scope()
        neu = NeuronGroup(len(names), model=P['eqs'], method='linear', threshold=P['eq_th'], reset=P['eq_rst'], refractory='rfc', namespace=P)
        neu.v = P['v_0']; neu.g = 0; neu.rfc = P['t_rfc']
        syn = Synapses(neu, neu, 'w : volt', on_pre='g += w', delay=P['t_dly'])
        syn.connect(i=pre, j=po); syn.w = W * P['w_syn']
        mon = SpikeMonitor(neu)
        pois = []
        for i in inp:
            pois.append(PoissonInput(target=neu[i:i+1], target_var='v', N=1, rate=rate * Hz, weight=P['w_syn'] * P['f_poi']))
            neu[i].rfc = 0 * ms
        net = Network(neu, syn, mon, *pois); net.run(t_on * ms); net.remove(*pois); net.run((t_tot - t_on) * ms)
        for i, ts in mon.spike_trains().items():
            for t in ts: res.append((float(t / ms) / 1000, k, int(i)))
    cond = f"{'signed' if signed else 'unsigned'}_{'real' if not seed else f'rw{seed}'}"
    df = pd.DataFrame(res, columns=['t', 'trial', 'nid']); df.to_parquet(f'{OUT}/{species}_{cond}.parquet')
    return cond, len(df)

if __name__ == '__main__':
    from brian2 import prefs; prefs.codegen.target = 'numpy'
    for sp, fn in [('worm', worm), ('larva', larva)]:
        names, pre, post, w, sign, inp, has_sign = fn()
        meta = dict(n_neurons=len(names), n_edges=int(len(pre)), n_synapses=float(w.sum()), n_input=len(inp), has_sign=has_sign,
                    n_inhib_edges=int((sign < 0).sum()))
        json.dump(meta, open(f'{OUT}/{sp}_meta.json', 'w')); print(sp, meta, flush=True)
        for signed in ([True, False] if has_sign else [False]):
            for seed in [0, 1, 2, 3]:
                t = time.time(); c, ns = run(sp, names, pre, post, w, sign, inp, seed, signed)
                print(sp, c, 'spikes', ns, round(time.time() - t), 's', flush=True)
