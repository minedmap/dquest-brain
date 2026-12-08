"""Colab worker: run Shiu Drosophila LIF model experiment.
argv: exp_name n_run r_poi_hz ids_comma [r_poi2_hz ids2_comma]
Writes /content/out/<exp_name>.parquet
pip install upgrades numpy -> must run sim in a fresh subprocess, not this kernel.
"""
import os, sys, subprocess, time
t0 = time.time()
if not os.path.exists('/content/Drosophila_brain_model'):
    subprocess.run('git clone -q --depth 1 https://github.com/philshiu/Drosophila_brain_model.git /content/Drosophila_brain_model', shell=True, check=True)
subprocess.run(f'{sys.executable} -m pip -q install brian2 pyarrow', shell=True, check=True)
os.makedirs('/content/out', exist_ok=True)
inner = r'''
import os, sys, time
os.chdir('/content/Drosophila_brain_model'); sys.path.insert(0, '.')
from model import run_exp, default_params
from brian2 import Hz
exp, n, r1, ids1 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), [int(x) for x in sys.argv[4].split(',') if x]
ids2, r2 = [], 0.0
if len(sys.argv) > 6:
    r2, ids2 = float(sys.argv[5]), [int(x) for x in sys.argv[6].split(',') if x]
P = dict(default_params); P['n_run'] = n; P['r_poi'] = r1 * Hz; P['r_poi2'] = r2 * Hz
print('cpus', os.cpu_count(), flush=True)
run_exp(exp_name=exp, neu_exc=ids1, neu_exc2=ids2, params=P, path_res='/content/out',
        path_comp='./2023_03_23_completeness_630_final.csv',
        path_con='./2023_03_23_connectivity_630_final.parquet', n_proc=-1)
'''
open('/content/inner.py', 'w').write(inner)
p = subprocess.run([sys.executable, '/content/inner.py', *sys.argv[1:]], capture_output=True, text=True)
print(p.stdout[-3000:]); print(p.stderr[-3000:])
print('DONE' if p.returncode == 0 else f'FAIL rc={p.returncode}', sys.argv[1], round(time.time() - t0), 's', flush=True)
