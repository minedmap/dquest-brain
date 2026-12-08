"""Colab batch worker: run many Shiu-model experiments in one VM.
argv[1]: JSON list of [exp_name, n_run, r1_hz, r2_hz]; ids from argv[2] (ids1) and argv[3] (ids2) comma lists.
Writes /content/out/<exp>.parquet each, then /content/out.tgz
"""
import os, sys, subprocess, time, json
t0 = time.time()
if not os.path.exists('/content/Drosophila_brain_model'):
    subprocess.run('git clone -q --depth 1 https://github.com/philshiu/Drosophila_brain_model.git /content/Drosophila_brain_model', shell=True, check=True)
subprocess.run(f'{sys.executable} -m pip -q install brian2 pyarrow', shell=True, check=True)
os.makedirs('/content/out', exist_ok=True)
inner = r'''
import os, sys, json, time
os.chdir('/content/Drosophila_brain_model'); sys.path.insert(0, '.')
from model import run_exp, default_params
from brian2 import Hz
jobs = json.loads(sys.argv[1]); ids1 = [int(x) for x in sys.argv[2].split(',')]; ids2 = [int(x) for x in sys.argv[3].split(',')]
for exp, n, r1, r2 in jobs:
    t = time.time()
    P = dict(default_params); P['n_run'] = n; P['r_poi'] = r1 * Hz; P['r_poi2'] = r2 * Hz
    run_exp(exp_name=exp, neu_exc=ids1, neu_exc2=ids2, params=P,
            path_res='/content/out', path_comp='./2023_03_23_completeness_630_final.csv',
            path_con='./2023_03_23_connectivity_630_final.parquet', n_proc=-1)
    print('JOB', exp, round(time.time() - t), 's', flush=True)
'''
open('/content/inner.py', 'w').write(inner)
p = subprocess.run([sys.executable, '/content/inner.py', *sys.argv[1:]], capture_output=True, text=True)
print('\n'.join(l for l in p.stdout.splitlines() if l.startswith('JOB')))
print(p.stderr[-2000:] if p.returncode else '')
subprocess.run('cd /content && tar czf out.tgz out', shell=True)
print('DONE' if p.returncode == 0 else f'FAIL rc={p.returncode}', round(time.time() - t0), 's', flush=True)
