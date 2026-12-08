import os, sys, subprocess
# Colab driver: clone model, install brian2, then run /content/persist_sim.py in a fresh process.
if not os.path.exists('/content/Drosophila_brain_model'):
    subprocess.run('git clone -q --depth 1 https://github.com/philshiu/Drosophila_brain_model.git /content/Drosophila_brain_model', shell=True, check=True)
subprocess.run(f'{sys.executable} -m pip -q install brian2 pyarrow joblib', shell=True, check=True)
args = open('/content/args.txt').read().split()
p = subprocess.run([sys.executable, '/content/persist_sim.py', *args], capture_output=True, text=True)
print('\n'.join(l for l in p.stdout.splitlines() if l.startswith(('JOB', 'rewired'))))
print(p.stderr[-1500:] if p.returncode else '')
subprocess.run('cd /content && tar czf out.tgz out', shell=True)
print('DONE' if p.returncode == 0 else f'FAIL rc={p.returncode}', flush=True)
