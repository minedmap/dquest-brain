"""Shared paths, spec loading, hashing, run directories and the memory watchdog for the verification pipeline."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / 'verify'
SPECS = VERIFY / 'hypotheses'
OUT = VERIFY / 'out'
MODEL = ROOT / 'Drosophila_brain_model'
RESULTS = ROOT / 'results'
COMP = MODEL / '2023_03_23_completeness_630_final.csv'
CON = MODEL / '2023_03_23_connectivity_630_final.parquet'
PY_MAIN = ROOT / '.venv' / 'bin' / 'python'
PY_FLY = ROOT / '.venv-fly' / 'bin' / 'python'
MN9 = 720575940660219265
ORDER = ['H1', 'H2', 'H2b', 'H3', 'H3-PER', 'H4', 'H5']
SMOKE, FULL = 'smoke', 'full'

sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_spec(hid: str) -> dict:
    return yaml.safe_load((SPECS / f'{hid}.yaml').read_text())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def code_version() -> str:
    """Hash of the code the results depend on (verify/, viz/embodied/, viz/web/src, viz/render, model files)."""
    h = hashlib.sha256()
    files = sorted([*VERIFY.glob('**/*.py'), *(ROOT / 'viz/embodied').glob('*.py'), *(ROOT / 'viz/web/src').glob('*.ts'),
                    *(ROOT / 'viz/render').glob('*.mjs'), ROOT / 'viz/export_activity.py', MODEL / 'model.py',
                    MODEL / 'utils.py', ROOT / 'species_sim.py'])
    for f in files:
        if '__pycache__' in f.parts or (f.is_relative_to(OUT)):
            continue
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def git_sha() -> str:
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'verify', 'viz'], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return sha + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def new_run_id(tier: str) -> str:
    return time.strftime('%Y%m%d-%H%M%S') + f'-{tier}'


def run_dir(run_id: str) -> Path:
    d = OUT / run_id
    for sub in ('raw', 'figures', 'clips', 'keyframes', 'cache'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def write_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default))
    tmp.replace(p)


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def read_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


# ------------------------------------------------------------------ memory watchdog
class LowMemory(RuntimeError):
    pass


def mem_available_gb() -> float:
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1024 / 1024
    return float('nan')


class Watchdog:
    """Polls MemAvailable; when it drops below `min_gb`, sets `tripped` and calls `on_trip` (e.g. terminate pools)."""

    def __init__(self, min_gb: float = 2.0, period_s: float = 2.0):
        self.min_gb, self.period_s = min_gb, period_s
        self.tripped = False
        self.callbacks: list = []
        self._stop = threading.Event()
        self.lowest = float('inf')
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop.is_set():
            m = mem_available_gb()
            self.lowest = min(self.lowest, m)
            if m < self.min_gb and not self.tripped:
                self.tripped = True
                log(f'WATCHDOG: MemAvailable {m:.2f} GB < {self.min_gb} GB - stopping cleanly')
                for cb in self.callbacks:
                    try:
                        cb()
                    except Exception:
                        pass
            self._stop.wait(self.period_s)

    def check(self):
        if self.tripped:
            raise LowMemory(f'available memory fell below {self.min_gb} GB')

    def stop(self):
        self._stop.set()


def trials_for(entry, tier: str) -> int:
    t = entry.get('trials', entry) if isinstance(entry, dict) else entry
    return int(t[tier]) if isinstance(t, dict) else int(t)


def slug(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', s)
