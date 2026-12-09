"""Condition runner on the NumPy LIF (viz/embodied/lif.py, spike-identical to Brian2 for identical inputs).

A condition = connectome variant + Poisson stimuli (model indices, rate, on/off ms) + duration + trials + seed.
Output parquet in the results/ format: t [s], trial, flywire_id (species: node index), exp_name.
Cached by hash(condition + sim code + data md5) under verify/out/cache/lif/; a run links the cached file into raw/.
"""
from __future__ import annotations

import hashlib
import os
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import CON, COMP, OUT, ROOT, LowMemory, log, md5_file, stable_hash

CACHE = OUT / 'cache' / 'lif'
SIM_CODE = [ROOT / 'viz/embodied/lif.py', Path(__file__), ROOT / 'species_sim.py']


def sim_code_hash() -> str:
    h = hashlib.sha256()
    for f in SIM_CODE:
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


_DATA_MD5 = None


def data_md5() -> str:
    global _DATA_MD5
    if _DATA_MD5 is None:
        _DATA_MD5 = md5_file(CON)[:12] + md5_file(COMP)[:12]
    return _DATA_MD5


# ------------------------------------------------------------------------------------------- connectomes
def adult_edges(rewire_seed: int = 0, unsigned: bool = False):
    """persist_sim.py rule: df['Postsynaptic_Index'] = default_rng(seed).permutation(...); unsigned = abs(weights)."""
    ids = pd.read_csv(COMP, index_col=0).index.to_numpy(np.int64)
    df = pd.read_parquet(CON, columns=['Presynaptic_Index', 'Postsynaptic_Index', 'Excitatory x Connectivity'])
    pre = df['Presynaptic_Index'].to_numpy(np.int64)
    post = df['Postsynaptic_Index'].to_numpy(np.int64)
    w = df['Excitatory x Connectivity'].to_numpy(np.float64)
    del df
    if unsigned:
        w = np.abs(w)
    if rewire_seed:
        post = np.random.default_rng(rewire_seed).permutation(post)
    return ids, pre, post, w


def edges_for(conn: dict):
    """conn = {species: adult|worm|larva, rewire_seed: int, signed: bool}. Returns (ids, pre, post, w)."""
    sp, seed, signed = conn['species'], int(conn.get('rewire_seed', 0)), bool(conn.get('signed', True))
    if sp == 'adult':
        return adult_edges(seed, unsigned=not signed)
    from ..groups import species_edges
    ids, pre, post, w, _ = species_edges(sp, seed, signed)
    return ids, pre, post, w


# ------------------------------------------------------------------------------------------- worker
_W = {'key': None, 'lif': None}


def _get_lif(conn: dict):
    import sys
    sys.path.insert(0, str(ROOT / 'viz' / 'embodied'))
    from lif import ShiuLIF
    key = stable_hash(conn)
    if _W['key'] != key:
        _W['lif'] = None
        _W['lif'] = ShiuLIF(edges=edges_for(conn))
        _W['key'] = key
    return _W['lif']


def _trial(job):
    """job: dict(conn, stimuli=[(idx list, rate, on_ms, off_ms)], t_ms, trial, seed, guard_frac)."""
    lif = _get_lif(job['conn'])
    dt = lif.p['dt']
    stims = job['stimuli']
    idx_all = np.concatenate([np.asarray(s[0], np.int64) for s in stims]) if stims else np.zeros(0, np.int64)
    lif.set_poisson(idx_all, 0.0)
    lif.rng = np.random.default_rng(job['seed'])
    lif.reset()
    seg = []
    for s in stims:
        seg.append((len(s[0]), float(s[1]), float(s[2]), float(s[3])))
    n_steps = int(round(job['t_ms'] / dt))
    guard = job.get('guard_frac')
    seen = np.zeros(lif.N, bool) if guard else None
    out_s, out_i = [], []
    prev = None
    t0 = time.time()
    saturated_at = None
    for n in range(n_steps):
        t = n * dt
        rates = tuple(r if on <= t < off else 0.0 for (_, r, on, off) in seg)
        if rates != prev:
            lif.poi_rate[:] = np.repeat(rates, [k for (k, _, _, _) in seg]) if seg else 0.0
            prev = rates
        s = lif.step()
        if len(s):
            out_s.append(np.full(len(s), n, np.int32)); out_i.append(s.astype(np.int64))
            if guard is not None:
                seen[s] = True
                if n % 50 == 0 and seen.sum() > guard * lif.N:
                    saturated_at = t
                    break
    st = np.concatenate(out_s) if out_s else np.zeros(0, np.int32)
    ix = np.concatenate(out_i) if out_i else np.zeros(0, np.int64)
    return dict(trial=job['trial'], step=st, idx=ix, seconds=time.time() - t0, saturated_at_ms=saturated_at,
                n_seen=int(seen.sum()) if guard is not None else None, N=lif.N)


def trial_seed(base: int, cond_name: str, trial: int) -> int:
    return int(np.random.SeedSequence([int(base), zlib.crc32(cond_name.encode()), int(trial)]).generate_state(1)[0])


def cond_key(cond: dict) -> str:
    c = {k: v for k, v in cond.items() if k not in ('label',)}
    return stable_hash(dict(cond=c, code=sim_code_hash(), data=data_md5()))


def run_conditions(conds: list[dict], procs: int = 2, watchdog=None) -> dict:
    """conds: dict(name, conn, stimuli, t_ms, trials, seed, ids (array, model index -> id), guard_frac?).
    Returns name -> dict(path, cached, seconds, meta). Runs all uncached trials in one pool."""
    CACHE.mkdir(parents=True, exist_ok=True)
    res, todo = {}, []
    for c in conds:
        key = cond_key({k: v for k, v in c.items() if k != 'ids'})
        path = CACHE / f'{key}.parquet'
        if path.exists():
            meta = _read_meta(path)
            res[c['name']] = dict(path=path, cached=True, seconds=0.0, key=key, meta=meta)
        else:
            todo.append((c, key, path))
    if not todo:
        return res
    jobs = []
    for c, key, path in todo:
        for k in range(c['trials']):
            jobs.append(dict(name=c['name'], conn=c['conn'], stimuli=c['stimuli'], t_ms=c['t_ms'], trial=k,
                             seed=trial_seed(c['seed'], c['name'], k), guard_frac=c.get('guard_frac')))
    jobs.sort(key=lambda j: stable_hash(j['conn']))   # same connectome back to back -> fewer rebuilds per worker
    log(f'LIF: {len(todo)} conditions, {len(jobs)} trials on {procs} processes')
    got: dict[str, list] = {c['name']: [] for c, _, _ in todo}
    t0 = time.time()
    ctx = get_context('fork')
    pool = ctx.Pool(procs, maxtasksperchild=None)
    if watchdog is not None:
        watchdog.callbacks.append(pool.terminate)
    try:
        for done, r in enumerate(pool.imap_unordered(_run_job, jobs, chunksize=1), 1):
            got[r['name']].append(r)
            if watchdog is not None:
                watchdog.check()
            if done % max(1, len(jobs) // 10) == 0 or done == len(jobs):
                log(f'  {done}/{len(jobs)} trials ({time.time() - t0:.0f} s)')
    except Exception:
        pool.terminate()
        if watchdog is not None and watchdog.tripped:
            raise LowMemory('available memory < 2 GB during LIF runs')
        raise
    finally:
        pool.close()
        if watchdog is not None and pool.terminate in watchdog.callbacks:
            watchdog.callbacks.remove(pool.terminate)
    for c, key, path in todo:
        rs = sorted(got[c['name']], key=lambda r: r['trial'])
        ids = c['ids']
        parts = [pd.DataFrame(dict(t=r['step'] * 1e-4, trial=r['trial'], flywire_id=ids[r['idx']])) for r in rs]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['t', 'trial', 'flywire_id'])
        df['t'] = df['t'].astype(float); df['trial'] = df['trial'].astype(np.int64)
        df['flywire_id'] = df['flywire_id'].astype(np.int64)
        df['exp_name'] = c['name']
        meta = dict(trials=c['trials'], seconds=round(sum(r['seconds'] for r in rs), 1),
                    saturated_at_ms=[r['saturated_at_ms'] for r in rs], n_seen=[r['n_seen'] for r in rs],
                    N=rs[0]['N'] if rs else None)
        tmp = path.with_suffix('.tmp.parquet')
        df.to_parquet(tmp); tmp.replace(path)
        _write_meta(path, meta)
        res[c['name']] = dict(path=path, cached=False, seconds=meta['seconds'], key=key, meta=meta)
    return res


def _run_job(job):
    r = _trial(job)
    r['name'] = job['name']
    return r


def _write_meta(path: Path, meta: dict):
    import json
    path.with_suffix('.json').write_text(json.dumps(meta))


def _read_meta(path: Path) -> dict:
    import json
    p = path.with_suffix('.json')
    return json.loads(p.read_text()) if p.exists() else {}


def link_into(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)
