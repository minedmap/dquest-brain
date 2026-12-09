"""Orchestrator: python -m verify run H1 [H3 ...|all] --tier smoke|full ; python -m verify report <run_id>"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import gates, groups, hyp
from .common import (CON, COMP, FULL, MN9, OUT, ORDER, PY_FLY, ROOT, SMOKE, VERIFY, LowMemory, Watchdog, code_version,
                     git_sha, load_spec, log, md5_file, new_run_id, read_json, run_dir, sha256_file, slug, stable_hash,
                     write_json)
from .sims.lif import CACHE as LIF_CACHE, cond_key, edges_for, link_into, run_conditions

BODY_CACHE = OUT / 'cache' / 'body'
GATE_CACHE = OUT / 'cache' / 'gates'
BODY_CODE = [VERIFY / 'sims/embodied.py', ROOT / 'viz/embodied/body.py', ROOT / 'viz/embodied/replay_open_loop.py',
             ROOT / 'viz/embodied/decoder_neurons.csv', ROOT / 'viz/embodied/grooming_poses.json']


# ------------------------------------------------------------------------------------------------ prereg lock
def check_lock() -> dict:
    lock = json.loads((VERIFY / 'prereg.lock').read_text())
    dev = (VERIFY / 'DEVIATIONS.md').read_text()
    rows = []
    for f, h in lock['files'].items():
        now = sha256_file(ROOT / f)
        ok = now == h or now in dev
        rows.append(dict(file=f, locked=h, now=now, match=now == h, deviation_logged=now != h and now in dev, ok=ok))
    return dict(name='prereg_lock', passed=all(r['ok'] for r in rows), locked_at=lock['locked_at'], files=rows)


def environment() -> dict:
    import importlib.metadata as md
    vers = {}
    for p in ['numpy', 'pandas', 'scipy', 'brian2', 'pyarrow', 'matplotlib', 'networkx', 'cect']:
        try:
            vers[p] = md.version(p)
        except Exception:
            vers[p] = None
    fly = subprocess.run([str(PY_FLY), '-c', 'import importlib.metadata as m;import json;print(json.dumps({p: m.version(p) '
                          'for p in ["flygym","mujoco","numpy"]}))'], capture_output=True, text=True).stdout.strip()
    node = subprocess.run(['node', '-e', 'console.log(process.version)'], capture_output=True, text=True).stdout.strip()
    pw = read_json(ROOT / 'viz/render/node_modules/playwright/package.json', {}).get('version')
    cpu = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
    model = next((l.split(':', 1)[1].strip() for l in cpu.splitlines() if l.startswith('Model name')), platform.machine())
    mem = next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemTotal')) / 1024 / 1024
    return dict(git_sha=git_sha(), python=sys.version.split()[0], packages=vers, body_env=json.loads(fly or '{}'),
                node=node, playwright=pw, cpu=model, n_cpu=__import__('os').cpu_count(), mem_total_gb=round(mem, 1),
                platform=platform.platform(), code_version=code_version())


# ------------------------------------------------------------------------------------------------ gates
def cached_gate(name: str, key_obj, fn):
    GATE_CACHE.mkdir(parents=True, exist_ok=True)
    p = GATE_CACHE / f'{name}_{stable_hash(key_obj)}.json'
    if p.exists():
        r = json.loads(p.read_text()); r['cached'] = True
        return r
    r = fn(); r['cached'] = False
    write_json(p, r)
    return r


def gate_equivalence():
    key = dict(code=[sha256_file(VERIFY / 'metrics/brain.py'), sha256_file(VERIFY / 'groups.py'),
                     sha256_file(VERIFY / 'gates.py')], data=md5_file(CON))
    return cached_gate('metric_equivalence', key, gates.metric_equivalence)


def _xcheck_job(x):
    from .sims.brian2_check import crosscheck
    conn = x['conn']
    stims = []
    for g, r in x['stim']:
        if g == 'worm_inputs':
            stims.append((list(groups.species_graph('worm')[5]), r))
        else:
            stims.append((hyp.idx(g), r))
    # one input group per rate: run the check with every group's events merged at their own rates
    res = None
    if len(stims) == 1:
        res = crosscheck(conn, stims[0][0], stims[0][1], x['t_ms'], off_ms=x.get('off_ms'))
    else:
        res = crosscheck_multi(conn, stims, x['t_ms'])
    return res


def crosscheck_multi(conn, stims, t_ms):
    """Several groups at different rates: same check, input events drawn per group at its own rate."""
    from .sims import brian2_check as B
    import numpy.random as npr
    # draw events per group with one rng, then pass all events as one 'group' with rate given by the union draw
    ev_idx = []
    rng = npr.default_rng(7)
    T = int(round(t_ms / 0.1))
    events = [(k, i) for k in range(T) for idx, r in stims for i in idx if rng.random() < r * 0.1 * 1e-3]
    return B.crosscheck_events(conn, sorted({i for idx, _ in stims for i in idx}), events, t_ms)


def gate_brian2(hid, x):
    key = dict(x=x, code=[sha256_file(VERIFY / 'sims/brian2_check.py'), sha256_file(ROOT / 'viz/embodied/lif.py')],
               data=md5_file(CON) if x['conn']['species'] == 'adult' else 'species')

    def fn():
        import multiprocessing as mp
        with mp.get_context('fork').Pool(1) as p:   # Brian2 network memory is returned to the OS afterwards
            r = p.apply(_xcheck_job, (x,))
        r['name'] = f'brian2_identity_{hid}'
        return r
    r = cached_gate(f'brian2_{slug(hid)}', key, fn)
    r['name'] = f'brian2_identity_{hid}'
    return r


def gate_rewiring(seeds_by_species: dict) -> dict:
    """Rewired connectomes keep every in/out degree and every presynaptic neuron's weights and signs."""
    rows = []
    for sp, seeds in seeds_by_species.items():
        for signed in ([True] if sp == 'adult' else ([True, False] if sp == 'worm' else [False])):
            ids, pre, post, w = edges_for(dict(species=sp, rewire_seed=0, signed=signed))
            ind0 = np.bincount(post, minlength=len(ids)); out0 = np.bincount(pre, minlength=len(ids))
            for s in seeds:
                _, pre1, post1, w1 = edges_for(dict(species=sp, rewire_seed=s, signed=signed))
                ok = (np.array_equal(np.bincount(post1, minlength=len(ids)), ind0) and
                      np.array_equal(np.bincount(pre1, minlength=len(ids)), out0) and np.array_equal(pre1, pre) and
                      np.array_equal(w1, w) and int((post1 != post).sum()) > 0)
                rows.append(dict(species=sp, signed=signed, seed=s, passed=bool(ok), n_moved=int((post1 != post).sum()),
                                 self_loops=int((pre1 == post1).sum())))
    return dict(name='rewiring_preserves_degree_and_sign', passed=all(r['passed'] for r in rows), rows=rows)


def gate_sanity(raw: dict, conds: list) -> dict:
    rows = []
    for c in conds:
        d = raw[c['name']]
        if not c['stimuli']:
            rows.append(dict(cond=c['name'], check='no stimulus -> silence', spikes=int(len(d)), passed=len(d) == 0))
            continue
        for idxs, rate, on, off in c['stimuli']:
            ids = c['ids'][np.asarray(idxs, int)]
            x = d[(d.flywire_id.isin(ids)) & (d.t * 1000 >= on) & (d.t * 1000 < off)]
            obs = len(x) / (len(ids) * c['trials'] * (off - on) / 1000.0)
            rows.append(dict(cond=c['name'], check='inputs fire near their Poisson rate (±10%)', nominal_hz=rate,
                             observed_hz=round(obs, 2), passed=bool(abs(obs - rate) <= 0.1 * rate)))
    return dict(name='sanity', passed=all(r['passed'] for r in rows), rows=rows)


def gate_lif_rate(raw) -> dict:
    from .metrics import brain as M
    d = raw['H1.sugar150']; d = d[d.t < 1.0]
    n = int(d.trial.nunique())
    r, _ = M.rates_exp01(d, n_run=n)
    o, _ = M.rates_exp01(pd.read_parquet(ROOT / 'results/sugar_n30.parquet'), n_run=30)
    j = pd.concat([r.rename('lif'), o.rename('b2')], axis=1).fillna(0)
    c = float(np.corrcoef(j.lif, j.b2)[0, 1])
    return dict(name='lif_vs_brian2_sugar_rates', passed=c >= 0.95, r=c, n_lif_trials=n, n_brian2_trials=30,
                note='LIF (this run, H1.sugar150, 0-1 s) vs October Brian2 results/sugar_n30.parquet, outer join')


# ------------------------------------------------------------------------------------------------ body runs
def body_code_hash():
    h = hashlib.sha256()
    for f in BODY_CODE:
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def run_body(jobs: list, lif_res: dict, watchdog) -> dict:
    """jobs: [(cond name, t_ms, on, off)]. Returns cond -> DataFrame of logged joints. Cached per condition."""
    BODY_CACHE.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for name, t_ms, on, off in jobs:
        key = stable_hash(dict(lif=lif_res[name]['key'], t=t_ms, code=body_code_hash()))
        p = BODY_CACHE / f'{key}.parquet'
        if p.exists():
            out[name] = pd.read_parquet(p)
        else:
            todo.append((name, t_ms, key, p))
    if not todo:
        return out
    tasks = []
    for name, t_ms, key, p in todo:
        n = int(read_json(Path(lif_res[name]['path']).with_suffix('.json'), {}).get('trials', 0)) or \
            int(pd.read_parquet(lif_res[name]['path'], columns=['trial']).trial.max() + 1)
        for k in range(n):
            tasks.append(dict(parquet=str(lif_res[name]['path']), trial=k, t_ms=t_ms, cond=name))
    log(f'body: {len(tasks)} replays ({len(todo)} conditions) on 2 processes')
    tmp = OUT / 'cache' / 'body_tmp'; tmp.mkdir(parents=True, exist_ok=True)
    halves = [tasks[0::2], tasks[1::2]]
    procs = []
    t0 = time.time()
    for k, h in enumerate(halves):
        if not h:
            continue
        jf = tmp / f'jobs{k}.json'; jf.write_text(json.dumps(h))
        lf = open(tmp / f'log{k}.txt', 'w')
        procs.append((subprocess.Popen([str(PY_FLY), str(VERIFY / 'sims/embodied.py'), str(jf), str(tmp / f'out{k}.parquet')],
                                       stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT), lf, k))
    watchdog.callbacks += [p.kill for p, _, _ in procs]
    last = 0
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(5)
        if watchdog.tripped:
            raise LowMemory('available memory < 2 GB during body runs')
        if time.time() - last > 120:
            done = sum(sum(1 for l in open(tmp / f'log{k}.txt') if l.startswith('job ')) for _, _, k in procs)
            log(f'  body {done}/{len(tasks)} ({time.time() - t0:.0f} s)'); last = time.time()
    for p, lf, k in procs:
        lf.close()
        if p.returncode != 0:
            raise RuntimeError(f'body replay failed: {(tmp / f"log{k}.txt").read_text()[-2000:]}')
    df = pd.concat([pd.read_parquet(tmp / f'out{k}.parquet') for _, _, k in procs], ignore_index=True)
    for name, t_ms, key, p in todo:
        d = df[df.cond == name].sort_values(['trial', 't_ms']).reset_index(drop=True)
        d.to_parquet(p); out[name] = d
    log(f'body done in {time.time() - t0:.0f} s')
    return out


# ------------------------------------------------------------------------------------------------ main run
LIKELY_CAUSES = [
    'smoke tier: 3 trials per condition - criteria with p-values or fractions have little power (not binding)',
    'simulator: NumPy LIF (spike-identical to Brian2 for identical inputs) but a different Poisson random stream than the October Brian2/Colab runs',
    'protocol differences written into the spec (H3: 30 instead of 10 trials; H4/H5: 10 instead of 3 rewire seeds)',
    'metric outside reproduction tolerance (listed under reproduction)',
]


def resolve(hids: list) -> list:
    if hids == ['all']:
        return list(ORDER)
    for h in hids:
        if h not in ORDER:
            raise SystemExit(f'unknown hypothesis {h}; choose from {ORDER} or all')
    return [h for h in ORDER if h in hids]


def run(hids: list, tier: str, run_id: str | None = None, clips: bool = True) -> str:
    hids = resolve(hids)
    run_id = run_id or new_run_id(tier)
    D = run_dir(run_id)
    wd = Watchdog(2.0)
    T0 = time.time()
    man = read_json(D / 'manifest.json', {}) or dict(run_id=run_id, tier=tier, hypotheses=hids, started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    man['environment'] = environment()
    man['spec_sha256'] = {h: sha256_file(VERIFY / 'hypotheses' / f'{h}.yaml') for h in hids}
    timing = man.setdefault('timing_s', {})
    write_json(D / 'manifest.json', man)
    verdicts = read_json(D / 'verdicts.json', {}) or {}
    metrics_all = read_json(D / 'metrics.json', {}) or {}
    gates_all = read_json(D / 'gates.json', {}) or {}
    visual = read_json(D / 'visual.json', {}) or {}

    def save():
        man['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z'); man['wall_s'] = round(time.time() - T0, 1)
        man['mem_lowest_available_gb'] = round(wd.lowest, 2)
        for n, o in [('manifest', man), ('verdicts', verdicts), ('metrics', metrics_all), ('gates', gates_all),
                     ('visual', visual)]:
            write_json(D / f'{n}.json', o)

    try:
        t = time.time()
        log(f'run {run_id}: {hids} ({tier})')
        g = gates_all.setdefault('global', {})
        g['prereg_lock'] = check_lock()
        g['environment'] = dict(name='environment', passed=True, **man['environment'])
        g['metric_equivalence'] = {k: v for k, v in gate_equivalence().items() if k != 'checks'}
        from .metrics.neuropil import fetch as fetch_neuropil
        fetch_neuropil()   # FlyWire 783 neuropil tables for H2b (Zenodo, md5-checked), recorded in data_md5 below
        files = [CON, COMP, ROOT / 'Drosophila_brain_model/results/example/sugarR.parquet', ROOT / 'results/sugar_n30.parquet',
                 ROOT / 'results/bitter_n30.parquet', *sorted((ROOT / 'results').glob('mix_a*/*.parquet')),
                 ROOT / 'results/p4_real/persist_real.parquet', ROOT / 'results/p4_rw1/persist_rw1.parquet',
                 ROOT / 'results/p4_rw2/persist_rw2.parquet', ROOT / 'results/persist_rw3.parquet',
                 *sorted((ROOT / 'results/species').glob('*.parquet')),
                 ROOT / 'viz/data/raw/zenodo_10676866/per_neuron_neuropil_count_pre_783.feather',
                 ROOT / 'viz/data/raw/zenodo_10676866/per_neuron_neuropil_count_post_783.feather']
        g['data_md5'] = cached_gate('data_md5', [str(f) + str(f.stat().st_mtime) + str(f.stat().st_size) for f in files],
                                    lambda: dict(name='data_md5', passed=all(f.exists() for f in files),
                                                 files={str(f.relative_to(ROOT)): md5_file(f) for f in files}))
        timing['global_gates'] = round(time.time() - t, 1)
        save()
        for k, v in g.items():
            if not v['passed']:
                raise GateFailed(f'global gate {k} failed')
        stop = False
        for hid in hids:
            if stop:
                verdicts[hid] = dict(status='NOT_RUN', reason='stopped after an earlier NEEDS HUMAN REVIEW')
                continue
            th = time.time()
            P = hyp.plan(hid, tier)
            deps = [c for d in hyp.DEPENDS.get(hid, []) for c in hyp.plan(d, tier)['conds']]
            conds = list({c['name']: c for c in deps + P['conds']}.values())
            body_jobs = list({j[0]: j for d in hyp.DEPENDS.get(hid, []) for j in hyp.plan(d, tier)['body']
                              if hid in ('H2', 'H3-PER') and j[0] == 'H1.nostim'}.values()) + P['body']
            gh = gates_all.setdefault(hid, {})
            # Brian2 identical-input cross-check (one condition per hypothesis)
            if P['xcheck']:
                t = time.time(); log(f'{hid}: Brian2 identical-input cross-check')
                gh['brian2_identity'] = gate_brian2(hid, P['xcheck']); timing[f'{hid}.gate_brian2'] = round(time.time() - t, 1)
                save()
                if not gh['brian2_identity']['passed']:
                    raise GateFailed(f'{hid}: Brian2 cross-check failed')
            # LIF
            t = time.time()
            if hid in ('H1', 'H2', 'H2b', 'H3-PER') and not any(c['name'] == 'H1.sugar150' for c in conds):
                pass
            res = run_conditions(conds, procs=2, watchdog=wd)
            timing[f'{hid}.lif'] = round(time.time() - t, 1)
            raw = {}
            for c in conds:
                link_into(res[c['name']]['path'], D / 'raw' / f'{slug(c["name"])}.parquet')
                raw[c['name']] = pd.read_parquet(res[c['name']]['path'])
                if c.get('guard_frac'):
                    meta = res[c['name']]['meta']
                    sat = meta.get('saturated_at_ms', [None])[0]
                    raw[c['name'] + '_meta'] = dict(saturated=sat is not None, saturated_at_ms=sat,
                                                     n_seen=meta.get('n_seen', [None])[0], N=meta.get('N'),
                                                     frac_seen=(meta.get('n_seen', [0])[0] or 0) / max(1, meta.get('N') or 1),
                                                     guard_frac=c['guard_frac'])
            # sanity gates
            gh['sanity'] = gate_sanity(raw, [c for c in conds if not c.get('guard_frac')])
            if any(c['conn']['rewire_seed'] for c in conds):
                by = {}
                for c in conds:
                    if c['conn']['rewire_seed']:
                        by.setdefault(c['conn']['species'], set()).add(c['conn']['rewire_seed'])
                by = {k: sorted(v) for k, v in by.items()}
                t = time.time()
                gh['rewiring'] = cached_gate('rewiring', dict(by=by, data=md5_file(CON)), lambda: gate_rewiring(by))
                timing[f'{hid}.gate_rewiring'] = round(time.time() - t, 1)
            if 'H1.sugar150' in raw:
                gh['lif_vs_brian2_rates'] = gate_lif_rate(raw)
            save()
            failed = [k for k, v in gh.items() if not v['passed']]
            if failed:
                raise GateFailed(f'{hid}: gates failed: {failed}')
            # body
            body = {}
            if body_jobs:
                t = time.time()
                res_body = {c['name']: res[c['name']] for c in conds}
                body = run_body(body_jobs, res_body, wd)
                for k, d in body.items():
                    d.to_parquet(D / 'raw' / f'body_{slug(k)}.parquet')
                timing[f'{hid}.body'] = round(time.time() - t, 1)
            # metrics + verdict
            t = time.time()
            E = hyp.evaluate(hid, tier, raw, body)
            timing[f'{hid}.metrics'] = round(time.time() - t, 1)
            from .metrics import brain as _B
            _B._ADJ = None   # the 14.7M-edge adjacency dict is ~3 GB: never keep it across hypotheses
            del raw
            __import__('gc').collect()
            metrics_all[hid] = E['metrics']
            orig = hyp.ORIGINAL_VERDICT[hid]
            rep_ok = all(r['within'] for r in E['reproduction'])
            status = 'OK'
            if orig is not None and E['verdict'] != orig:
                status = 'NEEDS_HUMAN_REVIEW'
            verdicts[hid] = dict(verdict=E['verdict'], original_verdict=orig, status=status,
                                 reproduction='CONSISTENT' if rep_ok else 'CHANGED',
                                 out_of_tolerance=[r for r in E['reproduction'] if not r['within']],
                                 reproduction_detail=E['reproduction'], criteria=E['criteria'], tier=tier,
                                 binding=tier == FULL)
            if status == 'NEEDS_HUMAN_REVIEW':
                verdicts[hid]['likely_causes'] = ([LIKELY_CAUSES[0]] if tier == SMOKE else []) + LIKELY_CAUSES[1:]
            save()
            log(f'{hid}: verdict {E["verdict"]} (October {orig}) - reproduction '
                f'{verdicts[hid]["reproduction"]} - {status}')
            # clips
            if clips and P['clips']:
                for cl in P['clips']:
                    t = time.time()
                    try:
                        from .visual.clips import make_clip
                        visual[cl['name']] = dict(hypothesis=hid, **make_clip(hid, dict(cl), D, wd))
                    except LowMemory:
                        raise
                    except Exception as e:
                        visual[cl['name']] = dict(hypothesis=hid, passed=False, error=f'{type(e).__name__}: {e}',
                                                  trace=traceback.format_exc()[-3000:])
                    timing[f'{hid}.clip.{cl["name"]}'] = round(time.time() - t, 1)
                    log(f'{hid}: clip {cl["name"]} - checks {"passed" if visual[cl["name"]].get("passed") else "FAILED"}')
                    save()
            timing[f'{hid}.total'] = round(time.time() - th, 1)
            save()
            if status == 'NEEDS_HUMAN_REVIEW' and tier == FULL:
                log(f'{hid}: verdict differs from October -> NEEDS HUMAN REVIEW; stopping (old reports untouched)')
                stop = True
        man['status'] = 'stopped_needs_review' if stop else 'complete'
    except GateFailed as e:
        man['status'] = f'gate_failed: {e}'; log(f'STOP: {e}')
    except LowMemory as e:
        man['status'] = f'stopped_low_memory: {e}'; log(f'STOP: {e}')
    except Exception as e:
        man['status'] = f'error: {type(e).__name__}: {e}'; man['trace'] = traceback.format_exc()[-4000:]
        log(f'ERROR: {e}'); traceback.print_exc()
    finally:
        wd.stop()
        save()
    log(f'run {run_id} {man["status"]} in {time.time() - T0:.0f} s -> {D}')
    return run_id


class GateFailed(RuntimeError):
    pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m verify')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('hyp', nargs='+'); r.add_argument('--tier', choices=[SMOKE, FULL], default=SMOKE)
    r.add_argument('--run-id'); r.add_argument('--no-clips', action='store_true')
    rp = sub.add_parser('report'); rp.add_argument('run_id')
    eq = sub.add_parser('gates')
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        rid = run(a.hyp, a.tier, a.run_id, clips=not a.no_clips)
        print(rid)
    elif a.cmd == 'report':
        from .report.build import build
        print(build(a.run_id))
    elif a.cmd == 'gates':
        print(json.dumps({k: v for k, v in gate_equivalence().items() if k != 'checks'}, indent=1, default=str))
