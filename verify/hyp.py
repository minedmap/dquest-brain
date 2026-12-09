"""Per-hypothesis plans (spec -> simulation conditions, body jobs, Brian2 cross-check, clips) and evaluation
(metrics -> locked criteria -> verdict, reproduction vs October)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from . import groups, stats
from .common import COMP, MN9, MODEL, RESULTS, load_spec, trials_for
from .metrics import behaviour as BH
from .metrics import brain as M

ORIGINAL_VERDICT = {'H1': 'SUPPORTED', 'H2': 'NOT_SUPPORTED', 'H2b': None, 'H3': 'SUPPORTED', 'H3-PER': None,
                    'H4': 'SUPPORTED', 'H5': 'PARTIALLY_SUPPORTED'}
DEPENDS = {'H2': ['H1'], 'H2b': ['H1', 'H2'], 'H3-PER': ['H1', 'H3'], 'H5': ['H4']}
PRE_MS = 150.0   # evidence clips: silent baseline before the stimulus (labelled in the clip)


@lru_cache(None)
def IDS() -> np.ndarray:
    return pd.read_csv(COMP, index_col=0).index.to_numpy(np.int64)


@lru_cache(None)
def POS() -> dict:
    return {int(f): i for i, f in enumerate(IDS())}


def idx(group: str) -> list:
    p = POS()
    return [p[i] for i in groups.group_ids(group)]


def adult(name, stims, t_ms, trials, seed, rewire=0, signed=True, guard=None):
    return dict(name=name, conn=dict(species='adult', rewire_seed=int(rewire), signed=bool(signed)),
                stimuli=[[idx(g), float(r), float(on), float(off)] for g, r, on, off in stims], t_ms=float(t_ms),
                trials=int(trials), seed=int(seed), ids=IDS(), guard_frac=guard)


def species(name, sp, rewire, signed, t_ms, trials, seed, rate=200.0, on=0.0, off=500.0):
    names, pre, post, w, sign, inp, _ = groups.species_graph(sp)
    return dict(name=name, conn=dict(species=sp, rewire_seed=int(rewire), signed=bool(signed)),
                stimuli=[[[int(i) for i in inp], rate, on, off]], t_ms=float(t_ms), trials=int(trials), seed=int(seed),
                ids=np.arange(len(names), dtype=np.int64), guard_frac=None)


def H3_LEVELS():
    return [(s, b) for s in M.LV for b in M.LV if (s, b) != (0, 0)]


def seeds_for(spec_entry, tier):
    s = spec_entry[tier] if isinstance(spec_entry, dict) else spec_entry
    return [int(x) for x in s]


# ------------------------------------------------------------------------------------------------ plans
def plan(hid: str, tier: str) -> dict:
    """conds: LIF conditions; body: [(cond name, t_ms, on_ms, off_ms)]; xcheck: Brian2 identical-input check;
    clips: clip definitions (conditions shifted by PRE_MS, one trial)."""
    S = load_spec(hid)
    P = S.get('protocol', {})
    out = dict(conds=[], body=[], xcheck=None, clips=[])
    if hid == 'H1':
        c = {x['name']: x for x in P['conditions']}
        out['conds'] = [adult('H1.sugar150', [('sugar', 150, 0, 1000)], 1300, trials_for(c['sugar150'], tier), P['seed']),
                        adult('H1.nostim', [], 1300, trials_for(c['nostim'], tier), P['seed'])]
        out['body'] = [('H1.sugar150', 1300, 0, 1000), ('H1.nostim', 1300, 0, 1000)]
        out['xcheck'] = dict(conn=dict(species='adult', rewire_seed=0, signed=True), stim=[('sugar', 150)], t_ms=1000)
        out['clips'] = [dict(name='H1_sugar150', layout='brain_body', panels=[('sugar150', [('sugar', 150, 0, 1000)], 0, True)],
                             sim_ms=1300, speed=0.3)]
    elif hid == 'H2':
        c = {x['name']: x for x in P['conditions']}
        out['conds'] = plan('H1', tier)['conds'][:1] + [
            adult('H2.bitter150', [('bitter', 150, 0, 1000)], 1300, trials_for(c['bitter150'], tier), P['seed'])]
        out['body'] = [('H2.bitter150', 1300, 0, 1000)]
        out['xcheck'] = dict(conn=dict(species='adult', rewire_seed=0, signed=True), stim=[('bitter', 150)], t_ms=1000)
        out['clips'] = [dict(name='H2_sugar150_vs_bitter150', layout='side_by_side',
                             panels=[('sugar150', [('sugar', 150, 0, 1000)], 0, True),
                                     ('bitter150', [('bitter', 150, 0, 1000)], 0, True)], sim_ms=1150, speed=0.25)]
    elif hid == 'H2b':
        out['conds'] = plan('H2', tier)['conds']
    elif hid == 'H3':
        n = trials_for(P['trials'], tier)
        out['conds'] = [adult(f'H3.s{s}_b{b}', [(g, r, 0, 1000) for g, r in (('sugar', s), ('bitter', b)) if r], 1000, n,
                              P['seed']) for s, b in H3_LEVELS()]
        out['xcheck'] = dict(conn=dict(species='adult', rewire_seed=0, signed=True), stim=[('sugar', 150), ('bitter', 100)],
                             t_ms=1000)
        out['clips'] = [dict(name='H3_sugar150_bitter100', layout='brain_body',
                             panels=[('s150_b100', [('sugar', 150, 0, 1000), ('bitter', 100, 0, 1000)], 0, True)],
                             sim_ms=1150, speed=0.25)]
    elif hid == 'H3-PER':
        h3 = plan('H3', tier)
        out['conds'] = h3['conds'] + [plan('H1', tier)['conds'][1]]
        out['body'] = [(c['name'], 1000, 0, 1000) for c in h3['conds']] + [('H1.nostim', 1300, 0, 1000)]
    elif hid == 'H4':
        conds = {x['name']: x for x in P['conditions']}
        n = trials_for(conds['real'], tier)
        st = [('sugar', 200, 0, 500)]
        out['conds'] = [adult('H4.real', st, 1000, n, P['seed'])] + [
            adult(f'H4.rw{k}', st, 1000, trials_for(conds['rewired'], tier), P['seed'], rewire=k)
            for k in seeds_for(conds['rewired']['rewire_seeds'], tier)]
        out['xcheck'] = dict(conn=dict(species='adult', rewire_seed=1, signed=True), stim=[('sugar', 200)], t_ms=1000,
                             off_ms=500)
        out['clips'] = [dict(name='H4_real_vs_rewired1', layout='side_by_side',
                             panels=[('real', st, 0, True), ('rewired_seed1', st, 1, True)], sim_ms=1000, speed=0.25)]
    elif hid == 'H5':
        sp = P['species']
        conds = list(plan('H4', tier)['conds'])
        for name, signs in (('worm', ['unsigned', 'signed']), ('larva', ['unsigned'])):
            e = sp[name]
            n = trials_for(e['trials'], tier)
            for sg in signs:
                for k in [0] + seeds_for(e['rewire_seeds'], tier):
                    conds.append(species(f'H5.{name}_{sg}_{"real" if k == 0 else f"rw{k}"}', name, k, sg == 'signed', 1000,
                                         n, P['seed']))
        conds.append(adult('H5.adult_unsigned_probe', [('sugar', 200, 0, 500)], 1000, 1, P['seed'], signed=False, guard=0.5))
        out['conds'] = conds
        out['xcheck'] = dict(conn=dict(species='worm', rewire_seed=0, signed=False), stim=[('worm_inputs', 200)],
                             t_ms=1000, off_ms=500)
        out['clips'] = [dict(name='H5_worm_larva_adult', layout='three_panel', sim_ms=1000, speed=0.25)]
    return out


# ------------------------------------------------------------------------------------------------ helpers
def window(df: pd.DataFrame, t1: float = 1.0) -> pd.DataFrame:
    return df[df.t < t1]


def check(metric_value, op: str, value) -> bool | None:
    if metric_value is None or (isinstance(metric_value, float) and math.isnan(metric_value)):
        return False
    if op == '>=': return bool(metric_value >= value)
    if op == '<=': return bool(metric_value <= value)
    if op == '<': return bool(metric_value < value)
    if op == '>': return bool(metric_value > value)
    if op == '==': return bool(metric_value == value)
    return None


def apply_criteria(hid: str, metrics: dict) -> list:
    S = load_spec(hid)
    out = []
    for layer, items in S.get('criteria', {}).items():
        if not isinstance(items, list):
            continue
        for c in items:
            if not isinstance(c, dict) or c.get('op') == 'report':
                if isinstance(c, dict):
                    out.append(dict(layer=layer, id=c['id'], metric=c['metric'], op='report', value=None,
                                    observed=metrics.get(c['metric']), passed=None, desc_ko=c.get('desc_ko', '')))
                continue
            v = metrics.get(c['metric'])
            out.append(dict(layer=layer, id=c['id'], metric=c['metric'], op=c['op'], value=c['value'], observed=v,
                            passed=check(v, c['op'], c['value']), desc_ko=c.get('desc_ko', '')))
    return out


def tol(name, new, orig, rel=None, abs_=None):
    if new is None or (isinstance(new, float) and math.isnan(new)):
        ok = False
    elif rel is not None:
        ok = abs(new - orig) <= rel * abs(orig) if orig else abs(new) <= 1e-12
    else:
        ok = abs(new - orig) <= abs_
    return dict(metric=name, original=orig, new=new, tolerance=(f'±{rel * 100:.0f}%' if rel is not None else f'±{abs_}'),
                within=bool(ok))


def spec_tolerances(hid, metrics) -> list:
    out = []
    for t in load_spec(hid).get('reproduction_tolerances', []) or []:
        if 'rule' in t or isinstance(t.get('original'), dict):
            continue
        out.append(tol(t['metric'], metrics.get(t['metric']), t['original'], t.get('rel'), t.get('abs')))
    return out


def crit(C, cid):
    return next(c['passed'] for c in C if c['id'] == cid)


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(hid: str, tier: str, raw: dict, body: dict | None) -> dict:
    """raw: cond name -> DataFrame (t, trial, flywire_id). body: cond name -> logged joint DataFrame."""
    return {'H1': ev_H1, 'H2': ev_H2, 'H2b': ev_H2b, 'H3': ev_H3, 'H3-PER': ev_PER, 'H4': ev_H4, 'H5': ev_H5}[hid](
        tier, raw, body or {})


def _behaviour(body, cond, base_cond='H1.nostim', on=0.0, off=1000.0, retract=200.0):
    thr = BH.threshold(body[base_cond])
    pt = BH.per_trial(body[cond], thr['threshold_rad'], on, off, retract_ms=retract)
    return thr, pt


def ev_H1(tier, raw, body):
    df = window(raw['H1.sugar150']); n = int(raw['H1.sugar150'].trial.max() + 1) if len(raw['H1.sugar150']) else 0
    n = len(plan_trials('H1.sugar150', tier))
    r, sd = M.rates_exp01(df, n_run=n)
    corr, ref_mn9 = M.r_vs_authors(r, MODEL / 'results/example/sugarR.parquet')
    pt = M.mn9_per_trial(df, n)
    rd, _ = M.rates_exp02(df, n)
    sm = M.summ_exp02(rd, list(groups.sugar()), M.hops(list(groups.sugar())), 'sugar')
    # secondary: downstream-only r (inputs removed)
    dfr = pd.read_parquet(MODEL / 'results/example/sugarR.parquet')
    ref = dfr.groupby('flywire_id').size() / dfr.trial.nunique()
    j = pd.concat([r.rename('ours'), ref.rename('ref')], axis=1).fillna(0).drop(list(groups.sugar()), errors='ignore')
    r_down = float(np.corrcoef(j.ours, j.ref)[0, 1])
    # LIF vs October Brian2 rates (gate input)
    oct_ = pd.read_parquet(RESULTS / 'sugar_n30.parquet')
    ro, _ = M.rates_exp01(oct_, n_run=30)
    jj = pd.concat([r.rename('lif'), ro.rename('b2')], axis=1).fillna(0)
    r_lif_oct = float(np.corrcoef(jj.lif, jj.b2)[0, 1])
    mn9 = float(r.get(MN9, 0.0))
    m = dict(n_trials=n, mn9_mean_hz=mn9, mn9_sd_hz=float(sd.get(MN9, 0.0)), mn9_trials_firing=int((pt > 0).sum()),
             mn9_trials_firing_frac=float((pt > 0).mean()), mn9_mean_rel_err=abs(mn9 - 84.1) / 84.1,
             r_vs_authors=corr, r_vs_authors_downstream_only=r_down, r_lif_vs_october_brian2=r_lif_oct,
             downstream_responding=sm['active'], downstream_act10=sm['act10'], max_hop=sm['max_hop'],
             mn9_per_trial=pt.tolist(), authors_mn9_hz=ref_mn9,
             top_downstream=[(int(k), float(v)) for k, v in r.drop(list(groups.sugar()), errors='ignore')
                             .sort_values(ascending=False).head(30).items()])
    if body:
        thr, b = _behaviour(body, 'H1.sugar150', retract=200.0)
        m.update(behaviour_threshold=thr, per_extended_frac=float(b.extended.mean()),
                 per_retracted_frac=float(b.retracted.mean()), per_trials=b.to_dict('records'),
                 retract_latency_ms_median=float(b.retract_latency_ms.median()))
    C = apply_criteria('H1', m)
    brain_ok = all(c['passed'] for c in C if c['layer'] == 'brain')
    v = 'SUPPORTED' if brain_ok else ('NOT_SUPPORTED' if not crit(C, 'B1') and not crit(C, 'B2') else 'INCONCLUSIVE')
    return dict(metrics=m, criteria=C, verdict=v, reproduction=spec_tolerances('H1', m))


_TRIALS = {}


def plan_trials(name, tier):
    """trial indices of a condition (from the plan)."""
    key = (name, tier)
    if key not in _TRIALS:
        for hid in ('H1', 'H2', 'H3', 'H4', 'H5'):
            for c in plan(hid, tier)['conds']:
                _TRIALS[(c['name'], tier)] = list(range(c['trials']))
    return _TRIALS[key]


def ev_H2(tier, raw, body):
    S, B = list(groups.sugar()), list(groups.bitter())
    ds, db = window(raw['H1.sugar150']), window(raw['H2.bitter150'])
    rs, _ = M.rates_exp02(ds, len(plan_trials('H1.sugar150', tier)))
    rb, _ = M.rates_exp02(db, len(plan_trials('H2.bitter150', tier)))
    adj = M.adjacency()
    ss, sb = M.summ_exp02(rs, S, M.hops(S, adj), 'sugar'), M.summ_exp02(rb, B, M.hops(B, adj), 'bitter')
    ov = M.overlap_exp02(rs, rb, S, B)
    m = dict(sugar=ss, bitter=sb, overlap=ov, sugar_downstream=ss['active'], bitter_downstream=sb['active'],
             downstream_ratio_sugar_over_bitter=ss['active'] / sb['active'] if sb['active'] else float('inf'),
             bitter_max_hop=sb['max_hop'], sugar_max_hop=ss['max_hop'], bitter_mn9_hz=float(rb.get(MN9, 0.0)),
             jaccard=ov['jaccard'],
             bitter_responding_ids=[int(i) for i in rb.drop(B, errors='ignore').pipe(lambda x: x[x > 0]).index],
             sugar_responding_ids=[int(i) for i in rs.drop(S, errors='ignore').pipe(lambda x: x[x > 0]).index])
    if body:
        thr, b = _behaviour(body, 'H2.bitter150', retract=None)
        m.update(behaviour_threshold=thr, per_extended_frac=float(b.extended.mean()), per_trials=b.to_dict('records'))
    C = apply_criteria('H2', m)
    b1, b2 = crit(C, 'B1'), crit(C, 'B2')
    v = 'NOT_SUPPORTED' if b1 and b2 else ('SUPPORTED' if not b1 and not b2 else 'INCONCLUSIVE')
    return dict(metrics=m, criteria=C, verdict=v, reproduction=spec_tolerances('H2', m))


def ev_H2b(tier, raw, body):
    from .metrics.neuropil import integrative_fraction, main_neuropil_table
    h2 = ev_H2(tier, raw, {})['metrics']
    S = load_spec('H2b')
    integ = S['definitions']['integrative_neuropils']
    T = main_neuropil_table()
    fb = integrative_fraction(h2['bitter_responding_ids'], integ, T)
    fs = integrative_fraction(h2['sugar_responding_ids'], integ, T)
    m = dict(bitter=fb, sugar=fs, bitter_integrative_frac=fb['integrative_frac'], bitter_integrative_n=fb['integrative_n'],
             sugar_integrative_frac=fs['integrative_frac'], sugar_integrative_n=fs['integrative_n'])
    C = apply_criteria('H2b', m)
    v = 'SUPPORTED' if crit(C, 'B1') and crit(C, 'B2') else 'NOT_SUPPORTED'
    return dict(metrics=m, criteria=C, verdict=v, reproduction=[])


_OCT3 = None


def october_H3():
    global _OCT3
    if _OCT3 is None:
        import glob, re
        files = {}
        for f in glob.glob(str(RESULTS / 'mix_a*/mix_s*_b*.parquet')):
            s, b = map(int, re.findall(r'mix_s(\d+)_b(\d+)', f)[0]); files[(s, b)] = f
        _OCT3 = M.mix_tables(files, set(groups.sugar()) | set(groups.bitter()), n=10)
    return _OCT3


def ev_H3(tier, raw, body):
    n = len(plan_trials('H3.s50_b0', tier))
    files = {(s, b): raw[f'H3.s{s}_b{b}'] for s, b in H3_LEVELS()}
    T = M.mix_tables(files, set(groups.sugar()) | set(groups.bitter()), n=n)
    tr = T['trials']; tr[(0, 0)] = np.zeros(n)
    sp = {}
    for s in M.LV[1:]:
        x = np.repeat(M.LV, n); y = np.concatenate([tr[(s, b)] for b in M.LV])
        sp[s] = stats.spearman_less(x, y)
    adj, rej = stats.holm([sp[s][1] for s in M.LV[1:]])
    all_neg = all(rj and sp[s][0] < 0 for s, rj in zip(M.LV[1:], rej))
    cells = [(s, b) for s in M.LV[1:] for b in M.LV[1:]]

    def mean_trade(R):
        idx = {k: i for i, k in enumerate(sorted(tr))}
        mean = {k: R[idx[k]].mean(1) for k in tr}
        return np.mean([mean[(s, b)] - mean[(s, 0)] - mean[(0, b)] for s, b in cells], axis=0)
    keys = sorted(tr)
    lo, hi = stats.bootstrap_ci(mean_trade, [tr[k] for k in keys], n_boot=10000, seed=3003)
    O = october_H3()
    rep = []
    worst = []
    for s, b in H3_LEVELS():
        new, old = float(T['mn9'].loc[s, b]), float(O['mn9'].loc[s, b])
        sd_o, sd_n = float(O['mn9sd'].loc[s, b]), float(T['mn9sd'].loc[s, b])
        lim = max(5.0, 2 * math.sqrt(sd_o ** 2 / 10 + sd_n ** 2 / n))
        ok = abs(new - old) <= lim
        worst.append(dict(cell=f's{s}_b{b}', original=round(old, 2), new=round(new, 2), limit=round(lim, 2), within=ok))
    rep.append(dict(metric='mn9_table_cells', original='24 cells (Oct)', new=f'{sum(w["within"] for w in worst)}/24 within',
                    tolerance='|Δ| ≤ max(5 Hz, 2·SE)', within=all(w['within'] for w in worst), cells=worst))
    m = dict(n_trials=n, mn9=T['mn9'].round(2).to_dict(), mn9sd=T['mn9sd'].round(2).to_dict(),
             trade=T['trade'].round(2).to_dict(), supp=T['supp'].round(1).to_dict(), nact=T['nact'].to_dict(),
             monotonic_exp03=T['mono'], mean_trade_hz=T['mean_trade'], mean_trade_ci=[lo, hi], mean_trade_ci_high=hi,
             mean_trade_ci_low=lo, spearman={int(s): dict(rho=sp[s][0], p=sp[s][1], p_holm=a, reject=r)
                                             for s, a, r in zip(M.LV[1:], adj, rej)},
             spearman_holm_all_negative=all_neg)
    rep += spec_tolerances('H3', m)
    C = apply_criteria('H3', m)
    any_sig = any(r and sp[s][0] < 0 for s, r in zip(M.LV[1:], rej))
    v = 'SUPPORTED' if crit(C, 'B1') and crit(C, 'B2') else (
        'NOT_SUPPORTED' if lo > 0 or not any_sig else 'INCONCLUSIVE')
    return dict(metrics=m, criteria=C, verdict=v, reproduction=rep)


def ev_PER(tier, raw, body):
    thr = BH.threshold(body['H1.nostim'])
    rows = []
    for s, b in H3_LEVELS():
        pt = BH.per_trial(body[f'H3.s{s}_b{b}'], thr['threshold_rad'], 0.0, 1000.0, retract_ms=None)
        pt['s'], pt['b'] = s, b; rows.append(pt)
    P = pd.concat(rows, ignore_index=True)
    prob = P.pivot_table(index='s', columns='b', values='extended', aggfunc='mean')
    peak = P.pivot_table(index='s', columns='b', values='peak_rad', aggfunc='mean')
    sp = {}
    for s in M.LV[1:]:
        d = P[P.s == s]; sp[s] = stats.spearman_less(d.b.to_numpy(), d.peak_rad.to_numpy())
    adj, rej = stats.holm([sp[s][1] for s in M.LV[1:]])
    frac = float(np.mean([r and sp[s][0] < 0 for s, r in zip(M.LV[1:], rej)]))
    pb0 = [float(prob.loc[s, 0]) for s in M.LV[1:]]
    mono = bool(all(np.diff(pb0) >= 0))
    m = dict(behaviour_threshold=thr, per_probability=prob.round(3).to_dict(), per_peak_rad=peak.round(4).to_dict(),
             spearman_peak={int(s): dict(rho=sp[s][0], p=sp[s][1], p_holm=a, reject=r) for s, a, r in zip(M.LV[1:], adj, rej)},
             per_spearman_holm_negative_frac=frac, per_prob_b0_by_sugar=dict(zip(M.LV[1:], pb0)),
             per_prob_monotone_sugar_at_b0=mono)
    C = apply_criteria('H3-PER', m)
    k1, k2 = crit(C, 'K1'), crit(C, 'K2')
    v = 'SUPPORTED' if k1 and k2 else ('NOT_SUPPORTED' if not k1 and not k2 else 'INCONCLUSIVE')
    return dict(metrics=m, criteria=C, verdict=v, reproduction=[])


def h4_rows(tier, raw):
    names = [c['name'] for c in plan('H4', tier)['conds']]
    D = {('real' if n == 'H4.real' else n.split('.')[1]): raw[n] for n in names}
    n = len(plan_trials('H4.real', tier))
    return M.persist_rows(D, set(groups.sugar()), n_trials=n)


def ev_H4(tier, raw, body):
    P4 = h4_rows(tier, raw)
    pr, prw, pp = M.persist_test(P4, 'persist_ms', 'real')
    nr, nrw, pn = M.persist_test(P4, 'norm_post', 'real')
    seeds = sorted(set(P4.cond) - {'real'}, key=lambda c: int(c[2:]))
    real = P4[P4.cond == 'real']
    per_seed = {c: dict(persist_ratio=real.persist_ms.mean() / P4[P4.cond == c].persist_ms.mean()
                        if P4[P4.cond == c].persist_ms.mean() > 0 else float('nan'),
                        norm_ratio=real.norm_post.mean() / P4[P4.cond == c].norm_post.mean()
                        if P4[P4.cond == c].norm_post.mean() > 0 else float('nan'),
                        persist_ms=P4[P4.cond == c].persist_ms.mean(), norm_post=P4[P4.cond == c].norm_post.mean(),
                        p_persist=stats.mannwhitney_greater(real.persist_ms, P4[P4.cond == c].persist_ms))
                for c in seeds}
    rw = P4[P4.cond != 'real']
    m = dict(n_real=int(len(real)), n_rewired=int(len(rw)), n_seeds=len(seeds), persist_real_ms=pr,
             persist_rewired_ms=prw, mw_p_persist=pp, ratio_persist=pr / prw if prw > 0 else float('inf'),
             norm_real=nr, norm_rewired=nrw, mw_p_norm=pn, ratio_norm=nr / nrw if nrw > 0 else float('inf'),
             ratio_persist_ci=list(stats.ratio_ci(real.persist_ms, rw.persist_ms, seed=4004)),
             ratio_norm_ci=list(stats.ratio_ci(real.norm_post, rw.norm_post, seed=4004)),
             per_seed=per_seed, t90_ms=dict(real=real.t90_ms.mean(), rewired=rw.t90_ms.mean()),
             n_active=dict(real=real.n_active.mean(), rewired=rw.n_active.mean()),
             on_rate=dict(real=real.on_rate.mean(), rewired=rw.on_rate.mean()), rows=P4.to_dict('records'))
    C = apply_criteria('H4', m)
    ok = all(c['passed'] for c in C if c['passed'] is not None)
    bad_p = (m['ratio_persist'] <= 1 or pp >= 0.05) and (m['ratio_norm'] <= 1 or pn >= 0.05)
    v = 'SUPPORTED' if ok else ('NOT_SUPPORTED' if bad_p else 'INCONCLUSIVE')
    return dict(metrics=m, criteria=C, verdict=v, reproduction=spec_tolerances('H4', m))


def ev_H5(tier, raw, body):
    S = load_spec('H5')
    rows = []
    for name, d in raw.items():
        if not name.startswith('H5.') or 'probe' in name:
            continue
        sp, sg, c = name[3:].split('_')
        g = groups.species_hops(sp)
        x = d.rename(columns={'flywire_id': 'id'})
        n = len(plan_trials(name, tier))
        rows += M.species_rows(lambda tr, x=x: x[x.trial == tr], g, sp, sg, 0 if c == 'real' else int(c[2:]), n)
    ga = groups.adult_hops()
    n4 = len(plan_trials('H4.real', tier))
    for c in plan('H4', tier)['conds']:
        x = raw[c['name']].rename(columns={'flywire_id': 'id'})
        seed = c['conn']['rewire_seed']
        rows += M.species_rows(lambda tr, x=x: x[x.trial == tr], ga, 'adult', 'signed', seed, n4)
    R = pd.DataFrame(rows)
    summ = M.species_summary(R)
    sel = S['definitions']['ordering_rows']
    row = {sp: summ[(summ.sp == sp) & (summ.sign == sg)].iloc[0] for sp, sg in sel.items()}
    ci = {}
    for sp, sg in sel.items():
        m_ = R[(R.sp == sp) & (R.sign == sg)]
        ci[sp] = dict(persist=stats.ratio_ci(m_[m_.real].persist, m_[~m_.real].persist, seed=5005),
                      norm=stats.ratio_ci(m_[m_.real].norm_post, m_[~m_.real].norm_post, seed=5005))
    order = lambda col: bool(row['worm'][col] < row['larva'][col] < row['adult'][col])
    probe = raw.get('H5.adult_unsigned_probe_meta', {})
    m = dict(summary=summ.to_dict('records'), ordering_rows=sel,
             persist_ratio={k: float(v['ratio']) for k, v in row.items()},
             norm_ratio={k: float(v['norm_ratio']) for k, v in row.items()},
             reach_pct={k: float(v['reach']) for k, v in row.items()}, ratio_ci=ci,
             order_persist_ratio=order('ratio'), order_norm_ratio=order('norm_ratio'), order_reach=order('reach'),
             adult_unsigned_saturated=probe.get('saturated'), adult_unsigned_probe=probe)
    C = apply_criteria('H5', m)
    npass = sum(bool(c['passed']) for c in C if c['id'].startswith('O'))
    v = 'SUPPORTED' if npass == 3 else ('PARTIALLY_SUPPORTED' if npass else 'NOT_SUPPORTED')
    rep = []
    for t in S['reproduction_tolerances']:
        for sp, orig in t['original'].items():
            key = {'persist_ratio': 'persist', 'norm_ratio': 'norm'}.get(t['metric'])
            new = m[t['metric']][sp]
            ok = abs(new - orig) <= 0.25 * abs(orig)
            if key:
                lo, hi = ci[sp][key]
                ok = ok or (lo <= orig <= hi)
            rep.append(dict(metric=f'{t["metric"]}[{sp}]', original=orig, new=new,
                            tolerance='±25% or original in 95% CI' if key else '±25%', within=bool(ok)))
    return dict(metrics=m, criteria=C, verdict=v, reproduction=rep)
