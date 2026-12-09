"""Figures for the verification report: the original figure types plus behaviour plots (matplotlib, Korean font)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..common import MN9

C_NEW, C_OLD, C_RW = '#1f77b4', '#9aa5b1', '#e76f51'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fams = {f.name for f in fm.fontManager.ttflist}
    for c in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'Noto Serif CJK KR']:
        if c in fams:
            plt.rcParams['font.family'] = c; break
    plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['figure.dpi'] = 120
    return plt


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); __import__('matplotlib.pyplot').pyplot.close(fig)
    return path


def h1(m: dict, body: dict, D: Path) -> list:
    plt = _plt(); out = []
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    pt = np.array(m['mn9_per_trial'])
    ax[0].bar(range(len(pt)), pt, color=C_NEW); ax[0].axhline(84.1, color=C_OLD, ls='--', label='10월 평균 84.1 Hz')
    ax[0].axhspan(84.1 * .85, 84.1 * 1.15, color=C_OLD, alpha=.15, label='허용 범위 ±15%')
    ax[0].set_xlabel('시행'); ax[0].set_ylabel('MN9 발화율 (Hz)'); ax[0].set_title('시행별 MN9 발화율'); ax[0].legend(fontsize=8)
    top = m['top_downstream'][:20]
    ax[1].barh(range(len(top))[::-1], [v for _, v in top], color=[('#d62728' if i == MN9 else C_NEW) for i, _ in top])
    ax[1].set_yticks(range(len(top))[::-1]); ax[1].set_yticklabels([('MN9' if i == MN9 else str(i)[-6:]) for i, _ in top], fontsize=7)
    ax[1].set_xlabel('평균 발화율 (Hz)'); ax[1].set_title('하류 뉴런 상위 20 (입력 제외)')
    out.append(save(fig, D / 'figures/H1_mn9.png'))
    if body and 'H1.sugar150' in body:
        out.append(behaviour_traces(body['H1.sugar150'], body.get('H1.nostim'), m['behaviour_threshold']['threshold_rad'],
                                    1000.0, 'H1: 당 150 Hz (0–1000 ms) 동안 주둥이 각도', D / 'figures/H1_behaviour.png'))
    return out


def behaviour_traces(df, base, thr, off, title, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for k, d in df.groupby('trial'):
        ax.plot(d.t_ms, d.q_rostrum.abs(), color=C_NEW, lw=.7, alpha=.6, label='자극 시행' if k == 0 else None)
    if base is not None:
        for k, d in base.groupby('trial'):
            ax.plot(d.t_ms, d.q_rostrum.abs(), color=C_OLD, lw=.7, alpha=.8, label='무자극 기준선' if k == 0 else None)
    ax.axhline(thr, color='#d62728', ls='--', lw=1, label=f'문턱 {thr:.3f} rad')
    ax.axvspan(0, off, color='#fde047', alpha=.15, label='자극 ON')
    ax.set_xlabel('시간 (ms)'); ax.set_ylabel('|주둥이(rostrum) 각도| (rad)'); ax.set_title(title); ax.legend(fontsize=8, ncol=4)
    return save(fig, path)


def h2(m: dict, body: dict, D: Path) -> list:
    plt = _plt(); out = []
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    hs, hb = m['sugar']['hop_dist'], m['bitter']['hop_dist']
    ks = sorted({int(k) for k in list(hs) + list(hb)})
    x = np.arange(len(ks))
    ax[0].bar(x - .2, [hs.get(str(k), hs.get(k, 0)) for k in ks], .4, color=C_NEW, label='당')
    ax[0].bar(x + .2, [hb.get(str(k), hb.get(k, 0)) for k in ks], .4, color=C_RW, label='쓴맛')
    ax[0].set_xticks(x); ax[0].set_xticklabels([str(k) for k in ks]); ax[0].set_xlabel('입력에서의 거리 (단계)')
    ax[0].set_ylabel('반응 뉴런 수'); ax[0].set_title('전파 거리 분포'); ax[0].legend()
    ax[1].bar(['당', '쓴맛'], [m['sugar_downstream'], m['bitter_downstream']], color=[C_NEW, C_RW])
    ax[1].bar(['당', '쓴맛'], [412, 62], fill=False, edgecolor='k', ls='--', label='10월')
    ax[1].set_ylabel('하류 반응 뉴런 수'); ax[1].set_title(f'반응 뉴런 수 (Jaccard {m["jaccard"]:.3f})'); ax[1].legend()
    out.append(save(fig, D / 'figures/H2_spread.png'))
    if body and 'H2.bitter150' in body:
        out.append(behaviour_traces(body['H2.bitter150'], None, m['behaviour_threshold']['threshold_rad'], 1000.0,
                                    'H2: 쓴맛 150 Hz 동안 주둥이 각도', D / 'figures/H2_behaviour.png'))
    return out


def h2b(m: dict, D: Path) -> list:
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, key, col, name in [(ax[0], 'bitter', C_RW, '쓴맛'), (ax[1], 'sugar', C_NEW, '당')]:
        bn = m[key]['by_neuropil']
        items = sorted(bn.items(), key=lambda kv: -kv[1])[:15]
        a.barh(range(len(items))[::-1], [v for _, v in items], color=col)
        a.set_yticks(range(len(items))[::-1]); a.set_yticklabels([k for k, _ in items], fontsize=8)
        a.set_title(f'{name}: 주 영역 (통합 영역 비율 {m[key]["integrative_frac"] * 100:.1f}%)'); a.set_xlabel('뉴런 수')
    return [save(fig, D / 'figures/H2b_neuropil.png')]


def _heat(ax, M, title, fmt='{:.1f}', cmap='viridis', vmin=None, vmax=None):
    LV = [0, 50, 100, 150, 200]
    A = np.array([[M.get(str(b), M.get(b, {})).get(str(s), M.get(str(b), M.get(b, {})).get(s, np.nan)) for b in LV] for s in LV], float)
    im = ax.imshow(A, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(5)); ax.set_xticklabels(LV); ax.set_yticks(range(5)); ax.set_yticklabels(LV)
    ax.set_xlabel('쓴맛 (Hz)'); ax.set_ylabel('당 (Hz)'); ax.set_title(title, fontsize=10)
    for i in range(5):
        for j in range(5):
            if not np.isnan(A[i, j]):
                ax.text(j, i, fmt.format(A[i, j]), ha='center', va='center', color='w', fontsize=7)
    return im


def h3(m: dict, oct_mn9: pd.DataFrame, D: Path) -> list:
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    _heat(ax[0], m['mn9'], f'MN9 (Hz), 시행 {m["n_trials"]}회', vmin=0, vmax=100)
    _heat(ax[1], {str(b): {str(s): float(oct_mn9.loc[s, b]) for s in oct_mn9.index} for b in oct_mn9.columns},
          'MN9 (Hz), 10월 (10회)', vmin=0, vmax=100)
    _heat(ax[2], m['trade'], f'절충 지수 (Hz), 평균 {m["mean_trade_hz"]:.1f}', cmap='coolwarm', vmin=-80, vmax=80)
    out = [save(fig, D / 'figures/H3_tables.png')]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    LV = [0, 50, 100, 150, 200]
    for s in LV[1:]:
        ax.plot(LV, [m['mn9'][str(b) if str(b) in m['mn9'] else b][str(s) if str(s) in m['mn9'][str(b) if str(b) in m['mn9'] else b] else s] for b in LV], 'o-', label=f'당 {s}')
        ax.plot(LV, [oct_mn9.loc[s, b] for b in LV], ':', color='gray', lw=.8)
    ax.set_xlabel('쓴맛 (Hz)'); ax.set_ylabel('MN9 (Hz)'); ax.set_title('쓴맛 세기에 따른 MN9 (점선 = 10월)'); ax.legend(fontsize=8)
    out.append(save(fig, D / 'figures/H3_curves.png'))
    return out


def per(m: dict, D: Path) -> list:
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    _heat(ax[0], m['per_probability'], '주둥이 신장 확률', fmt='{:.2f}', vmin=0, vmax=1)
    _heat(ax[1], m['per_peak_rad'], '최대 각도 (rad)', fmt='{:.2f}', vmin=0, vmax=1.2)
    return [save(fig, D / 'figures/H3PER_heatmaps.png')]


def h4(m: dict, D: Path) -> list:
    plt = _plt()
    R = pd.DataFrame(m['rows'])
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, col, name in [(ax[0], 'persist_ms', '자극 종료 후 지속 시간 (ms)'), (ax[1], 'norm_post', '정규화 잔류')]:
        a.boxplot([R[R.cond == 'real'][col], R[R.cond != 'real'][col]])
        a.set_xticks([1, 2]); a.set_xticklabels(['실제', f'재배선 ({m["n_seeds"]} seeds)'])
        a.set_title(name)
    ps = m['per_seed']
    ks = sorted(ps, key=lambda c: int(c[2:]))
    ax[2].bar(range(len(ks)), [ps[k]['persist_ratio'] for k in ks], color=C_NEW, label='지속 시간 비')
    ax[2].plot(range(len(ks)), [ps[k]['norm_ratio'] for k in ks], 'o', color=C_RW, label='정규화 잔류 비')
    ax[2].axhline(3, color='k', ls='--', lw=.8, label='기준 3')
    ax[2].set_xticks(range(len(ks))); ax[2].set_xticklabels([k[2:] for k in ks]); ax[2].set_xlabel('재배선 seed')
    ax[2].set_title('seed별 비 (실제/재배선)'); ax[2].legend(fontsize=7)
    return [save(fig, D / 'figures/H4_persist.png')]


def h5(m: dict, D: Path) -> list:
    plt = _plt()
    sp = ['worm', 'larva', 'adult']; nm = ['선충', '유충', '성체']
    orig = dict(persist_ratio=dict(worm=2.1, larva=8.6, adult=6.2), norm_ratio=dict(worm=1.8, larva=2.6, adult=3.2),
                reach_pct=dict(worm=12.98, larva=8.63, adult=0.28))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, key, title in [(ax[0], 'reach_pct', '반응 비율 (%)'), (ax[1], 'persist_ratio', '지속성 비 (실제/재배선)'),
                          (ax[2], 'norm_ratio', '보정 잔류 비')]:
        x = np.arange(3)
        a.bar(x - .2, [m[key][s] for s in sp], .4, color=C_NEW, label='이번')
        a.bar(x + .2, [orig[key][s] for s in sp], .4, color=C_OLD, label='10월')
        if key != 'reach_pct':
            ci = [m['ratio_ci'][s]['persist' if key == 'persist_ratio' else 'norm'] for s in sp]
            a.errorbar(x - .2, [m[key][s] for s in sp], yerr=np.abs(np.array(ci).T - np.array([m[key][s] for s in sp])),
                       fmt='none', color='k', lw=.8)
        a.set_xticks(x); a.set_xticklabels(nm); a.set_title(title); a.legend(fontsize=8)
    return [save(fig, D / 'figures/H5_species.png')]
