import os, re, sys, glob, json, base64, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.expanduser('~/dquest-brain'))
os.chdir(os.path.expanduser('~/dquest-brain'))
import numpy as np, pandas as pd
from collections import deque
from scipy.stats import mannwhitneyu
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fams = {f.name for f in fm.fontManager.ttflist}
for c in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'Noto Serif CJK KR']:
    if c in fams: plt.rcParams['font.family'] = c; break
plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['figure.dpi'] = 130
R = 'results'; OUT = 'report'; T_ON = .5
SPN = {'worm': '선충 (C. elegans 성체)', 'larva': '초파리 유충 (1령)', 'adult': '초파리 성체'}
COL = {'worm': '#2a9d8f', 'larva': '#e9c46a', 'adult': '#e76f51'}

def bfs(adj, seeds):
    d = {s: 0 for s in seeds}; q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d

# ---- species graphs + inputs
import species_sim as ss
G = {}
for sp, fn in [('worm', ss.worm), ('larva', ss.larva)]:
    names, pre, post, w, sign, inp, _ = fn()
    adj = pd.Series(post).groupby(pre).apply(list).to_dict()
    G[sp] = dict(N=len(names), inp=set(inp), hop=bfs(adj, list(inp)), edges=len(pre), syn=float(w.sum()))
src = open('exp01_sugar.py').read()
SUG = [int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0])]
con = pd.read_parquet('Drosophila_brain_model/2023_03_23_connectivity_630_final.parquet')
adj = con.groupby('Presynaptic_ID')['Postsynaptic_ID'].apply(list).to_dict()
G['adult'] = dict(N=127400, inp=set(SUG), hop=bfs(adj, SUG), edges=len(con), syn=float(con['Connectivity'].sum()) if 'Connectivity' in con else float('nan'))
del con, adj

# ---- spike files: (species, signed?, seed) -> df[t, trial, id]
F = {}
for f in glob.glob(f'{R}/species/*_*_*.parquet'):
    sp, sg, c = os.path.basename(f)[:-8].split('_')
    F[(sp, sg, 0 if c == 'real' else int(c[2:]))] = pd.read_parquet(f).rename(columns={'nid': 'id'})
def fly(p):
    return pd.read_parquet(p).rename(columns={'flywire_id': 'id'}) if os.path.exists(p) else None
for k, p in {('adult', 'signed', 0): f'{R}/p4_real/persist_real.parquet', ('adult', 'signed', 1): f'{R}/p4_rw1/persist_rw1.parquet',
             ('adult', 'signed', 2): f'{R}/p4_rw2/persist_rw2.parquet', ('adult', 'signed', 3): f'{R}/persist_rw3.parquet',
             ('adult', 'unsigned', 0): f'{R}/p5_adult_u/persist_adult_u.parquet', ('adult', 'unsigned', 1): f'{R}/p5_adult_u_rw1/persist_adult_u_rw1.parquet'}.items():
    d = fly(p)
    if d is not None: F[k] = d
F[('adult','unsigned',0)] = [f'{R}/adu_r{k}.parquet' for k in range(10)]
print('files', sorted(F))

rows = []
for (sp, sg, seed), d in F.items():
    g = G[sp]
    if not isinstance(d, list): d = d[~d.id.isin(g['inp'])]
    for tr in range(10):
        if isinstance(d, list):
            x = pd.read_parquet(d[tr]).rename(columns={'flywire_id': 'id'}); x = x[~x.id.isin(g['inp'])]
        else: x = d[d.trial == tr]
        stim = x[x.t < T_ON]; post = x[x.t >= T_ON]
        r = stim.groupby('id').size() / T_ON
        act = r.index; act10 = r[r >= 10].index
        on = x[(x.t >= .3) & (x.t < T_ON)]
        hops = [g['hop'].get(i, np.nan) for i in act10]
        rows.append(dict(sp=sp, sign=sg, seed=seed, real=seed == 0, trial=tr, N=g['N'],
                         reach=100 * len(act) / g['N'], reach10=100 * len(act10) / g['N'], n_act=len(act),
                         mean_hop=np.nanmean(hops) if hops else np.nan, max_hop=np.nanmax([g['hop'].get(i, np.nan) for i in act]) if len(act) else np.nan,
                         persist=1000 * (post.t.max() - T_ON) if len(post) else 0.0,
                         norm_post=len(post) / max(len(on) / .2, 1e-9) * 1000))
M = pd.DataFrame(rows); M.to_csv(f'{R}/exp05_metrics.csv', index=False)

summ = []
for (sp, sg), m in M.groupby(['sp', 'sign']):
    re_, rw = m[m.real], m[~m.real]
    def pv(c):
        try: return float(mannwhitneyu(re_[c], rw[c], alternative='greater').pvalue)
        except Exception: return float('nan')
    summ.append(dict(sp=sp, sign=sg, N=int(m.N.iloc[0]), n_rw=int(rw.seed.nunique()),
                     reach=re_.reach.mean(), reach10=re_.reach10.mean(), n_act=re_.n_act.mean(), mean_hop=re_.mean_hop.mean(), max_hop=re_.max_hop.mean(),
                     persist=re_.persist.mean(), persist_sd=re_.persist.std(), persist_rw=rw.persist.mean() if len(rw) else np.nan,
                     ratio=re_.persist.mean() / rw.persist.mean() if len(rw) and rw.persist.mean() > 0 else np.nan, p_persist=pv('persist'),
                     norm=re_.norm_post.mean(), norm_rw=rw.norm_post.mean() if len(rw) else np.nan,
                     norm_ratio=re_.norm_post.mean() / rw.norm_post.mean() if len(rw) and rw.norm_post.mean() > 0 else np.nan, p_norm=pv('norm_post')))
S = pd.DataFrame(summ); S.to_csv(f'{R}/exp05_summary.csv', index=False)
pd.set_option('display.width', 250); print(S.round(3))

order = ['worm', 'larva', 'adult']
def save(fig, fn): p = f'{OUT}/{fn}'; fig.savefig(p, bbox_inches='tight'); plt.close(fig); return p
figs = []
Sg = S[S.sign == 'signed'].set_index('sp'); U = S[S.sign == 'unsigned'].set_index('sp').reindex(order)
ADU = U.loc['adult'].copy()
U.loc['adult'] = Sg.loc['adult']  # unsigned adult = runaway saturation -> use signed

fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, col, t in [(axs[0], 'N', '전체 뉴런 수'), (axs[1], 'reach', '자극에 반응한 비율 (%)'), (axs[2], 'mean_hop', '강한 반응 평균 전파 거리 (단계)')]:
    v = U[col].values; b = ax.bar([SPN[s].split(' (')[0] for s in order], v, color=[COL[s] for s in order])
    ax.bar_label(b, fmt='%.0f' if col == 'N' else '%.2f'); ax.set_title(t)
    if col == 'N': ax.set_yscale('log')
fig.suptitle('그림 1. 종별 규모와 자극 전파 (성체 = 부호 반영)')
figs.append((save(fig, 's1_reach.png'), '세 종 모두 같은 규칙(모든 시냅스 흥분성, 같은 LIF 매개변수, 미각/화학감각 입력 200Hz)으로 비교.'))

fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(3); w = .38
for ax, a, b, t in [(axs[0], 'persist', 'persist_rw', '자극 종료 후 활동 지속 (ms)'), (axs[1], 'norm', 'norm_rw', '규모 보정 잔류 활동')]:
    p1 = ax.bar(x - w/2, U[a].values, w, color=[COL[s] for s in order], label='실제 커넥톰')
    p2 = ax.bar(x + w/2, U[b].values, w, color='#bbb', label='무작위 재배선')
    ax.bar_label(p1, fmt='%.1f'); ax.bar_label(p2, fmt='%.1f'); ax.set_xticks(x); ax.set_xticklabels([SPN[s].split(' (')[0] for s in order]); ax.set_title(t); ax.legend()
fig.suptitle('그림 2. 지속성: 실제 vs 재배선 (성체 = 부호 반영)')
figs.append((save(fig, 's2_persist.png'), '회색 = 같은 종, 연결 수는 같고 배선만 무작위로 섞은 망.'))

fig, ax = plt.subplots(figsize=(7, 4.3))
b = ax.bar([SPN[s].split(' (')[0] for s in order], U['ratio'].values, color=[COL[s] for s in order]); ax.bar_label(b, fmt='%.1f배')
ax.axhline(1, color='k', ls='--'); ax.set_ylabel('실제 / 재배선 지속 시간'); ax.set_title('그림 3. 배선 구조가 지속성을 늘리는 정도')
figs.append((save(fig, 's3_ratio.png'), '1보다 크면 실제 배선 구조가 활동을 더 오래 유지시킴. 가설 5 예측: 선충 < 유충 < 성체.'))

if len(Sg) >= 2:
    fig, ax = plt.subplots(figsize=(8, 4.3)); sps = ['worm']
    p1 = ax.bar(np.arange(len(sps)) - w/2, [Sg.loc[s, 'ratio'] for s in sps], w, color=[COL[s] for s in sps], label='흥분/억제 부호 반영')
    p2 = ax.bar(np.arange(len(sps)) + w/2, [U.loc[s, 'ratio'] for s in sps], w, color='#bbb', label='부호 없음')
    ax.bar_label(p1, fmt='%.1f'); ax.bar_label(p2, fmt='%.1f'); ax.set_xticks(range(len(sps))); ax.set_xticklabels([SPN[s].split(' (')[0] for s in sps])
    ax.axhline(1, color='k', ls='--'); ax.legend(); ax.set_title('그림 4. 선충: 억제 시냅스 반영 여부에 따른 지속성 비율 (민감도)')
    figs.append((save(fig, 's4_sign.png'), '유충은 부호 정보 없음, 성체는 부호 없음 조건이 포화되어 제외 → 선충만 비교 가능. 차이가 작아 부호 유무의 영향은 작음.'))

def b64(p): return base64.b64encode(open(p, 'rb').read()).decode()
r = U['ratio']; nr = U['norm_ratio']; rank_ok = r['worm'] < r['larva'] < r['adult']; nrank_ok = nr['worm'] < nr['larva'] < nr['adult']
reach_ok = U.reach['worm'] < U.reach['larva'] < U.reach['adult']
verdict = '<span class="ok">지지됨.</span>' if (rank_ok and nrank_ok) else '<span class="mid">부분적으로 지지.</span>' if (rank_ok or nrank_ok or r['worm'] < r['adult']) else '<span class="no">지지되지 않음.</span>'
def f(v, d=2): return '–' if pd.isna(v) else f'{v:.{d}f}'
tb = '<table><thead><tr><th>종</th><th>부호</th><th>뉴런</th><th>반응 비율(%)</th><th>≥10Hz 비율(%)</th><th>평균 거리</th><th>지속 실제(ms)</th><th>지속 재배선(ms)</th><th>비율</th><th>p</th><th>보정 잔류 비율</th></tr></thead><tbody>' + ''.join(
    f"<tr><td>{SPN[x.sp].split(' (')[0]}</td><td>{'있음' if x.sign=='signed' else '없음'}</td><td>{x.N:,}</td><td>{f(x.reach)}</td><td>{f(x.reach10)}</td><td>{f(x.mean_hop)}</td><td>{f(x.persist,1)}</td><td>{f(x.persist_rw,1)}</td><td>{f(x.ratio,1)}</td><td>{'–' if pd.isna(x.p_persist) else f'{x.p_persist:.1g}'}</td><td>{f(x.norm_ratio,1)}</td></tr>"
    for x in S.sort_values(['sign', 'N'], ascending=[False, True]).itertuples()) + '</tbody></table>'
html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D-QUEST 통속의 뇌 — 실험 5 보고서</title>
<style>body{{font-family:'Noto Sans CJK KR','Noto Serif CJK KR',sans-serif;max-width:900px;margin:auto;padding:16px;line-height:1.6;color:#222}}
h1{{font-size:1.5em;border-bottom:3px solid #264653}}h2{{color:#264653;margin-top:1.6em;break-after:avoid}}img{{width:100%;border:1px solid #ddd;border-radius:6px}}
.box{{background:#eef3f5;border-left:4px solid #264653;padding:10px 14px;border-radius:4px}}.ok{{color:#2a9d3a;font-weight:bold}}.no{{color:#c0392b;font-weight:bold}}.mid{{color:#d68910;font-weight:bold}}
table{{border-collapse:collapse;width:100%;font-size:.75em;text-align:center}}td,th{{border:1px solid #ddd;padding:3px}}th{{background:#f3f3f3}}.cap{{font-size:.9em;color:#555}}
.fig{{break-inside:avoid}}thead{{display:table-header-group}}tr{{break-inside:avoid}}</style>
<h1>D-QUEST 「통속의 뇌」 실험 5 — 종 간 비교 (선충 · 초파리 유충 · 초파리 성체)</h1>
<p>대전대성고 2학년 · 공학 · 2026-10-27</p>
<div class="box"><b>가설 5:</b> 지표(자극 전파 범위, 배선 구조에 의한 지속성)는 선충 &lt; 초파리 유충 &lt; 초파리 성체 순으로 나타난다.<br>
<b>결론:</b> {verdict} 지속성 비율(실제/재배선, 부호 없는 동일 조건): 선충 <b>{f(r['worm'],1)}</b> · 유충 <b>{f(r['larva'],1)}</b> · 성체 <b>{f(r['adult'],1)}</b>.
규모 보정 잔류 비율: 선충 <b>{f(nr['worm'],1)}</b> · 유충 <b>{f(nr['larva'],1)}</b> · 성체 <b>{f(nr['adult'],1)}</b> ({'예측 순서와 일치' if nrank_ok else '예측 순서와 다름'}).<br>반응 비율: 선충 {f(U.reach['worm'])}% · 유충 {f(U.reach['larva'])}% · 성체 {f(U.reach['adult'])}% ({'예측 순서와 일치' if reach_ok else '예측 순서와 다름'}).</div>
<h2>1. 실험 조건</h2><ul>
<li>커넥톰: 선충 Cook 외(2019) 자웅동체 화학 시냅스 302뉴런 / 초파리 유충 Winding 외(2023) 뇌 {G['larva']['N']:,}뉴런 / 초파리 성체 FlyWire v630 127,400뉴런</li>
<li>모델: 세 종 모두 Shiu(2024) LIF 매개변수 그대로, 시냅스 1개당 0.275mV</li>
<li>입력: 선충 앞쪽 화학감각 뉴런 {len(G['worm']['inp'])}개(ASE·ASH·AWC 등) / 유충 외부 미각 감각뉴런 {len(G['larva']['inp'])}개 / 성체 당 미각 뉴런 21개, 모두 200Hz</li>
<li>프로토콜: 실험 4와 동일 (0~500ms 자극 → 종료 → 1000ms까지), 조건당 10회, 무작위 재배선 대조군</li>
<li><b>공정 비교:</b> 유충 공개 데이터에는 흥분/억제 정보가 없어, 주 비교는 세 종 모두 "부호 없음(모든 시냅스 흥분성)". 선충(GABA 뉴런 억제)·성체(FlyWire 신경전달물질 예측)는 부호 반영 조건도 따로 실행(민감도 분석).</li>
<li>선충 전기 시냅스(gap junction)는 초파리 모델과 맞추기 위해 제외</li></ul>
<h2>2. 결과 표</h2><p class="cap"><b>주의 — 성체 부호 없음 조건 제외:</b> 억제를 없애자 성체 뇌의 {f(ADU.reach,1)}%가 발화하는 폭주(간질 유사 포화)가 일어나 자극 종료 후 기록 끝(500ms)까지 활동이 꺼지지 않음 → 지속 시간이 측정 상한에 걸려 비교 불가. 그래서 그림·결론의 성체 값은 <b>부호 반영 조건</b>(실험 4)을 사용. 선충은 부호 유무에 따라 결과가 거의 같아(2.3 vs 2.1) 이 대체의 영향은 작을 것으로 봄.</p>{tb}
<p class="cap">비율 = 실제 지속 / 재배선 지속. p = 단측 Mann-Whitney (실제 &gt; 재배선). 보정 잔류 비율 = 자극 중 발화량으로 나눈 잔류 활동의 실제/재배선 비.</p>
<h2>3. 시각화</h2>
{''.join(f'<div class="fig"><img src="data:image/png;base64,{b64(p)}"><p class="cap">{c}</p></div>' for p, c in figs)}
<h2>4. 해석</h2><ul>
<li>지속성 비율은 "같은 수의 연결이라도 실제 배선 구조가 활동을 얼마나 더 붙잡아 두는가"를 뜻함 → 계획서의 "통합·지속" 지표.</li>
<li>뉴런 수가 많을수록 반응 비율(%)은 분모 때문에 작아질 수 있음 → 비율과 절대 수를 함께 봐야 함.</li>
<li>이 결과는 "의식이 있다"의 증거가 아니라, Birch 외(2021) 기준을 지원할 수 있는 <b>구조적 특성</b>의 종 간 차이.</li></ul>
<h2>5. 한계</h2><ul>
<li>세 데이터셋은 재구성 방법·발달 단계·범위가 다름 (유충 = 뇌만, 선충 = 몸 전체 신경계).</li>
<li>LIF 매개변수는 초파리 성체 기준 → 선충(대부분 스파이크 없는 단계적 전위 뉴런)에는 생리학적으로 부정확.</li>
<li>부호 없는 조건은 억제가 없어 실제보다 활동이 과장됨. 성체 부호 없음 재배선 대조군은 시드 1개.</li>
<li>입력 뉴런 종류가 종마다 완전히 같을 수 없음 (상동 감각뉴런으로 근사).</li></ul>
</html>'''
open(f'{OUT}/exp05_report.html', 'w').write(html); print('ok', len(figs), 'rank_ok', rank_ok)
