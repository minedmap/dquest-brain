import os, re, sys, pickle, base64, json, warnings
warnings.filterwarnings('ignore')
os.chdir(os.path.expanduser('~/dquest-brain/Drosophila_brain_model')); sys.path.insert(0, '.')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from collections import deque

fams = {f.name for f in fm.fontManager.ttflist}
for c in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'Noto Serif CJK KR', 'NanumGothic']:
    if c in fams: plt.rcParams['font.family'] = c; break
plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['figure.dpi'] = 130

OUT = os.path.expanduser('~/dquest-brain/report'); os.makedirs(OUT, exist_ok=True)
R = '../results'; T = 1.0; MN9 = 720575940660219265
CS, CB = '#ff9f1c', '#6a4c93'   # sugar orange, bitter purple
src = open('../exp01_sugar.py').read()
SUGAR = [int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0])]
asrc = open('../analyze_exp02.py').read()
BITTER = [int(x) for x in re.findall(r'7205759\d+', asrc.split('BITTER = [')[1].split(']')[0])]
S = json.load(open(f'{R}/exp02_summary.json'))
sug = pd.read_parquet(f'{R}/sugar_n30.parquet'); bit = pd.read_parquet(f'{R}/bitter_n30.parquet')

sez = pickle.load(open('sez_neurons.pickle', 'rb'))
name = {i: k for k, ids in sez.items() for i in ids}
for i, s in enumerate(SUGAR): name.setdefault(s, f'sugar GRN {i+1}')
for i, s in enumerate(BITTER): name.setdefault(s, f'bitter GRN {i+1}')
name[MN9] = 'MN9'
lab = lambda i: name.get(i, f'…{str(i)[-6:]}')

def rates(df):
    n = df.trial.nunique()
    per = df.groupby(['flywire_id', 'trial']).size().unstack(fill_value=0).reindex(columns=range(n), fill_value=0)
    return per.mean(1), per.std(1)
rs, ss = rates(sug); rb, sb = rates(bit)
ds = rs.drop(SUGAR, errors='ignore').sort_values(ascending=False); ds = ds[ds > 0]
db = rb.drop(BITTER, errors='ignore').sort_values(ascending=False); db = db[db > 0]

con = pd.read_parquet('2023_03_23_connectivity_630_final.parquet')
adj = con.groupby(con.columns[0])[con.columns[1]].apply(list).to_dict()
def hops(seeds):
    d = {s: 0 for s in seeds}; q = deque(seeds)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d
hs, hb = hops(SUGAR), hops(BITTER)

def save(fig, fn):
    p = f'{OUT}/{fn}'; fig.savefig(p, bbox_inches='tight'); plt.close(fig); return p
figs = []

# 1 raster side by side
fig, axs = plt.subplots(1, 2, figsize=(12, 6.5), sharex=True)
for ax, df, inp, dn, col, ttl in [(axs[0], sug, SUGAR, ds, CS, '당 자극'), (axs[1], bit, BITTER, db, CB, '쓴맛 자극')]:
    order = inp + list(dn.index[:40]); d0 = df[df.trial == 0]
    for y, nid in enumerate(order):
        t = d0.loc[d0.flywire_id == nid, 't'].values
        c = '#d62728' if nid == MN9 else (col if nid in inp else '#1f77b4')
        ax.vlines(t, y + .1, y + .9, color=c, lw=.6)
    ax.axhline(len(inp), color='k', lw=.6, ls='--'); ax.set_ylim(61, 0); ax.set_xlim(0, T)
    ax.set_yticks([len(inp) / 2, len(inp) + 20]); ax.set_yticklabels(['입력\n21개', '하류\n상위 40'])
    ax.set_xlabel('시간 (s)'); ax.set_title(f'{ttl} — 하류 반응 {len(dn)}개')
fig.suptitle('그림 1. 스파이크 래스터 비교 (1회차). 쓴맛은 하류 뉴런이 40개도 채 안 되게 빈칸이 많음', y=1.0)
figs.append((save(fig, 'g1_raster.png'), '같은 세기(150Hz)·같은 수(21개)의 입력인데 쓴맛 쪽 하류 반응이 훨씬 적다.'))

# 2 counts
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = ['반응한 하류 뉴런\n(>0Hz)', '강하게 반응\n(≥10Hz)', '매우 강하게\n(≥50Hz)']
vs = [len(ds), (ds >= 10).sum(), (ds >= 50).sum()]; vb = [len(db), (db >= 10).sum(), (db >= 50).sum()]
x = np.arange(3); w = .38
b1 = ax.bar(x - w/2, vs, w, color=CS, label='당'); b2 = ax.bar(x + w/2, vb, w, color=CB, label='쓴맛')
ax.bar_label(b1); ax.bar_label(b2); ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('뉴런 수'); ax.legend()
ax.set_title(f'그림 2. 반응 범위 — 당 {len(ds)}개 vs 쓴맛 {len(db)}개 (약 {len(ds)/max(len(db),1):.1f}배 차이)')
figs.append((save(fig, 'g2_counts.png'), f'뇌 전체 약 12.7만 개 중 당은 {S["sugar"]["pct_brain"]}%, 쓴맛은 {S["bitter"]["pct_brain"]}%만 반응.'))

# 3 hop distribution
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, key, ttl in [(axs[0], 'hop_dist', '반응한 전체'), (axs[1], 'hop_dist10', '≥10Hz 뉴런만')]:
    hops_ = [1, 2, 3]
    a = [S['sugar'][key].get(str(h), 0) for h in hops_]; b = [S['bitter'][key].get(str(h), 0) for h in hops_]
    x = np.arange(3); p1 = ax.bar(x - w/2, a, w, color=CS, label='당'); p2 = ax.bar(x + w/2, b, w, color=CB, label='쓴맛')
    ax.bar_label(p1); ax.bar_label(p2); ax.set_xticks(x); ax.set_xticklabels([f'{h}단계' for h in hops_])
    ax.set_xlabel('입력 뉴런에서 시냅스 몇 번 건너갔나'); ax.set_ylabel('뉴런 수'); ax.set_title(ttl); ax.legend()
fig.suptitle('그림 3. 신호가 퍼진 거리 (그래프 최단 경로 홉 수)')
figs.append((save(fig, 'g3_hops.png'), f'쓴맛 신호는 최대 2단계, 강한 반응은 평균 {S["bitter"]["mean_hop10"]}단계에서 멈춤. 당은 3단계까지, 평균 {S["sugar"]["mean_hop10"]}단계. → 쓴맛 = 짧은 경로에 국한.'))

# 4 rate distribution
fig, ax = plt.subplots(figsize=(9, 4.5))
lo = max(min(ds.min(), db.min()), .03); bins = np.logspace(np.log10(lo), np.log10(max(ds.max(), db.max())), 35)
ax.hist(ds.values, bins=bins, color=CS, alpha=.7, label=f'당 ({len(ds)})'); ax.hist(db.values, bins=bins, color=CB, alpha=.7, label=f'쓴맛 ({len(db)})')
ax.set_xscale('log'); ax.set_xlabel('발화율 (Hz, 로그)'); ax.set_ylabel('뉴런 수'); ax.legend()
ax.set_title('그림 4. 하류 뉴런 발화율 분포')
figs.append((save(fig, 'g4_dist.png'), '강도 분포 모양은 비슷하나 쓴맛은 뉴런 수 자체가 적다.'))

# 5 PSTH
bins_t = np.arange(0, T + .01, .01)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=False)
for df, inp, dn, col, l in [(sug, SUGAR, ds, CS, '당'), (bit, BITTER, db, CB, '쓴맛')]:
    for ax, ids, ls in [(axs[0], inp, '--'), (axs[0], list(dn.index[:40]), '-')]:
        h, _ = np.histogram(df[df.flywire_id.isin(ids)]['t'].values, bins_t)
        ax.plot(bins_t[:-1], h / (30 * len(ids) * .01), color=col, ls=ls, label=f'{l} {"입력" if ls=="--" else "하류 상위40"}')
    h, _ = np.histogram(df[df.flywire_id == MN9]['t'].values, bins_t)
    axs[1].plot(bins_t[:-1], h / (30 * .01), color=col, label=f'{l} 자극 시 MN9')
axs[0].set_title('입력 vs 하류 평균 발화율'); axs[1].set_title('섭식 운동 뉴런 MN9')
for ax in axs: ax.set_xlabel('시간 (s)'); ax.set_ylabel('Hz'); ax.legend(fontsize=8)
fig.suptitle('그림 5. 시간에 따른 발화율 (30회 평균)')
figs.append((save(fig, 'g5_psth.png'), f'MN9: 당 자극 시 {S["sugar"]["mn9"]}Hz, 쓴맛 자극 시 {S["bitter"]["mn9"]}Hz → 쓴맛은 섭식 운동을 일으키지 않음.'))

# 6 overlap
ov = S['overlap']
fig, ax = plt.subplots(figsize=(8, 2.8))
parts = [(ov['sugar_only'], CS, f'당에만 {ov["sugar_only"]}'), (ov['both'], '#2a9d3a', f'공통 {ov["both"]}'), (ov['bitter_only'], CB, f'쓴맛에만 {ov["bitter_only"]}')]
left = 0
for v, c, l in parts:
    ax.barh(0, v, left=left, color=c, label=l); left += v
ax.set_yticks([]); ax.set_xlabel('하류 뉴런 수'); ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, -.35))
ax.set_title(f'그림 6. 두 자극이 활성화한 뉴런의 겹침 (자카드 유사도 {ov["jaccard"]})')
figs.append((save(fig, 'g6_overlap.png'), f'공통 뉴런 {ov["both"]}개, 10Hz 이상 공통 {ov["both10"]}개 → 당과 쓴맛은 거의 완전히 분리된 경로를 사용.'))

# 7 top 15 bitter downstream
t15 = db.head(15)
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(range(len(t15)), t15.values, xerr=sb[t15.index].values, color=CB, capsize=2)
ax.set_yticks(range(len(t15))); ax.set_yticklabels([f'{lab(i)} ({hb.get(i,"?")}단계)' for i in t15.index], fontsize=9)
ax.invert_yaxis(); ax.set_xlabel('평균 발화율 (Hz, 오차막대=표준편차)')
ax.set_title('그림 7. 쓴맛 자극에 가장 강하게 반응한 하류 뉴런 15개')
figs.append((save(fig, 'g7_bitter_top.png'), '괄호 안은 입력에서의 거리. 대부분 1단계(입력과 직접 연결된 뉴런).'))

def b64(p): return base64.b64encode(open(p, 'rb').read()).decode()
rows = ''.join(f'<tr><td>{k}</td><td>{a}</td><td>{b}</td></tr>' for k, a, b in [
    ('반응한 하류 뉴런', S['sugar']['active'], S['bitter']['active']),
    ('≥10Hz 뉴런', S['sugar']['act10'], S['bitter']['act10']),
    ('뇌 전체 대비 비율', f"{S['sugar']['pct_brain']}%", f"{S['bitter']['pct_brain']}%"),
    ('최대 전파 거리', f"{S['sugar']['max_hop']}단계", f"{S['bitter']['max_hop']}단계"),
    ('강한 반응 평균 거리', f"{S['sugar']['mean_hop10']}단계", f"{S['bitter']['mean_hop10']}단계"),
    ('하류 총 발화량', f"{int(S['sugar']['total_rate'])} Hz", f"{int(S['bitter']['total_rate'])} Hz"),
    ('MN9 (섭식 운동)', f"{S['sugar']['mn9']} Hz", f"{S['bitter']['mn9']} Hz")])
html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D-QUEST 통속의 뇌 — 실험 2 보고서</title>
<style>body{{font-family:'Noto Sans CJK KR','Noto Serif CJK KR',sans-serif;max-width:900px;margin:auto;padding:16px;line-height:1.6;color:#222}}
h1{{font-size:1.5em;border-bottom:3px solid {CB}}}h2{{color:{CB};margin-top:1.6em;break-after:avoid}}img{{width:100%;border:1px solid #ddd;border-radius:6px}}
.box{{background:#f5f1fa;border-left:4px solid {CB};padding:10px 14px;border-radius:4px}}.no{{color:#c0392b;font-weight:bold}}
table{{border-collapse:collapse;width:100%;font-size:.9em}}td,th{{border:1px solid #ddd;padding:5px 8px}}th{{background:#eee}}.cap{{font-size:.9em;color:#555}}
.fig{{break-inside:avoid}}thead{{display:table-header-group}}tr{{break-inside:avoid}}</style>
<h1>D-QUEST 「통속의 뇌」 실험 2 — 혐오 자극의 전파 범위</h1>
<p>대전대성고 2학년 · 공학 · 2026-10-26</p>
<div class="box"><b>가설 2:</b> 혐오 자극(쓴맛)은 운동 출력으로 가는 짧은 경로뿐 아니라 통합 영역의 활동도 바꾼다.<br>
<b>결론:</b> <span class="no">이 모델·조건에서는 지지되지 않음.</span> 쓴맛 자극은 당 자극보다 <b>{S['sugar']['active']/max(S['bitter']['active'],1):.1f}배 적은</b> 뉴런({S['bitter']['active']}개)만 활성화했고, 입력에서 <b>최대 2단계</b>까지만 퍼졌다. 단, 이 모델은 억제 효과를 단독 자극으로는 볼 수 없어 결론은 잠정적(5절).</div>
<h2>1. 실험 조건</h2><ul>
<li>모델·매개변수: 실험 1과 동일 (Shiu 2024 LIF, FlyWire v630, 뉴런 {S['n_total_neurons']:,}개)</li>
<li>자극: 쓴맛 감지 미각 뉴런(GRN) 21개, 150Hz 포아송 입력 — 당 실험과 같은 수·같은 세기</li>
<li>1초 × 30회 (Colab 계정 3개에서 10회씩 병렬, 각 약 10분)</li>
<li>비교 대조: 실험 1의 당 자극 결과</li>
<li>전파 거리: 커넥톰 그래프에서 입력 뉴런으로부터의 최단 시냅스 단계 수(홉)</li></ul>
<h2>2. 핵심 수치</h2><table><thead><tr><th>지표</th><th>당 자극</th><th>쓴맛 자극</th></tr></thead><tbody>{rows}
<tr><td>공통 하류 뉴런</td><td colspan="2">{ov['both']}개 (≥10Hz 공통 {ov['both10']}개, 자카드 {ov['jaccard']})</td></tr></tbody></table>
<h2>3. 시각화</h2>
{''.join(f'<div class="fig"><img src="data:image/png;base64,{b64(p)}"><p class="cap">{c}</p></div>' for p, c in figs)}
<h2>4. 해석</h2><ul>
<li><b>범위:</b> 쓴맛 신호는 소수 뉴런, 짧은 경로(1~2단계)에 국한 → "단순 반사 경로에서 끝나는가?"에 대해 이 모델에서는 "그렇다"에 가까움.</li>
<li><b>분리:</b> 당과 쓴맛은 하류 뉴런을 거의 공유하지 않음(공통 {ov['both']}개) → 두 감각이 서로 다른 회로로 처리됨.</li>
<li><b>행동 출력:</b> 쓴맛은 섭식 운동 뉴런 MN9를 전혀 활성화하지 않음(0Hz) → 실제 초파리 행동(쓴맛 거부)과 일치.</li></ul>
<h2>5. 한계와 주의</h2><ul>
<li><b>억제가 안 보임:</b> 이 LIF 모델은 자극이 없으면 모든 뉴런이 침묵(자발 활동 0). 쓴맛의 주된 효과로 알려진 <b>섭식 억제</b>는 이미 발화 중인 뉴런이 있어야 측정 가능 → 쓴맛 단독 실험으로는 억제 범위가 0으로 잡힘. 즉 "광범위하지 않다"는 결론은 <b>흥분성 전파</b>에 한정.</li>
<li>모델에 신경조절물질(도파민 등)·가소성 없음 → 실제 동물보다 전파가 좁게 나올 수 있음.</li>
<li>뉴런의 뇌 영역 정보(통합 영역 여부)는 아직 미부착 — 홉 수로 대신 측정.</li></ul>
<h2>6. 다음 단계</h2><ol>
<li><b>가설 3 (혼합 자극):</b> 당+쓴맛 동시 자극, 세기별 조합 → 쓴맛이 당 반응(MN9)을 얼마나 억제하는지 = 억제 범위 측정 가능</li>
<li>뉴런별 뇌 영역·세포 유형 주석 부착 → "통합 영역" 직접 판정</li>
<li>쓴맛 세기 변화(50~200Hz)에 따른 범위 변화</li></ol>
</html>'''
open(f'{OUT}/exp02_report.html', 'w').write(html)
print('ok', len(figs))
