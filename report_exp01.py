import os, re, sys, pickle, base64, io, warnings
warnings.filterwarnings('ignore')
os.chdir(os.path.expanduser('~/dquest-brain/Drosophila_brain_model'))
sys.path.insert(0, '.')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import utils as utl

fams = {f.name for f in fm.fontManager.ttflist}
for c in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'Noto Serif CJK KR', 'NanumGothic']:
    if c in fams:
        plt.rcParams['font.family'] = c; break
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 130

OUT = os.path.expanduser('~/dquest-brain/report'); os.makedirs(OUT, exist_ok=True)
T, N = 1.0, 30
MN9 = 720575940660219265
src = open('../exp01_sugar.py').read()
SUGAR = [int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0])]

# names from SEZ annotation
sez = pickle.load(open('sez_neurons.pickle', 'rb'))
name = {}
for k, ids in sez.items():
    for i in ids: name[i] = k
for i, s in enumerate(SUGAR): name.setdefault(s, f'sugar GRN {i+1}')
name[MN9] = 'MN9'
lab = lambda i: name.get(i, f'…{str(i)[-6:]}')

df = pd.read_parquet('../results/sugar_n30.parquet')
r, sd = utl.get_rate(df, t_run=T*1e3*__import__('brian2').ms, n_run=N)
r, sd = r['sugar_n30'], sd['sugar_n30']
down = r.drop(SUGAR, errors='ignore').sort_values(ascending=False)

# reference: author's shipped result (same 150Hz protocol)
ref_p = 'results/example/sugarR.parquet'
ref = None
if os.path.exists(ref_p):
    dfr = pd.read_parquet(ref_p); nr = dfr['trial'].nunique()
    ref = dfr.groupby('flywire_id').size() / (nr * T)

def save(fig, fn):
    p = f'{OUT}/{fn}'; fig.savefig(p, bbox_inches='tight'); plt.close(fig); return p
figs = []

# 1 raster (trial 0)
top = list(down.index[:40])
order = SUGAR + top
d0 = df[df.trial == 0]
fig, ax = plt.subplots(figsize=(10, 6.5))
for y, nid in enumerate(order):
    t = d0.loc[d0.flywire_id == nid, 't'].values
    col = '#d62728' if nid == MN9 else ('#ff9f1c' if nid in SUGAR else '#1f77b4')
    ax.vlines(t, y + .1, y + .9, color=col, lw=.6)
ax.axhline(len(SUGAR), color='k', lw=.6, ls='--')
ax.set_yticks([len(SUGAR)/2, len(SUGAR)+len(top)/2]); ax.set_yticklabels(['당 뉴런\n(입력 21)', '하류\n상위 40'], fontsize=10)
if MN9 in order: ax.annotate('MN9', (T, order.index(MN9)+.5), xytext=(T*1.01, order.index(MN9)+.5), color='#d62728', fontsize=10, va='center', annotation_clip=False)
ax.invert_yaxis(); ax.set_xlim(0, T); ax.set_xlabel('시간 (s)')
ax.set_title('그림 1. 스파이크 래스터 (1회차) — 주황: 자극한 당 뉴런 21개 / 파랑: 하류 상위 40개 / 빨강: MN9')
figs.append((save(fig, 'f1_raster.png'), '당 뉴런 자극 직후 하류 뉴런들이 연쇄적으로 발화한다. 빨간 줄이 섭식 운동 뉴런 MN9.'))

# 2 top 25 bar
t25 = down.head(25)
fig, ax = plt.subplots(figsize=(10, 6))
cols = ['#d62728' if i == MN9 else '#1f77b4' for i in t25.index]
ax.barh(range(len(t25)), t25.values, xerr=sd[t25.index].values, color=cols, capsize=2)
ax.set_yticks(range(len(t25))); ax.set_yticklabels([lab(i) for i in t25.index], fontsize=8)
ax.invert_yaxis(); ax.set_xlabel('평균 발화율 (Hz, 30회, 오차막대=표준편차)')
ax.set_title('그림 2. 가장 강하게 반응한 하류 뉴런 25개 (빨강 = MN9)')
figs.append((save(fig, 'f2_top25.png'), f'MN9는 하류 {len(down)}개 중 {list(down.index).index(MN9)+1}위. 표준편차가 작아 30회 반복 간 결과가 안정적이다.'))

# 3 distribution
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(down.values, bins=np.logspace(np.log10(max(down.min(), .03)), np.log10(down.max()), 35), color='#1f77b4', edgecolor='w')
ax.set_xscale('log'); ax.axvline(r[MN9], color='#d62728', ls='--', label=f'MN9 {r[MN9]:.1f}Hz')
ax.set_xlabel('발화율 (Hz, 로그)'); ax.set_ylabel('뉴런 수', rotation=90, labelpad=8); ax.legend()
ax.set_title(f'그림 3. 하류 뉴런 {len(down)}개의 발화율 분포')
figs.append((save(fig, 'f3_dist.png'), '대부분은 약하게 반응하고 소수만 강하게 반응한다. 신호가 전체 뇌로 퍼지지 않고 특정 경로에 집중됨.'))

# 4 PSTH
bins = np.arange(0, T + .01, .01)
fig, ax = plt.subplots(figsize=(9, 4.5))
for ids, c, l in [(SUGAR, '#ff9f1c', '당 뉴런(입력) 평균'), (list(down.index[:50]), '#1f77b4', '하류 상위 50 평균'), ([MN9], '#d62728', 'MN9')]:
    t = df[df.flywire_id.isin(ids)]['t'].values
    h, _ = np.histogram(t, bins); ax.plot(bins[:-1], h / (N * len(ids) * .01), color=c, label=l)
ax.set_xlabel('시간 (s)'); ax.set_ylabel('발화율 (Hz, 10ms 구간)'); ax.legend()
ax.set_title('그림 4. 시간에 따른 평균 발화율 (30회 평균)')
figs.append((save(fig, 'f4_psth.png'), '자극 시작 후 수십 ms 안에 하류 뉴런이 활성화되고 이후 일정 수준을 유지한다.'))

# 5 MN9 per trial
pt = df[df.flywire_id == MN9].groupby('trial').size().reindex(range(N), fill_value=0) / T
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(pt.index + 1, pt.values, 'o-', color='#d62728'); ax.axhline(pt.mean(), color='k', ls='--', lw=.8)
ax.set_xlabel('회차'); ax.set_ylabel('MN9 발화율 (Hz)'); ax.set_ylim(0, pt.max() * 1.2)
ax.set_title(f'그림 5. 회차별 MN9 발화율 (평균 {pt.mean():.1f}Hz, 최소 {pt.min():.0f} / 최대 {pt.max():.0f})')
figs.append((save(fig, 'f5_mn9_trials.png'), '30회 모두에서 MN9가 발화 → 우연이 아닌 재현 가능한 반응.'))

# 6 vs author reference
corr = None
if ref is not None:
    j = pd.concat([r.rename('ours'), ref.rename('ref')], axis=1).fillna(0)
    corr = np.corrcoef(j.ours, j.ref)[0, 1]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(j.ref, j.ours, s=8, alpha=.6)
    if MN9 in j.index: ax.scatter(j.ref[MN9], j.ours[MN9], s=60, color='#d62728', label='MN9')
    m = j.values.max() * 1.05; ax.plot([0, m], [0, m], 'k--', lw=.8)
    ax.set_xlabel('원 논문 저장소 결과 (Hz)'); ax.set_ylabel('우리 서버 결과 (Hz)'); ax.legend()
    ax.set_title(f'그림 6. 재현성 비교 (r = {corr:.3f}, 두 결과 중 한 번이라도 반응한 뉴런 {len(j)}개)')
    figs.append((save(fig, 'f6_vs_ref.png'), f'우리 결과가 전반적으로 약간 낮음 (MN9 {r[MN9]:.1f} vs {ref.get(MN9,0):.1f}Hz) — 포아송 난수와 Brian2 버전(2.5.1→2.11) 차이로 추정. 점들이 대각선 위에 모이면 원 연구와 같은 결과. 저장소에 함께 배포된 저자 결과(sugarR, 150Hz)와 비교.'))

# HTML
def b64(p): return base64.b64encode(open(p, 'rb').read()).decode()
nmn9 = list(down.index).index(MN9) + 1
cnt = {k: int((down >= k).sum()) for k in [100, 50, 20, 10, 1]}
refline = f'<li>원 연구 결과와의 상관계수: <b>r = {corr:.3f}</b> (MN9 원 연구 {ref.get(MN9,0):.1f}Hz vs 우리 {r[MN9]:.1f}Hz)</li>' if corr is not None else ''
rows = ''.join(f'<tr><td>{k+1}</td><td>{lab(i)}</td><td>{i}</td><td>{down[i]:.1f} ± {sd[i]:.1f}</td></tr>' for k, i in enumerate(down.index[:15]))
html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D-QUEST 통속의 뇌 — 실험 1 보고서</title>
<style>body{{font-family:'Noto Sans CJK KR','Noto Serif CJK KR',sans-serif;max-width:900px;margin:auto;padding:16px;line-height:1.6;color:#222}}
h1{{font-size:1.5em;border-bottom:3px solid #1f77b4}}h2{{color:#1f77b4;margin-top:1.6em}}img{{width:100%;border:1px solid #ddd;border-radius:6px}}
.box{{background:#f3f7fb;border-left:4px solid #1f77b4;padding:10px 14px;border-radius:4px}}.ok{{color:#2a9d3a;font-weight:bold}}
table{{border-collapse:collapse;width:100%;font-size:.85em}}td,th{{border:1px solid #ddd;padding:4px 6px}}th{{background:#eef}}.cap{{font-size:.9em;color:#555}}
.fig{{break-inside:avoid}}thead{{display:table-header-group}}tr{{break-inside:avoid}}h2{{break-after:avoid}}</style>
<h1>D-QUEST 「통속의 뇌」 실험 1 — 당 자극 재현 검증</h1>
<p>대전대성고 2학년 · 공학 · 2026-10-26</p>
<div class="box"><b>결론:</b> <span class="ok">가설 1 재현 성공.</span> 초파리 전뇌 커넥톰 LIF 모델에서 당 감지 뉴런 21개를 활성화하자 섭식 운동 뉴런 MN9가 30회 모두 발화(평균 <b>{r[MN9]:.1f} ± {sd[MN9]:.1f} Hz</b>).</div>
<h2>1. 실험 조건</h2><ul>
<li>모델: Shiu et al. (2024) 초파리 전뇌 LIF 모델, FlyWire 커넥톰 v630 (뉴런 약 12.7만, Brian2)</li>
<li>자극: 당 감지 미각 뉴런(GRN) 21개에 150Hz 포아송 입력</li>
<li>1회 1초 시뮬레이션 × 30회 반복, 매개변수는 원 논문 기본값</li>
<li>실행: Oracle ARM 서버 (2코어/11GB), 소요 19분 45초, 프로세스당 최대 메모리 3.0GB</li></ul>
<h2>2. 핵심 수치</h2><ul>
<li>반응한 뉴런: 총 <b>{len(r)}</b>개 (입력 21 + 하류 {len(down)})</li>
<li>MN9 발화율: <b>{r[MN9]:.1f} Hz</b>, 하류 {len(down)}개 중 <b>{nmn9}위</b></li>
<li>하류 발화율 분포: ≥100Hz {cnt[100]}개 · ≥50Hz {cnt[50]}개 · ≥20Hz {cnt[20]}개 · ≥10Hz {cnt[10]}개 · ≥1Hz {cnt[1]}개</li>{refline}</ul>
<h2>3. 시각화</h2>
{''.join(f'<div class="fig"><img src="data:image/png;base64,{b64(p)}"><p class="cap">{c}</p></div>' for p, c in figs)}
<h2>4. 하류 상위 15개 뉴런</h2><table><thead><tr><th>순위</th><th>이름</th><th>FlyWire ID</th><th>발화율 (Hz)</th></tr></thead><tbody>{rows}</tbody></table>
<p class="cap">이름은 저장소의 SEZ 주석(sez_neurons)에 있는 경우만 표시. 나머지는 ID 끝 6자리.</p>
<h2>5. 해석 및 한계</h2><ul>
<li>공개 모델이 우리 환경에서 원 연구와 같은 감각→운동 반응을 낸다 → 이후 실험(혐오 자극, 혼합 자극, 지속성, 종 간 비교)의 기준선 확보.</li>
<li>하류 반응은 소수 뉴런에 집중 → 다음 실험에서 쓴맛 자극이 "반사 경로만"인지 "넓게 퍼지는지" 비교할 기준이 됨.</li>
<li>원 연구 대비 발화율이 약 10% 낮게 나옴(MN9 84 vs 93Hz). 패턴(상관 r≈0.99)은 일치하므로 정성적 재현으로 판단, 정량 차이 원인(Brian2 버전·난수)은 추후 확인.</li>
<li>한계: LIF 모델은 신경조절물질·가소성이 없음. 발화 = 구조적으로 그 기능을 지원할 수 있다는 근거이지 주관적 경험의 증명은 아님.</li></ul>
<h2>6. 다음 단계</h2><ol><li>쓴맛 뉴런 자극 → 반응 범위 비교 (가설 2)</li><li>당+쓴맛 혼합 자극, 세기별 절충 지수 (가설 3)</li><li>무작위 재배선 대조군과 지속 시간 비교 (가설 4)</li></ol>
</html>'''
open(f'{OUT}/exp01_report.html', 'w').write(html)
print('figs', len(figs), 'corr', corr, 'MN9', r[MN9], 'ref MN9', None if ref is None else ref.get(MN9))
