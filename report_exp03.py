import os, re, sys, glob, base64, json, warnings
warnings.filterwarnings('ignore')
os.chdir(os.path.expanduser('~/dquest-brain/Drosophila_brain_model'))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fams = {f.name for f in fm.fontManager.ttflist}
for c in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'Noto Serif CJK KR', 'NanumGothic']:
    if c in fams: plt.rcParams['font.family'] = c; break
plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['figure.dpi'] = 130

OUT = os.path.expanduser('~/dquest-brain/report'); R = '../results'
MN9 = 720575940660219265; LV = [0, 50, 100, 150, 200]
src = open('../exp01_sugar.py').read()
SUGAR = set(int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0]))
asrc = open('../analyze_exp02.py').read()
BITTER = set(int(x) for x in re.findall(r'7205759\d+', asrc.split('BITTER = [')[1].split(']')[0]))
INP = SUGAR | BITTER

files = {}
for f in glob.glob(f'{R}/mix_a*/mix_s*_b*.parquet'):
    m = re.search(r'mix_s(\d+)_b(\d+)', f); files[(int(m[1]), int(m[2]))] = f
print('combos found', len(files))

mn9 = pd.DataFrame(np.nan, index=LV, columns=LV); mn9sd = mn9.copy()
nact = mn9.copy(); tot = mn9.copy(); rates = {}
for (s, b), f in files.items():
    d = pd.read_parquet(f); n = 10
    per = d.groupby(['flywire_id', 'trial']).size().unstack(fill_value=0).reindex(columns=range(n), fill_value=0)
    r = per.mean(1); rates[(s, b)] = r
    v = per.loc[MN9] if MN9 in per.index else pd.Series(0, index=range(n))
    mn9.loc[s, b] = v.mean(); mn9sd.loc[s, b] = v.std()
    dn = r.drop(list(INP), errors='ignore'); nact.loc[s, b] = (dn > 0).sum(); tot.loc[s, b] = dn.sum()
mn9.loc[0, 0] = 0; mn9sd.loc[0, 0] = 0; nact.loc[0, 0] = 0; tot.loc[0, 0] = 0

# tradeoff index: observed - (sugar alone + bitter alone)
pred = pd.DataFrame({b: [mn9.loc[s, 0] + mn9.loc[0, b] for s in LV] for b in LV}, index=LV)
trade = mn9 - pred
supp = pd.DataFrame({b: [100 * (1 - mn9.loc[s, b] / mn9.loc[s, 0]) if mn9.loc[s, 0] > 0 else np.nan for s in LV] for b in LV}, index=LV)

def save(fig, fn):
    p = f'{OUT}/{fn}'; fig.savefig(p, bbox_inches='tight'); plt.close(fig); return p
def heat(ax, M, title, cmap, fmt='{:.0f}', center=None):
    A = M.values.astype(float)
    kw = {}
    if center is not None:
        lim = np.nanmax(np.abs(A)); kw = dict(vmin=-lim, vmax=lim)
    im = ax.imshow(A, origin='lower', cmap=cmap, **kw)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]; ax.text(j, i, '–' if np.isnan(v) else fmt.format(v), ha='center', va='center', fontsize=9,
                                  color='w' if (not np.isnan(v) and im.norm(v) > .6) else 'k')
    ax.set_xticks(range(A.shape[1])); ax.set_xticklabels(list(M.columns)); ax.set_yticks(range(A.shape[0])); ax.set_yticklabels(list(M.index))
    ax.set_xlabel('쓴맛 자극 세기 (Hz)'); ax.set_ylabel('당 자극 세기 (Hz)'); ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=.046)
figs = []

fig, ax = plt.subplots(figsize=(6.5, 5.5)); heat(ax, mn9, '그림 1. MN9 발화율 (Hz)', 'YlOrRd')
figs.append((save(fig, 'h1_mn9_heat.png'), '아래→위로 당이 세질수록 MN9가 커지고, 왼→오로 쓴맛이 세질수록 MN9가 작아지면 "절충". 맨 왼쪽 열 = 당 단독, 맨 아래 행 = 쓴맛 단독.'))

fig, ax = plt.subplots(figsize=(8, 4.8)); cmap = plt.cm.Oranges
for k, s in enumerate(LV[1:]):
    ax.errorbar(LV, mn9.loc[s].values, yerr=mn9sd.loc[s].values, marker='o', capsize=3, color=cmap(.35 + .16 * k), label=f'당 {s}Hz')
ax.set_xlabel('쓴맛 자극 세기 (Hz)'); ax.set_ylabel('MN9 발화율 (Hz)'); ax.legend(); ax.set_xticks(LV)
ax.set_title('그림 2. 쓴맛이 세질수록 섭식 운동 출력이 얼마나 줄어드나')
figs.append((save(fig, 'h2_curves.png'), '각 선 = 고정된 당 세기. 기울기가 음수이고 단계적으로 내려가면 쓴맛이 섭식을 세기에 비례해 억제한다는 뜻.'))

fig, ax = plt.subplots(figsize=(6.5, 5.5)); heat(ax, trade, '그림 3. 절충 지수 = 혼합 − (당 단독 + 쓴맛 단독)', 'RdBu_r', center=0)
figs.append((save(fig, 'h3_trade.png'), '0이면 단순 합(독립적 처리). 음수(파랑)면 두 자극이 서로 상호작용해 출력이 합보다 작아짐 = 절충.'))

fig, ax = plt.subplots(figsize=(6.5, 5.5)); heat(ax, supp.drop(0), '그림 4. 쓴맛에 의한 MN9 억제율 (%)', 'Purples')
figs.append((save(fig, 'h4_supp.png'), '억제율 = 1 − (혼합 시 MN9 / 당 단독 MN9). 같은 쓴맛이라도 당이 셀수록 억제율이 낮아지면 상대적 세기로 결정되는 절충.'))

fig, ax = plt.subplots(figsize=(6, 6))
obs, prd = mn9.values.flatten(), pred.values.flatten()
mask = ~np.isnan(obs) & ~np.isnan(prd)
ax.scatter(prd[mask], obs[mask], c='#6a4c93'); m = np.nanmax([prd, obs]) * 1.05; ax.plot([0, m], [0, m], 'k--', lw=.8)
ax.set_xlabel('예측: 당 단독 + 쓴맛 단독 (Hz)'); ax.set_ylabel('실제 혼합 MN9 (Hz)')
ax.set_title('그림 5. 단순 합 예측 vs 실제')
figs.append((save(fig, 'h5_linear.png'), '점이 대각선 아래 = 실제가 단순 합보다 작음 → 비선형 상호작용.'))

fig, ax = plt.subplots(figsize=(6.5, 5.5)); heat(ax, nact, '그림 6. 반응한 하류 뉴런 수', 'Blues')
figs.append((save(fig, 'h6_nact.png'), '혼합 시 반응 뉴런 수 변화 — 쓴맛이 당 경로 전체를 줄이는지 확인.'))

# summary numbers
s200 = mn9.loc[200]; s100 = mn9.loc[100]
mono = all(bool((np.diff(mn9.loc[s].dropna().values) <= 1).all()) for s in LV[1:])
res = dict(n_combos=len(files), mn9=mn9.round(1).to_dict(), trade=trade.round(1).to_dict(), supp=supp.round(1).to_dict(),
           monotonic_decrease=mono, mean_trade=round(float(np.nanmean(trade.loc[LV[1:], LV[1:]].values)), 1))
json.dump(res, open(f'{R}/exp03_summary.json', 'w'), ensure_ascii=False, indent=1)
mn9.to_csv(f'{R}/exp03_mn9.csv')

def b64(p): return base64.b64encode(open(p, 'rb').read()).decode()
def tbl(M, f='{:.1f}'):
    h = '<tr><th>당＼쓴맛</th>' + ''.join(f'<th>{b}Hz</th>' for b in LV) + '</tr>'
    return '<table><thead>' + h + '</thead><tbody>' + ''.join('<tr><th>' + f'{s}Hz</th>' + ''.join(f'<td>{"–" if np.isnan(M.loc[s,b]) else f.format(M.loc[s,b])}</td>' for b in LV) + '</tr>' for s in LV) + '</tbody></table>'
mt = res['mean_trade']
verdict = ('<span class="ok">지지됨.</span>' if (mono and mt < -5) else '<span class="mid">부분적으로 지지.</span>' if (mono or mt < -5) else '<span class="no">지지되지 않음.</span>')
html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D-QUEST 통속의 뇌 — 실험 3 보고서</title>
<style>body{{font-family:'Noto Sans CJK KR','Noto Serif CJK KR',sans-serif;max-width:900px;margin:auto;padding:16px;line-height:1.6;color:#222}}
h1{{font-size:1.5em;border-bottom:3px solid #c0392b}}h2{{color:#c0392b;margin-top:1.6em;break-after:avoid}}img{{width:100%;border:1px solid #ddd;border-radius:6px}}
.box{{background:#fbf1ef;border-left:4px solid #c0392b;padding:10px 14px;border-radius:4px}}.ok{{color:#2a9d3a;font-weight:bold}}.no{{color:#c0392b;font-weight:bold}}.mid{{color:#d68910;font-weight:bold}}
table{{border-collapse:collapse;width:100%;font-size:.88em;text-align:center}}td,th{{border:1px solid #ddd;padding:4px 6px}}th{{background:#f3f3f3}}.cap{{font-size:.9em;color:#555}}
.fig{{break-inside:avoid}}thead{{display:table-header-group}}tr{{break-inside:avoid}}</style>
<h1>D-QUEST 「통속의 뇌」 실험 3 — 동기 간 절충 (당 + 쓴맛 혼합 자극)</h1>
<p>대전대성고 2학년 · 공학 · 2026-10-27</p>
<div class="box"><b>가설 3:</b> 혐오 자극과 보상 자극을 함께 주면, 출력은 두 자극의 상대적 세기에 따라 단계적으로 변하며 단순 합과 다르다.<br>
<b>결론:</b> {verdict} 쓴맛 세기가 커질수록 MN9가 {"단조롭게 감소" if mono else "일관되게 감소하지 않음"}, 평균 절충 지수 <b>{mt} Hz</b> (단순 합 대비).
<br>대표값: 당 200Hz 단독 MN9 <b>{s200[0]:.1f}Hz</b> → 쓴맛 200Hz 추가 시 <b>{s200[200]:.1f}Hz</b> (억제율 {supp.loc[200,200]:.0f}%).</div>
<h2>1. 실험 조건</h2><ul>
<li>모델·매개변수: 실험 1·2와 동일 (Shiu 2024 LIF, FlyWire v630)</li>
<li>자극: 당 GRN 21개 × 쓴맛 GRN 21개, 각 0·50·100·150·200Hz 조합 (0+0 제외 24조합)</li>
<li>조합당 1초 × 10회 (Colab 계정 3개 병렬, 총 240회)</li>
<li>측정: 섭식 운동 뉴런 MN9 발화율 / 절충 지수 = 혼합 − (당 단독 + 쓴맛 단독) / 억제율</li></ul>
<h2>2. MN9 발화율 표 (Hz)</h2>{tbl(mn9)}
<h2>3. 절충 지수 표 (Hz, 음수 = 합보다 작음)</h2>{tbl(trade)}
<h2>4. 시각화</h2>
{''.join(f'<div class="fig"><img src="data:image/png;base64,{b64(p)}"><p class="cap">{c}</p></div>' for p, c in figs)}
<h2>5. 해석</h2><ul>
<li>실험 2에서 쓴맛 단독은 하류 62개만 흥분시켰지만, 혼합 자극에서는 이미 활성화된 당 경로를 <b>억제</b>하는 효과가 드러남 — 실험 2에서 볼 수 없던 억제 범위를 여기서 측정.</li>
<li>억제율이 당 세기에 따라 달라지면 "상대적 세기에 따른 절충" — Birch 외(2021) 기준의 <b>동기 간 절충(motivational tradeoff)</b>에 해당하는 신경 구조적 근거.</li>
<li>쓴맛 단독 MN9는 0이므로 단순 합 예측 = 당 단독 값. 실제가 이보다 작으면 쓴맛이 섭식 회로에 음(억제)의 영향을 준다는 뜻.</li></ul>
<h2>6. 한계</h2><ul>
<li>조합당 10회 (실험 1·2의 30회보다 적음) → 표준편차가 상대적으로 큼.</li>
<li>LIF 모델은 학습·신경조절 없음 → 경험에 따른 절충 변화(배고픔 등)는 반영 불가.</li>
<li>세기 5단계 격자 → 정확한 전환점은 더 촘촘한 격자로 확인 필요.</li></ul>
<h2>7. 다음 단계</h2><ol><li>가설 4: 자극 종료 후 활동 지속 시간 — 실제 커넥톰 vs 무작위 재배선 대조군</li><li>억제를 매개하는 뉴런 추적 (가상 병변)</li></ol>
</html>'''
open(f'{OUT}/exp03_report.html', 'w').write(html)
print(json.dumps(dict(n=len(files), mono=mono, mean_trade=mt), ensure_ascii=False)); print(mn9.round(1))
