import os, re, sys, glob, base64, json, warnings
warnings.filterwarnings('ignore')
os.chdir(os.path.expanduser('~/dquest-brain/Drosophila_brain_model'))
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fams = {f.name for f in fm.fontManager.ttflist}
for c in ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'Noto Serif CJK KR', 'NanumGothic']:
    if c in fams: plt.rcParams['font.family'] = c; break
plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['figure.dpi'] = 130
OUT = os.path.expanduser('~/dquest-brain/report'); R = '../results'
T_ON, T_TOT = 0.5, 1.0
src = open('../exp01_sugar.py').read()
SUGAR = set(int(x) for x in re.findall(r'7205759\d+', src.split('sugar=')[1].split(']')[0]))

paths = {'실제 커넥톰': glob.glob(f'{R}/p4_real/persist_real.parquet')}
for k in [1, 2, 3]:
    paths[f'재배선 #{k}'] = glob.glob(f'{R}/p4_rw{k}/persist_rw{k}.parquet') + glob.glob(f'{R}/persist_rw{k}.parquet')
D = {k: pd.read_parquet(v[0]) for k, v in paths.items() if v}
print('conds', list(D))
COL = {'실제 커넥톰': '#1f77b4', '재배선 #1': '#e76f51', '재배선 #2': '#f4a261', '재배선 #3': '#e9c46a'}

rows = []
for cond, d in D.items():
    d = d[~d.flywire_id.isin(SUGAR)]
    for tr in range(10):
        x = d[d.trial == tr]; on = x[(x.t >= .3) & (x.t < T_ON)]; post = x[x.t >= T_ON]
        last = post.t.max() - T_ON if len(post) else 0.0
        t90 = (np.percentile(post.t, 90) - T_ON) if len(post) else 0.0
        rows.append(dict(cond=cond, trial=tr, n_active=x[x.t < T_ON].flywire_id.nunique(), on_rate=len(on) / .2,
                         post_spikes=len(post), persist_ms=1000 * last, t90_ms=1000 * t90,
                         norm_post=len(post) / max(len(on) / .2, 1e-9) * 1000))
M = pd.DataFrame(rows); M['group'] = np.where(M.cond == '실제 커넥톰', 'real', 'rewired')
M.to_csv(f'{R}/exp04_metrics.csv', index=False)
agg = M.groupby('cond')[['n_active', 'on_rate', 'post_spikes', 'persist_ms', 't90_ms', 'norm_post']].agg(['mean', 'std']).round(2)
print(agg)
def test(col):
    a, b = M[M.group == 'real'][col], M[M.group == 'rewired'][col]
    if len(a) == 0 or len(b) == 0: return float('nan'), float('nan'), float('nan')
    return float(a.mean()), float(b.mean()), float(mannwhitneyu(a, b, alternative='greater').pvalue)
stats = {c: test(c) for c in ['persist_ms', 't90_ms', 'norm_post', 'n_active', 'on_rate']}
print(stats)

def save(fig, fn):
    p = f'{OUT}/{fn}'; fig.savefig(p, bbox_inches='tight'); plt.close(fig); return p
figs = []
# 1 PSTH around offset
fig, ax = plt.subplots(figsize=(10, 4.8)); bins = np.arange(.4, .62, .002)
for cond, d in D.items():
    d = d[~d.flywire_id.isin(SUGAR)]; h, _ = np.histogram(d.t, bins)
    ax.plot((bins[:-1] - T_ON) * 1000, h / 10 / .002, color=COL[cond], label=cond, lw=1.6 if cond.startswith('실제') else 1)
ax.axvline(0, color='k', ls='--'); ax.set_yscale('symlog'); ax.set_xlabel('자극 종료 기준 시간 (ms)'); ax.set_ylabel('하류 전체 발화 (spikes/s, 로그)')
ax.legend(); ax.set_title('그림 1. 자극 종료 전후 하류 활동 (10회 평균)')
figs.append((save(fig, 'p1_psth.png'), '점선 = 자극 종료. 오른쪽으로 오래 이어질수록 활동이 오래 남는 것.'))
# 2 persistence
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, col, ttl in [(axs[0], 'persist_ms', '마지막 스파이크까지 (ms)'), (axs[1], 't90_ms', '종료 후 활동의 90% 소진까지 (ms)')]:
    conds = list(D)
    ax.boxplot([M[M.cond == c][col] for c in conds], tick_labels=conds, widths=.5)
    for i, c in enumerate(conds):
        y = M[M.cond == c][col]; ax.scatter(np.random.normal(i + 1, .05, len(y)), y, color=COL[c], s=14, zorder=3)
    ax.set_ylabel('ms'); ax.set_title(ttl); ax.tick_params(axis='x', labelsize=8)
fig.suptitle('그림 2. 자극 종료 후 활동 지속 시간')
figs.append((save(fig, 'p2_persist.png'), f'실제 평균 {stats["persist_ms"][0]:.1f}ms vs 재배선 평균 {stats["persist_ms"][1]:.1f}ms (단측 Mann-Whitney p = {stats["persist_ms"][2]:.2g}).'))
# 3 confound: stim-phase activity
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, col, ttl in [(axs[0], 'n_active', '자극 중 반응한 하류 뉴런 수'), (axs[1], 'norm_post', '정규화 잔류 활동 (종료 후 스파이크 / 자극 중 발화율, ms 단위)')]:
    conds = list(D); ax.bar(range(len(conds)), [M[M.cond == c][col].mean() for c in conds], yerr=[M[M.cond == c][col].std() for c in conds],
                            color=[COL[c] for c in conds], capsize=3)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, fontsize=8); ax.set_title(ttl, fontsize=10)
fig.suptitle('그림 3. 자극 중 반응 규모(교란 변수) 및 이를 보정한 잔류 활동')
figs.append((save(fig, 'p3_norm.png'), '재배선 망은 자극 중 반응 자체가 작을 수 있음 → 오른쪽(정규화)으로 규모 차이를 보정해 비교.'))

def b64(p): return base64.b64encode(open(p, 'rb').read()).decode()
res = dict(stats=stats, agg=json.loads(agg.to_json()), conds=list(D))
json.dump(res, open(f'{R}/exp04_summary.json', 'w'), ensure_ascii=False, indent=1)
pm, pr, pp = stats['persist_ms']; nm, nr, np_ = stats['norm_post']
sup = pp < .05 and np_ < .05
part = (pp < .05) != (np_ < .05)
verdict = '<span class="ok">지지됨.</span>' if sup else ('<span class="mid">부분적으로 지지.</span>' if part else '<span class="no">지지되지 않음.</span>')
tb = '<table><thead><tr><th>조건</th><th>자극 중 반응 뉴런</th><th>자극 중 발화율(spk/s)</th><th>종료 후 스파이크</th><th>지속(ms)</th><th>90% 소진(ms)</th><th>정규화 잔류</th></tr></thead><tbody>' + ''.join(
    f'<tr><td>{c}</td>' + ''.join(f'<td>{agg.loc[c,(k,"mean")]:.1f} ± {agg.loc[c,(k,"std")]:.1f}</td>' for k in ['n_active', 'on_rate', 'post_spikes', 'persist_ms', 't90_ms', 'norm_post']) + '</tr>' for c in D) + '</tbody></table>'
html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D-QUEST 통속의 뇌 — 실험 4 보고서</title>
<style>body{{font-family:'Noto Sans CJK KR','Noto Serif CJK KR',sans-serif;max-width:900px;margin:auto;padding:16px;line-height:1.6;color:#222}}
h1{{font-size:1.5em;border-bottom:3px solid #2a9d8f}}h2{{color:#2a9d8f;margin-top:1.6em;break-after:avoid}}img{{width:100%;border:1px solid #ddd;border-radius:6px}}
.box{{background:#eef8f6;border-left:4px solid #2a9d8f;padding:10px 14px;border-radius:4px}}.ok{{color:#2a9d3a;font-weight:bold}}.no{{color:#c0392b;font-weight:bold}}.mid{{color:#d68910;font-weight:bold}}
table{{border-collapse:collapse;width:100%;font-size:.8em;text-align:center}}td,th{{border:1px solid #ddd;padding:4px}}th{{background:#f3f3f3}}.cap{{font-size:.9em;color:#555}}
.fig{{break-inside:avoid}}thead{{display:table-header-group}}tr{{break-inside:avoid}}</style>
<h1>D-QUEST 「통속의 뇌」 실험 4 — 자극 종료 후 활동 지속성</h1>
<p>대전대성고 2학년 · 공학 · 2026-10-27</p>
<div class="box"><b>가설 4:</b> 자극 종료 후 활동이 남는 시간은 실제 커넥톰에서 무작위로 다시 배선한 대조군보다 길다.<br>
<b>결론:</b> {verdict} 지속 시간 실제 <b>{pm:.1f}ms</b> vs 재배선 <b>{pr:.1f}ms</b> (p = {pp:.2g}); 반응 규모를 보정한 잔류 활동 실제 {nm:.2f} vs 재배선 {nr:.2f} (p = {np_:.2g}).</div>
<h2>1. 실험 조건</h2><ul>
<li>자극: 당 GRN 21개 200Hz, 0~500ms 동안만 → 500ms에 입력 제거 → 1000ms까지 기록</li>
<li>실제 커넥톰 1조건 + 무작위 재배선 대조군 {len(D)-1}조건(서로 다른 난수 시드), 각 10회</li>
<li>재배선 방법: 모든 시냅스의 후시냅스 대상을 무작위로 섞음 → 각 뉴런의 입력·출력 연결 수와 시냅스 세기·부호(흥분/억제)는 그대로, "누가 누구와 연결되었나"만 무작위화</li>
<li>지속 시간 = 자극 종료 후 하류(입력 뉴런 제외) 마지막 스파이크까지 시간. 90% 소진 = 종료 후 스파이크의 90%가 나온 시점</li>
<li>실행: Colab 3계정 + 서버 1개 병렬</li></ul>
<h2>2. 결과 표 (평균 ± 표준편차, 10회)</h2>{tb}
<h2>3. 시각화</h2>
{''.join(f'<div class="fig"><img src="data:image/png;base64,{b64(p)}"><p class="cap">{c}</p></div>' for p, c in figs)}
<h2>4. 해석</h2><ul>
<li>무작위 재배선은 연결 "수"는 같고 "구조"만 다름 → 차이가 나면 그 원인은 실제 신경망의 배선 구조(재귀 회로 등).</li>
<li>재배선 망은 감각 입력이 하류로 잘 전달되지 않아 자극 중 반응 자체가 작을 수 있으므로, 정규화 지표로 규모 차이를 보정해 판단.</li>
<li>지속 시간이 수십 ms 수준인 것은 예상 결과(계획서)와 일치: LIF 모델에는 느린 신경조절 작용이 없어 실제 동물(분 단위 정서 상태, Gibson 외 2015)보다 훨씬 짧음.</li></ul>
<h2>5. 한계</h2><ul>
<li>조건당 10회, 재배선 시드 {len(D)-1}개.</li>
<li>단순 LIF 모델: 신경조절·가소성·자발 활동 없음 → "지속성"의 절대 시간은 생물학적 의미가 제한적이고, 상대 비교(실제 vs 재배선)만 의미.</li>
<li>재배선 시 자기 연결(self-loop)이 소수 생김.</li></ul>
<h2>6. 다음 단계</h2><ol><li>가설 5: 선충·초파리 유충 커넥톰으로 같은 검사 → 종 간 비교</li><li>지속 활동을 유지하는 재귀 회로 뉴런 추적</li></ol>
</html>'''
open(f'{OUT}/exp04_report.html', 'w').write(html)
print('ok', len(figs))
