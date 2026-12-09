"""Korean HTML (+ PDF via Playwright/Chromium) verification report in the style of report/exp0*_report.html."""
from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

import pandas as pd

from ..common import OUT, ROOT, VERIFY, load_spec, read_json
from . import figures as F

CSS = """body{font-family:'Noto Sans CJK KR','Noto Serif CJK KR',sans-serif;max-width:960px;margin:auto;padding:16px;line-height:1.6;color:#222}
h1{font-size:1.5em;border-bottom:3px solid #1f77b4}h2{color:#1f77b4;margin-top:1.8em;break-after:avoid}h3{margin-bottom:.3em}
img{width:100%;border:1px solid #ddd;border-radius:6px}.box{background:#eef4fb;border-left:4px solid #1f77b4;padding:10px 14px;border-radius:4px}
.warn{background:#fdf2e9;border-left:4px solid #d68910;padding:10px 14px;border-radius:4px}
.ok{color:#2a9d3a;font-weight:bold}.no{color:#c0392b;font-weight:bold}.mid{color:#d68910;font-weight:bold}
table{border-collapse:collapse;width:100%;font-size:.8em;text-align:center;margin:.5em 0}td,th{border:1px solid #ddd;padding:4px}th{background:#f3f3f3}
.cap{font-size:.9em;color:#555}td.r{white-space:nowrap;min-width:3.2em}.fig{break-inside:avoid}thead{display:table-header-group}tr{break-inside:avoid}
.kf{display:grid;grid-template-columns:1fr 1fr;gap:6px}.kf div{font-size:.8em;color:#555}code{font-size:.85em}
td.l{text-align:left}"""

VK = {'SUPPORTED': ('지지됨', 'ok'), 'NOT_SUPPORTED': ('지지되지 않음', 'no'), 'INCONCLUSIVE': ('판단 보류', 'mid'),
      'PARTIALLY_SUPPORTED': ('부분적으로 지지', 'mid'), None: ('(10월 검증 없음)', ''), 'NOT_RUN': ('실행 안 함', 'mid')}


def vk(v):
    t, c = VK.get(v, (str(v), ''))
    return f'<span class="{c}">{t}</span>'


def img(p: Path, cap: str = '') -> str:
    if not p or not Path(p).exists():
        return ''
    b = base64.b64encode(Path(p).read_bytes()).decode()
    return f'<div class="fig"><img src="data:image/png;base64,{b}">' + (f'<p class="cap">{cap}</p>' if cap else '') + '</div>'


def fmt(x, nd=3):
    if isinstance(x, bool):
        return '예' if x else '아니오'
    if isinstance(x, float):
        if abs(x) != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f'{x:.2e}'
        return f'{x:.{nd}g}' if abs(x) < 1 else f'{x:.{max(1, nd - 1)}f}'
    if isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) for v in x):
        return f'[{fmt(x[0])}, {fmt(x[1])}]'
    return html.escape(str(x))


def crit_table(C) -> str:
    rows = ''.join(
        f'<tr><td>{c["id"]}</td><td class="l">{html.escape(c["desc_ko"])}</td><td>{html.escape(c["metric"])} {c["op"]} '
        f'{fmt(c["value"]) if c["value"] is not None else ""}</td><td>{fmt(c["observed"]) if not isinstance(c["observed"], dict) else "(표 참조)"}</td>'
        f'<td class="r">{"" if c["passed"] is None else ("<span class=ok>✓</span>" if c["passed"] else "<span class=no>✗</span>")}</td></tr>'
        for c in C)
    return f'<table><thead><tr><th>ID</th><th>사전 등록 기준</th><th>조건</th><th>관측값</th><th>통과</th></tr></thead>{rows}</table>'


def rep_table(R) -> str:
    if not R:
        return '<p class="cap">재현 허용 오차 없음 (10월에 검증하지 않은 신규 가설).</p>'
    rows = ''.join(f'<tr><td class="l">{html.escape(str(r["metric"]))}</td><td>{fmt(r["original"])}</td><td>{fmt(r["new"])}</td>'
                   f'<td>{html.escape(str(r["tolerance"]))}</td><td>{"<span class=ok>✓</span>" if r["within"] else "<span class=no>✗</span>"}</td></tr>'
                   for r in R)
    extra = ''
    for r in R:
        if r.get('cells'):
            bad = [c for c in r['cells'] if not c['within']]
            extra += ('<p class="cap">허용 범위 밖 셀: ' + ', '.join(f'{c["cell"]} (10월 {c["original"]}, 이번 {c["new"]}, 한계 ±{c["limit"]})'
                                                              for c in bad) + '</p>') if bad else '<p class="cap">24개 셀 모두 허용 범위 안.</p>'
    return (f'<table><thead><tr><th>지표</th><th>10월</th><th>이번</th><th>허용 오차</th><th>범위 안</th></tr></thead>{rows}</table>' + extra)


def gate_rows(G: dict) -> str:
    out = ''
    for k, v in G.items():
        if not isinstance(v, dict):
            continue
        det = ''
        if k == 'brian2_identity':
            det = (f'입력 이벤트 {v["input_events"]}개, 스파이크 NumPy {v["numpy_spikes"]} / Brian2 {v["brian2_spikes"]}, '
                   f'일치 {v["identical"]}, 불일치 {v["only_numpy"] + v["only_brian2"]}')
        elif k == 'sanity':
            det = '; '.join(f'{r["cond"]}: {r["check"]}' + (f' ({r.get("observed_hz")} / {r.get("nominal_hz")} Hz)' if 'observed_hz' in r else f' ({r.get("spikes")} spikes)')
                            for r in v['rows'][:6]) + (f' … 외 {len(v["rows"]) - 6}건' if len(v['rows']) > 6 else '')
        elif k == 'rewiring':
            det = f'{len(v["rows"])}개 재배선 연결체: 모든 입력/출력 차수, 시냅스 전 뉴런별 가중치·부호 보존'
        elif k == 'lif_vs_brian2_rates':
            det = f'r = {v["r"]:.4f} (LIF {v["n_lif_trials"]}회 vs 10월 Brian2 30회)'
        elif k == 'metric_equivalence':
            det = f'{v["n_checks"]}개 검사 중 실패 {v["n_failed"]}'
        elif k == 'prereg_lock':
            det = f'잠금 {v["locked_at"]}, 파일 {len(v["files"])}개 해시 일치' if v['passed'] else '해시 불일치'
        elif k == 'data_md5':
            det = f'{len(v["files"])}개 파일 md5 기록 (부록)'
        elif k == 'environment':
            det = f'git {v["git_sha"][:12]}, Python {v["python"]}, {v["cpu"]} × {v["n_cpu"]}'
        out += f'<tr><td>{k}</td><td class="r">{"<span class=ok>통과</span>" if v.get("passed") else "<span class=no>실패</span>"}</td><td class="l">{html.escape(det)}</td></tr>'
    return f'<table><thead><tr><th>게이트</th><th>결과</th><th>내용</th></tr></thead>{out}</table>'


def clip_section(V: dict, hid: str, D: Path) -> str:
    out = ''
    for name, c in V.items():
        if c.get('hypothesis') != hid:
            continue
        if c.get('error'):
            out += f'<div class="warn">클립 {name} 생성 실패: <code>{html.escape(c["error"])}</code></div>'
            continue
        rows = ''
        for ch in c['checks']:
            d = {k: v for k, v in ch.items() if k not in ('check', 'passed', 'samples', 'first_mismatches', 'panel', 'page_errors')}
            rows += (f'<tr><td>{ch["check"]}</td><td>{html.escape(str(ch.get("panel", "합성")))}</td><td class="r">{"<span class=ok>통과</span>" if ch["passed"] else "<span class=no>실패</span>"}</td>'
                     f'<td class="l">{html.escape(", ".join(f"{k}={fmt(v)}" for k, v in d.items()))}</td></tr>')
        kfs = ''.join(f'<div>{img(D / k["path"])}t = {k["t_ms"]:.0f} ms</div>' for k in c.get('keyframes', []))
        out += (f'<h3>영상 증거: <code>{c["path"]}</code></h3><p class="cap">링크: <a href="{c["path"]}">{c["path"]}</a> '
                f'(1280×720, 30 fps). 앞 150 ms는 입력 없는 기준 구간이며 영상에 표시됨.</p><div class="kf">{kfs}</div>'
                f'<table><thead><tr><th>검사</th><th>패널</th><th>결과</th><th>값</th></tr></thead>{rows}</table>')
    return out


INTERP = {
    'H1': '당 감지 뉴런 21개만 자극해도 섭식 운동 뉴런 MN9가 강하게 발화하는 것은 커넥톰 배선에서 나오는 구조적 결과다. 체화 층은 MN9 → 주둥이 디코더(손으로 정한 근사)가 뇌 출력을 따라가는지를 확인한다.',
    'H2': '쓴맛 입력의 하류 반응은 당보다 훨씬 좁고 짧은 경로에 머무르며, MN9와 주둥이는 움직이지 않는다. 이 모델에서는 쓴맛이 통합 영역까지 퍼진다는 가설이 지지되지 않는다는 10월 결론을 같은 기준으로 다시 확인한다.',
    'H2b': '10월 보고서가 한계로 남긴 "주 신경망 영역" 분석이다. 반응 뉴런 수가 적으므로 비율은 소수 뉴런에 민감하다.',
    'H3': '당과 쓴맛을 함께 주면 MN9 출력은 쓴맛 세기에 따라 단계적으로 줄고, 두 단독 반응의 합과 다르다(절충 지수 < 0). 시행 수를 30회로 늘려 통계 검정으로 확인한다.',
    'H3-PER': '같은 혼합 조건에서 가상 주둥이 신장의 확률과 최대 각도를 읽는다. 디코더가 MN9를 따라가므로 이 층은 독립적인 생물학적 증거가 아니라 파이프라인 일관성 검사다.',
    'H4': '같은 차수·가중치를 유지한 채 연결 대상만 섞은 대조군보다 실제 커넥톰에서 자극 후 활동이 오래 남는다면, 지속성은 배선 구조에서 나온다. 재배선 seed를 10개로 늘려 분포를 본다.',
    'H5': '종 간 비교는 연결체 규모·입력 정의·부호 정보가 서로 달라 해석에 한계가 크다. 정렬(선충 < 유충 < 성체)은 지표별로 따로 판정한다.',
}
LIMITS = {
    'H1': '저자 결과와의 상관은 원 정의대로 입력 뉴런 21개를 포함하므로 높게 나오기 쉽다(입력 제외 값도 함께 보고). 주둥이 각도는 디코더 근사의 출력이다.',
    'H2': '자극 세기 150 Hz 한 조건만 본다. 쓴맛 입력 뉴런 정의는 analyze_exp02.py 목록을 그대로 쓴다.',
    'H2b': '주 영역은 FlyWire 783 시냅스 수(시냅스 전+후)로 정의하며 630 모델로 supervoxel 대응을 거친다. 대응되지 않는 뉴런은 분모에서 빠진다(개수 보고).',
    'H3': '1초 일정 자극만 다룬다. 시간 구조(예: 순서, 지연)는 다루지 않는다.',
    'H3-PER': '근육, 운동 뉴런 풀, 감각 되먹임이 없는 개방 루프 재생이다.',
    'H4': '자극 후 활동은 LIF 모델 매개변수(막 시상수, 시냅스 지연)에 의존한다.',
    'H5': '선충은 Cook 2019 화학 시냅스, 유충은 Winding 2023 연결 행렬(부호 없음)이며 성체만 부호가 있다. 성체 부호 없는 조건은 포화되어 비교할 수 없다.',
}


def build(run_id: str) -> str:
    D = OUT / run_id
    man, V, M, G, VIS = (read_json(D / f'{n}.json', {}) for n in ['manifest', 'verdicts', 'metrics', 'gates', 'visual'])
    figs = {}
    body = {}
    for p in (D / 'raw').glob('body_*.parquet'):
        body[p.stem[5:]] = pd.read_parquet(p)
    try:
        if 'H1' in M:
            figs['H1'] = F.h1(M['H1'], body, D)
        if 'H2' in M:
            figs['H2'] = F.h2(M['H2'], body, D)
        if 'H2b' in M:
            figs['H2b'] = F.h2b(M['H2b'], D)
        if 'H3' in M:
            from ..hyp import october_H3
            figs['H3'] = F.h3(M['H3'], october_H3()['mn9'], D)
        if 'H3-PER' in M:
            figs['H3-PER'] = F.per(M['H3-PER'], D)
        if 'H4' in M:
            figs['H4'] = F.h4(M['H4'], D)
        if 'H5' in M:
            figs['H5'] = F.h5(M['H5'], D)
    except Exception as e:  # a figure must never hide the verdicts
        figs['_error'] = str(e)
    tier = man.get('tier')
    h = [f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>가설 자동 검증 보고서 {run_id}</title><style>{CSS}</style></head><body>',
         f'<h1>가설 자동 검증 보고서 — 실행 {html.escape(run_id)}</h1>',
         f'<p>단계(tier): <b>{tier}</b>{" — 시행 수가 적은 점검 실행이므로 판정은 구속력이 없다" if tier == "smoke" else ""}. '
         f'시작 {man.get("started", "")}, 상태 <b>{html.escape(str(man.get("status")))}</b>, 소요 {man.get("wall_s", 0) / 60:.1f}분.</p>',
         '<div class="box">이 보고서는 10월 실험(exp01–exp05, <code>report/exp0*_report.html</code>)의 사전 등록 가설을 viz 스택(NumPy LIF, NeuroMechFly 몸, 3D 뷰어)으로 '
         '다시 실행한 결과다. 판정은 실행 전에 잠근 기준(<code>verify/prereg.lock</code>)만으로 내린다. '
         '<b>모델 결과는 구조적 뒷받침일 뿐, 경험이나 의식의 증거가 아니다.</b></div>']
    # summary
    rows = ''
    for hid in man.get('hypotheses', []):
        v = V.get(hid, {})
        st = v.get('status', '')
        rows += (f'<tr><td><a href="#{hid}">{hid}</a></td><td class="l">{html.escape(load_spec(hid)["title_ko"])}</td>'
                 f'<td>{vk(v.get("original_verdict"))}</td><td>{vk(v.get("verdict", st))}</td>'
                 f'<td>{"" if not v.get("reproduction") else (("<span class=ok>일치(CONSISTENT)</span>" if v["reproduction"] == "CONSISTENT" else "<span class=mid>변화(CHANGED)</span>"))}</td>'
                 f'<td>{"<span class=no>사람 검토 필요</span>" if st == "NEEDS_HUMAN_REVIEW" else html.escape(st)}</td></tr>')
    h.append(f'<h2>요약</h2><table><thead><tr><th>가설</th><th>내용</th><th>10월 판정</th><th>이번 판정</th><th>재현</th><th>상태</th></tr></thead>{rows}</table>')
    vis_ok = [c.get('passed') for c in VIS.values()]
    h.append(f'<p class="cap">영상 일관성 검사: {sum(bool(x) for x in vis_ok)}/{len(vis_ok)} 클립 통과. 행동 지표는 화면이 아니라 기록된 관절 각도에서 계산한다.</p>')
    if any(v.get('status') == 'NEEDS_HUMAN_REVIEW' for v in V.values()):
        h.append('<div class="warn"><b>사람 검토 필요.</b> 하나 이상의 판정이 10월 보고서와 다르다. 예전 보고서는 수정하지 않았다. '
                 '가능한 원인은 각 가설 절에 적었다.</div>')
    h.append('<h2>전역 게이트</h2>' + gate_rows(G.get('global', {})))
    for hid in man.get('hypotheses', []):
        S = load_spec(hid); v = V.get(hid, {}); m = M.get(hid, {})
        h.append(f'<h2 id="{hid}">{hid}. {html.escape(S["title_ko"])}</h2><div class="box">{html.escape(S["hypothesis_ko"])}</div>')
        if not v or v.get('status') == 'NOT_RUN':
            h.append(f'<p class="mid">실행되지 않음: {html.escape(str(v.get("reason", "")))}</p>'); continue
        h.append(f'<p>판정: {vk(v["verdict"])} (10월: {vk(v.get("original_verdict"))}) · 재현: <b>{v["reproduction"]}</b>'
                 f'{" · <span class=no>사람 검토 필요</span>" if v["status"] == "NEEDS_HUMAN_REVIEW" else ""}</p>')
        if v['status'] == 'NEEDS_HUMAN_REVIEW':
            h.append('<div class="warn"><b>가능한 원인</b><ul>' + ''.join(f'<li>{html.escape(c)}</li>' for c in v.get('likely_causes', []))
                     + '</ul></div>')
        P = S.get('protocol', {})
        h.append(f'<h3>조건</h3><pre style="font-size:.72em;white-space:pre-wrap">{html.escape(json.dumps(P, ensure_ascii=False))}</pre>'
                 f'<p class="cap">이번 실행 시행 수는 tier={tier} 값을 쓴다. 연결체 변형: real / rewire(seed) / unsigned.</p>')
        h.append('<h3>게이트</h3>' + gate_rows(G.get(hid, {})))
        h.append('<h3>기준 판정</h3>' + crit_table(v['criteria']))
        h.append('<h3>10월과 비교</h3>' + rep_table(v.get('reproduction_detail', [])))
        h.append('<h3>주요 지표</h3>' + key_metrics(hid, m))
        for f in figs.get(hid, []):
            h.append(img(f))
        h.append(clip_section(VIS, hid, D))
        h.append(f'<h3>해석</h3><p>{INTERP[hid]}</p><h3>한계</h3><p>{LIMITS[hid]}</p>')
    # appendix
    lock = json.loads((VERIFY / 'prereg.lock').read_text())
    dev = (VERIFY / 'DEVIATIONS.md').read_text()
    t = man.get('timing_s', {})
    h.append('<h2>부록</h2><h3>prereg.lock</h3><table><thead><tr><th>파일</th><th>sha256</th></tr></thead>' +
             ''.join(f'<tr><td class="l">{k}</td><td><code>{v[:16]}…</code></td></tr>' for k, v in lock['files'].items()) +
             f'</table><p class="cap">잠금 시각 {lock["locked_at"]}, 기준 커밋 {lock["base_commit"]}</p>')
    h.append(f'<h3>기준 변경 기록 (deviations)</h3><pre style="font-size:.75em;white-space:pre-wrap">{html.escape(dev)}</pre>')
    h.append('<h3>소요 시간</h3><table><thead><tr><th>단계</th><th>초</th></tr></thead>' +
             ''.join(f'<tr><td class="l">{k}</td><td>{v}</td></tr>' for k, v in t.items()) + '</table>')
    env = man.get('environment', {})
    h.append(f'<h3>환경 (manifest)</h3><pre style="font-size:.75em;white-space:pre-wrap">{html.escape(json.dumps(env, ensure_ascii=False, indent=1))}</pre>')
    md5 = G.get('global', {}).get('data_md5', {}).get('files', {})
    h.append('<h3>데이터 md5</h3><table><thead><tr><th>파일</th><th>md5</th></tr></thead>' +
             ''.join(f'<tr><td class="l">{k}</td><td><code>{v}</code></td></tr>' for k, v in md5.items()) + '</table>')
    if figs.get('_error'):
        h.append(f'<p class="no">그림 생성 오류: {html.escape(figs["_error"])}</p>')
    h.append('<p class="cap">생성: <code>python -m verify report ' + html.escape(run_id) + '</code></p></body></html>')
    out = D / 'report.html'
    out.write_text('\n'.join(h))
    pdf = D / 'report.pdf'
    r = subprocess.run(['node', str(VERIFY / 'report/pdf.mjs'), str(out), str(pdf)], capture_output=True, text=True,
                       cwd=ROOT / 'viz/render')
    if r.returncode != 0:
        print('PDF failed:', r.stderr[-800:])
    return str(out)


def key_metrics(hid, m) -> str:
    pick = {
        'H1': ['n_trials', 'mn9_mean_hz', 'mn9_sd_hz', 'mn9_trials_firing', 'r_vs_authors', 'r_vs_authors_downstream_only',
               'r_lif_vs_october_brian2', 'downstream_responding', 'downstream_act10', 'max_hop', 'per_extended_frac',
               'per_retracted_frac', 'retract_latency_ms_median'],
        'H2': ['sugar_downstream', 'bitter_downstream', 'downstream_ratio_sugar_over_bitter', 'sugar_max_hop',
               'bitter_max_hop', 'bitter_mn9_hz', 'jaccard', 'per_extended_frac'],
        'H2b': ['bitter_integrative_frac', 'bitter_integrative_n', 'sugar_integrative_frac', 'sugar_integrative_n'],
        'H3': ['n_trials', 'mean_trade_hz', 'mean_trade_ci', 'monotonic_exp03', 'spearman_holm_all_negative'],
        'H3-PER': ['per_spearman_holm_negative_frac', 'per_prob_monotone_sugar_at_b0'],
        'H4': ['n_real', 'n_rewired', 'n_seeds', 'persist_real_ms', 'persist_rewired_ms', 'ratio_persist', 'ratio_persist_ci',
               'mw_p_persist', 'norm_real', 'norm_rewired', 'ratio_norm', 'ratio_norm_ci', 'mw_p_norm'],
        'H5': ['persist_ratio', 'norm_ratio', 'reach_pct', 'order_persist_ratio', 'order_norm_ratio', 'order_reach',
               'adult_unsigned_saturated'],
    }[hid]
    rows = ''
    for k in pick:
        if k in m:
            v = m[k]
            vv = ', '.join(f'{a}: {fmt(b)}' for a, b in v.items()) if isinstance(v, dict) else fmt(v)
            rows += f'<tr><td class="l">{k}</td><td class="l">{vv}</td></tr>'
    extra = ''
    if hid == 'H1' and 'behaviour_threshold' in m:
        b = m['behaviour_threshold']
        extra = f'<p class="cap">주둥이 문턱: 무자극 {b["n_baseline_trials"]}회 최대 {b["baseline_max_rad"]:.4f} rad + 0.15 = {b["threshold_rad"]:.4f} rad.</p>'
    if hid in ('H3', 'H3-PER'):
        sp = m.get('spearman') or m.get('spearman_peak') or {}
        extra = '<table><thead><tr><th>당 (Hz)</th><th>ρ</th><th>p</th><th>Holm p</th><th>기각</th></tr></thead>' + ''.join(
            f'<tr><td>{s}</td><td>{fmt(d["rho"])}</td><td>{fmt(d["p"])}</td><td>{fmt(d["p_holm"])}</td><td>{fmt(d["reject"])}</td></tr>'
            for s, d in sp.items()) + '</table>'
    if hid == 'H5':
        o = dict(persist=dict(worm=2.06, larva=8.56, adult=6.21), norm=dict(worm=1.79, larva=2.59, adult=3.17),
                 reach=dict(worm=12.98, larva=8.63, adult=0.28))
        od = {k: v['worm'] < v['larva'] < v['adult'] for k, v in o.items()}
        nw = dict(persist=m.get('order_persist_ratio'), norm=m.get('order_norm_ratio'), reach=m.get('order_reach'))
        extra += ('<table><thead><tr><th>정렬 기준</th><th>10월 값 (선충 / 유충 / 성체)</th><th>10월 성립</th><th>이번 성립</th></tr></thead>' +
                  ''.join(f'<tr><td>{n}</td><td>{" / ".join(str(o[k][s]) for s in ("worm", "larva", "adult"))}</td><td>{fmt(od[k])}</td><td>{fmt(nw[k])}</td></tr>'
                          for k, n in (('persist', 'O1 지속성 비'), ('norm', 'O2 보정 잔류 비'), ('reach', 'O3 반응 비율'))) + '</table>'
                  '<p class="cap">10월 값은 results/exp05_summary.csv (선충·유충 부호 없음, 성체 부호 있음). 판정 단계는 같아도 개별 정렬의 성립 여부가 바뀔 수 있다.</p>')
    if hid == 'H5' and m.get('adult_unsigned_probe'):
        p = m['adult_unsigned_probe']
        extra += (f'<p class="cap">성체 부호 없음 시험 시행: {"포화 — 비교 불가" if p.get("saturated") else "포화 아님"}'
                 f'{f" (t = {p[chr(115) + "aturated_at_ms"]:.0f} ms에 {p["frac_seen"] * 100:.1f}% 발화)" if p.get("saturated") else ""}.</p>')
    if hid == 'H4':
        extra = '<p class="cap">seed별 비: ' + ', '.join(f'{k}: {d["persist_ratio"]:.2f}/{d["norm_ratio"]:.2f}' for k, d in m.get('per_seed', {}).items()) + ' (지속/정규화)</p>'
    return f'<table><tbody>{rows}</tbody></table>{extra}'
