"""Metrics, document formatting and local PDF rendering for the inspection reports."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import math
import shutil
import subprocess
import tempfile

import numpy as np

from bench_io import ROOT
from dynamic5.report import Document as PrintElements, ensure, h

PRINT = ROOT / 'src' / 'dynamic5'
HZ = 20
TITLE = '조립과 카메라 검사 정책의 환경 전이'


def number(x, digits=2):
    if x is None:
        return '—'
    # Remove binary noise in sums of thirds before rounding decimal ties.
    value = Decimal(str(round(float(x), 10))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f'{value if value else abs(value):.{digits}f}'


def span(values, digits=0):
    values = list(values)
    if not values:
        return "—"
    lo, hi = number(min(values), digits), number(max(values), digits)
    return lo if lo == hi else f'{lo}~{hi}'


def metric(rows):
    """The time denominator may be zero. The PS and SR denominators never are."""
    n = len(rows)
    ensure(n, 'Empty policy cell')
    seconds = [r['completion_s'] for r in rows if r['success']]
    ok = len(seconds)
    summary=dict(n=n, successes=ok, failures=n-ok, sr=100.*ok/n,
                ps=round(math.fsum(r['ps'] for r in rows)/n, 12),
                contacts=sum(r['obstacle_contact'] for r in rows),
                mean_s=float(np.mean(seconds)) if ok else None,
                median_s=float(np.median(seconds)) if ok else None,
                p90_s=float(np.percentile(seconds, 90)) if ok else None)
    if 'motion' in rows[0]:
        for key in ('tcp_distance_mm','tcp_mean_mm_s','tcp_peak_mm_s'):
            summary[key]=float(np.mean([r['motion'][key] for r in rows if r['success']])) if ok else None
    return summary


def timing(r):
    first = r['first_success_step']
    if r['success']:
        ensure(first is not None and 8 <= first <= r['steps'], 'Success without a valid step')
        ensure(math.isclose(r['completion_s'], first/HZ, abs_tol=1.e-8), 'Completion time mismatch')
    else:
        ensure(r['completion_s'] is None, 'Failed trial must not have a completion time')


def fields(prefix, values, labels, scale=1):
    return {f'{prefix}_{key}': val*scale for key, val in zip(labels, values, strict=True)}


def scene_id(r):
    return f"{r.get('split','eval')}-{r.get('evaluation_variant',r['variant'])}-{r['task']}-{r['seed']}"


def compact(group):
    x = metric(group)
    return [f"{x['successes']}/{x['n']}", number(x['sr']), number(x['ps']),
            *[number(x[k]) for k in ('mean_s','median_s','p90_s')]]


def paired(first, second):
    index = {(r['model'],r['task'],r['seed']): r for r in first}
    ensure(len(index)==len(first)>0, 'Duplicate or missing Easy trial')
    changes = []
    wins = losses = 0
    for r in second:
        a = index.pop((r['model'],r['task'],r['seed']), None)
        ensure(a is not None and all(a[k]==r[k] for k in ('checkpoint_sha256','targets','left_class','class_id')),
               'Unpaired trial or changed policy, bins or object')
        ensure((a['pick_xy'],a['goal_xy'])==(r['pick_xy'],r['goal_xy']), 'Mismatched trajectory pair')
        wins += int(r['success'] and not a['success'])
        losses += int(a['success'] and not r['success'])
        if r['success'] and a['success']:
            changes.append(r['completion_s']-a['completion_s'])
    ensure(not index, 'Unmatched trials')
    before,after=metric(first),metric(second)
    return dict(gain=wins, loss=losses, common=len(changes), both_failed=len(first)-wins-losses-len(changes),
                average_sr=(before['sr']+after['sr'])/2, delta_ps=after['ps']-before['ps'],
                delta_s=float(np.mean(changes)) if changes else None, delta_sr=100*(wins-losses)/len(first))


class Document(PrintElements):
    """Keep the validated Korean typography and check every page before publishing."""
    def __init__(self):
        self.html=[]
        self.md=[f'# {TITLE}', '2026년 12월 19일 · 두산 A0912 / Robotiq 2F-85 · Isaac Lab']
        self.number=0

    def page(self, tag, title, lead, cls='tight'):
        if self.number:
            self.html.append('</main></section>')
        self.number += 1
        self.html.append(f'<section class="{cls}"><header><strong>{self.number:02}　{h(tag)}</strong>'
                         '<span>협동로봇 모방학습 연구　 /　2026. 12. 19.</span></header>'
                         '<footer><span>DOOSAN A0912　 /　ROBOTIQ 2F-85　 /　ISAAC LAB</span>'
                         f'<span>{self.number:02}　/　_TOTAL_</span></footer><main>'
                         f'<h1>{h(title)}</h1><p class="lead">{h(lead)}</p>')
        self.md.extend([f'## {self.number}. {title}',lead])

    def pdf(self):
        browser = ROOT.parent/'.runtime/isaaclab3/native/browser'
        font = ROOT.parent/'3humanoid/UBTech_walker_S2/correction_lab/static/fonts/NotoSansKR-wght.ttf'
        bundled = ROOT.parent/'.runtime/isaaclab3/native/node/bin/node'
        node = str(bundled) if bundled.is_file() else shutil.which('node')
        ensure(node and font.is_file() and browser.is_dir(), 'Need local print runtime')
        style = "@font-face{font-family:Noto;font-weight:100 900;src:url('"+font.as_uri()+"')}"
        style += (PRINT/'print.css').read_text() + '''
        table.q td, table.q th {font-size:12px;padding:3px 5px}
        table.q td:nth-child(2),table.q th:nth-child(2){text-align:left}
        table.q tr:nth-child(4n+2){background:var(--tint)}
        table.m td,table.m th{padding:4px 5px}
        aside{font-size:13.1px}
        .cover h1{font-size:30px}
        .cover img{max-width:93%;margin:auto}
        table.z td{padding:5px;font-size:12px}
        small,figcaption{font-size:11.7px}
        '''
        doc = ('<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><title>'+h(self.md[0].removeprefix('# '))+'</title>'
               '<style>'+style+'</style><body>'+''.join(self.html)+'</main></section></body></html>')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'index.html'
            path.write_text(doc.replace('_TOTAL_',str(self.number)))
            dest=path.with_suffix('.pdf')
            subprocess.run([node,PRINT/'print.mjs',path,dest,browser],cwd=ROOT,check=True,timeout=120)
            pdf=dest.read_bytes()
        ensure(pdf.startswith(b'%PDF-') and pdf.rstrip().endswith(b'%%EOF'), 'Incomplete PDF')
        return pdf
