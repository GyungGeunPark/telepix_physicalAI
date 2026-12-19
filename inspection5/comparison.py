"""Publish the joint report from two independently audited, completed runs."""
from collections import Counter
from datetime import date
from itertools import chain
from pathlib import Path
from statistics import mean
import tempfile

import numpy as np
from bench_io import ROOT, dump, load, sha
from dynamic5.report import ensure
from hard5.report import Document, number
from inspection5.report import MODEL, TASK, REASONS
from inspection5.spec import NAMES, TASKS, MODELS
from inspection5.publications import STEM

RUN = 'isaac_20261219_inspection5_'
TITLE = '조립·검사 정책의 한영 학습 및 전이 평가'
WORLD = {'easy':'Easy','hard':'Hard'}
LANG = ('영어', '한국어')
VLA = ('pi05', 'groot')


def subset(pairs, variant, model=None, task=None):
    return [(a,b) for a,b in pairs if a['variant']==variant
            and (model is None or a['model']==model)
            and (task is None or a['task']==task)]


def stats(rows):
    wins = [r for r in rows if r['success']]
    times = [r['completion_s'] for r in wins]
    n = len(rows)
    return dict(n=n, ok=len(wins), sr=len(wins)*100/n, ps=mean(r['ps'] for r in rows),
                seconds=mean(times) if wins else None)


def deltas(pairs):
    gain = sum(not a['success'] and b['success'] for a,b in pairs)
    loss = sum(a['success'] and not b['success'] for a,b in pairs)
    return gain,loss,100*(gain-loss)/len(pairs)


def clock(v):
    return number(v)


def matched_interval(group):
    # Resample held-out layouts within task, keeping each EN/KO pair together.
    arr=np.asarray([[int(b['success'])-int(a['success']) for a,b in group if a['task']==t]
                    for t in TASKS])
    ensure(arr.shape==(5,100), 'Need five complete panels for a stratified interval')
    rng=np.random.default_rng(261219)
    diffs=np.zeros(5000)
    for row in arr:
        diffs += row[rng.integers(0,100,size=(len(diffs),100))].mean(1)*20.
    return np.quantile(diffs,[.025,.975])


def describe(pairs):
    result={}
    for idx,lang in enumerate(('en','ko')):
        result[lang]={v:{m:stats([p[idx] for p in subset(pairs,v,m)]) for m in MODELS}
                      for v in WORLD}
    return result


def compare_inputs(bases):
    from inspection5.spec import cases
    details={}
    for v in WORLD:
        xs=[]
        for base in bases:
            with np.load(base/v/'eval/inputs.npz',allow_pickle=False) as archive:
                ensure(list(zip(archive['tasks'],archive['seeds']))==cases(True),'Wrong input order')
                xs.append({k:archive[k] for k in ('rgb','features','states')})
        a,b=xs
        ensure(np.array_equal(a['states'],b['states']),'Different initial robot states')
        mae=np.abs(a['rgb'].astype(np.int16)-b['rgb'].astype(np.int16)).mean(axis=(1,2,3))
        details[v]=dict(changed=int((mae>0).sum()), mean=float(mae.mean()), maximum=float(mae.max()),
                        features=int((a['features']!=b['features']).any(axis=1).sum()))
    return details


def render(pairs, printed, *, sensitivity=None, training=None, signals=None, inputs=None):
    d=Document()
    d.md=['# '+TITLE, f'실험 시작 2026년 12월 19일 · 발행 {printed} · 두산 A0912 / Robotiq 2F-85']
    ensure(len(pairs)==4000,'Incomplete matched set')
    def page(topic,heading,lead,cls='tight'):
        d.page(topic,heading,lead,cls)
        d.html[-1]=d.html[-1].replace('2026. 12. 19.',printed)
    overall=describe(pairs)
    strong=max(((overall[l]['hard'][m]['sr'],l,m) for m in MODELS for l in overall),key=lambda x:x[0])
    top=[LANG[i]+' '+MODEL[m] for i,l in enumerate(overall) for m in MODELS
         if overall[l]['hard'][m]['sr']==strong[0]]
    page('한영 비교',TITLE,'조립 세 작업과 카메라 검사 두 작업을 평가했습니다. '
         f'Hard에서 가장 높은 완수율은 {", ".join(top)}의 {strong[0]:.1f}%였습니다. '
         '표의 각 행은 학습부터 새로 진행한 한 모델의 결과입니다.','cover tight')
    d.numbers([('학습 시범','500개'),('검증 시범','50개'),('본평가','8,000회'),('한영 대응','4,000쌍')])
    rows=[]
    for m in MODELS:
        for idx,l in enumerate(overall):
            a,b=[overall[l][v][m] for v in WORLD]
            rows.append([MODEL[m],LANG[idx],f"{a['ok']}/500",f"{a['sr']:.1f}",f"{a['ps']:.2f}",
                         f"{b['ok']}/500",f"{b['sr']:.1f}",f"{b['ps']:.2f}",f"{b['sr']-a['sr']:+.1f}"])
    d.table(['정책','언어','Easy 성공','SR','PS','Hard 성공','SR','PS','ΔSR'],rows,'m')
    d.text('SR과 PS 단위는 %입니다. ΔSR은 Hard에서 Easy를 뺀 값(%p)입니다. 각 환경에서 5종을 100회씩 시행했고, 검출 실패와 중간에 멈춘 동작도 분모에 넣었습니다.','small')
    d.text('한영 비교를 읽는 법','h2')
    d.text('π0.5와 GR00T N1.7은 언어별로 지시문을 바꾸고 따로 학습했습니다. ACT와 Diffusion Policy에는 작업 번호를 입력했습니다. 두 정책은 첫 영상이 같은 시드에서 한영 동작 명령도 일치했습니다. 훈련 난수를 고정했으므로 학습을 반복할 때의 변동 폭은 알 수 없습니다.')
    d.text('이 실험의 ACT와 Diffusion은 초기 특징과 작업 번호로 동작 구간을 예측한 변형입니다. 원 논문에서 사용한 제어 주기나 재계획 절차까지 재현하지는 않았습니다. 참고 문헌은 Zhao 외, arXiv 2304.13705와 Chi 외, arXiv 2303.04137입니다.','small')
    d.text('Easy와 Hard는 같은 물체·목표 배치를 공유합니다. Hard에서는 조명, 높이, 질감, 방해물과 지시문을 함께 바꾸었습니다. 한 요인의 효과를 분리하려면 별도 대조가 필요합니다.','aside')
    page('실험 설계','어떤 동작을 완료로 인정했는가',
         'Isaac Lab의 PhysX에서 물체를 실제로 집고 옮깁니다. 조립은 손을 뗀 뒤의 상태를, 검사는 파지 중 실제 검사 영상과 순서를 확인합니다.')
    d.table(['작업','작업별 요구사항','PS 단계 수'],[
        ['부품 끼우기','키홈에 삽입하고 놓기 · 수평 6 mm, 방향 90° ±10°',6],
        ['부품 포개기','하부 부품 위에 안착 · 수평 5 mm, 방향 0° ±10°',6],
        ['큐브샛 패널 장착','브래킷 안에 장착 · 수평 4.5 mm, 방향 0° ±5°',6],
        ['카메라 앞 검사','정렬하고 정면 표식을 촬영한 뒤 파지 유지',5],
        ['검사 대상 회전','왼쪽·정면·오른쪽 표식을 순서대로 촬영하고 파지 유지',7]],'m')
    d.text('PS는 각 시행에서 순서대로 통과한 단계의 비율을 평균합니다. 최종 안정 조건까지 충족한 시행만 성공입니다. 완료 시간은 성공 판정이 처음 성립한 제어 스텝을 20으로 나눈 값입니다.')
    d.text('전문가 시범과 학습','h2')
    d.text('한 언어에서 작업별 55개의 배치 시드를 고정했습니다. 끝자리가 9인 5개를 검증에 남겼습니다. 시범 생성기는 목표 위치와 파지 상태를 이용합니다. 학습과 평가에서는 첫 관측으로 144개의 5차원 명령을 예측해 20 Hz로 7.2초간 실행했습니다.')
    d.table(['모델','훈련량','배치','LoRA r / α','LoRA 학습률','기타 학습률'],[
        ['ACT','140 에폭',256,'8 / 16','0.0008','0.0018'],
        ['Diffusion Policy','140 에폭',256,'8 / 16','0.0008','0.0018'],
        ['π0.5','900 스텝',32,'16 / 32','0.00015','0.001'],
        ['GR00T N1.7','900 스텝',32,'16 / 32','0.0001','0.0015']],'m')
    d.text('한 번에 한 모델을 학습했습니다. 기타 학습률은 앞 두 모델의 기본층과 VLA의 출력부에 적용했습니다. 각 언어의 상세 보고서에서 저랭크 모듈 위치와 검증 오차를 확인할 수 있습니다.','small')
    for v,name in WORLD.items():
        rows=[]
        for t in TASKS:
            for m in MODELS:
                matched=subset(pairs,v,m,t)
                ensure(len(matched)==100,'Mismatch for '+v+' '+m+' '+t)
                a,b=(stats(col) for col in zip(*matched))
                rows.append([TASK[t],MODEL[m],a['ok'],f"{a['ps']:.1f}",clock(a['seconds']),
                             b['ok'],f"{b['ps']:.1f}",clock(b['seconds']),f"{b['ok']-a['ok']:+d}"])
        page('세부 성적',name+' · 작업별 성공과 완료 시간',
             '한 행은 언어별 100회입니다. SR은 성공 횟수와 같은 수치이며 PS는 전체 시행의 진행도입니다. '
             '시간은 성공한 시행만 평균한 초 단위 값이며 성공이 없으면 —로 표시합니다.')
        d.table(['작업','모델','영 SR','영 PS','영 초','한 SR','한 PS','한 초','한−영'],rows,'q')
        d.text('모든 배치와 조건에서 평가한 기록은 한영 대응 CSV에 보존했습니다. 두 언어의 성공 집합이 다르면 평균 완료 시간도 서로 다른 시드를 포함할 수 있습니다.','small')
    page('동일 시드 비교','같은 배치에서 성공 여부가 바뀐 횟수',
         '영어 모델이 실패하고 한국어 모델이 성공한 경우와 반대의 경우를 각각 셌습니다. 성공률 차이가 작더라도 다른 배치에서 실패할 수 있습니다.')
    rows=[]
    for v in WORLD:
        for m in MODELS:
            group=subset(pairs,v,m)
            g,l,delta=deltas(group)
            lo,hi=matched_interval(group)
            both=sum(a['success'] and b['success'] for a,b in group)
            rows.append([WORLD[v],MODEL[m],both,500-both-g-l,g,l,f'{delta:+.1f}',f'{lo:+.1f} ~ {hi:+.1f}'])
    d.table(['환경','모델','둘 다 성공','둘 다 실패','한 성공만','영 성공만','차이','95% 구간'],rows,'m')
    d.text('단위는 시행 수이며 차이와 구간은 %p입니다. 작업별로 대응 시드 100개를 복원 추출해 5,000번 계산한 백분위 구간입니다. 훈련 난수나 모델을 다시 뽑았을 때의 변동은 포함하지 않습니다.','small')
    d.text('Hard에서 두 VLA가 보인 작업별 차이','h2')
    rows=[]
    for t in TASKS:
        group=[q for q in subset(pairs,'hard',task=t) if q[0]['model'] in VLA]
        g,l,delta=deltas(group)
        rows.append([NAMES[t],*(str(sum(p[i]['success'] for p in group))+'/200' for i in (0,1)),g,l,f'{delta:+.1f}'])
    d.table(['작업','영어 성공','한국어 성공','한 성공만','영 성공만','차이 (%p)'],rows,'m')
    d.text('두 모델은 같은 배치를 사용하므로 200건은 100개 장면에서 각각 두 번 실행한 결과입니다.','small')
    if inputs is not None:
        page('영상의 일치 여부','언어 외에 어떤 입력이 달랐는가',
             '물체와 목표 위치, 조명 설정, 초기 물리 상태를 맞추고 언어별로 영상을 다시 렌더링했습니다. 최초 상부 카메라의 RGB 배열과 여기서 계산한 특징을 직접 대조했습니다.')
        d.table(['조건','장면','RGB 차이','특징 차이','평균 절대차','장면별 최대'],
                [[WORLD[v],500,inputs[v]['changed'],inputs[v]['features'],
                  f"{inputs[v]['mean']:.3f}",f"{inputs[v]['maximum']:.3f}"] for v in WORLD],'m')
        d.text('RGB 차이와 특징 차이는 한 요소라도 달라진 장면 수입니다. 절대차는 각 픽셀과 색상 채널의 0~255 값에서 계산했습니다. 장면별 최대는 한 장면의 평균 절대차 중 가장 큰 값입니다.','small')
        d.text('Hard에서 영상이 같았던 시드와 달랐던 시드','h2')
        cols=[]
        for m in MODELS:
            for same in (True,False):
                selected=[(a,b) for a,b in subset(pairs,'hard',m)
                          if (a['image_sha256']==b['image_sha256'])==same]
                ensure(len(selected)==(500-inputs['hard']['changed'] if same else inputs['hard']['changed']),'Image panel mismatch')
                if not selected:
                    continue
                g,l,delta=deltas(selected)
                assembly=[pair for pair in selected if pair[0]['task'] in TASKS[:3]]
                cols.append([MODEL[m],'일치' if same else '차이',len(selected),
                            sum(a['actions_sha256']!=b['actions_sha256'] for a,b in selected),
                            g+l, f'{delta:+.1f}',f'{deltas(assembly)[2]:+.1f}' if assembly else '—'])
        d.table(['모델','첫 RGB','시드 수','명령 차이','성패 차이','전체 ΔSR','조립 ΔSR'],cols,'m')
        d.text('명령 차이는 144개 명령 중 한 값이라도 달랐던 시행 수입니다. 성패 차이는 한쪽만 성공한 시행 수입니다. ΔSR은 한국어 완수율에서 영어 완수율을 뺀 값입니다(%p).','small')
        if inputs['hard']['changed']==150 and all(
                (a['image_sha256']!=b['image_sha256'])==(a['task'] in TASKS[:3] and a['seed']%2==1)
                for a,b in subset(pairs,'hard')):
            d.text('첫 영상이 달랐던 150개 장면은 모두 조립 작업의 홀수 시드였습니다. 일치한 350개에는 검사 200개가 포함됩니다. 조립 열은 두 집단에서 각각 작업별 50개씩 총 150개로 맞췄습니다. 시드와 영상이 함께 달라져 영상 차이의 영향만 분리할 수 없습니다.')
        if inputs.get('inspection_example'):
            d.text('ACT 회전 검사 시드 1091085에서는 첫 영상과 동작 명령, 부품 자세가 같아도 검사 카메라의 후속 영상이 달랐습니다. 영어 실험은 통과했고 한국어 실험은 왼쪽 면의 표식을 확인하지 못했습니다.','aside')
    page('실패 분석','어느 단계에서 실패했는가',
         '각 행은 두 언어와 네 모델을 합친 800회입니다. 원장에서 처음 충족하지 못한 단계를 집계했습니다. 물리적 원인을 확정하려면 궤적과 영상을 함께 검토해야 합니다.')
    rows=[]
    for t in TASKS:
        for v in WORLD:
            group=list(chain.from_iterable(subset(pairs,v,task=t)))
            misses=Counter(r['reason'].removeprefix('missing_') for r in group if not r['success'])
            fail=sum(misses.values())
            common=' · '.join(f'{REASONS.get(k,k)} {n}' for k,n in misses.most_common(2)) or '—'
            rows.append([TASK[t],WORLD[v],800-fail,fail,common])
    d.table(['작업','환경','성공','실패','가장 잦은 미통과 단계와 횟수'],rows,'m')
    d.text('Hard의 환경 변화와 난이도','h2')
    for level in (1,2,3):
        group=[r for r in chain.from_iterable(subset(pairs,'hard')) if r['level']==level]
        if group:
            s=stats(group)
            d.text(f"소품 {level}개 조건에서 {s['ok']:,}/{s['n']:,}회 성공했습니다. SR {s['sr']:.1f}%, PS {s['ps']:.1f}%입니다.")
    d.text('방해물 개수별로 다른 장면을 사용했습니다. 상판 높이, 조명과 질감도 함께 달라져 방해물 수만으로 성능 차이를 설명할 수 없습니다.','aside')
    if signals is not None:
        page('동작 명령 검산','파지 유지와 회전 지시를 어떻게 수행했는가',
             '두 검사 모두 성공하려면 부품을 끝까지 쥐어야 합니다. 회전 검사는 먼저 왼쪽 면을 보여 주어야 합니다. 아래 표는 평가에 사용한 명령에서 직접 센 횟수입니다.')
        rows=[]
        for i,l in enumerate(('en','ko')):
            for m in MODELS:
                for v in WORLD:
                    front,turn=[signals[l,v,m,t] for t in TASKS[3:]]
                    both=front+turn
                    rows.append([LANG[i],MODEL[m],WORLD[v],
                                sum(r['last_open'] for r in front),sum(r['last_open'] for r in turn),
                                sum(not r['holding'] for r in both),sum(r['missing_left_command'] for r in turn)])
        d.table(['언어','모델','환경','정면 열기','회전 열기','파지 해제','왼쪽 명령 누락'],rows,'q')
        d.text('정면·회전 열기는 각 100회 중 마지막 명령이 그리퍼 열림인 횟수입니다. 파지 해제는 두 검사 200회 중 종료 시점에 두 손가락의 동시 접촉이 없는 횟수입니다. 왼쪽 명령 누락은 회전 검사 100회 중 −90°±10° 명령이 한 번도 없었던 횟수입니다. 한 시행에서 여러 항목이 겹칠 수 있습니다.','small')
        d.text('정지 조건만 바꿔도 해결되지 않는 실패','h2')
        d.text('손을 펴도록 명령했거나 부품을 놓친 경우와 올바른 면을 향한 상태에서 정지 조건을 통과하지 못한 경우를 구분해야 합니다. 같은 배치에 지시문만 바꾼 대조와 조명만 바꾼 대조를 각각 실행하면 언어와 환경에 따른 영향을 구분할 수 있습니다.')
        page('상판 높이','상판 높이와 회전 검사 성공률',
             'Hard의 상판 높이를 기준 200 mm에서 달라진 양에 따라 15 mm씩 나누었습니다. 각 칸은 25회 중 성공한 횟수입니다. 표의 범위는 mm 단위로 왼쪽 경계를 포함합니다.')
        height_rows=[]
        for t in ('inspect','rotate'):
            for idx,l in enumerate(('en','ko')):
                for m in MODELS:
                    group=signals[l,'hard',m,t]
                    blocks=[[r for r in group if h<=r['table_offset_mm']<h+15] for h in (-30,-15,0,15)]
                    ensure(all(len(block)==25 for block in blocks),'Height imbalance')
                    height_rows.append([TASK[t],LANG[idx],MODEL[m],*(sum(r['success'] for r in block) for block in blocks)])
        d.table(['작업','언어','모델','−30 ~ −15','−15 ~ 0','0 ~ 15','15 ~ 30'],height_rows,'q')
        d.text('파지 높이와 표식 위치','h2')
        turns=[r for l in ('en','ko') for m in ('act','diffusion') for r in signals[l,'hard',m,'rotate']]
        z=[r['min_command_z_mm'] for r in turns]
        limits=f'{min(z):.1f}' if min(z)==max(z) else f'{min(z):.1f}~{max(z):.1f}'
        d.text(f'두 언어의 ACT와 Diffusion 회전 검사 400회에서 최저 높이 명령은 {limits} mm였습니다. 손을 같은 절대 높이로 내리면 탁자가 높아질수록 부품을 잡는 위치가 낮아져 손가락이 측면 표식을 가릴 가능성이 있습니다.')
        high=[r for r in turns if r['table_offset_mm']>=17.9]
        if high and all('diff_success' in r for r in high):
            d.text(f"기준보다 17.9 mm 이상 높은 {len(high)}회 중 기존 판정에서 {sum(r['success'] for r in high)}회, 다음 쪽의 자세 차분 판정에서 {sum(r['diff_success'] for r in high)}회 성공했습니다. 결과를 본 뒤 나눈 구간이며 다른 배치에도 이 높이부터 실패한다고 볼 수는 없습니다.",'aside')
        d.text('상판 높이에 맞춰 접근 높이를 보정한 뒤, 같은 시드에서 표식 노출 면적과 SR이 함께 회복되는지 확인해야 합니다. 높이 구간별로 다른 환경 변화가 섞여 있으므로 이 결과만으로 가림의 영향을 확정할 수 없습니다.','small')
    if sensitivity is not None:
        page('판정 기준 민감도','검사 중 정지 조건을 다르게 측정하면',
             '두 검사 작업의 3,200회에서 저장된 궤적과 검사 영상을 재사용했습니다. 본평가의 각속도를 20 Hz로 기록한 연속 자세 간 회전각을 시간 간격으로 나눈 값으로 바꾸어 다시 채점했습니다.')
        def measures(task,variant):
            group=[sensitivity['groups'][l][variant][m][task] for l in ('en','ko') for m in MODELS]
            get=lambda key: sum(r[key] for r in group)
            n=get('n')
            ensure(n==800 and get('original_successes')==sum(r['success'] for r in
                   chain.from_iterable(subset(pairs,variant,task=task))), 'Stillness source mismatch')
            return [TASK[task],WORLD[variant],n,get('original_successes'),get('diff_successes'),get('gained'),get('lost'),
                    ('+' if get('gained')>=get('lost') else '')+number(100*(get('gained')-get('lost'))/n)]
        d.table(['검사','환경','시행','기존 성공','차분 성공','실패→성공','성공→실패','ΔSR'],
                [measures(t,v) for t in TASKS[3:] for v in WORLD],'m')
        x=sensitivity['overall']
        d.text(f"기존 기준을 적용하면 {x['original_successes']:,}회, 자세 차분을 적용하면 {x['diff_successes']:,}회 성공했습니다. ΔSR의 단위는 %p입니다. 최종 성적은 기존 기준을 유지했습니다.")
        d.text('각속도의 두 측정 방법','h2')
        d.text('현재 판정은 물리 엔진이 보고한 순간 각속도의 크기가 0.35 rad/s 미만일 때만 정지로 인정합니다. 비교 판정은 50 ms 간격의 두 자세에서 얻은 순회전각으로 각속도를 추정하고 같은 임계값을 사용합니다. 병진 속도와 파지·정렬·표식·최종 안정 조건은 그대로 두었습니다.')
        d.text('접촉 중에는 구간 안에서 움직인 뒤 원래 자세로 돌아올 수 있습니다. 이 경우 차분은 실제 진동을 작게 측정할 수 있습니다. 두 결과의 차이만으로 물리 엔진의 오류나 완수율 향상을 단정할 수 없습니다.','aside')
        d.text('시간 여유','h2')
        d.text('144스텝 안에 마지막 면을 촬영하고 8스텝 연속 안정 상태를 유지해야 합니다. 영상은 4스텝마다 기록하므로 136스텝이 마지막 유효 촬영 시점입니다. 회전 검사에서 132스텝에 세 번째 면을 확인하면 다음 촬영 기회는 한 번뿐입니다.')
    if training is not None:
        page('학습 검산','저랭크 어댑터가 예측에 미친 영향',
             '체크포인트를 불러온 뒤 같은 검증 시범 25개에 대해 전문가와 모델의 그리퍼 중심 위치 명령 차이를 측정했습니다. VLA는 어댑터만 비활성화한 상태에서도 같은 오차를 계산했습니다.')
        rows=[]
        for i,lang in enumerate(('en','ko')):
            for m in MODELS:
                rec,res=training[lang][m]
                error=res['validation']['mean_tcp_error_mm']
                plain=res.get('validation_without_lora',{}).get('mean_tcp_error_mm')
                rows.append([LANG[i],MODEL[m],rec['optimizer_steps'],rec['nonzero_lora_updates'],
                             f"{error:.3f}",'—' if plain is None else f"{plain:.3f}",
                             rec['checkpoint_sha256'][:10]])
        d.table(['학습','모델','갱신 수','변경 층','적용 (mm)','해제 (mm)','가중치 해시'],rows,'m')
        d.text('변경 층은 LoRA 가중치가 실제로 바뀐 층의 개수입니다. 해시는 SHA-256 앞 10자리입니다. —는 해당 설정의 위치 오차를 별도로 측정하지 않은 경우입니다.','small')
        d.text('오차와 실제 성공률의 관계','h2')
        d.text('같은 검증 시범을 입력해 저랭크 어댑터를 끄고 켠 결과입니다. 작은 위치 오차에도 파지 직후 부품이 기울거나 회전이 지연되면 실패할 수 있습니다. 평가 환경에서의 완수 여부는 별도로 측정했습니다.')
        d.text('웹 검증을 본평가와 분리했습니다','h2')
        d.text('브라우저에서 기존 영어 수동 학습 모델로 부품 끼우기, 신규 한국어 기준 모델로 회전 검사, 신규 영어 기준 모델로 정면 검사를 각각 Easy와 Hard에 실행했습니다. 6개 기록 모두 점수와 영상을 확인했습니다. 각 작업에서 첫 시드를 다시 썼으므로 별도 독립 표본에 넣지 않았습니다.')
    page('해석과 재현','다음 실험에서 확인할 사항',
         '먼저 실패가 많은 조건의 같은 시드를 재생하고, 물체 검출과 실제 파지·정렬 단계의 오차를 구분합니다.')
    hardest=min(TASKS,key=lambda t:sum(r['success'] for r in chain.from_iterable(subset(pairs,'hard',task=t))))
    lost=[r for r in chain.from_iterable(subset(pairs,'hard',task=hardest)) if not r['success']]
    d.text('우선 검토할 장면','h2')
    if lost:
        r=lost[0]
        reason=r['reason'].removeprefix('missing_')
        d.text(f"Hard에서 실패가 가장 많았던 작업은 {NAMES[hardest]}입니다. 800회 중 {len(lost)}회 실패했습니다. "
               f"재생 예시로 {MODEL[r['model']]}의 시드 {r['seed']}에서 {REASONS.get(reason,reason)} 단계를 통과하지 못했습니다. 두 언어와 Easy의 같은 시드를 대조할 수 있습니다.")
    d.text('개선 방향','h2')
    d.text('첫 관측만 사용하는 방식에서는 초기 추정 오차가 이후 동작까지 남습니다. 파지 직전과 목표 정렬 직후에 영상을 다시 받아 짧은 구간을 재계획하는 방식을 같은 평가 시드로 비교할 필요가 있습니다.')
    d.text('언어 효과를 분리하려면 하나의 체크포인트와 같은 초기 영상을 고정한 뒤 지시문만 번역해 재추론합니다. 이후 여러 학습 시드로 반복해 훈련 변동을 따로 추정합니다.')
    d.text('실기로 옮기기 전 확인할 항목','h2')
    d.text('상부 카메라와 검사 카메라의 외부 보정, 그리퍼의 힘과 손가락 간격, 관절 제한과 지연, 부품의 마찰 및 공차를 실측합니다. 검사 작업은 초점·반사·가림에 따른 오판을 먼저 확인하고 저속에서 파지 유지와 정지 조건을 시험해야 합니다.')
    d.text('재현 및 결과 확인','h2')
    d.text('통합 실험실의 조립·검사에서 언어를 고르고 수동 실험의 정책 평가를 엽니다. 기준 체크포인트와 전체 작업 100회를 선택하면 한 모델에 대해 1,000회를 실행합니다. 수동 평가는 이 보고서의 수치에 더하지 않습니다.')
    d.text('언어별 실험 폴더의 audit.json, scenes.csv, trials.csv, SUMMARY.pdf와 한영 대응 CSV가 근거 자료입니다. 기존 조립·분류의 두 작업이 바뀌어 이전 전체 평균과 직접 비교하지 않았습니다.','small')
    return d,overall


def check_inspection_example(bases,pairs):
    for a,b in subset(pairs,'hard','act','rotate'):
        if a['seed']!=1091085:
            continue
        if not (a['success'] and b['reason']=='missing_left'
                and a['actions_sha256']==b['actions_sha256'] and a['image_sha256']==b['image_sha256']):
            return False
        with np.load(bases[0]/'hard'/a['trace'],allow_pickle=False) as x, np.load(
                bases[1]/'hard'/b['trace'],allow_pickle=False) as y:
            return (all(np.array_equal(x[k],y[k]) for k in ('tcp','part'))
                    and not np.array_equal(x['inspection'],y['inspection']))
    return False


def add_rescored_results(signals,path):
    from csv import DictReader
    def key(row):
        return tuple(row[k] for k in ('language','variant','model','task'))+(int(row['seed']),)
    with path.open(encoding='utf-8-sig') as f:
        rows=list(DictReader(f))
    lookup={key(row):row for row in rows}
    ensure(len(lookup)==len(rows)==3200, 'Incomplete rescoring table')
    for sample in chain.from_iterable(signals.values()):
        row=lookup.pop(key(sample))
        ensure(row['actions_sha256']==sample['command_sha256']
               and row['original_success']==str(bool(sample['success']))
               and row['diff_success'] in ('True','False'), 'Rescoring join mismatch')
        sample['diff_success']=int(row['diff_success']=='True')
    ensure(not lookup, 'Unmatched rescored cases')


def publish(root=ROOT):
    from inspection5.pairs import compare
    folder=root/'reports'
    folder.mkdir(exist_ok=True)
    bases=[root/'runs'/(RUN+lang) for lang in ('en','ko')]
    hashes=[sha(b/'audit.json') for b in bases]
    training={}
    for language,b in zip(('en','ko'),bases):
        training[language]={}
        for m in MODELS:
            model=b/'clean/models'/m
            rec=load(model/'receipt.json')
            ensure(sha(model/'RESULT.json')==rec['metrics_sha256'] and rec['checkpoint_reload_passed']
                   and rec['nonzero_lora_updates']>0,'Changed training metrics')
            training[language][m]=rec,load(model/'RESULT.json')
    with tempfile.TemporaryDirectory(dir=folder,prefix='.comparison-') as temp:
        targets=Path(temp)
        csv=targets/(STEM+'_대응시드.csv')
        pairs=compare(*bases,csv)
        from inspection5.stillness import publish as sensitivity_report
        sensitivity=sensitivity_report(*bases,targets)
        from inspection5.command_checks import check
        signals=check(bases,pairs,targets/(STEM+'_검사명령.csv'))
        add_rescored_results(signals,targets/'inspection5_stillness.csv')
        inputs=compare_inputs(bases)
        inputs['inspection_example']=check_inspection_example(bases,pairs)
        doc,summary=render(pairs,date.today().isoformat(),sensitivity=sensitivity,training=training,signals=signals,inputs=inputs)
        summary['inputs']=inputs
        summary['stillness']=sensitivity['overall']
        files={'.md':('\n\n'.join(doc.md)+'\n').encode(),'.pdf':doc.pdf()}
        for suffix,content in files.items():
            dump(targets/(STEM+suffix),content)
        ensure(hashes==[sha(b/'audit.json') for b in bases],'Inputs changed during publication')
        summary['audit_sha256']=hashes
        summary['artifacts']={p.name:sha(p) for p in targets.iterdir()}
        dump(targets/(STEM+'.json'),summary)
        for item in targets.iterdir():
            item.replace(folder/item.name)
    return summary


if __name__=='__main__':
    print(publish())

