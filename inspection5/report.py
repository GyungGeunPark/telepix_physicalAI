"""Publish one audited language run. No simulator or policy is loaded here."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np

from bench_io import dump, sha
from dynamic5.report import csvdata, ensure, frame
from hard5.report import Document, compact, fields, metric, number, paired, scene_id, span, timing
from inspection5.spec import (
    CAMERA_TASKS, EVALUATIONS, LANGUAGE, MODELS, NAMES, PROTOCOL, TASKS, TITLES, cases, split,
)

LANG = {'en':'영어','ko':'한국어'}[LANGUAGE]
BASE_NAME = 'isaac_20261219_inspection5_'+LANGUAGE
CONDS = ('easy','hard')
WORLD = dict(clean='Clean',easy='Easy',hard='Hard')
TASK = dict(NAMES,panel='패널 장착',inspect='정면 검사',rotate='회전 검사')
MODEL = dict(TITLES,diffusion='Diffusion')
REASONS = dict(grasp='파지',lift='들기',alignment='정렬',insertion='삽입',stack='포개기',
               mount='장착',release='놓기·후퇴',stable='최종 안정',left='왼쪽 면',front='정면',right='오른쪽 면')
MOTION = ('tcp_distance_mm','tcp_mean_mm_s','tcp_peak_mm_s','sustained_completion_s')
TITLE = f'조립과 카메라 검사 정책의 환경 전이 · {LANG} 지시문'


def _verified(path, digest):
    raw = path.read_bytes()
    ensure(sha256(raw).hexdigest()==digest, f'Changed after audit: {path}')
    return json.loads(raw)


def _sources(base):
    ensure(base.name==BASE_NAME,'Wrong experiment or language')
    current=sha(base/'audit.json')
    audit=_verified(base/'audit.json',current)
    ensure((audit['status'],audit['language'],audit['protocol'])==('pass',LANGUAGE,PROTOCOL),
           'A successful audit for this language and protocol is required')
    manifest=_verified(base/'clean/data/manifest.json',audit['manifest_sha256'])
    demos=manifest['episodes']
    ensure(manifest['protocol']==PROTOCOL and manifest['hz']==20 and
           Counter((r['task'],r['seed'],r['split']) for r in demos)==
           Counter((task,seed,split(seed)) for task,seed in cases()),'Unexpected demo split')
    ensure(all(r['success'] and r['variant']=='clean' for r in demos),'Incomplete demonstration')
    models={}
    for model in MODELS:
        ref=audit['variants']['easy']['models'][model]
        path=base/'clean/models'/model/'RESULT.json'
        result=_verified(path,ref['metrics_sha256'])
        ensure(result['model']==model and result['checkpoint_sha256']==ref['checkpoint_sha256'] and
               result['manifest_sha256']==audit['manifest_sha256'] and result['adapter']=='LoRA' and
               (result['train'],result['validation_count'])==(250,25) and result['checkpoint_reload_passed'],
               f'Wrong training evidence for {model}')
        models[model]=result
    trials={v:[] for v in CONDS}
    scenes={scene_id(r):_scene(r) for r in demos}
    for v in CONDS:
        verified=audit['variants'][v]
        for m in MODELS:
            ensure(verified['models'][m]['metrics_sha256']==audit['variants']['easy']['models'][m]['metrics_sha256'],
                   'Different training evidence across evaluation conditions')
            for t in TASKS:
                key=f'eval/{m}/{t}.json'
                entries=_verified(base/v/key,verified['ledger_sha256'][key])['rows']
                expect=[s for task,s in cases(True) if task==t]
                ensure([r['seed'] for r in entries]==expect,'Incomplete or reordered evaluation ledger')
                checked=verified['results'][m][t]['rows']
                for r,physics in zip(entries,checked,strict=True):
                    timing(r)
                    ensure((r['variant'],r['model'],r['task'],r['training_variant'],r['evaluation_variant'])==
                           (v,m,t,'clean',v) and r['checkpoint_sha256']==models[m]['checkpoint_sha256'],
                           'Wrong policy or evaluation condition')
                    ensure(all(r[k]==physics[k] for k in ('seed','level','success','reason','completion_s',
                               'first_success_step','obstacle_contact','trace_sha256','video_sha256','sensor_error'))
                           and math.isclose(r['ps'],physics['ps'],abs_tol=1e-8),'Physical score mismatch')
                    r['motion']={k:physics[k] for k in MOTION}
                    r['post_peaks_n']=physics['post_peaks_n']
                    if t in CAMERA_TASKS:
                        ensure(len(r['metrics']['views'])==physics['captured_views'] and
                               r['metrics']['required_views']==physics['required_views'],'Missing exposure records')
                    desc=_scene(r)
                    ensure(scenes.setdefault(desc['scene_id'],desc)==desc,'Scene differs between policies')
                    trials[v].append(r)
        final,stats=metric(trials[v]),verified['stats']
        ensure((final['n'],final['successes'])==(stats['n'],stats['successes']) and
               math.isclose(final['ps'],stats['ps'],abs_tol=1e-8),'Audited result differs from report')
    ensure(len(scenes)==1275 and sum(map(len,trials.values()))==audit['stats']['evaluations']==4000,
           'Incomplete paired experiment')
    return current,demos,list(scenes.values()),trials,models


def _scene(r):
    pick,goal=r['pick_xy'],r['goal_xy']
    posts=r['obstacle']['posts'] if r['obstacle'] else []
    ensure(len(posts)==r['level'],'Wrong prop count')
    texture=r['texture']
    data=dict(scene_id=scene_id(r),language=LANGUAGE,environment=r['variant'],split=r.get('split','eval'),
              task=r['task'],task_ko=NAMES[r['task']],seed=r['seed'],direction=r['direction'],
              **fields('pick',pick,('x_mm','y_mm'),1000),**fields('goal',goal,('x_mm','y_mm'),1000),
              distance_xy_mm=math.dist(pick,goal)*1000,table_z_mm=r['table_z']*1000,
              table_offset_mm=r['table_offset_mm'],level=r['level'],obstacle_count=len(posts),
              texture_id=texture['id'],texture_uv_deg=texture['uv_rotation_deg'],
              texture_u=texture['uv_offset'][0],texture_v=texture['uv_offset'][1],
              texture_repeat_m=texture['uv_repeat_m'],texture_sha256=texture['sha256'],
              roughness_sha256=texture['roughness_sha256'],instruction_id=r['instruction_id'],
              instruction=r['instruction'],initial_luma_255=r['rgb_luma_mean'],image_sha256=r['image_sha256'],
              sensor_error=r.get('sensor_error',''))
    for idx,post in enumerate(posts,1):
        prefix=f'guard_{idx}'
        data.update(fields(prefix,post['center'],('x_mm','y_mm','z_mm'),1000))
        for name in ('width_mm','depth_mm','height_mm','kind'):
            data[prefix+'_'+name]=post[name]
    for name,val in r['lighting'].items():
        if name.endswith('_xyz_m'):
            data.update(fields(name[:-6],val,('x_mm','y_mm','z_mm'),1000))
        else:
            data[name+'_usd_intensity' if name in ('dome','key','fill') else name]=val
    if r['variant']=='clean':
        data.update(demo_path='clean/data/'+r['path'],demo_sha256=r['sha256'],
                    demo_video='clean/'+r['video'],demo_video_sha256=r['video_sha256'])
        if r.get('inspection_video'):
            data.update(inspection_video='clean/'+r['inspection_video'],
                        inspection_video_sha256=r['inspection_video_sha256'])
    return data


def _trial(r):
    data=dict(scene_id=scene_id(r),language=LANGUAGE,model_ko=TITLES[r['model']],task_ko=NAMES[r['task']])
    for key in ('variant','training_variant','evaluation_variant','model','task','seed','success','ps','reason',
                'first_success_step','completion_s','steps','level','obstacle_contact','first_obstacle_step',
                'post_peak_n','sensor_error','table_offset_mm','instruction','instruction_id',
                'actions_sha256','input_sha256','image_sha256','checkpoint_sha256'):
        data[key]=r[key]
    data.update(r['motion'])
    for key in ('trace','video','inspection_video'):
        if key in r:
            data[key]=r['variant']+'/'+r[key]
            data[key+'_sha256']=r[key+'_sha256']
    for idx,peak in enumerate(r['post_peaks_n'],1):
        data[f'guard_{idx}_peak_n']=peak
    data['stage_count']=len(r['stages'])
    data['completed_stages']=len(r['events'])
    for key,step in r['events'].items():
        data[f'event_{key}_step']=step
    for key,value in r['metrics'].items():
        if key=='views':
            data['captured_views']=len(value)
            for shot in value:
                prefix='view_'+shot['face']
                for attr in ('step','yaw_deg','marker_pixels','stripe_pixels'):
                    data[prefix+'_'+attr]=shot[attr]
                data.update(fields(prefix,shot['pixel_xy'],('x_px','y_px')))
        elif key=='camera_xyz_m':
            data.update(fields('camera',value,('x_mm','y_mm','z_mm'),1000))
        elif not isinstance(value,(list,dict)):
            data[key]=value
    return data


def _clips(r, model):
    for key in ('video','inspection_video'):
        if key=='inspection_video' and r['task'] not in CAMERA_TASKS:
            continue
        prefix='video/' if key=='video' else 'video/inspection/'
        expected=f"{prefix}{model}/{r['task']}/{r['seed']}.mp4"
        ensure(r[key]==expected,'Unexpected clip path')
        yield (r['variant']+'/'+expected,r[key+'_sha256'])


def _checked_clip(base,name,digest):
    p=base/name
    ensure(p.resolve()==p and p.is_file() and sha(p)==digest,'Changed video '+name)
    return p


def _examples(demos,trials):
    for task in TASKS:
        yield 'demo',next(r for r in demos if r['task']==task and r['split']=='train')
    for rows in trials.values():
        for m in MODELS:
            for t in TASKS:
                group=[r for r in rows if (r['model'],r['task'])==(m,t)]
                for won in (True,False):
                    example=next((r for r in group if r['success']==won),None)
                    if example is not None:
                        yield m,example


def _bundle(base,path,docs,examples):
    listing=[]
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for key,value in docs.items():
            archive.writestr(key,value)
        for model,r in examples:
            for name,digest in _clips(r,model):
                source=_checked_clip(base,name,digest)
                archive.write(source,name,compress_type=zipfile.ZIP_STORED)
                listing.append(dict(scene_id=scene_id(r),model=model,task=r['task'],seed=r['seed'],
                                    variant=r['variant'],success=r['success'],ps=r['ps'],reason=r['reason'],
                                    camera='inspection' if '/inspection/' in name else 'left_right_wrist',
                                    video=name,video_sha256=digest))
        archive.writestr('videos.csv',csvdata(listing))
    with zipfile.ZipFile(path) as archive:
        expected=len(docs)+1+len(listing)
        ensure(len(set(archive.namelist()))==len(archive.namelist())==expected and
               archive.testzip() is None,'Invalid examples ZIP')
    return len(listing)


def _summary(trials):
    by_model={m:{v:[r for r in trials[v] if r['model']==m] for v in CONDS} for m in MODELS}
    return dict(language=LANGUAGE,protocol=PROTOCOL,
                conditions={v:metric(trials[v]) for v in CONDS},
                comparison={m:paired(rows['easy'],rows['hard']) for m,rows in
                            [('all',trials),*by_model.items()]},
                model_summary={m:{v:metric(rows[v]) for v in CONDS} for m,rows in by_model.items()},
                model_task_summary={m:{t:{v:metric([r for r in rows[v] if r['task']==t])
                                           for v in CONDS} for t in TASKS} for m,rows in by_model.items()})


def _overview(doc,base,examples,summary):
    stats=summary['conditions']
    easy,hard=stats['easy'],stats['hard']
    pairs=summary['comparison']
    doc.page('실험 결과',TITLE,
             f'두산 A0912로 조립 3종과 카메라 검사 2종을 수행했습니다. {LANG} 지시문으로 구성한 '
             '시범에서 네 정책을 학습하고, 각 정책이 새로운 배치와 복합적인 환경 변화에 얼마나 잘 대응하는지 평가했습니다.',
             'cover tight')
    doc.numbers([('학습 시범','250개'),('검증 시범','25개'),('평가 시행','4,000회'),
                 ('Hard − Easy',number(pairs['all']['delta_sr'])+'%p')])
    demo=next(r for _,r in examples if r['task']=='inspect' and r['variant']=='clean')
    movie=_checked_clip(base,*next(_clips(demo,'demo')))
    doc.image(frame(movie,30),f"카메라 앞 검사 시범 · 시드 {demo['seed']} · 왼쪽 고정 카메라, 오른쪽 고정 카메라, 손목 카메라 순서입니다.")
    doc.md.append(f"[정면 검사 시범 재생](clean/{demo['video']})")
    doc.text('정책별 완수율과 진행도','h2')
    table=[]
    for m in (*MODELS,'all'):
        a=stats if m=='all' else summary['model_summary'][m]
        table.append([MODEL.get(m,'전체'),*[number(a[v][k]) for v in CONDS for k in ('sr','ps')],
                      number(pairs[m]['delta_sr'])])
    doc.table(['정책','Easy SR','Easy PS','Hard SR','Hard PS','SR 차이'],table,'z')
    doc.text(f"Easy에서 {easy['n']:,}회 중 {easy['successes']:,}회, Hard에서 {hard['n']:,}회 중 "
             f"{hard['successes']:,}회 완수했습니다. 각 정책은 조건별로 500회 수행했습니다.")
    doc.text('SR은 전체 시행 중 마지막 조건까지 만족한 비율입니다. PS는 시행별로 순서대로 통과한 단계의 '
             '비율을 평균한 값입니다. 두 값은 %로, 조건 간 차이는 %p로 표시했습니다.','aside')
    doc.text('같은 정책과 배치에서 달라진 결과','h2')
    doc.table(['모두 성공','Easy만 성공','Hard만 성공','모두 실패'],
              [[f"{pairs['all'][k]:,}회" for k in ('common','loss','gain','both_failed')]])
    doc.text('한 쌍은 같은 모델·작업·시드를 두 환경에 적용한 결과입니다. 네 정책이 동일한 500개 배치를 '
             '공유하므로 2,000쌍을 서로 다른 2,000개 배치로 해석할 수 없습니다.','small')


def _rules(doc,base,examples):
    doc.page('로봇과 판정','조립은 놓은 뒤, 검사는 쥔 채 판정합니다',
             'Isaac Lab에서 두산 A0912 6축 로봇과 Robotiq 2F-85 평행 그리퍼를 사용했습니다. '
             'PhysX가 계산한 양쪽 패드 접촉, 부품의 자세와 속도, 검사 카메라의 영상을 기록했습니다.')
    doc.table(['작업','단계','필수 조건'],[
        ['부품 끼우기',6,'수평 오차 6 mm 이내, 회전 90° ±10°, 삽입 깊이 20~32 mm'],
        ['부품 포개기',6,'수평 오차 5 mm 이내, 회전 0° ±10°, 바닥 면이 지지 영역 안에 위치'],
        ['큐브샛 패널 장착',6,'수평 오차 4.5 mm 이내, 회전 0° ±5°, 패널이 가이드 안에 위치'],
        ['카메라 앞 검사',5,'정면 0° ±10°로 유지하고 카메라에서 정면 표식 확인'],
        ['검사 대상 회전',7,'왼쪽 면 −90° → 정면 0° → 오른쪽 면 +90° 순으로 확인, 각 ±10°'],
    ],'l m')
    doc.text('모든 작업에서 양쪽 패드로 잡고 부품 하단을 상판에서 55 mm 이상 들어야 합니다. '
             '정렬 시 기울기는 10° 이내입니다. 조립은 물체가 받침에 접촉하고 안착 높이 오차가 2 mm 이내여야 하며, '
             '그리퍼를 열고 물체에서 충분히 후퇴해야 합니다.')
    doc.text('검사 카메라가 확인한 세 방향','h2')
    demo=next(r for _,r in examples if r['task']=='rotate' and r['variant']=='clean')
    shots=demo['metrics']['views']
    ensure([v['face'] for v in shots]==['left','front','right'],'Missing demonstration views')
    movie=_checked_clip(base,*list(_clips(demo,'demo'))[1])
    cap=cv2.VideoCapture(str(movie))
    panels=[]
    try:
        for shot in shots:
            cap.set(cv2.CAP_PROP_POS_FRAMES,shot['step']//4)
            ok,img=cap.read()
            ensure(ok and img.shape==(256,256,3),'Invalid inspection recording')
            panels.append(img)
    finally:
        cap.release()
    doc.image(np.concatenate(panels,axis=1),f"회전 시범 시드 {demo['seed']} · "+'　'.join(
        f"{REASONS[v['face']]} {v['step']/20:.2f}초 ({v['yaw_deg']:.1f}°)" for v in shots))
    doc.md.append(f"[회전 검사 카메라 영상](clean/{demo['inspection_video']}) · [3시점 리플레이](clean/{demo['video']})")
    doc.text('검사 카메라는 256×256픽셀 영상을 초당 5장 기록합니다. 수평·높이 오차가 각각 12 mm 이내이고 '
             '자세와 정지 조건을 세 제어 주기 연속 만족한 시점에 영상을 판독합니다. '
             '37×37픽셀 영역에서 색상 표식 320픽셀 이상과 '
             '검은 줄무늬 30픽셀 이상, 줄 양옆의 색상 분포를 확인합니다.')
    doc.text('최종 성공은 마지막 8스텝(0.4초) 동안 선속도 15 mm/s 미만, 각속도 0.35 rad/s 미만을 '
             '포함한 작업별 안정 조건을 유지한 경우입니다. 소품 접촉만으로 실패 처리하지 않습니다.','aside')


def _environment(doc,scenes):
    clean,easy,hard=([s for s in scenes if s['environment']==v] for v in ('clean',*CONDS))
    doc.page('전문가 시범과 평가 환경','새 배치에서 환경 변화량을 측정했습니다',
             '작업마다 Clean 시범 55개를 학습 50개와 검증 5개로 분리했습니다. '
             '평가는 학습·검증과 겹치지 않는 작업별 100개 배치에서 시작합니다. '
             '같은 배치가 Easy와 Hard에서 한 번씩 쓰이며 네 정책이 첫 관측을 공유합니다.')
    doc.text('로봇 기준의 수평 좌표 범위 · mm','h2')
    def limits(rows,key,d=1):
        return span((r[key] for r in rows),d)
    doc.table(['조건','장면','물체 X','물체 Y','목표 X','목표 Y','이송 거리'],
              [[name,len(rows),*[limits(rows,key) for key in
                ('pick_x_mm','pick_y_mm','goal_x_mm','goal_y_mm','distance_xy_mm')]]
               for name,rows in [('Clean',clean),('Easy',easy),('Hard',hard)]],'m')
    doc.text('이송 거리는 물체와 목표의 초기 XY 직선거리입니다. 팔의 실제 이동거리는 성공 시점까지 따로 집계했습니다.','small')
    doc.text('장면마다 바꾼 조건','h2')
    variables=[('상판 높이 편차 (mm)','table_offset_mm',3),
               ('화이트밸런스 (K)','wb_kelvin',0),('광량 배율','brightness_scale',4),
               ('주광 입사각 (°)','key_incidence_deg',2),('보조광 입사각 (°)','fill_incidence_deg',2),
               ('주광 높이 (mm)','key_z_mm',1),('보조광 높이 (mm)','fill_z_mm',1),
               ('초기 RGB 평균 밝기','initial_luma_255',1)]
    doc.table(['측정 항목','Clean','Easy','Hard'],
              [[label,*[limits(g,key,d) for g in (clean,easy,hard)]] for label,key,d in variables],'m')
    doc.text('광량 배율은 렌더러의 설정값입니다. RGB 밝기는 첫 상부 영상의 채널 가중 평균(0~255)입니다. '
             '입사각과 반사각은 수평 상판 중앙의 법선을 기준으로 계산했습니다.','small')
    doc.text('방해물과 지시문','h2')
    bounds=[]
    for n in (1,2,3):
        subset=[s for s in hard if s['level']==n]
        bounds.append([str(n)+'개',len(subset),*[span(r[f'guard_{i}_{key}_mm'] for r in subset
                       for i in range(1,n+1)) for key in ('width','depth','height')]])
    doc.table(['장면당 소품','장면','폭 (mm)','깊이 (mm)','높이 (mm)'],bounds,'m')
    doc.text(f"Hard에서 상판 재질 {len(set(r['texture_id'] for r in hard))}종과 학습에 쓰지 않은 "
             f"{LANG} 표현 {len(set(r['instruction'] for r in hard))}종을 사용했습니다. "
             '각 광원의 위치·방향, 소품별 중심 좌표·크기, 상판 무늬 회전과 지시문은 scenes.csv에서 확인할 수 있습니다.','aside')


def _training(doc,models):
    doc.page('모방학습과 LoRA','첫 관측에서 7.2초의 명령을 예측합니다',
             '전문가가 물체와 목표의 정확한 위치를 사용해 시범을 만들었습니다. 정책에는 초기 로봇 상태 18개와 '
             '상부 RGB(192×192)에서 추출한 10개 특징을 전달했습니다. 검사 카메라는 판정에만 사용했습니다.')
    doc.text('ACT와 Diffusion Policy는 작업 번호를 사용합니다. π0.5와 GR00T N1.7은 첫 RGB와 '
             f'{LANG} 지시문도 입력받습니다. 모델이 한 번에 예측한 144개 명령을 20 Hz로 실행하며, '
             '동작 중 재계획은 하지 않습니다. 각 명령은 그리퍼 기준점(TCP)의 XYZ, 닫힘 정도와 손목 회전각입니다.')
    doc.text('저랭크 적응 학습을 적용한 위치','h2')
    table=[]
    scopes=['시각 특징층 2개·은닉층·출력층','시각 특징층 2개·은닉층·출력층',
            'Gemma 행동 전문가 0~17층 Q·V','행동 DiT 28~31층 Q·K·V·출력']
    for m,scope in zip(MODELS,scopes,strict=True):
        x=models[m]
        lr=(x['base']['lr'],x['lora']['lr']) if 'base' in x else (x['lr_lora'],x['lr_head'])
        table.append([MODEL[m],scope,f"{x['rank']} / {x['alpha']}",x['batch_size'],f'{lr[0]:g} / {lr[1]:g}'])
    doc.table(['정책','LoRA 적용 범위','랭크 / α','배치','초기 학습률'],table,'l m')
    doc.text('초기 학습률은 첫 두 정책의 경우 기본망과 LoRA 순서이며, 두 VLA의 경우 LoRA와 새 출력층 순서입니다. '
             '두 VLA에서 시각·언어 백본은 고정했습니다.','small')
    a,d=models['act'],models['diffusion']
    doc.text(f"ACT와 Diffusion은 {a['chunk']}스텝 구간을 {a['stride']}스텝 간격으로 추출했습니다. "
             f"기본망을 {a['base']['epochs']}에포크, LoRA를 {a['lora']['epochs']}에포크 학습했습니다. "
             f"ACT는 잠재 차원 {a['architecture']['latent']}의 조건부 변분 오토인코더를, Diffusion은 "
             f"잡음 {d['architecture']['noise_steps']}단계와 DDIM {d['architecture']['ddim_steps']}단계를 사용했습니다.")
    doc.text('최적화와 검증 오차','h2')
    doc.table(['정책','시드','갱신 수','가중치 감쇠','선택 에포크','평균 mm','P95 mm'],
              [[MODEL[m],x['seed'],f"{x['optimizer_steps']:,}",x['weight_decay'],
                ' / '.join(str(x[p]['best_epoch']) for p in ('base','lora')) if 'base' in x else '마지막',
                number(x['validation']['mean_tcp_error_mm']),number(x['validation']['p95_tcp_mm'])]
               for m,x in models.items()],'m')
    doc.text('AdamW와 코사인 감쇠를 적용했습니다. ACT와 Diffusion은 단계별 검증 오차 최저점, VLA는 마지막 가중치를 '
             '선택했습니다. 평균과 P95는 검증 시범 25개의 TCP 위치 명령 오차입니다.','small')
    doc.table(['정책','LoRA 갱신 모듈','학습 시간 (분)','파지 명령 일치율','절대 회전 오차 (°)'],
              [[MODEL[m],len(x['lora_delta_norms']),number(x['elapsed_s']/60,1),
                number(100*x['validation']['gripper_accuracy'])+'%',number(math.degrees(x['validation']['mean_abs_yaw_rad']))]
               for m,x in models.items()],'m')
    doc.text('높이·파지·회전은 학습 시범의 명령값으로 양자화했습니다. 손목 명령은 −90°, 0°, +90°입니다. '
             '판정에는 실제 부품 자세와 영상을 사용했습니다.','aside')


def _results(doc,variant,rows):
    group=metric(rows)
    doc.page(WORLD[variant]+' 평가',WORLD[variant]+'에서 측정한 작업별 성능',
             '시범과 같은 상판·조명·지시문을 유지하고 물체와 목표를 새로 배치했습니다.' if variant=='easy' else
             'Easy와 같은 물체·목표 배치에 방해물을 놓고, 조명과 상판의 높이·질감, 지시문을 함께 바꿨습니다.',
             'tight b' if variant=='hard' else 'tight')
    doc.numbers([('완수',f"{group['successes']:,}회"),('실패',f"{group['failures']:,}회"),
                 ('SR',number(group['sr'])+'%'),('평균 PS',number(group['ps'])+'%')])
    doc.text('정책별 성공 횟수와 완료 시간','h2')
    doc.table(['작업','정책','완수','SR (%)','PS (%)','평균 (초)','중앙 (초)','P90 (초)'],
              [[TASK[t],MODEL[m],*compact([r for r in rows if r['task']==t and r['model']==m])]
               for t in TASKS for m in MODELS],'q')
    doc.text(f'각 행의 {EVALUATIONS}회에는 실패도 포함합니다. 시간은 최종 성공한 시행에서 처음으로 '
             '안정 조건을 충족한 시각입니다. 성공이 없으면 시간 칸에 —를 표시합니다.','small')
    table=[]
    for t in TASKS[-2:]:
        relevant=[r for r in rows if r['task']==t]
        views=sum(len(r['metrics']['views']) for r in relevant)
        target=sum(r['metrics']['required_views'] for r in relevant)
        all_seen=sum(len(r['metrics']['views'])==r['metrics']['required_views'] for r in relevant)
        table.append([TASK[t],f'{views:,} / {target:,}',all_seen,sum(r['success'] for r in relevant)])
    doc.table(['영상 검사','확인한 면 / 요구한 면','모든 면 확인 (회)','최종 성공 (회)'],table,'m')
    doc.text('요구한 면을 모두 촬영했어도 마지막 안정 구간에 파지나 정렬을 잃으면 실패입니다.','small')


def _changes(doc,trials,summary):
    pairs=summary['comparison']
    doc.page('동일 시드 비교','같은 장면에서 결과가 바뀐 횟수',
             'Easy와 Hard의 모델·작업·시드를 직접 대조했습니다. 조건별 성공 건수만 비교하면 '
             'Easy에서 실패하고 Hard에서 성공한 사례와 그 반대 사례가 서로 상쇄됩니다.')
    doc.table(['정책','모두 성공','Easy만','Hard만','모두 실패','ΔSR (%p)','ΔPS (%p)'],
              [[MODEL.get(m,'전체'),d['common'],d['loss'],d['gain'],d['both_failed'],
                number(d['delta_sr']),number(d['delta_ps'])] for m in (*MODELS,'all') for d in [pairs[m]]],'z m')
    doc.text('차이는 Hard 값에서 Easy 값을 뺀 수치입니다. Easy만 또는 Hard만 열은 해당 조건에서만 성공한 횟수입니다.','small')
    doc.text('완료 시간과 그리퍼 이동 속도','h2')
    doc.table(['정책','조건','성공 수','평균 시간 (초)','거리 (mm)','속력 (mm/s)','최대 (mm/s)'],
              [[MODEL[m],WORLD[v],x['successes'],number(x['mean_s']),
                *[number(x[k],1) for k in MOTION[:3]]] for m in MODELS for v in CONDS
               for x in [summary['model_summary'][m][v]]],'m')
    doc.text('시작부터 첫 성공 확인까지 TCP가 매 0.05초 이동한 거리를 합산했습니다. 속력은 개별 이동거리를 '
             '완료 시간으로 나눈 뒤 평균했습니다. 최대 열은 시행별 최고 속력의 평균입니다.','small')
    common=pairs['all']
    doc.text(f"두 환경에서 모두 성공한 {common['common']:,}쌍의 평균 완료 시간 차이(Hard − Easy)는 "
             f"{number(common['delta_s'],3)}초입니다." if common['common'] else
             '두 환경에서 모두 성공한 쌍이 없어 완료 시간 차이를 계산하지 않았습니다.','aside')
    doc.text('Hard에서 소품 수와 접촉에 따른 결과','h2')
    rows=[]
    for n in (1,2,3):
        selected=[r for r in trials['hard'] if r['level']==n]
        if selected:
            x=metric(selected)
            rows.append([n,x['n'],x['contacts'],x['successes'],number(x['sr']),number(x['ps'])])
    doc.table(['소품 수','시행','접촉','완수','SR (%)','PS (%)'],rows,'m')
    doc.text('각 그룹의 배치와 조명, 지시문도 달라집니다. 이 표는 소품 개수만 바꾼 인과 비교에 사용할 수 없습니다.','small')


def _failures(doc,trials):
    doc.page('실패 분석','처음 통과하지 못한 단계를 찾았습니다',
             '각 실패를 첫 미완료 단계에 한 번만 배정했습니다. 예를 들어 부품을 놓친 뒤 정렬과 촬영을 '
             '하지 못했더라도, 이후 단계의 미달을 중복 집계하지 않습니다.')
    table=[]
    for v in CONDS:
        for task in TASKS:
            rows=[r for r in trials[v] if r['task']==task]
            failed=[r for r in rows if not r['success']]
            reasons=Counter(REASONS[r['reason'].removeprefix('missing_')] for r in failed)
            cause=' · '.join(f'{k} {n}' for k,n in reasons.most_common(2)) or '—'
            table.append([WORLD[v],TASK[task],len(failed),sum(bool(r['sensor_error']) for r in rows),
                          sum(r['first_success_step'] is not None for r in failed),cause])
    doc.table(['조건','작업','실패','검출 오류','유지 실패','주요 미통과 단계 (회)'],table,'l m')
    doc.text('검출 오류는 초기 RGB에서 특징을 얻지 못한 시행의 수입니다. 해당 관측은 중립값으로 대체해 '
             '평가에 포함했습니다. 유지 실패는 도중에 성공 상태에 도달했으나 마지막에 조건을 잃은 경우입니다.','small')
    doc.text('실패 단계와 환경 요인','h2')
    for v in CONDS:
        rows=trials[v]
        bad=[r for r in rows if not r['success']]
        if not bad:
            doc.text(f'{WORLD[v]}에서 관측한 실패가 없습니다. 다른 설정에서도 같은 결과가 나온다는 보장은 없습니다.')
            continue
        reasons=Counter(r['reason'] for r in bad)
        key,n=reasons.most_common(1)[0]
        example=next(r for r in bad if r['reason']==key)
        doc.text(f"{WORLD[v]} 실패 {len(bad):,}회 중 {REASONS[key.removeprefix('missing_')]} 단계가 "
                 f"{n:,}회({number(100*n/len(bad),1)}%)로 가장 많았습니다. "
                 f"영상 예시는 {MODEL[example['model']]}의 {TASK[example['task']]} 시드 {example['seed']}입니다.")
    contact=[]
    for flag in (False,True):
        group=[r for r in trials['hard'] if r['obstacle_contact']==flag]
        if group:
            x=metric(group)
            contact.append(['접촉' if flag else '비접촉',x['n'],x['successes'],x['failures'],number(x['sr']),number(x['ps'])])
    doc.table(['Hard 소품','시행','성공','실패','SR (%)','PS (%)'],contact,'m')
    doc.text('접촉 여부는 실행 후의 관측값입니다. 궤적 오차가 접촉을 유발하기도 하므로 두 그룹의 차이만으로 '
             '소품 때문에 실패했다고 단정할 수 없습니다.','small')
    doc.text('다음 실험에서 확인할 항목','h2')
    doc.text('파지 전 실패는 첫 영상의 위치 오차와 접근 높이를 대조하고, 정렬 후 실패는 접촉력과 실제 부품 위치를 '
             '대조합니다. 검사 실패는 자세 오차가 큰 경우와 자세는 맞지만 표식을 읽지 못한 경우로 나누어 확인합니다.')
    doc.text('동일한 배치에서 상판 높이, 광원, 표면, 방해물, 지시문을 한 가지씩 바꾸고, '
             '조건별 차이가 반복 학습에서도 유지되는지 확인해야 합니다.','aside')


def _limits(doc):
    doc.page('해석과 재현','실물 적용 전 확인할 항목',
             '평가가 측정한 범위는 같은 로봇·카메라·물체 형상을 사용하는 시뮬레이션입니다. 새 하드웨어, '
             '새 부품 형상, 실제 결함 검출률은 이 실험으로 판단할 수 없습니다.')
    doc.text('환경 전이 결과를 해석할 때','h2')
    doc.text('시범과 평가 시드는 분리했지만 물체와 목표의 좌표를 읽는 방식은 같습니다. 물체 및 목표 위치를 '
             '기준으로 상대 이동량을 예측하고, 높이·회전·파지를 이미 관측한 값에 맞추기 때문에 '
             '새 좌표에도 학습한 이동 순서를 적용할 수 있습니다.')
    doc.text('두 VLA의 시각·언어 백본은 고정했고 ACT와 Diffusion은 텍스트를 입력받지 않습니다. '
             '따라서 네 정책의 Hard 성적을 지시문 이해 능력만으로 설명할 수 없습니다. '
             '한 언어에서 모델별로 한 번씩 학습했으므로 초기화에 따른 성능 변동은 추정하지 않았습니다.')
    doc.text('시뮬레이션에서 실물로 옮길 때','h2')
    doc.table(['대상','실물에서 확인할 내용'],[
        ['카메라와 작업대','렌즈 왜곡과 카메라 외부 파라미터를 보정하고, 작업대 높이별로 표식 중심의 실제 좌표와 추정값을 대조합니다.'],
        ['부품과 그리퍼','실제 가공 공차, 부품 질량, 접촉 마찰과 그리퍼 유격을 측정합니다. 파지 중 미끄러짐과 손목 각도 오차를 별도로 기록합니다.'],
        ['검사 영상','표식의 반사와 그림자, 노출·초점 변화에 따른 오검출을 점검합니다. 불량 선별에는 별도의 결함 라벨과 검사 성능 평가가 필요합니다.'],
        ['제어와 지연','촬영·추론·로봇 통신 지연을 계측합니다. 이동 도중 다시 관측하는 조건을 추가해 파지와 정렬 오차가 얼마나 줄어드는지 비교합니다.'],
    ],'l')
    doc.text('원장과 영상 확인','h2')
    doc.text('scenes.csv에는 시범 275개와 환경별 평가 장면 500개씩을, trials.csv에는 실패를 포함한 '
             '4,000회 전체 결과를 담았습니다. scene_id로 장면을 연결하고 model·task·seed 조합으로 두 조건을 비교합니다.')
    doc.text('EXAMPLES.zip에는 작업별 학습 시범 하나와 각 환경·정책·작업에서 처음 관측한 성공 및 실패 영상을 '
             '담았습니다. videos.csv에서 같은 시드의 3시점 리플레이와 검사 카메라 영상을 찾을 수 있습니다.')
    doc.text(f'기록 위치는 runs/{BASE_NAME}/입니다. 기존 ust 컨테이너에서 '
             f'TELEPIX_LANG={LANGUAGE} bash tools/lab.sh -m inspection5 report 명령으로 검산과 보고서 생성을 다시 실행할 수 있습니다.','aside')


def publish(base):
    """Publish only a complete matching ledger. Keep both language roots independent."""
    base=Path(base).resolve(strict=True)
    audit_hash,demos,scenes,trials,models=_sources(base)
    result=_summary(trials)
    examples=list(_examples(demos,trials))
    doc=Document()
    doc.md=[f'# {TITLE}','2026년 12월 19일 · 두산 A0912 / Robotiq 2F-85 · Isaac Lab']
    _overview(doc,base,examples,result)
    _rules(doc,base,examples)
    _environment(doc,scenes)
    _training(doc,models)
    for v in CONDS:
        _results(doc,v,trials[v])
    _changes(doc,trials,result)
    _failures(doc,trials)
    _limits(doc)
    docs={'REPORT.md':('\n\n'.join(doc.md)+'\n').encode(), 'SUMMARY.pdf':doc.pdf(),
          'scenes.csv':csvdata(scenes),'trials.csv':csvdata([_trial(r) for v in CONDS for r in trials[v]])}
    with tempfile.TemporaryDirectory(dir=base,prefix='.report-') as tmp:
        bundle=Path(tmp)/'EXAMPLES.zip'
        count=_bundle(base,bundle,docs,examples)
        ensure(sha(base/'audit.json')==audit_hash,'Audit changed during publication')
        for key,content in docs.items():
            dump(base/key,content)
        bundle.replace(base/'EXAMPLES.zip')
    hashes={name:sha(base/name) for name in (*docs,'EXAMPLES.zip')}
    result.update(pages=doc.number,videos=count,trial_count=sum(map(len,trials.values())),scene_count=len(scenes),
                  audit_sha256=audit_hash,hashes=hashes)
    dump(base/'report_summary.json',result)
    print(f'{LANG} 지시문 보고서 · {doc.number}쪽 · 영상 {count}개 · {base}',flush=True)
    return result
