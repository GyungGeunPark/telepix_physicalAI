"""Apply the experiment's original measured score and independently read it back."""
from concurrent.futures import ThreadPoolExecutor
import json
import os

import cv2
import numpy as np

from bench_io import arrayfile, dump, load, log, sha, status
from isaac_trials import TICKS, fingerprint
from .model import require
from .panels import stream
from .registry import safe, worlds
from .environment import expected as expected_scene
from .queueing import queue as new_queue
from .web import _stats, summarize


def _check_trace(m,world,task,seed,row,raw,panel,index,action,rec,cfg):
    spec=expected_scene(world,task,seed,cfg.get('environment'))
    require(row.get('environment')==cfg.get('environment') and
            all(np.array_equal(raw[k],spec[k]) for k in ('pick_xy','goal_xy','table_z')) and
            raw['post_forces_n'].shape==(len(action)+1,spec['level']),
            f'선택한 환경 또는 물리 배치 불일치 {seed}')
    require(all(k in row and row[k]==v for k,v in spec.items()) and
            row['variant']==world and row['model']==rec['model'] and
            row['checkpoint_sha256']==rec['checkpoint_sha256'] and row['input_sha256']==panel['sha256'],
            f'정책 또는 장면 정보 불일치 {seed}')
    require(fingerprint(raw)==row['reset_sha256']==panel['reset'][str(seed)] and
            np.array_equal(raw['states'][0],panel['states'][index]),f'초기 상태 불일치 {seed}')
    digest=m.rollouts.digest
    require(np.array_equal(raw['actions'],action) and digest(action)==row['actions_sha256'],
            f'명령이 선택한 정책 출력과 다릅니다. {seed}')
    rgb=raw['rgb']
    require(rgb.shape==(36,192,192,3) and rgb.dtype==np.uint8 and np.array_equal(raw['rgb_steps'],TICKS)
            and digest(rgb[0])==row['rerender_sha256'] and digest(panel['rgb'][index])==row['image_sha256']
            and json.loads(str(raw['lighting']))==spec['lighting'] and
            row['sensor_error']==str(panel['sensor_errors'][index]),f'카메라 또는 조명 불일치 {seed}')
    scored=m.score.score(spec,raw)
    history=scored.pop('success_history')
    require(np.array_equal(history,raw['success_history']) and
            all(k in row and row[k]==val for k,val in scored.items()) and
            bool(row['success'])==(row['completion_s'] is not None) and 0<=row['ps']<=100,
            f'물리 기록과 성공 판정 불일치 {seed}')


def _video(path,expected):
    require(sha(safe(path))==expected,'녹화 해시 불일치')
    clip=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    size=(256,256) if 'inspection' in path.parts else (1440,272)
    try:
        require(clip.isOpened() and tuple(int(clip.get(k)) for k in
                (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))==size and
                abs(clip.get(cv2.CAP_PROP_FPS)-5.)<.001,'녹화 규격 불일치')
        require(all(clip.grab() for _ in TICKS) and clip.retrieve()[0] and not clip.grab(),
                '녹화 디코딩 또는 길이 오류')
    finally:
        clip.release()


def run(job,m,req,pairs,panels,commands,policies,rec,seal):
    cfg=req['config']
    model=cfg['model']
    total=len(worlds(cfg))*len(pairs)
    docs={(v,t):dict(task=t,model=model,variant=v,training_variant='clean',evaluation_variant=v,
                     scope=req['scope'],language=req['language'],source=cfg['source'],source_sha256=seal,
                     policy=policies[v],rows=[]) for v in worlds(cfg) for t in cfg['tasks']}
    items=[(v,i,t,s) for i,(t,s) in enumerate(pairs) for v in worlds(cfg)]
    status(job,'evaluate','PhysX 정책 실행과 카메라 준비',model=model,total=total)
    with new_queue(job,m,cfg) as queue:
        def submit(v,i,t,s):
            return queue.send5(v,t,s,'policy',model,commands[v][i])
        for n,((v,i,t,s),(row,arrays,temp)) in enumerate(stream(queue,items,submit),1):
            x=panels[v]
            rgb=x['rgb'][i]
            row.update(attempt_index=n,sensor_error=str(x['sensor_errors'][i]),training_variant='clean',
                       evaluation_variant=v,source=cfg['source'],language=req['language'],
                       rgb_luma_mean=round(float(np.mean(rgb.astype(float)@[.2126,.7152,.0722])),5),
                       rerender_sha256=row['image_sha256'],image_sha256=m.rollouts.digest(rgb),
                       reset_rgb_mae=float(np.abs(arrays['rgb'][0].astype(np.int16)-rgb).mean()),
                       model=model,trace=f'eval/{model}/traces/{s}.npz',video=f'video/{model}/{t}/{s}.mp4',
                       checkpoint_sha256=rec['checkpoint_sha256'],input_sha256=x['sha256'])
            if 'environment' in cfg:
                row['environment']=cfg['environment']
            _check_trace(m,v,t,s,row,arrays,x,i,commands[v][i],rec,cfg)
            root=job/v
            trace,video=root/row['trace'],root/row['video']
            video.parent.mkdir(parents=True,exist_ok=True)
            require(not trace.exists() and not video.exists(),'중복 시행 오류')
            arrayfile(trace,**arrays)
            temp.replace(video)
            if t in ('inspect','rotate'):
                m.rollouts.camera_clip(root,temp,model,t,s,row)
            row.update(trace_sha256=sha(trace),video_sha256=sha(video))
            doc=docs[v,t]
            doc['rows'].append(row)
            doc.update(_stats(doc['rows']))
            dump(root/'eval'/model/(t+'.json'),doc)
            msg=f"{v.title()} · {m.spec.NAMES[t]} {doc['n']}/{cfg['per_task']} · {s} · PS {row['ps']:.1f} · {row['reason']}"
            log(job,f'{n}/{total} {msg}')
            status(job,'evaluate',msg,done=n,total=total,model=model,task=t,variant=v)


def verify(job,m,req,pairs,panels,commands,policies,rec,seal):
    cfg=req['config']
    model=cfg['model']
    ledgers={}
    records=[]
    videos=[]
    for v in worlds(cfg):
        for t in cfg['tasks']:
            path=safe(job/v/'eval'/model/(t+'.json'))
            doc=load(path)
            rows=doc['rows']
            expected=[s for task,s in pairs if task==t]
            require(len(expected)==cfg['per_task'] and [r['seed'] for r in rows]==expected
                    and doc['policy']==policies[v] and doc['source_sha256']==seal
                    and doc['source']==cfg['source'] and doc['scope']==req['scope']
                    and all(doc[k]==val for k,val in _stats(rows).items()),
                    f'{t} {v} 분모 또는 모델 원장 오류')
            records.extend(rows)
            ledgers[f'{v}/{t}']=sha(path)
    records.sort(key=lambda r:r['attempt_index'])
    expected=[(v,t,s) for t,s in pairs for v in worlds(cfg)]
    require([(r['variant'],r['task'],r['seed']) for r in records]==expected,'평가 모드·작업·시드 순서 불일치')
    total=len(records)
    status(job,'verify','물리 기록·성공 기준·영상 검증',done=total,total=total,model=model)

    def check(item):
        index,r=item
        v,t,s=expected[index]
        root=job/v
        require(r['attempt_index']==index+1 and r['trace']==f'eval/{model}/traces/{s}.npz' and
                r['video']==f'video/{model}/{t}/{s}.mp4' and r['source']==cfg['source']
                and r['language']==req['language'],'시행 식별자 오류')
        trace=safe(root/r['trace'])
        require(sha(trace)==r['trace_sha256'],f'물리 기록 지문 불일치 {s}')
        with np.load(trace,allow_pickle=False) as data:
            pos=index//len(worlds(cfg))
            _check_trace(m,v,t,s,r,dict(data),panels[v],pos,commands[v][pos],rec,cfg)
        _video(root/r['video'],r['video_sha256'])
        if t in ('inspect','rotate'):
            require(r['inspection_video']==f'video/inspection/{model}/{t}/{s}.mp4','검사 영상 경로 오류')
            _video(root/r['inspection_video'],r['inspection_video_sha256'])
        return 1+int(t in ('inspect','rotate'))

    with ThreadPoolExecutor(max_workers=min(6,len(os.sched_getaffinity(0)),total)) as pool:
        for i,count in enumerate(pool.map(check,enumerate(records)),1):
            videos.append(count)
            if i%50==0 or i==total:
                status(job,'verify',f'물리 기록·녹화 검증 {i}/{total}',done=total,total=total,model=model)
    result=dict(ledger_sha256=ledgers,summary=summarize(records,cfg['tasks'],worlds(cfg)),trials=total,
                videos=sum(videos),paired_seeds=len(pairs) if len(worlds(cfg))==2 else 0,verified=True)
    if 'mode' in cfg:
        result.update(mode=cfg['mode'],evaluation_seeds=len(pairs))
    if 'environment' in cfg:
        result['environment']=cfg['environment']
    return result
