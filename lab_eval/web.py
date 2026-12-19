"""HTTP entry points for independent, language-scoped policy evaluations."""
from collections import Counter
from datetime import datetime
from lab_core.locking import claim
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import threading
import uuid

from bench_io import dump, status as progress
from lab_core.http import RequestError, _tail, cli_busy, locked
from .registry import (JOB, MODELS, WORLDS, base, config, digest, job_path, language,
                       read, safe, source_info, sources, tasks, total_trials, worlds)


def _stats(rows):
    successes = sum(bool(r['success']) for r in rows)
    times = [r['completion_s'] for r in rows if r['success']]
    n = len(rows)
    return dict(n=n, successes=successes, failures=n-successes, sr=100*successes/n if n else None,
                ps=sum(r['ps'] for r in rows)/n if n else None,
                completion_s=sum(times)/len(times) if times else None,
                reasons=dict(Counter(r['reason'] for r in rows if not r['success'])))


def summarize(rows,chosen,variants=WORLDS):
    out={}
    for world in variants:
        values = [r for r in rows if r['variant']==world]
        out[world] = dict(**_stats(values),tasks={t:_stats([r for r in values if r['task']==t]) for t in chosen})
    return out


def request(job,scope):
    record=read(job/'request.json')
    if record.get('scope')!=scope or record.get('stage')!='evaluate' or record.get('language')!=language(scope):
        raise RequestError('이 실험 종류의 정책평가 기록이 없습니다.',404)
    return record, config(scope,record.get('config'))


@lru_cache(maxsize=128)
def _rows(path,stamp,scope,job,world,task,model,checkpoint):
    doc = read(path)
    result = []
    for r in doc.get('rows',[]):
        if (r['variant'],r['task'],r['model'],r['checkpoint_sha256'])!=(world,task,model,checkpoint):
            raise RequestError('시행 기록이 선택한 모델 또는 환경과 다릅니다.',409)
        prefix=f"/lab/eval/{scope}/{job}/{world}/{task}/{r['seed']}"
        row=dict(r,video=prefix+'.mp4')
        if r.get('inspection_video'):
            row['inspection_video']=prefix+'-inspection.mp4'
        result.append(row)
    return result


def rows(job,scope,req,cfg):
    values=[]
    for world in worlds(cfg):
        for task in cfg['tasks']:
            path=safe(job/world/'eval'/cfg['model']/(task+'.json'))
            if path.is_file():
                values.extend(_rows(path,digest(path),scope,job.name,world,task,
                                    cfg['model'],req['checkpoint_sha256']))
    return sorted(values,key=lambda row:row['attempt_index'])


def summary(job,scope):
    req,cfg=request(job,scope)
    state=read(job/'status.json') or dict(phase='evaluate',busy=True,done=0,
                total=total_trials(cfg),message='평가 준비 중')
    if state['busy'] and not locked(job/'bench.lock') and not locked(job.parent.parent/'.web-job.lock'):
        state.update(phase='error',busy=False,message='평가가 중단되었습니다. 완료된 시행만 표시합니다.')
    result=read(job/'result.json')
    replays=rows(job,scope,req,cfg)
    stats=summarize(replays,cfg['tasks'],worlds(cfg))
    verified=(state['phase']=='complete' and result.get('verified') is True and
              result.get('request_sha256')==digest(job/'request.json') and
              result.get('summary')==stats and result.get('mode')==cfg.get('mode') and
              result.get('trials')==total_trials(cfg) and
              ('environment' not in cfg or (result.get('environment')==cfg['environment'] and
               all(r.get('environment')==cfg['environment'] for r in replays))) and len(replays)==total_trials(cfg) and
              all(result.get('ledger_sha256',{}).get(f'{v}/{t}')==
                  digest(job/v/'eval'/cfg['model']/(t+'.json')) for v in worlds(cfg) for t in cfg['tasks']))
    return dict(id=job.name,stage='evaluate',scope=scope,language=req['language'],config=cfg,
                status=state,verified=verified,checkpoint_sha256=req['checkpoint_sha256'],
                summary=stats,replays=replays,result=result,tail=_tail(job,'progress.log').splitlines()[-16:])


def status(runs,scope):
    root=base(runs,scope,'_manual_eval')
    jobs=[]
    for job in sorted(root.glob('job_*'),reverse=True):
        if not JOB.fullmatch(job.name) or job.is_symlink() or not job.is_dir():
            continue
        if not (job/'request.json').is_file():
            continue
        jobs.append(summary(job,scope))
    return dict(scope=scope,language=language(scope),models=MODELS,tasks=tasks(scope),
                sources=sources(runs,scope),jobs=jobs,busy=locked(runs/'.web-job.lock') or cli_busy(runs))


def video(runs,scope,id,variant,task,seed,inspection=False):
    job=job_path(runs,scope,id)
    req,cfg=request(job,scope)
    if variant not in worlds(cfg) or task not in cfg['tasks'] or not str(seed).isascii() or not str(seed).isdigit():
        raise RequestError('녹화 경로를 확인하세요.',404)
    key='inspection_video' if inspection else 'video'
    prefix='video/inspection' if inspection else 'video'
    root=job/variant
    relative=f"{prefix}/{cfg['model']}/{task}/{seed}.mp4"
    ledger=read(root/'eval'/cfg['model']/(task+'.json'))
    matched=[r for r in ledger.get('rows',[]) if str(r.get('seed'))==str(seed)]
    path=safe(root/relative)
    if (len(matched)!=1 or matched[0].get(key)!=relative or not path.is_file()
            or matched[0].get('checkpoint_sha256')!=req['checkpoint_sha256']
            or matched[0].get(key+'_sha256')!=digest(path)):
        raise RequestError('검증 가능한 재생 파일이 없습니다.',404)
    return path


def _finish(proc,job):
    code=proc.wait()
    if code and read(job/'status.json').get('phase')!='error':
        progress(job,'error',f'평가 중단 · 종료 코드 {code} · console.log 확인',busy=False)


def launch(root,runs,scope,body):
    if os.environ.get('TELEPIX_IN_UST')!='1' or not Path('/.dockerenv').is_file():
        raise RequestError('기존 ust에서 웹 서버를 실행하세요.',409)
    cfg=config(scope,body)
    # An older browser may omit mode. A new launch is always one condition.
    cfg.setdefault('mode','easy')
    with (runs/'.web-job.lock').open('a') as lease:
        try:
            claim(lease)
        except BlockingIOError:
            raise RequestError('웹 작업이 진행 중입니다.',409) from None
        if cli_busy(runs) or locked(runs/'.five-model.lock'):
            raise RequestError('모델 또는 시뮬레이터 작업이 진행 중입니다.',409)
        src=source_info(runs,scope,cfg['source'],cfg['model'])
        n=total_trials(cfg)
        if shutil.disk_usage(runs).free < 1024**3 + n*8*1024**2:
            raise RequestError('평가 원장과 리플레이 저장 공간을 확인하세요.',409)
        name=datetime.now().strftime('job_%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
        job=job_path(runs,scope,name)
        job.mkdir(parents=True,exist_ok=False)
        lang=language(scope)
        dump(job/'request.json',dict(scope=scope,language=lang,stage='evaluate',config=cfg,
              checkpoint_sha256=src['checkpoint_sha256'],training_sha256=src['training_sha256']))
        progress(job,'evaluate','정책평가 대기 중',model=cfg['model'],total=n)
        with (job/'console.log').open('x') as out:
            proc=subprocess.Popen(['bash','tools/lab.sh','-m','lab_eval.runner',scope,name],cwd=root,
                    env=dict(os.environ,TELEPIX_LANG=lang),stdin=subprocess.DEVNULL,stdout=out,
                    stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),),start_new_session=True)
        threading.Thread(target=_finish,args=(proc,job),daemon=True).start()
    return dict(id=name,stage='evaluate',pid=proc.pid)
