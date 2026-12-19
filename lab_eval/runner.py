"""One isolated manual evaluation. Usage: bash tools/lab.sh -m lab_eval.runner SCOPE JOB."""
import argparse
import os
from pathlib import Path
import sys
import time

from bench_io import dump, load, log, sha, status
from lab_core.locking import lock
from . import ledger, model, panels, web
from .model import require
from .registry import MODELS, SCOPES, job_path, language, read, safe, worlds

ROOT=Path(__file__).resolve().parents[1]


def _snapshot(job,m):
    experiment=m.rollouts.snapshot(job)
    entries={}
    for path in sorted(Path(__file__).resolve().parent.glob('*.py')):
        dst=job/'source/lab_eval'/path.name
        dump(dst,path.read_bytes())
        entries[path.name]=sha(dst)
    # The manual renderer and endpoint sampler are not in the benchmark snapshot.
    shared={}
    for name in ('lab_core/environment.py','inspection5/manual_worker.py','inspection5/manual_environment.py'):
        dst=job/'source'/name
        dump(dst,(ROOT/name).read_bytes())
        shared[name]=sha(dst)
    dump(job/'source/evaluation.json',dict(experiment_sha256=experiment,code=entries,shared=shared))
    return sha(job/'source/evaluation.json')


def _source(job):
    path=safe(job/'source/evaluation.json')
    record=load(path)
    require(all(sha(safe(job/'source/lab_eval'/k))==v for k,v in record['code'].items())
            and all(sha(safe(job/'source'/k))==v for k,v in record['shared'].items())
            and sha(safe(job/'source/SHA256.json'))==record['experiment_sha256'],
            '정책평가 코드 기록이 변경되었습니다.')
    return sha(path)


def _verify(job,m,req,request_sha,seal):
    cfg=req['config']
    rec=model.receipt(m,job/'clean',cfg['model'],cfg['source'])
    require(rec['checkpoint_sha256']==req['checkpoint_sha256'] and
            sha(job/'clean/models'/cfg['model']/'training.json')==req['training_sha256'] and
            sha(job/'request.json')==request_sha and _source(job)==seal,
            '실행 요청·체크포인트·소스 지문 불일치')
    pairs=panels.selection(job,cfg,m)
    observations,cmd,meta={},{},{}
    for v in worlds(cfg):
        observations[v]=panels.read_panel(job,m,v,pairs,cfg)
        cmd[v],meta[v]=model.prediction(job,req['scope'],cfg,m,rec,v,observations[v],run=False)
    result=ledger.verify(job,m,req,pairs,observations,cmd,meta,rec,seal)
    result.update(request_sha256=request_sha,source_sha256=seal,checkpoint_sha256=rec['checkpoint_sha256'],
                  manifest_sha256=rec['manifest_sha256'],model=rec['model'],rank=rec['rank'],alpha=rec['alpha'],
                  input_sha256={v:meta[v]['input_sha256'] for v in worlds(cfg)},
                  prediction_sha256={v:meta[v]['output_sha256'] for v in worlds(cfg)})
    return result


def execute(runs,scope,name):
    job=job_path(runs,scope,name)
    req,cfg=web.request(job,scope)
    require(os.environ.get('TELEPIX_LANG')==language(scope),'작업자의 실험 언어 설정을 확인하세요.')
    with lock(job/'bench.lock'),lock(runs/'.robust.lock'):
        require(not any((job/name).exists() for name in ('result.json','clean','easy','hard','source')),
                '기존 기록은 덮어쓰지 않습니다. 새 작업을 실행하세요.')
        started=time.time()
        request_sha=sha(job/'request.json')
        m=model.modules(scope)
        seal=_snapshot(job,m)
        rec=model.freeze(job,scope,req,m)
        pairs=panels.selection(job,cfg,m)
        total=len(worlds(cfg))*len(pairs)
        log(job,f"{scope} · {MODELS[cfg['model']]} · {'/'.join(worlds(cfg))} · 시드 {len(pairs)}개 · 실패를 포함한 총 {total}회")
        status(job,'evaluate','초기 관측과 학습 시드 분리 확인',model=cfg['model'],total=total)
        panels.prepare(job,scope,m,pairs,cfg)
        observations,cmd,meta={},{},{}
        for v in worlds(cfg):
            status(job,'evaluate',f"{MODELS[cfg['model']]} · {v.title()} 입력 추론",
                   model=cfg['model'],variant=v,total=total)
            observations[v]=panels.read_panel(job,m,v,pairs,cfg)
            cmd[v],meta[v]=model.prediction(job,scope,cfg,m,rec,v,observations[v],run=True)
            log(job,f"{v.title()} · {len(cmd[v])}개 명령 · {meta[v]['actions_sha256']}")
        ledger.run(job,m,req,pairs,observations,cmd,meta,rec,seal)
        del observations,cmd,meta
        result=_verify(job,m,req,request_sha,seal)
        message=' · '.join(f"{v.title()} {r['successes']}/{r['n']} SR {r['sr']:.2f}% PS {r['ps']:.2f}"
                          for v,r in result['summary'].items())
        result.update(message=message,started=started,elapsed_s=round(time.time()-started,3))
        dump(job/'result.json',result)
        status(job,'complete',message,done=total,total=total,model=cfg['model'],busy=False)
        log(job,'검증 완료 · '+message)
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scope',choices=SCOPES)
    parser.add_argument('name')
    args=parser.parse_args()
    if os.environ.get('TELEPIX_IN_UST')!='1' or not Path('/.dockerenv').exists():
        sys.exit('Use bash tools/lab.sh in the existing ust container')
    runs=ROOT/'runs'
    job=job_path(runs,args.scope,args.name)
    web.request(job,args.scope)
    if (job/'result.json').exists():
        sys.exit('이미 완료된 평가입니다.')
    try:
        execute(runs,args.scope,args.name)
    except Exception as error:
        if not (job/'result.json').exists():
            prior=read(job/'status.json')
            message=str(error)[:320] or type(error).__name__
            status(job,'error',message,done=prior.get('done',0),total=prior.get('total',0),busy=False)
            log(job,'중단 · '+message)
        raise


if __name__=='__main__':
    main()
