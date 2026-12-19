"""Freeze one model and retain a prediction receipt for each evaluation condition."""
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

from bench_io import dump, load, log, sha
from .registry import clean_path, language, safe, source_info


def require(ok,why):
    if not ok:
        raise ValueError(why)


def modules(scope):
    lang=language(scope)
    from inspection5 import spec, model_data, policies, manual_train, rollouts, score, measure
    require(spec.LANGUAGE==lang,'실험 언어와 로드한 모델의 언어가 다릅니다.')
    return SimpleNamespace(spec=spec, model_data=model_data, policies=policies,
                           manual_train=manual_train, rollouts=rollouts, score=score, measure=measure)


def receipt(m,clean,model,source):
    loader=m.policies if source=='baseline' else m.manual_train
    return loader.receipt(clean,model)


def freeze(job,scope,req,m):
    cfg=req['config']
    model,source=cfg['model'],cfg['source']
    runs=job.parent.parent
    info=source_info(runs,scope,source,model)
    require(all(info[k]==req[k] for k in ('training_sha256','checkpoint_sha256')),
            '요청 이후 체크포인트 또는 학습 기록이 변경되었습니다.')
    orig=clean_path(runs,scope,source)
    local=job/'clean'
    rec=receipt(m,orig,model,source)
    require(rec['checkpoint_sha256']==req['checkpoint_sha256'],'체크포인트 불일치')
    # load only the chosen checkpoint and its sealed code, never the demonstration media.
    paths=[Path('data/manifest.json')]
    groups=[Path('source')/('training_'+model)]
    if source!='baseline':
        groups.append(Path('source/manual'))
        paths.append(Path('manual.json'))
    for folder in groups:
        paths.append(folder/'SHA256.json')
        paths.extend(folder/k for k in load(orig/folder/'SHA256.json'))
    weights=Path('models')/model
    paths.extend(weights/f for f in ('training.json','receipt.json','RESULT.json',rec['checkpoint']))
    if model in m.policies.VLA:
        paths.append(weights/'training_language.npz')
    for p in paths:
        require(not p.is_absolute() and '..' not in p.parts,'체크포인트 기록 경로 오류')
        src,dst=safe(orig/p),safe(local/p)
        require(not dst.exists(),'이미 복사한 모델입니다.')
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
        require(sha(src)==sha(dst),'체크포인트 복사본 해시 불일치')
    require(receipt(m,local,model,source)==rec,'개별 실행의 모델 복사본이 원본과 다릅니다.')
    log(job,f"{model} · {source} · LoRA rank {rec['rank']} · SHA-256 {rec['checkpoint_sha256']}")
    return rec


def launch_model(job,scope,world,model,m):
    # Use the three installed Python environments, including the native GR00T wrapper.
    pol=m.policies
    prefix,env=pol.runtime(model)
    env['TELEPIX_LANG']=language(scope)
    cmd=[*prefix,str(Path(__file__).with_name('infer.py').resolve()),model,str(job),world]
    subprocess.run(cmd,cwd=pol.ROOT,env=env,stdin=subprocess.DEVNULL,check=True)


def prediction(job,scope,cfg,m,rec,world,panel,*,run):
    model=cfg['model']
    folder=job/world/'eval'/model
    inputs=folder.parent/'inputs.npz'
    path=folder/'predictions.npz'
    digest=panel['sha256']
    require(sha(inputs)==digest,'추론용 입력이 변경되었습니다.')
    if run:
        folder.mkdir(parents=True,exist_ok=False)
        with m.policies.serial(model):
            launch_model(job,scope,world,model,m)
    require(receipt(m,job/'clean',model,cfg['source'])==rec and sha(inputs)==digest,
            '추론 중 체크포인트 또는 입력 원장이 변경되었습니다.')
    actions=m.policies.inspect_predictions(path,panel,model,rec,digest,transfer=world=='hard')
    meta=m.policies.policy_record(model,rec,panel,digest,path,actions,transfer=world=='hard')
    meta.update(source=cfg['source'],scope=scope,rank=rec['rank'],alpha=rec['alpha'])
    if 'environment' in cfg:
        meta.update(environment=cfg['environment'])
    if run:
        dump(folder/'policy.json',meta)
    require(load(folder/'policy.json')==meta,'모델·입력·명령 지문이 다릅니다.')
    return actions,meta
