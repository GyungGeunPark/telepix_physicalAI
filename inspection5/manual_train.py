"""Isolated web training jobs for the existing five-task Clean policies.

Each job receives its own manifest snapshot, training source, settings and
checkpoint. Demonstrations are read in place by the isolated training child.
No files in the official run are updated.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import time

from inspection5 import model_data as md, policies as pol
from inspection5.spec import LANGUAGE
from inspection5.model_data import dump, load, require, sha

BASE = pol.ROOT/f'runs/isaac_20261219_inspection5_{LANGUAGE}'
JOBS = BASE.with_name(BASE.name+'_manual')
JOB_NAME = re.compile(r'job_\d{8}_\d{6}_[a-f0-9]{8}', re.ASCII)
WORKER = pol.ROOT/'inspection5/manual_model_worker.py'


def defaults():
    chunk = dict(epochs=140, batch_size=256, lr_base=.0018, lr_lora=.0008, rank=8, alpha=16)
    expert = dict(steps=900, batch_size=32, rank=16, alpha=32)
    return dict(act=chunk.copy(), diffusion=chunk.copy(),
                pi05=dict(**expert, lr_lora=.00015, lr_head=.001),
                groot=dict(**expert, lr_lora=.0001, lr_head=.0015))


def limits():
    bounds = {}
    for model in md.MODELS:
        common = dict(rank=[1,32,1], alpha=[1,64,1])
        if model in pol.VLA:
            bounds[model] = dict(**common, steps=[8,10000,1], batch_size=[4,32,4],
                                 lr_lora=[.00002,.01,.00001], lr_head=[.00002,.01,.00001])
        else:
            bounds[model] = dict(**common, epochs=[2,1000,1], batch_size=[16,256,16],
                                 lr_base=[.00003,.01,.00001], lr_lora=[.00003,.01,.00001])
    return bounds


def validate(model, params):
    """Allow partial overrides, reject unknown keys, bools, strings and off-grid values."""
    require(type(model) is str and model in md.MODELS, '지원하지 않는 학습 모델입니다.')
    result = defaults()[model]
    require(type(params) is dict and set(params) <= set(result), '알 수 없는 학습 설정이 있습니다.')
    bounds = limits()[model]
    for name, value in params.items():
        lo, hi, step = bounds[name]
        numeric = type(value) is int or (type(result[name]) is float and type(value) is float)
        message = f'{name} 허용 범위는 {lo}~{hi}, 간격은 {step}입니다.'
        require(numeric and lo <= value <= hi, message)
        n = (value-lo)/step
        require(abs(n-round(n)) < 1e-8, message)
        result[name] = value
    if model in pol.VLA:
        require(result['steps']*result['batch_size'] >= len(md.TASKS)*md.TRAIN_PER_TASK,
                '학습 스텝 수와 배치 크기의 곱이 시범 250개 이상이어야 합니다.')
    return result


def _job(path):
    path = Path(path).absolute()
    require(path.parent == JOBS and JOB_NAME.fullmatch(path.name) and path.resolve() == path,
            '수동 실험 경로가 올바르지 않습니다.')
    return path


def _settings(config):
    require(type(config) is dict and set(config) == {'model','params','dataset'}, '학습 요청 형식 오류')
    model, dataset = config['model'], config['dataset']
    require(type(dataset) is str and (dataset == 'baseline' or JOB_NAME.fullmatch(dataset)),
            '수집 데이터 식별자가 올바르지 않습니다.')
    return dict(model=model, dataset=dataset, params=validate(model, config['params']))


def _dataset(name):
    location = BASE if name == 'baseline' else _job(JOBS/name)
    data = location/'clean/data'
    require(data.resolve() == data and (data/'manifest.json').is_file() and
            not (data/'manifest.json').is_symlink(), '수집 원장을 찾을 수 없습니다.')
    return data


def _check_dataset(data):
    from inspection5.spec import cases, split
    rows = md.verify_manifest(data)
    require([(r['task'], r['seed']) for r in rows] == cases() and
            all(r['split'] == split(r['seed']) and r['success'] is True for r in rows),
            '작업별 학습 50개와 검증 5개의 전체 Clean 시범이 필요합니다.')
    for row in rows:
        path = data/row['path']
        require(path.resolve() == path and path.is_file() and
                re.fullmatch('[0-9a-f]{64}', row['sha256']), f'학습 시범 누락 {row["seed"]}')
    return rows


def _manual_source(clean, *, write=False):
    folder = clean/'source/manual'
    index = folder/'SHA256.json'
    files = (Path(__file__).resolve(), WORKER)
    digests = {str(p.relative_to(pol.ROOT)):sha(p) for p in files}
    if write:
        folder.mkdir(parents=True)
        for name in digests:
            dest = folder/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((pol.ROOT/name).read_bytes())
        dump(index,digests)
    require(load(index)==digests and all(sha(folder/k)==v for k,v in digests.items()),
            '수동 학습 코드와 저장된 학습 코드가 다릅니다.')
    return sha(index)


def _launch(job, model, output):
    """Match the three offline environments used by the original policy runner."""
    prefix,env = pol.runtime(model)
    argv = [*prefix,str(WORKER),str(job),str(output)]
    log = job/'clean/models'/f'{model}.log'
    with log.open('x',encoding='utf-8') as stream:
        with subprocess.Popen(argv,cwd=pol.ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1,stdin=subprocess.DEVNULL) as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if line.strip():
                    print(line.rstrip(),flush=True)
        require(proc.returncode==0, f'{model} 학습이 종료 코드 {proc.returncode}로 중단됐습니다. {log}')


def _check_training(info, config, folder, manifest):
    model, params = config['model'], config['params']
    require(info['abi']==md.ABI and info['features']==md.FEATURES and info['model']==model and
            info['population']=='clean' and info['adapter']=='LoRA' and info['checkpoint_reload_passed'] and
            info['manifest_sha256']==manifest and info['checkpoint_sha256']==sha(folder/pol.checkpoint_name(model)) and
            info['train']==250 and info['validation_count']==25 and info['horizon']==md.H,
            '시범 분할, 재로딩 또는 체크포인트가 학습 요청과 다릅니다.')
    actual = {k:info[k] for k in ('rank','alpha','batch_size')}
    if model in pol.VLA:
        actual.update(steps=info['optimizer_steps'], lr_head=info['lr_head'], lr_lora=info['lr_lora'])
        require(info['training_language_sha256']==sha(folder/'training_language.npz') and
                info['training_draws']==params['steps']*params['batch_size'] and
                info['min_train_visits']>=1 and info['validation_draws']==0,
                'VLA 시범 방문 수 또는 지시문 불일치')
    else:
        actual.update(epochs=info['epochs'], lr_base=info['base']['lr'], lr_lora=info['lora']['lr'])
        updates = math.ceil(info['windows']/params['batch_size'])
        lora_epochs = max(1,round(params['epochs']*.2))
        require(info['windows']==250*((md.H-info['chunk'])//info['stride']+1) and
                info['optimizer_steps']==updates*params['epochs'] and
                info['lora']['epochs']==lora_epochs and info['base']['epochs']==params['epochs']-lora_epochs and
                all(info[k]['steps']==updates*info[k]['epochs'] for k in ('base','lora')),
                '기본 학습과 LoRA 단계의 업데이트 수 불일치')
    require(actual==params,'실제 학습값이 요청한 값과 다릅니다.')
    norms = info['lora_delta_norms']
    require(norms and all(math.isfinite(x) and x>0 for x in norms.values()) and
            0 < info['lora_ablation_max_action_delta'] < math.inf and
            math.isfinite(info['validation']['mean_tcp_error_mm']), 'LoRA 또는 검증 오차 확인 실패')
    return actual


def receipt(clean, model):
    """Verify the self-contained model snapshot without reading training media."""
    clean = Path(clean).absolute()
    require(clean.name=='clean' and model in md.MODELS and clean.resolve()==clean, '학습 경로 오류')
    rec = pol.receipt(clean,model)
    folder = clean/'models'/model
    request = load(clean/'manual.json')
    config = _settings(request['config'])
    info = load(folder/'RESULT.json')
    require(config['model']==model and config['params']==rec['params'] and config['dataset']==rec['dataset'] and
            rec['manual_request_sha256']==sha(clean/'manual.json') and
            rec['manual_source_sha256']==request['manual_source_sha256']==_manual_source(clean) and
            request['source_sha256']==rec['source_sha256'] and request['manifest_sha256']==rec['manifest_sha256'],
            '수동 학습 설정이 저장된 모델과 다릅니다.')
    _check_training(info,config,folder,rec['manifest_sha256'])
    require(all(rec[k]==info[k] for k in ('rank','alpha','optimizer_steps','adapter','batch_size','seed','train'))
            and rec['validation_metrics']==info['validation'] and rec['validation']==info['validation_count'],
            '학습 결과와 영수증이 다릅니다.')
    return rec


def train(job: Path, config: dict):
    """Launch a single private runtime and atomically publish one reloaded model."""
    job = _job(job)
    config = _settings(config)
    model = config['model']
    clean = job/'clean'
    folder = clean/'models'/model
    with pol.serial(model):
        require(clean.resolve()==clean and folder.resolve()==folder, '모델 경로가 작업 폴더를 벗어났습니다.')
        if (folder/'training.json').is_file():
            rec = receipt(clean,model)
            require(load(clean/'manual.json')['config']==config,'다른 학습 설정은 새 작업으로 실행하세요.')
            return rec
        require(not clean.exists(), '기존 수집·학습 기록을 덮어쓸 수 없습니다. 새 학습을 시작하세요.')
        data = _dataset(config['dataset'])
        digest = sha(data/'manifest.json')
        _check_dataset(data)
        clean.mkdir(parents=True,exist_ok=False)
        (clean/'data').mkdir()
        snapshot = clean/'data/manifest.json'
        snapshot.write_bytes((data/'manifest.json').read_bytes())
        require(sha(snapshot)==digest, '학습 준비 중 시범 원장이 변경됐습니다.')
        source = pol.source_index(clean, model, write=True)
        manual = _manual_source(clean,write=True)
        request = dict(language=LANGUAGE,config=config, source_sha256=source, manual_source_sha256=manual,
                       manifest_sha256=digest, adapter='LoRA', container='ust')
        dump(clean/'manual.json',request)
        request_sha = sha(clean/'manual.json')
        temp = folder.with_name(f'.{model}.training-{time.time_ns()}')
        temp.mkdir(parents=True)
        start = time.monotonic()
        _launch(job,model,temp)
        info = load(temp/'RESULT.json')
        params = _check_training(info,config,temp,digest)
        require(sha(data/'manifest.json')==sha(snapshot)==digest and request_sha==sha(clean/'manual.json') and
                source==pol.source_index(clean,model) and manual==_manual_source(clean),
                '학습 중 코드, 설정 또는 시범 원장이 변경됐습니다.')
        rec = {k:info[k] for k in ('abi','model','manifest_sha256','checkpoint_sha256','train','rank',
                                    'alpha','optimizer_steps','adapter','checkpoint_reload_passed',
                                    'command_levels','batch_size','seed','lora_ablation_max_action_delta',
                                    'population','features','size_probe','obstacle_size_fit')}
        rec.update(language=LANGUAGE,checkpoint=pol.checkpoint_name(model),validation=info['validation_count'],
                   metrics_sha256=sha(temp/'RESULT.json'),source_sha256=source,
                   elapsed_s=time.monotonic()-start,container='ust',params=params,dataset=config['dataset'],
                   manual_source_sha256=manual,manual_request_sha256=request_sha,
                   nonzero_lora_updates=len(info['lora_delta_norms']),validation_metrics=info['validation'])
        if model in pol.VLA:
            rec['training_language_sha256']=info['training_language_sha256']
        dump(temp/'training.json',rec)
        temp.rename(folder)
        return receipt(clean,model)
