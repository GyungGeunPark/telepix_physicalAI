"""File-only registry. Never import language-specific model modules in a server."""
from functools import lru_cache
from pathlib import Path
import re

from bench_io import load, sha
from lab_core.http import RequestError
from lab_core.environment import DEFAULT, settings
from inspection5.spec import NAMES as TASKS, TITLES as MODELS

SCOPES = ('inspection5_en','inspection5_ko')
WORLDS = ('easy','hard')
HARD_DEFAULT = dict.fromkeys(DEFAULT, True)
JOB = re.compile(r'job_\d{8}_\d{6}_[0-9a-f]{8}', re.ASCII)
HEX = re.compile('[0-9a-f]{64}')


def language(scope):
    if type(scope) is not str or scope not in SCOPES:
        raise RequestError('정책평가 실험 종류를 확인하세요.')
    return scope.rsplit('_',1)[-1]


def tasks(scope):
    language(scope)
    return TASKS


def safe(path):
    if path.resolve()!=path.absolute():
        raise RequestError('실험 경로에 링크가 있습니다.',409)
    return path


def base(runs, scope, suffix=''):
    language(scope)
    return safe(runs/('isaac_20261219_' + scope + suffix))


def job_path(runs,scope,name):
    if type(name) is not str or not JOB.fullmatch(name):
        raise RequestError('평가 ID를 확인하세요.')
    return safe(base(runs,scope,'_manual_eval')/name)


def read(path):
    try:
        obj = load(safe(path))
        return obj if isinstance(obj,dict) else {}
    except (OSError,ValueError,RuntimeError):
        return {}


def config(scope,body):
    allowed = tasks(scope)
    required = {'source','model','tasks'}
    if (type(body) is not dict or not required <= set(body)
            or set(body) - required - {'per_task', 'mode', 'environment'}):
        raise RequestError('모델, 학습 기록, 작업 및 시도 수를 확인하세요.')
    model, source, chosen, n = body['model'], body['source'], body['tasks'], body.get('per_task',100)
    if type(model) is not str or model not in MODELS or type(source) is not str or (
            source!='baseline' and not JOB.fullmatch(source)):
        raise RequestError('등록한 정책 체크포인트를 선택하세요.')
    if (type(chosen) is not list or not chosen or not all(type(t) is str and t in allowed for t in chosen)
            or len(set(chosen))!=len(chosen)):
        raise RequestError('평가할 작업을 중복 없이 선택하세요.')
    if type(n) is not int or not 1<=n<=100:
        raise RequestError('평가 시도 수는 작업당 1~100회입니다.')
    cfg = dict(model=model, source=source, tasks=list(chosen), per_task=n)
    # Older saved jobs have no mode and always contain an Easy/Hard pair.
    if 'mode' in body:
        if type(body['mode']) is not str or body['mode'] not in WORLDS:
            raise RequestError('Easy 또는 Hard를 선택하세요.')
        cfg['mode'] = body['mode']
    if 'environment' in body and cfg.get('mode') != 'hard':
        raise RequestError('환경 변화는 Hard에서만 설정할 수 있습니다.')
    if cfg.get('mode') == 'hard':
        try:
            cfg['environment'] = settings(body.get('environment', HARD_DEFAULT))
        except ValueError as error:
            raise RequestError(str(error)) from error
    return cfg


def worlds(cfg):
    return (cfg['mode'],) if 'mode' in cfg else WORLDS


def total_trials(cfg):
    return len(worlds(cfg)) * len(cfg['tasks']) * cfg['per_task']


def clean_path(runs,scope,source):
    if source=='baseline':
        return safe(base(runs,scope)/'clean')
    if type(source) is not str or not JOB.fullmatch(source):
        raise RequestError('학습 실행 ID를 확인하세요.')
    return safe(base(runs,scope,'_manual')/source/'clean')


@lru_cache(maxsize=128)
def _digest(path, inode, size, modified, changed):
    return sha(path)


def digest(path):
    st = safe(path).stat()
    return _digest(path,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


def source_info(runs,scope,source,model):
    """Check the selected run, model and on-disk weights before offering the pair."""
    if model not in MODELS:
        raise RequestError('지원하지 않는 정책입니다.')
    clean = clean_path(runs,scope,source)
    folder = safe(clean/'models'/model)
    training, receipt = read(folder/'training.json'), read(folder/'receipt.json')
    weights = 'model.safetensors' if model in ('pi05','groot') else 'model.pt'
    checkpoint = folder/weights
    expected = training.get('checkpoint_sha256','')
    lang = language(scope)
    abi = 'isaac5-inspection-'+lang+'-v1'
    valid = (training.get('abi')==abi and training.get('language')==lang and training.get('model')==model and
             receipt.get('abi')==abi and receipt.get('language')==lang and
             training.get('checkpoint')==weights and type(expected) is str and HEX.fullmatch(expected)
             and receipt.get('checkpoint_sha256')==expected and receipt.get('model')==model
             and safe(checkpoint).is_file() and digest(checkpoint)==expected)
    if source!='baseline':
        old = clean.parent
        request, result = read(old/'request.json'), read(old/'result.json')
        valid = (valid and request.get('stage')=='train' and request.get('config',{}).get('model')==model
                 and request.get('language')==lang
                 and read(old/'status.json').get('phase')=='complete'
                 and result.get('request_sha256')==digest(old/'request.json')
                 and result.get('checkpoint_sha256')==expected)
    if not valid:
        raise RequestError('해당 언어·작업의 완료된 학습 기록과 원본 체크포인트가 필요합니다.',409)
    return dict(source=source, model=model, checkpoint_sha256=expected,
                training_sha256=digest(folder/'training.json'),
                label=MODELS[model]+' · '+('기준 모델' if source=='baseline' else source))


def sources(runs,scope):
    entries = [('baseline',m) for m in MODELS]
    for folder in sorted(base(runs,scope,'_manual').glob('job_*'), reverse=True):
        if not JOB.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        request = read(folder/'request.json')
        if request.get('stage')=='train':
            entries.append((folder.name,request.get('config',{}).get('model')))
    ready=[]
    for source,model in entries:
        try:
            ready.append(source_info(runs,scope,source,model))
        except (OSError,RequestError):
            continue
    return ready
