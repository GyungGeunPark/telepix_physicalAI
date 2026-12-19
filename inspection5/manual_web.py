"""Language-scoped manual API. Workers inherit the chosen language in a separate process."""
from datetime import datetime
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import threading
import uuid

from bench_io import dump, sha
from lab_core.http import RequestError, cli_busy, locked
from lab_core import manual_web as shared
from lab_core.collect import JOB_NAME
from lab_core.locking import claim
from inspection5.manual_environment import configuration
from inspection5.spec import CAMERA_TASKS, NAMES as TASKS, TITLES as MODELS, cases


def folder(runs, language):
    if language not in ('en', 'ko'):
        raise RequestError('언어를 확인하세요.')
    directory = Path(runs).absolute() / f'isaac_20261219_inspection5_{language}_manual'
    if directory.resolve() != directory:
        raise RequestError('수동 실험 경로를 확인하세요.', 409)
    return directory


def _request(job, language):
    req = shared.read(job / 'request.json', {})
    if (not isinstance(req, dict) or req.get('language') != language
            or req.get('stage') not in ('collect', 'train') or not isinstance(req.get('config'), dict)):
        return None
    return req


def get_job(runs, language, job):
    if type(job) is not str or not JOB_NAME.fullmatch(job):
        raise RequestError('유효한 실험 ID를 선택하세요.')
    path = folder(runs, language) / job
    if path.is_symlink() or not path.is_dir() or not _request(path, language):
        raise RequestError('해당 언어의 수동 실험을 찾지 못했습니다.', 404)
    return path


def _ready(job, language):
    result = shared.read(job / 'result.json', {})
    return (shared.complete(job) and result.get('language') == language
            and result.get('request_sha256') == sha(job / 'request.json'))


def validate(runs, language, body):
    folder(runs, language)
    if type(body) is not dict:
        raise RequestError('실험 설정 형식을 확인하세요.')
    if body.get('stage') == 'collect' and set(body) - {'environment'} == {'stage','tasks','per_task','batch'}:
        try:
            return configuration({k: v for k, v in body.items() if k != 'stage'})
        except (ValueError, TypeError) as exc:
            raise RequestError(str(exc)) from None
    if body.get('stage') != 'train' or set(body) != {'stage','model','dataset','params'}:
        raise RequestError('수집 또는 학습 설정을 확인하세요.')
    from inspection5.manual_train import validate as parameters
    try:
        params = parameters(body['model'], body['params'])
    except (ValueError, TypeError, OverflowError) as exc:
        raise RequestError(str(exc)) from None
    dataset = body['dataset']
    if dataset != 'baseline' and not _ready(get_job(runs, language, dataset), language):
        raise RequestError('같은 언어의 기본 환경에서 성공한 시범 275개가 필요합니다.')
    return dict(model=body['model'], dataset=dataset, params=params)


@lru_cache(maxsize=48)
def _views(path, updated, size):
    doc = shared.read(path, {})
    return {(r['task'], r['seed']): r.get('metrics', {}).get('views', [])
            for r in doc.get('episodes', []) + doc.get('rejected', []) if r.get('inspection_video')}


def summary(job, language):
    if not _request(job, language):
        return None
    entry = shared.summary(job, route=f'/inspection/{language}', models=MODELS)
    if not entry:
        return None
    entry['language'] = language
    entry['dataset_ready'] = _ready(job, language)
    path = job / 'clean/data/manifest.json'
    if entry['replays'] and path.is_file():
        info = path.stat()
        views = _views(path, info.st_mtime_ns, info.st_size)
        for item in entry['replays']:
            key = item['task'], item['seed']
            if item['task'] in CAMERA_TASKS and key in views:
                item['inspection_video'] = item['video'].removesuffix('.mp4') + '-inspection.mp4'
                item['metrics'] = dict(views=views[key])
    return entry


def video(runs, language, job, task, seed, inspection=False):
    path = get_job(runs, language, job)
    if (type(task) is not str or task not in TASKS or type(inspection) is not bool or
            inspection and task not in CAMERA_TASKS or _request(path, language)['stage'] != 'collect'):
        raise RequestError('해당 작업의 영상이 없습니다.', 404)
    seed = str(seed)
    doc = shared.read(path / 'clean/data/manifest.json', {})
    record = next((r for r in doc.get('episodes', []) + doc.get('rejected', [])
                   if r['task'] == task and str(r['seed']) == seed), None)
    key = 'inspection_video' if inspection else 'video'
    prefix = 'video/inspection/demo' if inspection else 'video/demo'
    expected = f'{prefix}/{task}/{seed}.mp4'
    movie = path / 'clean' / expected
    if (not seed.isascii() or not seed.isdecimal() or not record or record.get(key) != expected
            or not movie.is_file() or movie.resolve() != movie):
        raise RequestError('해당 시드의 녹화를 찾지 못했습니다.', 404)
    return movie


@lru_cache(maxsize=2)
def _planner(interval):
    from lab_core.manual_agent import codex_available, MODEL
    return dict(codex=codex_available(), model=MODEL)


def status(runs, language):
    import time
    from inspection5.manual_train import defaults, limits
    root = folder(runs, language)
    jobs = (summary(p, language) for p in sorted(root.glob('job_*'), reverse=True)
            if JOB_NAME.fullmatch(p.name) and not p.is_symlink() and p.is_dir())
    baseline = root.with_name(root.name.removesuffix('_manual'))
    data = shared.read(baseline / 'clean/data/manifest.json', {})
    return dict(language=language, busy=locked(runs / '.web-job.lock') or cli_busy(runs),
                defaults=defaults(), limits=limits(), tasks=TASKS, models=MODELS,
                planner=_planner(int(time.monotonic() // 30)),
                baseline_ready=len(data.get('episodes', [])) == len(cases()),
                jobs=[j for j in jobs if j])


def launch(root, runs, language, body, *, api_key=None):
    if os.environ.get('TELEPIX_IN_UST') != '1' or not Path('/.dockerenv').is_file():
        raise RequestError('기존 ust에서 실행하세요.', 409)
    cfg = validate(runs, language, body)
    if api_key is not None:
        from lab_core.manual_agent import valid_api_key
        if body['stage'] != 'collect' or not valid_api_key(api_key):
            raise RequestError('에이전틱 수집용 OpenAI API 키를 확인하세요.', 400)
    parent = folder(runs, language)
    with (runs / '.web-job.lock').open('a') as lease:
        try:
            claim(lease)
        except BlockingIOError:
            raise RequestError('다른 웹 작업이 진행 중입니다.', 409) from None
        if cli_busy(runs):
            raise RequestError('터미널 실험이 진행 중입니다.', 409)
        if shutil.disk_usage(runs).free < 6 * 1024**3:
            raise RequestError('실험 디스크 여유 공간을 확인하세요.', 409)
        job = parent / (datetime.now().strftime('job_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
        job.mkdir(parents=True, exist_ok=False)
        dump(job / 'request.json', dict(language=language, stage=body['stage'], config=cfg))
        with (job / 'console.log').open('w') as output:
            args = ['bash', 'tools/lab.sh', '-m', 'inspection5.manual_run', job.name]
            if api_key is not None:
                args.append('--openai-stdin')
            worker = subprocess.Popen(args,
                                      cwd=root, env=dict(os.environ, TELEPIX_LANG=language),
                                      start_new_session=True, stdin=subprocess.PIPE if api_key is not None else subprocess.DEVNULL,
                                      stdout=output, stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
        threading.Thread(target=shared._finish, args=(worker, job), daemon=True).start()
        if api_key is not None:
            # A per-job pipe is never passed on to Isaac Lab or training subprocesses.
            try:
                with worker.stdin as pipe:
                    pipe.write(api_key.encode('ascii'))
            except OSError:
                raise RequestError('수집 프로세스에 인증 정보를 전달하지 못했습니다.', 503) from None
    return dict(id=job.name, stage=body['stage'], language=language, pid=worker.pid)
