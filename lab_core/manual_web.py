"""Read-only job summaries and progress updates for manual experiments."""
from functools import lru_cache
import json

from lab_core.collect import dataset_reason, environment, is_clean, replay_rows
from lab_core.http import locked


def read(path, default=None):
    try:
        if path.resolve() != path.absolute():
            return default
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else default
    except (OSError, ValueError):
        return default


def complete(job):
    state = read(job / 'status.json', {})
    request = read(job / 'request.json', {})
    if (state.get('phase') != 'complete' or request.get('stage') != 'collect'
            or read(job / 'result.json', {}).get('dataset_ready') is not True):
        return False
    try:
        return is_clean(request['config'])
    except (KeyError, ValueError, TypeError):
        return False


@lru_cache(maxsize=64)
def _replays(path, job_name, updated, size, route):
    return replay_rows(read(path, {}), job_name, route)


def replays(job, route):
    path = job / 'clean/data/manifest.json'
    try:
        stat = path.stat()
    except FileNotFoundError:
        return []
    return _replays(path, job.name, stat.st_mtime_ns, stat.st_size, route)


def tail(path):
    if path.resolve() != path.absolute():
        return []
    try:
        with path.open('rb') as stream:
            stream.seek(max(path.stat().st_size - 5400, 0))
            return stream.read().decode('utf8', 'replace').splitlines()[-14:]
    except OSError:
        return []


def _training_progress(job, model, title, state, lines):
    for line in tail(job / 'clean/models' / (model + '.log')):
        if not line.startswith('{'):
            continue
        try:
            stats = json.loads(line)
        except ValueError:
            continue
        if stats.get('done') and stats.get('total') and stats.get('stage', '').endswith('_encode'):
            state.update(done=stats['done'], total=stats['total'], message=title + ' · 영상·지시문 인코딩')
            lines.append(f"인코딩 {stats['done']}/{stats['total']}")
        elif stats.get('step') and stats.get('total'):
            label = {'base': '기본 학습', 'lora': 'LoRA 학습'}.get(stats.get('phase'), '파인튜닝')
            state.update(done=stats['step'], total=stats['total'], message=title + ' · ' + label)
            lines.append(f"{label} {stats['step']}/{stats['total']} · 손실 {stats.get('loss', '—')}")
        elif stats.get('epoch'):
            lines.append(line[:144])


def summary(job, *, route, models):
    req = read(job / 'request.json')
    if not req:
        return None
    state = read(job / 'status.json', dict(phase='queued', busy=True, message='실행 대기 중', done=0, total=1))
    stage, cfg = req['stage'], req['config']
    lines = tail(job / 'progress.log')
    if stage == 'train' and state.get('busy') and cfg.get('model') in models:
        _training_progress(job, cfg['model'], models[cfg['model']], state, lines)
    if state.get('busy') and not locked(job.parent.parent / '.web-job.lock') and not locked(job / 'bench.lock'):
        state.update(phase='error', busy=False, message='실행 프로세스가 종료되었습니다. 기록을 확인해 주세요.')
    result = read(job / 'result.json', {})
    info = dict(id=job.name, stage=stage, config=cfg, status=state, tail=lines[-15:], replays=[], result=result)
    if stage == 'collect':
        info.update(environment=environment(cfg), replays=replays(job, route),
                    dataset_reason=result.get('dataset_reason') or dataset_reason(cfg))
    return info


def _finish(process, job):
    from bench_io import status
    result = process.wait()
    if result and read(job / 'status.json', {}).get('phase') != 'error':
        status(job, 'error', f'실행 종료 코드 {result} · console.log 확인', busy=False)
