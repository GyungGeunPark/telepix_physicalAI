"""Execute one isolated inspection job under the shared experiment locks."""
import os
from pathlib import Path
import sys
import time

from bench_io import ROOT, dump, load, log, sha, status
from lab_core.locking import lock
from inspection5.manual_web import MODELS, get_job, validate
from inspection5.spec import LANGUAGE


def _train(job, cfg):
    from inspection5.manual_train import train
    model = cfg['model']
    status(job, 'train', f'{MODELS[model]} · LoRA 학습 중', model=model, total=1)
    log(job, f"{MODELS[model]} · {cfg['params']}")
    rec = train(job, cfg)
    path = Path('clean/models') / model
    if (rec['language'] != LANGUAGE or rec['model'] != model
            or load(job / path / 'training.json') != rec or sha(job / path / rec['checkpoint']) != rec['checkpoint_sha256']):
        raise ValueError('학습 모델 또는 설정 기록이 일치하지 않습니다.')
    dump(job / path / 'receipt.json', rec)
    mm = rec['validation_metrics']['mean_tcp_error_mm']
    steps = rec['optimizer_steps']
    return steps, dict(message=f'{MODELS[model]} · {steps:,}회 갱신 · 검증 TCP 명령 오차 {mm:.4f} mm',
                       checkpoint_sha256=rec['checkpoint_sha256'], path=str(path / rec['checkpoint']),
                       validation_mm=mm, optimizer_steps=steps)


def execute(job, *, api_key=None):
    from inspection5.manual_collect import run_collection
    if get_job(ROOT / 'runs', LANGUAGE, job.name) != job:
        raise ValueError('수동 조립·검사 실험 경로가 올바르지 않습니다.')
    req = job / 'request.json'
    digest = sha(req)
    request = load(req)
    stage = request['stage']
    cfg = validate(ROOT / 'runs', LANGUAGE, {'stage': stage, **request['config']})
    if cfg != request['config'] or 'stage' in cfg or request['language'] != LANGUAGE:
        raise ValueError('수동 설정이 요청 기록과 다릅니다.')
    with lock(job / 'bench.lock'), lock(ROOT / 'runs/.robust.lock'):
        if (job / 'result.json').exists():
            raise ValueError('이미 완료된 실험입니다.')
        start = time.time()
        log(job, f'{job.name} · {stage} · 조립·검사 · {LANGUAGE}')
        status(job, stage, '실행 준비 중', total=1)
        if stage == 'collect':
            total, result = run_collection(job, cfg, api_key)
        else:
            total, result = _train(job, cfg)
        if digest != sha(req):
            raise ValueError('작업 중 실험 설정이 변경되었습니다.')
        result.update(language=LANGUAGE, started=start, elapsed_s=round(time.time()-start, 3),
                      request_sha256=digest, path=str((job / result['path']).relative_to(ROOT)))
        dump(job / 'result.json', result)
        status(job, 'complete', result['message'], done=total, total=total, busy=False)
        log(job, result['message'])


def main():
    if os.environ.get('TELEPIX_IN_UST') != '1' or not Path('/.dockerenv').is_file():
        raise SystemExit('Use bash tools/lab.sh -m inspection5.manual_run in ust')
    job = get_job(ROOT / 'runs', LANGUAGE, sys.argv[1])
    if (job / 'result.json').exists():
        raise SystemExit('이미 완료된 실험입니다.')
    try:
        key = None
        if sys.argv[2:] == ['--openai-stdin']:
            from lab_core.manual_agent import valid_api_key
            with sys.stdin.buffer as pipe:
                key = pipe.read(513).decode('ascii', errors='replace')
            if not valid_api_key(key):
                raise ValueError('수집용 API 키 전달이 완료되지 않았습니다.')
        elif sys.argv[2:]:
            raise ValueError('알 수 없는 수집 실행 옵션입니다.')
        execute(job, api_key=key)
    except Exception as exc:
        if not (job / 'result.json').exists():
            message = (str(exc) if isinstance(exc, (RuntimeError, ValueError)) else type(exc).__name__)[:290]
            status(job, 'error', message, busy=False)
            log(job, '중단 · ' + message)
        raise


if __name__ == '__main__':
    main()
