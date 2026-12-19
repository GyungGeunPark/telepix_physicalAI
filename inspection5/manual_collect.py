"""Per-language private collection, preserving rejected attempts and both camera recordings."""
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from bench_io import ROOT, arrayfile, dump, load, log, sha, status
from inspection5 import measure, rollouts, spec
from inspection5.manual_environment import configuration, scene
from inspection5.rollouts import Queue
from lab_core.collect import (JOB_NAME, LAYOUT, _candidate, _check_scene, _state, _stream, _valid,
                         dataset_reason, is_clean, require)

JOBS = ROOT / f'runs/isaac_20261219_inspection5_{spec.LANGUAGE}_manual'
ORDER = {pair: i for i, pair in enumerate(spec.cases())}


class ManualQueue(Queue):
    """Launch isolated manual workers for custom scene settings."""
    def __init__(self, job, environment):
        self.environment = dict(environment)
        super().__init__(job)

    def __enter__(self):
        try:
            for role in ['physics0', *(f'render{i}' for i in range(self.n))]:
                out = (self.root / f'{role}.log').open('wb')
                self.logs.append(out)
                self.children[role] = subprocess.Popen(
                    ['bash', str(rollouts.LAUNCH), 'isaac', 'inspection5/manual_worker.py',
                     str(self.root), role], cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=subprocess.STDOUT,
                    env=dict(os.environ, TELEPIX_LANG=spec.LANGUAGE, UV_OFFLINE='1',
                             OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='1'))
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def send5(self, v, task, seed, mode, model='demo', actions=None):
        require((v, mode, model) == ('clean', 'demo', 'demo') and actions is None, '수동 시범만 허용합니다.')
        planned = scene(task, seed, self.environment)
        i = self.number
        slot, w = divmod(i, self.n)
        request = dict(key=f'trial{i}', task=task, seed=seed, mode=mode, model=model, variant=v,
                       live=w == slot % self.n, spec=planned, language=spec.LANGUAGE,
                       environment=dict(self.environment))
        dump(self.root / f'physics0_{i}.json', request)
        dump(self.root / f'render{w}_{slot}.json', request)
        self.number += 1
        return request


def _source(job, clean):
    seal = rollouts.snapshot(job)
    files = ['inspection5/manual_collect.py', 'inspection5/manual_environment.py',
             'lab_core/manual_agent.py', 'lab_core/collect.py', 'lab_core/environment.py']
    if not clean:
        files += ['inspection5/manual_worker.py', 'lab_core/worker.py']
    paths = {p: ROOT / p if (ROOT / p).is_file() else ROOT / 'src' / p for p in files}
    code = {p: sha(f) for p, f in paths.items()}
    original = job / 'source/original.json'
    if original.exists():
        require(load(original) == code and all(sha(job / 'source' / p) == h for p, h in code.items()),
                '수동 수집 코드가 변경되었습니다.')
    else:
        for p, f in paths.items():
            dump(job / 'source' / p, f.read_bytes())
        dump(original, code)
    return seal


def _open(job, cfg):
    require(job.parent == JOBS and JOB_NAME.fullmatch(job.name) and job.resolve() == job,
            '수동 조립·검사 실험 경로가 올바르지 않습니다.')
    job.mkdir(parents=True, exist_ok=True)
    require(not any(p.is_symlink() for p in job.rglob('*')), '수집 폴더에 링크가 있습니다.')
    clean = is_clean(cfg)
    seal = _source(job, clean)
    path = job / 'clean/data/manifest.json'
    variant = 'clean' if clean else 'manual'
    expected = dict(manual_config=cfg, language=spec.LANGUAGE, environment=cfg['environment'],
                    clean_compatible=clean, variant=variant, source_sha256=seal,
                    protocol=spec.PROTOCOL if clean else 'manual-inspection-scenes-v1')
    if not path.exists():
        doc = rollouts.fresh(variant, seal)
        doc.update(**expected, rounds=[], attempts={t: 0 for t in spec.TASKS},
                   execution_worker='inspection5/' + ('worker.py' if clean else 'manual_worker.py'),
                   requested_tasks=cfg['tasks'], per_task=cfg['per_task'],
                   training_per_task=0, validation_per_task=0,
                   layout_randomization=[v for k, v in LAYOUT.items() if cfg['environment'][k]])
        dump(path, doc)
    doc = load(path)
    require(all(doc.get(k) == v for k, v in expected.items()), '기존 수집 설정과 다릅니다.')
    rows = sorted(doc['episodes'] + doc['rejected'], key=lambda r: r['attempt_index'])
    plans = [(r['task'], s, r['round']) for r in doc['rounds'] for s in r['seeds']]
    require(len(plans) == len({s for t, s, n in plans}) and len(rows) <= len(plans) and
            all(t in cfg['tasks'] and (t, s) in ORDER for t, s, n in plans) and
            Counter(r['task'] for r in rows) == Counter(doc['attempts']) and
            Counter(r['task'] for r in doc['episodes']) == Counter(doc['counts']),
            '시드·횟수가 원장과 다릅니다.')
    for i, (r, (t, s, n)) in enumerate(zip(rows, plans), 1):
        _check_scene(r, scene(t, s, cfg['environment']), spec.LANGUAGE, variant)
        require((r['attempt_index'], r['round'], r['split'], r['environment']) ==
                (i, n, spec.split(s) if clean else 'manual', cfg['environment']), '기존 시범 순서가 다릅니다.')
    return doc, path, rows


def _commit(path, doc, planned, number, result):
    row, z, video = result
    _check_scene(row, planned, spec.LANGUAGE, 'clean')
    task, seed = planned['task'], planned['seed']
    first = z['rgb'][0]
    row['rgb_luma_mean'] = round(float(np.mean(first.astype(float) @ [.2126, .7152, .0722])), 5)
    z['features'], row['sensor_error'] = measure.observe(first, task)
    z['terminal_state'], z['states'] = z['states'][-1], z['states'][:-1]
    row.update(environment=doc['environment'], variant=doc['variant'], slot=seed,
               split=spec.split(seed) if doc['clean_compatible'] else 'manual',
               round=number, attempt_index=sum(doc['attempts'].values()) + 1,
               path=f'{task}/{seed}.npz', video=f'video/demo/{task}/{seed}.mp4')
    out, dest = path.parent / row['path'], path.parent.parent / row['video']
    dest.parent.mkdir(exist_ok=True, parents=True)
    arrayfile(out, **z)
    rollouts.camera_clip(path.parent.parent, video, 'demo', task, seed, row)
    video.replace(dest)
    row.update(sha256=sha(out), video_sha256=sha(dest))
    doc['attempts'][task] += 1
    if row['success']:
        doc['counts'][task] += 1
        doc['episodes'].append(row)
        doc['episodes'].sort(key=lambda r: ORDER[r['task'], r['seed']])
        if doc['clean_compatible'] and len(doc['episodes']) == len(ORDER):
            counts = Counter(r['split'] for r in doc['episodes'] if r['task'] == task)
            doc.update(training_per_task=counts['train'], validation_per_task=counts['val'])
    else:
        doc['rejected'].append(row)
    dump(path, doc)
    return row


def collect(job, config, choose):
    """Invoke the scene selector between batches and keep the mixed camera rig alive."""
    job, config = Path(job).absolute(), configuration(config)
    selected = config['environment']
    doc, path, previous = _open(job, config)
    variant = doc['variant']
    target = config['per_task']
    total = len(config['tasks']) * target

    def update(message, task='', number=0, *, busy=True):
        done = sum(doc['attempts'].values())
        status(job, 'collect', message, task=task, variant=variant, done=done, total=total, busy=busy,
               round=number, successes=len(doc['episodes']), failures=len(doc['rejected']),
               counts=doc['counts'], attempts=doc['attempts'])
        log(job, f'수집 {done}/{total} · {message}')

    with ExitStack() as workers:
        queue = None
        for task in config['tasks']:
            pool = {s: scene(task, s, selected) for t, s in spec.cases() if t == task}
            history = [r for r in previous if r['task'] == task]
            used = {r['seed'] for r in history}
            rounds = [r for r in doc['rounds'] if r['task'] == task]
            while len(history) < target:
                remaining = target - len(history)
                if rounds and set(rounds[-1]['seeds']) - used:
                    number = rounds[-1]['round']
                    seeds = [s for s in rounds[-1]['seeds'] if s not in used]
                    _valid(seeds, min(remaining, len(seeds)), set(pool) - used)
                else:
                    number = len(rounds) + 1
                    available = [_candidate(r, selected) for s, r in pool.items() if s not in used]
                    take = min(config['batch'], remaining)
                    if take == spec.SAMPLES:
                        take = spec.SAMPLES // 2
                    update(f'{spec.NAMES[task]} {number}차 · 후보 {len(available)}개 중 {take}개 선택 대기',
                           task, number)
                    state = _state(task, number, available, take, history, doc['attempts'], selected)
                    seeds = choose(state)
                    _valid(seeds, take, set(pool) - used)
                    choice = dict(task=task, round=number, seeds=list(seeds))
                    rounds.append(choice)
                    doc['rounds'].append(choice)
                    dump(path, doc)
                update(f'{spec.NAMES[task]} {number}차 · 선택한 시드 {len(seeds)}개 수집', task, number)
                if queue is None:
                    queue = workers.enter_context(Queue(job) if doc['clean_compatible']
                                                  else ManualQueue(job, selected))
                for seed, result in _stream(queue, task, seeds):
                    row = _commit(path, doc, pool[seed], number, result)
                    used.add(seed)
                    history.append(row)
                    outcome = '성공' if row['success'] else '실패 · ' + row['reason']
                    elapsed = '' if row['completion_s'] is None else f" · {row['completion_s']:.2f}초"
                    update(f"{spec.NAMES[task]} {number}차 · {len(history)}/{target} · "
                           f"시드 {seed} · {outcome} · PS {row['ps']:.1f}{elapsed}", task, number)
    update(f"수집 완료 · 성공 {len(doc['episodes'])}개 · 실패 {len(doc['rejected'])}개", busy=False)
    return doc


def run_collection(job, config, api_key=None):
    from lab_core.manual_agent import MODEL, selector
    from inspection5.manual_train import _check_dataset
    label = '한국어' if spec.LANGUAGE == 'ko' else '영어'
    log(job, f'{MODEL} 수집 순서 결정 · {label} 지시문 · 전문가 IK · PhysX · RTX')
    if api_key is not None:
        log(job, 'OpenAI API 인증 및 첫 수집 계획 요청 중 · 계획 검증 후 시뮬레이션을 시작합니다.')
    doc = collect(job, config, selector(job, api_key))
    successes = len(doc['episodes'])
    total = successes + len(doc['rejected'])
    require(total == config['per_task'] * len(config['tasks']), '시도 수가 요청과 다릅니다.')
    why = dataset_reason(config, successes)
    if not why:
        _check_dataset(job / 'clean/data')
    message = f"{label} 수집 성공 {successes}/{total} · 계획 {len(doc['rounds'])}회"
    return total, dict(message=message, dataset_ready=not why, dataset_reason=why,
                       path='clean/data/manifest.json', planner=MODEL, provider='openai' if api_key is not None else 'codex')
