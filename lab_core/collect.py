"""Manual planning, queue streaming and replay metadata for assembly and inspection."""
from collections import Counter, deque
import json
import re

from inspection5.spec import SAMPLES, TASKS, split
from lab_core.environment import DEFAULT, settings

JOB_NAME = re.compile(r'job_\d{8}_\d{6}_[a-f0-9]{8}', re.ASCII)
LAYOUT = dict(object='object_xy', target='target_xy', lighting='lighting',
              height='table_z', texture='texture', clutter='obstacle')
REPLAY = ('task', 'seed', 'variant', 'success', 'ps', 'reason', 'attempt_index', 'round',
          'instruction', 'instruction_id', 'pick_xy', 'goal_xy', 'targets', 'class_id',
          'left_class', 'direction', 'lighting', 'texture', 'table_z', 'table_offset_mm',
          'obstacle', 'level', 'completion_s', 'obstacle_contact', 'post_peak_n')


def require(value, message):
    if not value:
        raise ValueError(message)


def environment(config):
    return settings(config.get('environment', DEFAULT))


def is_clean(config):
    return environment(config) == DEFAULT


def dataset_reason(config, successes=None):
    if not is_clean(config):
        return '맞춤 환경은 수집·재생용입니다. 학습하려면 물체 배치와 목표·기준 배치만 선택하세요.'
    if successes is not None and successes != len(TASKS) * SAMPLES:
        return '학습하려면 기본 환경 다섯 작업에서 각각 55개씩 총 275개 성공 시범이 필요합니다.'
    return ''


def _candidate(spec, selected=None):
    candidate = dict(seed=spec['seed'], direction=spec['direction'], class_id=spec['class_id'],
                     left_class=spec['left_class'], split=split(spec['seed']),
                     pick_xy=[round(x, 5) for x in spec['pick_xy']],
                     goal_xy=[round(x, 5) for x in spec['goal_xy']])
    if selected is not None:
        if not is_clean({'environment': selected}):
            candidate['split'] = 'manual'
        if selected['height']:
            candidate['table_offset_mm'] = spec['table_offset_mm']
        if selected['lighting']:
            light = spec['lighting']
            candidate.update(brightness_scale=light['brightness_scale'], wb_kelvin=light['wb_kelvin'],
                             incidence_deg=round(light['key_incidence_deg'], 2))
        if selected['texture']:
            candidate['texture_id'] = spec['texture']['id']
        if selected['clutter']:
            candidate['clutter_count'] = spec['level']
            candidate['clutter_xy_mm'] = [[round(x*1000) for x in p['center'][:2]]
                                           for p in (spec['obstacle'] or {}).get('posts', [])]
    return candidate


def _state(task, number, candidates, take, history, counts, selected=None):
    recent = [{k: row[k] for k in ('seed', 'direction', 'class_id', 'success', 'ps', 'reason',
                                    'completion_s', 'round')} for row in history if row['round'] == number - 1]
    coverage = {key: dict(Counter(str(r[key]) for r in history))
                for key in ('direction', 'class_id', 'left_class', 'split')}
    for key in ('pick_xy', 'goal_xy'):
        coverage[key] = dict(Counter(('left' if r[key][0] < .55 else 'right') +
                                     ('_low_y' if r[key][1] < 0 else '_high_y') for r in history))
    state = dict(task=task, round=number, candidates=candidates, take=take, recent=recent,
                 counts=counts, coverage=coverage, xy_unit='m')
    if selected is not None:
        state['environment'] = selected
        for key in ('clutter_count', 'texture_id', 'table_offset_mm', 'wb_kelvin'):
            if key in candidates[0]:
                coverage[key] = dict(Counter(str(_candidate(r, selected)[key]) for r in history))
    return json.loads(json.dumps(state, allow_nan=False, default=lambda x: x.item()))


def _valid(seeds, take, available):
    require(type(seeds) is list and len(seeds) == take and all(type(s) is int for s in seeds)
            and len(set(seeds)) == take and set(seeds) <= available,
            '선택한 시드 수, 중복, 후보 범위를 확인하세요.')


def _check_scene(row, spec, language, variant):
    require(row.get('variant') == variant and all(row.get(k) == v and k in row for k,v in spec.items()),
            '수집 결과와 요청한 ' + ('한국어' if language == 'ko' else '영어') + ' 장면이 다릅니다.')


def _stream(queue, task, seeds):
    waiting = deque()
    for seed in seeds:
        waiting.append(queue.send5('clean', task, seed, 'demo'))
        if len(waiting) >= 4:
            request = waiting.popleft()
            yield request['seed'], queue.take(request)
    while waiting:
        request = waiting.popleft()
        yield request['seed'], queue.take(request)


def replay_rows(doc, job_name, route):
    """Return the stored scene, never a newly sampled replacement for an older job."""
    rows = doc.get('episodes', []) + doc.get('rejected', [])
    options = doc.get('environment')
    if options is None:
        options = environment({})
    return [dict({key: row[key] for key in REPLAY if key in row},
                 environment=row.get('environment', options),
                 video=f"{route}/manual/replay/{job_name}/{row['task']}/{row['seed']}.mp4")
            for row in sorted(rows, key=lambda r: r['attempt_index'])]
