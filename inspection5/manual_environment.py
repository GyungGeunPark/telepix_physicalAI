"""Optional six-factor environments for private assembly and inspection demonstrations."""
import numpy as np

from lab_core.environment import DEFAULT, settings, _vary_one
from inspection5 import spec


def scene(task, seed, environment):
    opts = settings(environment)
    if task not in spec.TASKS or type(seed) != int or (task, seed) not in SLOTS:
        raise ValueError('수동 작업과 시드의 조합이 올바르지 않습니다.')
    row = spec.scene(task, seed)
    if opts == DEFAULT:
        return row
    idx = spec.TASKS.index(task)
    if not opts['object'] or not opts['target']:
        anchor = spec.scene(task, spec.TRAIN + idx * 10000)
        if opts['object'] or opts['target']:
            _vary_one(row, anchor, opts['object'])
        else:
            row = dict(anchor, seed=seed)
    if opts['height']:
        order = np.random.default_rng([idx, 60212]).permutation(spec.SAMPLES)
        u = np.random.default_rng([seed, 7123]).uniform(.05, .95)
        mm = round(float(-30 + 60 * (order[seed % 1000] + u) / spec.SAMPLES), 3) or .001
        row.update(table_offset_mm=mm, table_z=round(.2 + mm / 1000, 6))
    if opts['lighting']:
        row['lighting'] = spec.lighting(seed, True)
    if opts['texture']:
        row['texture'] = spec.texture(seed, True)
    if opts['clutter']:
        obstacles = spec.clutter(seed, row, row['table_z'])
        row.update(obstacle=obstacles, level=obstacles['count'])
    return row


SLOTS = frozenset(spec.cases())


def expert_actions(row):
    """Manual-only expert. Keep the inspection pose relative to the physical reticle."""
    if row['task'] not in spec.CAMERA_TASKS:
        from lab_core.worker import expert_actions as assembly_actions
        return assembly_actions(row)
    from inspection5.physics import reference, guard_posts, table_height
    z = table_height(row)
    posts = guard_posts(row['obstacle'], z)
    plan = reference(dict(task=row['task'], pick_xy=row['pick_xy'], goal_xy=row['goal_xy']))
    plan[:, 2] += z - .200
    if posts:
        clearance = max(p['height_mm'] for p in posts) / 1000 + .077
        plan[49:86, 2] = z + max(.161, clearance)
    return plan


def configuration(value):
    if type(value) is not dict or set(value) - {'tasks','per_task','batch','environment'}:
        raise ValueError('수집 설정 형식 오류')
    tasks = value.get('tasks')
    if (type(tasks) is not list or not tasks or any(type(t) is not str or t not in spec.TASKS for t in tasks)
            or len(set(tasks)) != len(tasks)):
        raise ValueError('조립·검사 작업 목록을 확인하세요.')
    n, batch = value.get('per_task'), value.get('batch', 10)
    if not all(type(x) is int and 1 <= x <= spec.SAMPLES for x in (n, batch)):
        raise ValueError('작업별 수집 횟수와 배치 크기는 1~55 사이 정수입니다.')
    return dict(tasks=list(tasks), per_task=n, batch=batch, environment=settings(value.get('environment', DEFAULT)))
