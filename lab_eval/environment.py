"""Held-out scenes for a single user-selected evaluation condition.

Hard always uses the original held-out instruction schedule.
Never use a training anchor or a cached panel for a custom observation.
"""
from inspection5 import spec
from lab_core.environment import _vary_one, settings

_SLOTS = frozenset(spec.cases(True))
_ANCHORS = {task: next(seed for t, seed in spec.cases(True) if t == task)
            for task in spec.TASKS}


def scene(task, seed, environment):
    opts = settings(environment)
    if type(task) is not str or type(seed) is not int or (task, seed) not in _SLOTS:
        raise ValueError('맞춤 평가에는 작업별 독립 평가 시드만 사용할 수 있습니다.')
    hard = spec.scene(task, seed, True)
    row = spec.scene(task, seed)
    if not (opts['object'] and opts['target']):
        anchor = spec.scene(task, _ANCHORS[task])
        if opts['object'] or opts['target']:
            _vary_one(row, anchor, opts['object'])
        else:
            row = dict(anchor, seed=seed)
    if opts['height']:
        # Use the same 100 height strata as Hard, independent of the requested count.
        row.update(table_offset_mm=hard['table_offset_mm'], table_z=hard['table_z'])
    if opts['lighting']:
        row['lighting'] = spec.lighting(seed, True)
    if opts['texture']:
        row['texture'] = spec.texture(seed, True)
    if opts['clutter']:
        # Sample last so the reserved footprints match the actual endpoints and height.
        obstacles = spec.clutter(seed, row, row['table_z'])
        row.update(obstacle=obstacles, level=obstacles['count'])
    row.update(instruction=hard['instruction'], instruction_id=hard['instruction_id'], environment=opts)
    return row


def expected(world, task, seed, environment=None):
    if world == 'hard' and environment is not None:
        row = scene(task, seed, environment)
        # Options are recorded separately from the physical scene for baseline cache parity.
        del row['environment']
        return row
    if world not in ('easy', 'hard') or environment is not None:
        raise ValueError('평가 조건과 환경 옵션이 일치하지 않습니다.')
    return spec.scene(task, seed, world == 'hard')
