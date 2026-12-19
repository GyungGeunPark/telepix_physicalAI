"""Independent controls for the manual assembly and inspection scenes."""
from math import atan2, degrees, floor

import numpy as np

DEFAULT = dict(object=True, target=True, lighting=False, height=False, texture=False, clutter=False)
_KEYS = tuple(DEFAULT)


def settings(value):
    if type(value) is not dict or set(value) != set(_KEYS) or any(type(v) is not bool for v in value.values()):
        raise ValueError('환경 옵션 여섯 개를 모두 참 또는 거짓으로 지정하세요.')
    return {k: value[k] for k in _KEYS}


def _vary_one(spec, anchor, move_object):
    """Sample the active endpoint only, keeping home-arm occlusion and reach limits."""
    rng = np.random.default_rng([spec['seed'], 1367, int(move_object)])
    lower, upper = np.array([.375, -.213]), np.array([.705, .213])
    pick = np.array(anchor['pick_xy'])
    goal = np.array(anchor['goal_xy'])

    def hidden(q, dx, dy, edge):
        x, y = q[0] - dx, q[1] + dy
        return (x < edge and y > -.125) or (x < .622 and y > .216)

    for _ in range(2048):
        if move_object:
            pick = rng.uniform(lower, upper)
            if hidden(pick, .020, .032, .417):
                continue
        else:
            goal = rng.uniform(lower, upper)
            if hidden(goal, .046, .046, .403):
                continue
        if .175 <= np.linalg.norm(goal - pick) <= .343:
            break
    else:
        raise ValueError(f"배치 가능한 위치가 없습니다. {spec['task']} {spec['seed']}")
    dx, dy = goal - pick
    spec.update(pick_xy=pick.tolist(), targets=[goal.tolist()], goal_xy=goal.tolist(),
                direction=floor((degrees(atan2(dy, dx)) + 22.5) / 45) % 8)
