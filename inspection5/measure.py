"""Initial overhead RGB only. The inspection lens is reserved for scoring."""
import numpy as np

from hard5 import measure as base

INSPECTION = ('inspect', 'rotate')
TASKS = ('fit', 'stack', 'panel', *INSPECTION)


def features(rgb, task):
    if task not in TASKS:
        raise ValueError('Invalid visual task')
    if task not in INSPECTION:
        return base.features(rgb, task)
    # Both parts use the red cap. Project the blue reticle onto the 1 mm
    # target surface instead of the 32 mm high insertion fixture.
    values = base.features(rgb, 'fit')
    centre = np.array([.55, 0.], dtype=np.float64)
    values[2:4] = centre + (values[2:4] - centre) * ((1.10 - .201) / (1.10 - .232))
    values[4:6] = values[2:4]
    return values


def observe(rgb, task):
    if task not in INSPECTION:
        if task not in TASKS:
            raise ValueError('Invalid visual task')
        return base.observe(rgb, task)
    try:
        return features(rgb, task), ''
    except ValueError as exc:
        if not str(exc).startswith(('Cannot localize part', 'Missing ')):
            raise
        return np.array([.55, 0., .55, 0., .55, 0., 0., 0., 0., 0.], np.float32), str(exc)
