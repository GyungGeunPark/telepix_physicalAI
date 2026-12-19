"""Optically verified ordered inspections, and unchanged contact-based assembly scores."""
import numpy as np

from hard5.score import score as assembly_score
from inspection5.physics import ASSEMBLY, H, INSPECTION, table_height
from isaac_score import EYE, SIZE, score as optical_score
from isaac_trials import TICKS


def camera_offset(spec):
    """Rigid shift of the old target, inspection camera and measurement frame."""
    x, y = spec['goal_xy']
    return np.array([x - .566, y - .084, table_height(spec) - .200])


def score(spec, raw):
    task = spec['task']
    if task in ASSEMBLY:
        return assembly_score(spec, raw)
    if task not in INSPECTION:
        raise ValueError(task)
    if not np.isclose(float(raw['table_z']), table_height(spec), rtol=0., atol=1.e-7):
        raise ValueError('Trace and inspection table heights disagree')
    if not all(np.array_equal(raw[k], spec[k]) for k in ('pick_xy', 'goal_xy')):
        raise ValueError('Inconsistent inspection coordinates')
    images = np.asarray(raw.get('inspection'))
    if images.shape != (len(TICKS), SIZE, SIZE, 3) or images.dtype != np.uint8:
        raise ValueError('Missing or invalid inspection camera exposures')
    force = np.asarray(raw['post_n'])
    if force.shape != (H + 1,) or not np.isfinite(force).all():
        raise ValueError('Invalid inspection prop force records')
    shift = camera_offset(spec)
    # Reuse the calibrated camera's face projection, colour/stripe thresholds
    # and the complete ordered event detector in its original coordinate frame.
    local = dict(raw)
    for key in ('part', 'tcp'):
        local[key] = np.array(raw[key], dtype=float, copy=True)
        local[key][:, :3] -= shift
    for key in ('pick_xy', 'goal_xy'):
        local[key] = np.asarray(raw[key], dtype=float) - shift[:2]
    exposures = dict(zip(map(int, TICKS), images, strict=True))
    row, _ = optical_score(task, spec['seed'], local, exposures)
    hits = np.flatnonzero(force > 1.e-5)
    row.update(pick_xy=list(spec['pick_xy']), goal_xy=list(spec['goal_xy']),
               completion_s=row['first_success_step'] / 20 if row['success'] else None,
               obstacle_contact=bool(hits.size), first_obstacle_step=int(hits[0]) if hits.size else None,
               post_peak_n=float(force.max()))
    row['metrics']['camera_xyz_m'] = (EYE + shift).tolist()
    return row
