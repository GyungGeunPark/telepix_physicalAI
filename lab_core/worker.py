"""Assembly expert for the manual demonstration worker."""
import numpy as np


def expert_actions(spec):
    """Absolute z commands follow the measured tabletop and clear all physical props."""
    from inspection5.physics import H, SEAT_HEIGHT, guard_posts, reference, table_height
    z = table_height(spec)
    posts = guard_posts(spec['obstacle'], z)
    if not posts and z == .200:
        return reference(spec)
    # Original 20 Hz expert timing. The bottom of the held part is about
    # 54 mm below the TCP. Allow at least another 23 mm above the tallest prop.
    carry = max(.161, max((p['height_mm'] for p in posts), default=0) / 1000 + .077)
    plan = np.zeros((H, 5), np.float32)
    plan[:64, :2] = spec['pick_xy']
    plan[64:, :2] = spec['goal_xy']
    plan[:, 2] = z + carry
    plan[:24, 2] = z + .197
    plan[24:49, 2] = z + .054
    plan[87:119, 2] = z + .055 + SEAT_HEIGHT[spec['task']]
    plan[35:106, 3] = 1.
    if spec['task'] == 'fit':
        plan[64:, 4] = np.pi / 2
    return plan
