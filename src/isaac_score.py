"""Score saved Isaac Lab telemetry and inspection exposures without a simulator."""
import math

import numpy as np


HORIZON = 144
TABLE_Z = .200
SOCKET_HEIGHT = .032
HALF_SIZE = np.array([.013, .013, .038])
OPEN_GAP, CLOSED_GAP = .085, .0255
FACES = {"peg": (), "fit": (), "inspect": ("front",), "rotate": ("left", "front", "right")}
NORMAL = {"left": np.array([0., 1., 0.]), "front": np.array([1., 0., 0.]), "right": np.array([0., -1., 0.])}
ANGLE = {"left": -90., "front": 0., "right": 90.}
EYE = np.array([.960, .084, .323])
SIZE = 256
FOCAL = SIZE / (2 * math.tan(math.radians(10)))  # 20 degree vertical field of view


def _rotations(q):
    """World-from-part rotation matrices from PhysX records in WXYZ order."""
    norms = np.linalg.norm(q, axis=1)
    if not np.allclose(norms, 1., rtol=0, atol=1e-3):
        raise ValueError("Expected unit part quaternions in WXYZ order")
    w, x, y, z = (q / norms[:, None]).T
    return np.stack((
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ), axis=1).reshape(-1, 3, 3)


def _projection(position, rotation, face):
    normal = NORMAL[face]
    center = position + rotation @ (normal * .0132 + [0., 0., -.018])
    offset = center - EYE
    # Camera forward, right, up are world -X, +Y, +Z respectively.
    depth = -offset[0]
    if depth <= 0 or (rotation @ normal) @ (-offset) < .94 * np.linalg.norm(offset):
        return None
    uv = (SIZE - 1) / 2 + FOCAL * np.array([offset[1], -offset[2]]) / depth
    if np.any(np.rint(uv) < 19) or np.any(np.rint(uv) >= SIZE - 19):
        return None
    return uv


def _image_check(rgb, face, center):
    """Measure the face-specific colored regions and the dark registration stripe."""
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("Inspection exposures must be 256×256 RGB uint8")
    x, y = np.rint(center).astype(int)
    if not (19 <= x < SIZE - 19 and 19 <= y < SIZE - 19):
        return False, 0, 0
    patch = rgb[y-18:y+19, x-18:x+19].astype(np.float32)
    r, g, b = patch.transpose(2, 0, 1)
    if face == "front":
        tag = (r > 95) & (g > 85) & (g > 1.65*b) & (r > 1.8*b)
    elif face == "left":
        tag = (g > 85) & (g > 1.65*r) & (g > 1.65*b)
    else:
        tag = (r > 95) & (b > 75) & (b > 1.65*g) & (r > 1.8*g)
    colored = int(tag.sum())
    stripe = int((patch[11:26, 15:22].max(axis=2) < 75).sum())
    valid = (colored >= 320 and stripe >= 30 and
             min(tag[11:26, 7:15].sum(), tag[11:26, 22:30].sum()) >= 55)
    return bool(valid), colored, stripe


def score(task, seed, raw, images):
    """Return the ledger row and accepted exposures, indexed after each action.

    Record 0 is the initial state. Records 1..144 determine the success history.
    Passing None as images requests the physics-only upper bound for preflight.
    Passing an empty mapping never certifies a view.
    """
    faces = FACES[task]
    stages = ["grasp", "lift", "alignment", *(faces or ("insertion", "release")), "stable"]

    def read(name, shape):
        value = np.asarray(raw[name], dtype=float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Expected finite {name} of shape {shape}")
        return value

    n = HORIZON + 1
    pick = read("pick_xy", (2,))
    goal = read("goal_xy", (2,))
    part = read("part", (n, 13))
    tcp = read("tcp", (n, 3))
    gap = read("gap", (n,))
    read("yaw", (n,))  # Wrist feedback is not a substitute for measured part orientation.
    contacts = np.asarray(raw["contacts"])
    if contacts.shape != (n, 3) or not np.isin(contacts, [False, True]).all():
        raise ValueError("Expected left, right and seat contact bits at each boundary")
    contacts = contacts.astype(bool, copy=False)

    rot = _rotations(part[:, 3:7])
    yaw = np.degrees(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
    tilt = np.degrees(np.arccos(np.clip(rot[:, 2, 2], -1., 1.)))
    bottom = part[:, 2] - np.abs(rot[:, 2, :]) @ HALF_SIZE
    lateral = 1000 * np.linalg.norm(part[:, :2] - goal, axis=1)
    height_error = 1000 * np.abs(part[:, 2] - .341)
    depth = 1000 * (TABLE_Z + SOCKET_HEIGHT - bottom)
    still = (np.linalg.norm(part[:, 7:10], axis=1) < .015) & (np.linalg.norm(part[:, 10:13], axis=1) < .35)
    grasp = contacts[:, 0] & contacts[:, 1]
    released = (gap > OPEN_GAP - .25 * (OPEN_GAP - CLOSED_GAP)) & ~contacts[:, :2].any(axis=1)
    withdrawn = tcp[:, 2] > TABLE_Z + 2 * HALF_SIZE[2] + .035

    events, views, captures, history = {}, [], [], []
    stable = view_ticks = 0
    max_lift = 0.

    def advance(stage, passed):
        if passed and stages[len(events)] == stage:
            events[stage] = t

    for t in range(1, n):
        advance("grasp", grasp[t])
        if grasp[t]:
            max_lift = max(max_lift, float(1000 * (bottom[t] - TABLE_Z)))
        advance("lift", max_lift >= 55)
        if not faces:
            angle_ok = task == "peg" or abs(yaw[t] - 90) <= 10
            aligned = lateral[t] <= (9 if task == "peg" else 6) and tilt[t] <= 10 and angle_ok
            advance("alignment", aligned and grasp[t] and depth[t] <= 3)
            seated = aligned and 20 <= depth[t] <= 32 and contacts[t, 2]
            advance("insertion", seated)
            clear = seated and released[t] and withdrawn[t]
            advance("release", clear)
            valid = clear and still[t] and "release" in events
        else:
            aligned = grasp[t] and lateral[t] <= 12 and tilt[t] <= 10 and height_error[t] <= 12
            advance("alignment", aligned)
            face = faces[min(len(views), len(faces) - 1)]
            good = aligned and still[t] and "alignment" in events and abs(yaw[t] - ANGLE[face]) <= 10
            view_ticks = view_ticks + 1 if good else 0
            valid = good and len(views) == len(faces)
            if len(views) < len(faces) and view_ticks >= 3 and t % 4 == 0 and t < HORIZON:
                uv = _projection(part[t, :3], rot[t], face)
                if uv is not None and (images is None or t in images):
                    if images is None:
                        passed, pixels, stripe = True, None, None
                    else:
                        passed, pixels, stripe = _image_check(images[t], face, uv)
                    if passed:
                        if images is not None:
                            captures.append(images[t])
                        views.append(dict(face=face, step=t, yaw_deg=float(yaw[t]), pixel_xy=uv.tolist(),
                                          marker_pixels=pixels, stripe_pixels=stripe))
                        advance(face, True)
                        view_ticks = 0
                        valid = len(views) == len(faces)
        stable = stable + 1 if valid else 0
        history.append(stable >= 8)

    metrics = dict(lateral_error_mm=float(lateral[-1]), tilt_deg=float(tilt[-1]),
                   max_lift_mm=max_lift, two_pad_grasp="grasp" in events, holding=bool(grasp[-1]),
                   part_yaw_deg=float(yaw[-1]), still=bool(still[-1]), stable_ticks=stable)
    if faces:
        metrics.update(views=views, required_views=len(faces), height_error_mm=float(height_error[-1]))
    else:
        metrics.update(insertion_depth_mm=float(depth[-1]), seated=bool(seated), key_aligned=bool(angle_ok),
                       seat_contact=bool(contacts[-1, 2]), released=bool(released[-1]), withdrawn=bool(withdrawn[-1]))
    if history[-1]:
        events["stable"] = HORIZON
    row = dict(seed=int(seed), task=task, success=history[-1], ps=100. * len(events) / len(stages),
               reason="success" if history[-1] else "missing_" + stages[len(events)],
               steps=HORIZON, stages=stages, events=events, metrics=metrics,
               pick_xy=pick.tolist(), goal_xy=goal.tolist(), success_history=history,
               first_success_step=history.index(True) + 1 if any(history) else None)
    if images is None:
        row["physics_only"] = True
    return row, np.asarray(captures, dtype=np.uint8).reshape(-1, SIZE, SIZE, 3)
