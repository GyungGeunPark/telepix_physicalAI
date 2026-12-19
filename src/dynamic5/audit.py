"""Shared numerical and physical checks used by the inspection audit."""
from __future__ import annotations
import hashlib
import itertools
import json
import math
from collections import Counter
import numpy as np
TASKS = ("fit", "stack", "panel", "color", "size")
MODELS = ("act", "diffusion", "pi05", "groot")
H = 144
FEATURES = ["part_x", "part_y", "left_x", "left_y", "right_x", "right_y",
            "part_attribute", "left_attribute", "right_attribute", "obstacle_size_rgb"]
CHANNELS = ["part", "target_left", "target_right", "dx_m", "dy_m", "z_m", "grip", "yaw_rad"]
LEVELS = ("z_levels", "grip_levels", "yaw_levels")


def need(value, label):
    if not value:
        raise ValueError(str(label))


def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_array(a, shape, label, dtype=None):
    need(a.shape == shape and (dtype is None or a.dtype == dtype) and np.isfinite(a).all(),
         f"Invalid {label} shape, type or finite value")


def check_values(actual, wanted, label=""):
    for key, expected in wanted.items():
        value = actual[key]
        if isinstance(expected, float):
            match = math.isclose(expected, value, abs_tol=1e-7, rel_tol=1e-9)
        elif isinstance(expected, bool):
            match = expected is value
        else:
            match = expected == value
        need(match, f"{label} {key}: {value} vs {expected}")


def measured_score(spec, raw):
    """Project all lower vertices into the cell and find ordered first passages.

    Sample zero establishes the initial conditions only. No contact hit or
    first-passage event is allowed to override the end-of-rollout hold.
    """
    task = spec["task"]
    idx = TASKS.index(task)
    goal = np.asarray(spec["goal_xy"])
    if task in ("color", "size"):
        destination = int(spec["class_id"] != spec["left_class"])
        need(np.array_equal(goal, spec["targets"][destination]), "incorrect bin label")
    for name, trailing in [("part", (13,)), ("contacts", (3,)), ("tcp", (3,)),
                           ("gap", ()), ("other_contact", ()), ("post_n", ())]:
        check_array(raw[name], (H + 1, *trailing), name)
    need(np.isin(raw["contacts"], (0, 1)).all() and np.isin(raw["other_contact"], (0, 1)).all(),
         "contact sensors must be binary")
    contacts = raw["contacts"].astype(bool, copy=False)
    held = contacts[:, :2].all(axis=1)
    p = raw["part"]
    q = p[:, 3:7]
    norm = np.linalg.norm(q, axis=1)
    need(np.max(np.abs(norm - 1)) <= .001, "bad WXYZ quaternion")
    w, x, y, z = (q / norm[:, None]).T
    axes = np.stack([1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)], axis=1).reshape(-1, 3, 3)
    tilt = np.degrees(np.arccos(axes[:, 2, 2].clip(-1, 1)))
    yaw = np.degrees(np.arctan2(axes[:, 1, 0], axes[:, 0, 0]))
    angle = np.abs((yaw + (90 if task == "fit" else 180)) % 360 - 180)
    side = .027 if spec.get("class_id") else .017
    fx, fy = ((.013, .013), (.021, .021), (.038, .031), (.013, .013), (side, side))[idx]
    corners = list(itertools.product((-fx, fx), (-fy, fy), (-.038,)))
    if task == "fit":
        corners.extend(itertools.product((.013, .025), (-.005, .005), (-.038,)))
    vertices = p[:, None, :3] + np.asarray(corners) @ axes.transpose(0, 2, 1)
    bottom = vertices[:, :, 2].min(axis=1)
    limits = (None, (.026, .026), (.0425, .0355), (.037, .037), (.037, .037))[idx]
    inside = np.ones(H + 1, dtype=bool)
    if limits:
        inside = (np.abs(vertices[:, :, :2] - goal) <= np.array(limits) + .00025).all(axis=(1, 2))
    radial = np.linalg.norm(p[:, :2] - goal, axis=1) * 1000
    aligned = (inside & (radial <= (6, 5, 4.5, 20, 20)[idx]) & (tilt <= 10)
               & (angle <= (10, 10, 5, 180, 180)[idx]))
    seat = (.003, .040, .024, .004, .004)[idx]
    height_error = np.abs(bottom - .2 - seat) * 1000
    depth = (.2 + (.032, .040, .036, .022, .022)[idx] - bottom) * 1000
    seated = (aligned & contacts[:, 2] & ~raw["other_contact"].astype(bool) & (height_error <= 2))
    if task == "fit":
        seated &= (depth >= 20) & (depth <= 32)
    open_fingers = (raw["gap"] > .070125) & ~contacts[:, :2].any(axis=1)
    back = raw["tcp"][:, 2] > .311 + seat
    clear = seated & open_fingers & back
    still = ((np.linalg.norm(p[:, 7:10], axis=1) < .015)
             & (np.linalg.norm(p[:, 10:13], axis=1) < .35))

    place = ("insertion", "stack", "mount", "sort", "sort")[idx]
    stages = ["grasp", "lift", "alignment", place, "release", "stable"]
    events = {}
    start = 1
    conditions = (held, held & (bottom >= .255), held & aligned & (depth <= 3), seated, clear)
    for name, cond in zip(stages[:-1], conditions, strict=True):
        steps = np.flatnonzero(cond[start:])
        if len(steps) == 0:
            break
        start += int(steps[0])
        events[name] = start
    valid = clear & still & (np.arange(H + 1) >= events.get("release", H + 1))
    history = np.zeros(H, bool)
    history[7:] = np.lib.stride_tricks.sliding_window_view(valid[1:], 8).all(axis=-1)
    success = bool(history[-1])
    if success:
        events["stable"] = H
    first = int(history.argmax()) + 1 if history.any() else None
    hits = np.flatnonzero(raw["post_n"] > .00001)
    final = dict(lateral_error_mm=float(radial[-1]), tilt_deg=float(tilt[-1]),
                 part_yaw_deg=float(yaw[-1]), yaw_error_deg=float(angle[-1]),
                 max_lift_mm=float(1000*(bottom[held].max(initial=.2)-.2)),
                 stable_ticks=H - int(np.flatnonzero(~valid)[-1]))
    final.update(two_pad_grasp="grasp" in events, holding=bool(held[-1]), contained=bool(inside[-1]),
                 seat_contact=bool(contacts[-1, 2]), seated=bool(seated[-1]),
                 seat_error_mm=float(height_error[-1]), wrong_bin_contact=bool(raw["other_contact"][-1]),
                 released=bool(open_fingers[-1]), withdrawn=bool(back[-1]), still=bool(still[-1]))
    if task == "fit":
        final.update(insertion_depth_mm=float(depth[-1]), key_aligned=bool(angle[-1] <= 10))
    if task in ("color", "size"):
        final.update(class_id=spec["class_id"], left_class=spec["left_class"], target_index=destination)
    return dict(steps=H, stages=stages, events=events, success=success, first_success_step=first,
                ps=100*len(events)/len(stages), reason="success" if success else "missing_"+stages[len(events)],
                obstacle_contact=bool(hits.size), first_obstacle_step=int(hits[0]) if hits.size else None,
                post_peak_n=float(raw["post_n"].max()), metrics=final, success_history=history)


def summarize(rows):
    n = len(rows)
    wins = sum(row["success"] for row in rows)
    first = sum(row["first_success_step"] is not None for row in rows)
    return dict(n=n, successes=wins, first_successes=first, first_then_lost=first-wins,
                sr=100*wins/n, ps=math.fsum(row["ps"] for row in rows)/n,
                contacts=sum(row["obstacle_contact"] for row in rows),
                reasons=dict(Counter(row["reason"] for row in rows)))


def _path(run, row, key, expected):
    need(row[key] == expected, f"wrong {key} path for {expected}")
    p = (run / expected).resolve(strict=True)
    need(p.is_relative_to(run.resolve()) and p.is_file(), f"file outside run {p}")
    return p


def video_digest(run, job):
    """Decode all streams without retaining frames in RAM."""
    import cv2
    name, row = job
    path = _path(run, row, "video", f"video/{name}/{row['task']}/{row['seed']}.mp4")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        need(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 5, f"video timing {path}")
        for step in range(36):
            ok, frame = cap.read()
            need(ok and frame.shape == (272, 1440, 3), f"video {path} frame {step}")
        need(not cap.read()[0], f"extra frames {path}")
    finally:
        cap.release()
    value = sha(path)
    if "video_sha256" in row:
        need(row["video_sha256"] == value, f"changed video {path}")
    if "acquisition_video_sha256" in row:
        need(row["acquisition_video_sha256"] == value, f"changed acquisition video {path}")
    return row["video"], value


def decoded(raw, features, levels):
    """Decode each tick independently from the measured reference and raw output."""
    out = raw[:, :, 3:].copy()
    picked = np.argmax(raw[:, :, :3], axis=2)
    anchors = features[:, :6].reshape(len(features), 3, 2)
    out[:, :, :2] += anchors[np.arange(len(raw))[:, None], picked]
    for j, name in enumerate(LEVELS, start=2):
        levels_j = np.asarray(levels[name], dtype=np.float32)
        if levels_j.size:
            nearest = np.argmin(np.abs(out[:, :, j, None] - levels_j), axis=-1)
            out[:, :, j] = levels_j[nearest]
    return out


def adapter_norm(down, up, rank, alpha):
    """Frobenius norm of the LoRA update using two small Gram matrices."""
    a, b = np.asarray(down, np.float64), np.asarray(up, np.float64)
    need(a.ndim == b.ndim == 2 and a.shape[0] == rank == b.shape[1], "invalid LoRA rank")
    square = np.sum((a @ a.T) * (b.T @ b))
    need(np.isfinite(square) and square > 0., "empty or non-finite LoRA product")
    return math.sqrt(square)*alpha/rank


def normalizers(states, visual, actions):
    """Rebuild train-only transforms in float64, independent of the Torch trainer."""
    points = visual[:, :6].reshape(len(visual), 3, 2)
    residual = actions[:, :, None, :2] - points[:, None]
    choice = np.argmin((residual**2).sum(axis=-1), axis=-1)
    relative = actions.copy()
    relative[:, :, :2] = residual[np.arange(len(visual))[:, None], np.arange(actions.shape[1]), choice]
    stats = {}
    for key, x, floor in (("state", states, .01), ("visual", visual, .005),
                          ("action", actions, .002), ("control", relative, [.006, .006, .04, .5, .5])):
        values = x.reshape(-1, x.shape[-1]).astype(np.float64)
        stats[key+"_mean"] = values.mean(axis=0)
        stats[key+"_scale"] = np.maximum(values.std(axis=0), floor)
    # The constant clean guard channel has no training variation. Its unit
    # scale is fixed at training time, not re-estimated on the blocked panel.
    if np.ptp(visual[:, 9]) == 0:
        stats["visual_scale"][9] = 1.
    return stats


def command_levels(commands):
    table = np.concatenate([x for x in commands if x is not None]).astype(np.float32)
    levels = {name: np.unique(col) for name, col in zip(LEVELS, table.T, strict=True)}
    return {name: x if len(x) <= (16 if name == "z_levels" else 8) else x[:0] for name, x in levels.items()}
