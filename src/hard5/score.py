"""Score the five assembly and sorting tasks from measured simulation states."""
import numpy as np

from isaac_score import _rotations
from hard5.physics import H, SEAT_HEIGHT, SORTING, table_height


# Event name, maximum radial error (mm), target yaw and tolerance (deg),
# upper edge of the target from the table (m), support or cavity half-extent.
RULES = {
    "fit": ("insertion", 6., 90., 10., .032, None),
    "stack": ("stack", 5., 0., 10., .040, (.026, .026)),
    "panel": ("mount", 4.5, 0., 5., .036, (.0425, .0355)),
    "color": ("sort", 20., 0., 180., .022, (.037, .037)),
    "size": ("sort", 20., 0., 180., .022, (.037, .037)),
}


def score(spec, raw):
    """PS counts ordered events. SR requires a stable final 0.4 s.

    Placement is checked against the actual part and physical support contact.
    Post contact is a measurement, not a termination or an automatic failure.
    """
    task = spec["task"]
    table_z = table_height(spec)
    if "table_z" in raw and not np.isclose(float(raw["table_z"]), table_z, rtol=0., atol=1.e-7):
        raise ValueError("Trace and scene disagree on table height")
    place, tol_mm, direction, tolerance, lip, region = RULES[task]
    goal, pick = np.asarray(spec["goal_xy"]), np.asarray(spec["pick_xy"])
    if task in SORTING:
        target = int(spec["class_id"] != spec["left_class"])
        if not np.array_equal(goal, spec["targets"][target]):
            raise ValueError("Sorting goal disagrees with the bin labels")
    stages = ["grasp", "lift", "alignment", place, "release", "stable"]

    def read(name, *shape):
        x = np.asarray(raw[name])
        if x.shape != (H + 1, *shape) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} telemetry")
        return x

    part = read("part", 13)
    tcp = read("tcp", 3)
    gap = read("gap")
    force = read("post_n")
    contacts = read("contacts", 3)
    wrong = read("other_contact")
    if not np.isin(contacts, (0, 1)).all() or not np.isin(wrong, (0, 1)).all():
        raise ValueError("Expected contact bits")
    contacts = contacts.astype(bool, copy=False)
    grasp = contacts[:, :2].all(axis=1)
    released = ~contacts[:, :2].any(axis=1) & (gap > .070125)
    withdrawn = tcp[:, 2] > table_z + .111 + SEAT_HEIGHT[task]
    rot = _rotations(part[:, 3:7])
    yaw = np.degrees(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
    tilt = np.degrees(np.arccos(np.clip(rot[:, 2, 2], -1., 1.)))
    yaw_error = np.abs((yaw - direction + 180.) % 360. - 180.)
    lateral = 1000 * np.linalg.norm(part[:, :2] - goal, axis=1)

    # Project all four bottom corners of the moving foot onto the target.
    # The keyed stem also has an offset lug. Its mating slot is enforced by
    # contact geometry, insertion depth and measured angular alignment.
    edge = (.017, .027)[int(spec["class_id"])] if task == "size" else .013
    half = {"stack": (.021, .021), "panel": (.038, .031)}.get(task, (edge, edge))
    origin = part[:, :3] - .038 * rot[:, :, 2]
    radius = np.abs(rot[:, :, :2]) @ half
    bottom = origin[:, 2] - radius[:, 2]
    contained = np.ones(H + 1, dtype=bool)
    if region is not None:
        # Use a single PhysX collision contact offset for grazing edges.
        contained = (np.abs(origin[:, :2] - goal) + radius[:, :2] <= np.asarray(region) + .00025).all(axis=1)
    else:
        lug = origin[:, 2] + .019 * rot[:, 2, 0] - np.abs(rot[:, 2, :2]) @ [.006, .005]
        bottom = np.minimum(bottom, lug)
    aligned = (lateral <= tol_mm) & (tilt <= 10.) & (yaw_error <= tolerance) & contained
    depth = 1000 * (table_z + lip - bottom)
    seat_error = 1000 * np.abs(bottom - table_z - SEAT_HEIGHT[task])
    seated = aligned & contacts[:, 2] & ~wrong.astype(bool) & (seat_error <= 2.)
    if task == "fit":
        seated &= (depth >= 20.) & (depth <= 32.)
    still = (np.linalg.norm(part[:, 7:10], axis=1) < .015) & (np.linalg.norm(part[:, 10:13], axis=1) < .35)
    clear = seated & released & withdrawn
    criteria = [grasp, grasp & (bottom >= table_z + .055), grasp & aligned & (depth <= 3.), seated, clear]
    events, history = {}, []
    stable = 0
    for i in range(1, H + 1):
        while len(events) < len(criteria) and criteria[len(events)][i]:
            events[stages[len(events)]] = i
        stable = stable + 1 if "release" in events and clear[i] and still[i] else 0
        history.append(stable >= 8)
    if history[-1]:
        events["stable"] = H
    completion = (history.index(True) + 1) / 20 if history[-1] else None
    hits = np.flatnonzero(force > 1.e-5)
    metrics = dict(lateral_error_mm=float(lateral[-1]), tilt_deg=float(tilt[-1]),
                   part_yaw_deg=float(yaw[-1]), yaw_error_deg=float(yaw_error[-1]),
                   max_lift_mm=float(max(0., np.max(bottom[grasp], initial=table_z) - table_z) * 1000),
                   two_pad_grasp="grasp" in events, holding=bool(grasp[-1]), contained=bool(contained[-1]),
                   seat_contact=bool(contacts[-1, 2]), seated=bool(seated[-1]), seat_error_mm=float(seat_error[-1]),
                   wrong_bin_contact=bool(wrong[-1]), released=bool(released[-1]), withdrawn=bool(withdrawn[-1]),
                   still=bool(still[-1]), stable_ticks=stable)
    if task == "fit":
        metrics.update(insertion_depth_mm=float(depth[-1]), key_aligned=bool(yaw_error[-1] <= tolerance))
    if task in SORTING:
        metrics.update(class_id=int(spec["class_id"]), left_class=int(spec["left_class"]), target_index=target)
    return dict(task=task, seed=int(spec["seed"]), success=history[-1], ps=100. * len(events) / len(stages),
                reason="success" if history[-1] else "missing_" + stages[len(events)], steps=H,
                stages=stages, events=events, metrics=metrics, success_history=history,
                completion_s=completion, first_success_step=history.index(True) + 1 if any(history) else None,
                pick_xy=pick.tolist(), goal_xy=goal.tolist(), obstacle_contact=bool(hits.size),
                first_obstacle_step=int(hits[0]) if hits.size else None, post_peak_n=float(force.max()))
