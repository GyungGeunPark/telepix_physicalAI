"""CPU reconstruction for the shared 216 mm command floor and variable table.

The servo and factor algebra follow dynamic5.audit. Only the workspace floor
and the fitted Clean visual statistics differ. A bright surface may trigger
the colour detector, so its training moments are recomputed from actual RGB.
"""
import hashlib
import math
import numpy as np

from dynamic5.audit import (H, LEVELS, TASKS, adapter_norm, check_array, check_values,
                            digest, measured_score as fixed_table_score, need)


def check_adapter(checkpoint, metrics, levels, expected_stats):
    """Read the saved factors on CPU without loading any policy implementation."""
    model, updates = metrics["model"], metrics["lora_delta_norms"]
    stat_keys = set(LEVELS).union(expected_stats, {"visual_mean", "visual_scale"})
    identity = {k: metrics[k] for k in ("abi", "model", "manifest_sha256")}
    if model in ("pi05", "groot"):
        from safetensors import safe_open
        with safe_open(str(checkpoint), framework="np") as f:
            check_values(f.metadata(), identity, checkpoint)
            used = {f"stat.{name}" for name in stat_keys}
            tensors = {k: f.get_tensor(k) for k in f.keys() if k.startswith("lora.") or k in used}
            need(any(k.startswith("head.") for k in f.keys()), f"absent action head {model}")
        keys = {f"lora.{name}.{end}" for name in updates for end in ("A", "B")}
        need(keys == {k for k in tensors if k.startswith("lora.")}, f"unmatched VLA factors {model}")
        pairs = {k: (tensors[f"lora.{k}.A"], tensors[f"lora.{k}.B"]) for k in updates}
        stats = {k: tensors[f"stat.{k}"] for k in stat_keys}
    else:
        import torch
        cp = torch.load(checkpoint, weights_only=True, map_location="cpu")
        check_values(cp, dict(**identity, rank=metrics["rank"], alpha=metrics["alpha"],
                              tasks=TASKS, channels=metrics["channels"], base_sha256=metrics["base_sha256"]),
                     checkpoint)
        state = {k: v.numpy() for k, v in cp["weights"].items()}
        keys = {f"{name}.{end}.weight" for name in updates for end in ("up", "down")}
        need(keys == {k for k in state if k.endswith((".up.weight", ".down.weight"))},
             f"unmatched adapter factors {model}")
        pairs = {k: (state[k+".down.weight"], state[k+".up.weight"]) for k in updates}
        stats = {k: cp["stats"][k].numpy() for k in stat_keys}
        base = hashlib.sha256()
        for key in sorted(set(state)-keys):
            base.update(key.replace(".base.", ".").encode())
            base.update(state[key].tobytes())
        need(base.hexdigest() == metrics["base_sha256"], f"changed frozen base {model}")
    need(all(np.array_equal(stats[k], levels[k]) for k in LEVELS), f"checkpoint levels {model}")
    obstacle_fit = dict(train_mean=float(stats["visual_mean"][9]), train_scale=float(stats["visual_scale"][9]))
    need(metrics["obstacle_size_fit"] == obstacle_fit, f"checkpoint size scaler {model}")
    for name, values in expected_stats.items():
        need(stats[name].shape == values.shape and np.allclose(stats[name], values, atol=3.e-6, rtol=1.e-5),
             f"normalization outside the 250 training episodes {model} {name}")
    for layer, (down, up) in pairs.items():
        norm = adapter_norm(down, up, metrics["rank"], metrics["alpha"])
        # Allow for GPU FP32/TF32 reductions used by the trainer.
        need(math.isclose(norm, updates[layer], rel_tol=.002), f"wrong LoRA norm {model} {layer}")


def servo(commands):
    """Independent rate- and acceleration-limited trajectory from policy commands."""
    lower = [.37, -.230, .216, 0., -1.58]
    upper = [.73, .230, .45, 1., 1.58]
    target = np.clip(np.asarray(commands, float), lower, upper)
    executed = np.empty((H+1, 5))
    executed[0] = [.407, -.015, .395, .085, 0.]
    velocity = np.zeros(3)

    def limited(vec, v):
        return vec * min(1., v / max(1.e-10, np.linalg.norm(vec)))

    for i, request in enumerate(target):
        error = request[:3] - executed[i, :3]
        distance = np.linalg.norm(error)
        rate = limited(error, min(.017, math.sqrt(.01*distance)))
        velocity += limited(rate - velocity, .006)
        if np.linalg.norm(velocity) > distance:
            velocity = error
        executed[i+1, :3] = executed[i, :3] + velocity
        width, yaw = executed[i, 3:]
        executed[i+1, 3] = width + min(.006, max(-.006, .085 + (.0255-.085)*request[3] - width))
        executed[i+1, 4] = yaw + min(.14, max(-.14, request[4] - yaw))
    return executed


def check_execution(raw, prediction, label):
    for name, shape in [("states", (H+1, 18)), ("joints", (H+1, 14)), ("yaw", (H+1,)),
                        ("pads", (H+1, 2, 7)), ("actions", (H, 5))]:
        check_array(raw[name], shape, f"{label} {name}")
    need(np.array_equal(raw["actions"], prediction), f"{label} substituted actions")
    motion = servo(prediction)
    need(np.allclose(raw["tcp"], motion[:, :3], atol=1e-8, rtol=0), f"{label} executed position")
    need(np.allclose(raw["gap"], motion[:, 3], atol=1e-7, rtol=0), f"{label} executed grip")
    need(np.allclose(raw["yaw"], motion[:, 4], atol=1e-7, rtol=0), f"{label} executed yaw")
    joints = raw["joints"][:, :6]
    rate = 20 * np.diff(joints, prepend=joints[[0]], axis=0)
    states = np.column_stack((joints, rate, (.085-raw["gap"])/(.085-.0255), raw["tcp"],
                              raw["yaw"], np.arange(H+1)/H))
    need(np.allclose(raw["states"], states, rtol=1e-6, atol=1e-7), f"{label} robot states")
    need(np.allclose(np.linalg.norm(raw["pads"][:, :, 3:], axis=2), 1., atol=.001, rtol=0),
         f"{label} pad orientations")


def check_height(raw, spec, label):
    z = np.asarray(raw["table_z"])
    check_array(z, (), "table_z")
    need(abs(float(z)-spec["table_z"]) <= 1.e-7, f"{label} trace table height")
    need(np.allclose(raw["part"][0, :2], spec["pick_xy"], atol=.0015, rtol=0),
         f"{label} object start position")
    need(abs(raw["part"][0, 2]-float(z)-.038) < .0015, f"{label} object above table")


def measured_score(spec, raw):
    """Translate only positions into the 200 mm datum of the corner scorer.

    Contact, force, rotation, linear velocity and angular velocity are unchanged.
    The servo must be audited separately in unshifted world coordinates.
    """
    check_height(raw, spec, spec["seed"])
    shifted = dict(raw)
    for k in ("part", "tcp"):
        values = np.array(raw[k], dtype=np.float64, copy=True)
        values[:,2] -= spec["table_z"]-.2
        shifted[k] = values
    return fixed_table_score(spec, shifted)


def check_trajectory(spec, row, raw, prediction, label):
    for key in ("pick_xy", "goal_xy"):
        need(np.array_equal(raw[key], spec[key]), f"{label} measured {key}")
    reset = digest(raw["pick_xy"], raw["goal_xy"], raw["states"][0], raw["part"][0], raw["contacts"][0])
    need(reset == row["reset_sha256"], f"{label} initial physics state")
    need(np.all(raw["post_n"] >= 0), f"{label} invalid force")
    if spec["obstacle"] is None:
        need(not raw["post_n"].any(), f"{label} force without obstacle")
    if spec["task"] not in ("color", "size"):
        need(not raw["other_contact"].any(), f"{label} wrong-bin sensor without bins")
    measured = measured_score(spec, raw)
    need(np.array_equal(raw["success_history"], measured.pop("success_history")), f"{label} success history")
    metrics = measured.pop("metrics")
    check_values(row["metrics"], metrics, label)
    check_values(row, measured, label)
    check_execution(raw, prediction, label)
    return dict(measured, metrics=metrics)


