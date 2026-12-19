"""Read only images from t=0 for observation. Labels are whole action sequences."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


INSTRUCTIONS = {
    "peg": "pick up the red peg and insert it upright into the blue socket then release it",
    "fit": "turn the keyed part into alignment and fit it into the matching blue slot then release it",
    "inspect": "hold the part in front of the inspection camera and present its front face",
    "rotate": "rotate the part at the inspection station to show the left front and right faces",
}
TASKS = tuple(INSTRUCTIONS)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(cond, message):
    if not cond:
        raise ValueError(message)


def _initial_frame(path):
    # Only decompress the prefix of larger collection recordings.
    with zipfile.ZipFile(path) as arc, arc.open("rgb.npy") as f:
        version = np.lib.format.read_magic(f)
        read = {(1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = read(f)
        check(shape in ((36, 192, 192, 3), (144, 192, 192, 3)) and dtype == np.uint8,
              f"Expected RGB [T,H,W,3] in {path}")
        if not fortran:
            pixel_count = int(np.prod(shape[1:]))
            return np.frombuffer(f.read(pixel_count), np.uint8).reshape(shape[1:])
    with np.load(path, allow_pickle=False) as a:
        return a["rgb"][0]


def read_train(root):
    root = Path(root).resolve()
    manifest = root / "manifest.json"
    digest = sha256(manifest)
    rows = json.loads(manifest.read_bytes())["episodes"]
    check(len(rows) == 600 and all(r["success"] for r in rows), "Need 600 completed demonstrations")
    keys = [(r["task"], int(r["seed"])) for r in rows]
    check(len(set(keys)) == len(keys), "Repeated task/seed in demonstration set")
    splits = np.array([r["split"] for r in rows])
    check(set(splits) == {"train", "val"}, "Expected train and val episodes only")
    task_index = np.array([TASKS.index(r["task"]) for r in rows], dtype=np.int64)
    for part, count in (("train", 135), ("val", 15)):
        check(np.all(np.bincount(task_index[splits == part], minlength=4) == count),
              f"Expected {count} demonstrations per task in {part}")
    paths = [(root / r["path"]).resolve() for r in rows]
    check(all(p.is_relative_to(root) for p in paths) and len(set(paths)) == len(rows),
          "Invalid demonstration path or duplicated episode")

    def read(path, row):
        check(sha256(path) == row["sha256"], f"Demonstration digest mismatch: {path}")
        with np.load(path, allow_pickle=False) as a:
            return _initial_frame(path), a["states"][0], a["features"], a["actions"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rgb, state, xy, acts = (np.stack(v) for v in zip(*pool.map(read, paths, rows)))
    verify(rgb, state, xy, [k[0] for k in keys])
    check(acts.shape == (len(rows), 144, 5) and np.isfinite(acts).all(), "Invalid actions")
    check(digest == sha256(manifest), "Training manifest changed")
    return dict(rgb=rgb, states=state.astype(np.float32), features=xy.astype(np.float32),
                actions=acts.astype(np.float32), task_index=task_index, tasks=[k[0] for k in keys],
                split=splits, manifest_sha256=digest,
                seeds=np.array([k[1] for k in keys], dtype=np.int64))


def verify(rgb, states, features, tasks):
    n = len(tasks)
    check(n and set(tasks) <= set(TASKS), "Unexpected task")
    check(rgb.shape == (n, 192, 192, 3) and rgb.dtype == np.uint8,
          "RGB input must be uint8 NHWC")
    check(states.shape == (n, 18) and np.isfinite(states).all(), "Invalid robot state")
    check(features.shape == (n, 4) and np.isfinite(features).all(), "Invalid vision features")


def read_panel(path):
    with np.load(path, allow_pickle=False) as a:
        rgb, states, xy, tasks = a["rgb"], a["states"], a["features"], a["tasks"].astype(str)
        seeds = a["seeds"]
    verify(rgb, states, xy, tasks)
    check(tasks.shape == (len(tasks),) and seeds.shape == tasks.shape
          and seeds.dtype.kind in "iu" and len(set(zip(tasks, seeds))) == len(tasks),
          "Invalid or repeated evaluation seeds")
    return dict(rgb=rgb, states=states.astype(np.float32), features=xy.astype(np.float32),
                tasks=tasks.tolist(), seeds=seeds.astype(np.int64))
