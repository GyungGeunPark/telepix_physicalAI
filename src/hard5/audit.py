"""Shared numerical and physical checks used by the inspection audit."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from dynamic5 import audit as independent
from dynamic5.audit import H, MODELS, TASKS, check_array, check_values, digest, need, read, sha
from hard5 import independent as physical
from hard5.spec import EVALUATIONS
ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("easy", "hard")
VLA = ("pi05", "groot")
N = EVALUATIONS * len(TASKS)


def light_check(rig):
    """Source X/Y above the tabletop, source Z above the arm, centre-ray angles."""
    target = np.asarray(rig["target_xyz_m"], float)
    check_array(target, (3,), "lighting target")
    need(np.array_equal(target,[.555,0.,.2]) and rig["kelvin"] == 5700 and
         4600 <= rig["wb_kelvin"] <= 6600, "Calibration or WB")
    scale = rig["brightness_scale"]
    need(math.isfinite(scale) and .75 <= scale <= 1.25 and rig["dome"] == round(750 * scale), "Brightness scale")
    for name, lo, hi, base, distance, elevation in (
        ("key", 1.84, 1.98, 4100., 1.28, 51.), ("fill", 2.20, 2.34, 1950., 1.23, 47.),
    ):
        pos = np.asarray(rig[f"{name}_xyz_m"], float)
        check_array(pos, (3,), f"{name} position")
        need(.30 <= pos[0] <= .81 and abs(pos[1]) <= .255 and lo <= pos[2] <= hi, f"{name} footprint or Z")
        dx, dy, dz = pos - target
        incidence = math.degrees(math.atan2(math.hypot(dx, dy), dz))
        for k, expected in (("incidence", incidence), ("reflection", incidence),
                            ("elevation", 90-incidence), ("azimuth", math.degrees(math.atan2(dy, dx)))):
            need(math.isclose(rig[f"{name}_{k}_deg"], expected, abs_tol=1.e-6), f"{name} {k}")
        # Direct-light proxy only. The renderer owns material, shadow and bounce effects.
        ray = math.sqrt(dx*dx + dy*dy + dz*dz)
        at_table = base * math.sin(math.radians(elevation)) / distance**2
        expected = at_table * scale * ray**3 / dz
        need(abs(rig[name]-expected) <= .500001, f"{name} intensity")


def guards(spec, hard):
    level, obstacle = spec["level"], spec["obstacle"]
    if not hard:
        need(level == 0 and obstacle is None, "Unexpected clutter in Clean/Easy scene")
        return []
    need(obstacle is not None and level in (1, 2, 3) and
         len(obstacle["posts"]) == obstacle["count"] == level, "Invalid clutter count")
    boxes = [(np.array(pt), np.array([.058, .054])) for pt in [spec["pick_xy"], *spec["targets"]]]
    sizes = {"case": ([44,32,34], [68,53,73]), "pack": ([30,29,52], [48,45,104]),
             "block": ([35,28,24], [58,56,69])}
    for post in obstacle["posts"]:
        center, half = (np.asarray(post[k], float) for k in ("center", "half"))
        check_array(center, (3,), "prop centre")
        check_array(half, (3,), "prop half-extents")
        need(post["kind"] in sizes, "Unknown prop material")
        lo, hi = sizes[post["kind"]]
        dims = np.array([post[x+"_mm"] for x in ("width", "depth", "height")])
        need(np.all((dims >= lo) & (dims <= hi)) and np.allclose(half*2000, dims, rtol=0, atol=1.e-7),
             "Prop dimensions")
        need(math.isclose(center[2]-half[2], spec["table_z"], abs_tol=1.e-8), "Prop base height")
        xy, radius = center[:2], half[:2]
        need(np.all(xy-radius >= [.345, -.215]) and np.all(xy+radius <= [.762, .210]), "Prop off table")
        for p, extents in boxes:
            need((np.abs(xy-p) >= radius+extents+.015-1.e-9).any(), "Invalid clearance")
        boxes.append((xy, radius))
    return obstacle["posts"]


def check_assets(rows):
    paths = {}
    for row in rows:
        for prefix in ("", "roughness_"):
            item = row["texture"]
            name, value = item[prefix+"path"], item[prefix+"sha256"]
            need(paths.setdefault(name, value) == value, "Multiple hashes for table texture")
    root = (ROOT/"assets").resolve()
    for name, value in paths.items():
        asset = (root/name).resolve(strict=True)
        need(asset.is_relative_to(root) and sha(asset) == value, f"Changed table texture {name}")
    return paths


def check_forces(raw, count):
    peak = raw["post_n"]
    check_array(peak, (H+1,), "obstacle peak")
    forces = raw["post_forces_n"]
    check_array(forces, (H+1, count), "individual guard forces")
    need((forces >= 0).all() and np.array_equal(peak, forces.max(axis=1, initial=0.)),
         "Individual guard force and peak mismatch")
    return forces.max(axis=0).tolist()


def aligned_rgb(raw, row):
    rgb = raw["rgb"]
    check_array(rgb, (36, 192, 192, 3), "episode RGB", np.uint8)
    need(np.array_equal(raw["rgb_steps"], np.arange(0, H, 4)), "RGB timeline")
    need(json.loads(str(raw["lighting"])) == row["lighting"], "Trace lighting metadata")
    return rgb[0]


def token_map(z):
    """Use only active token IDs. Catch missing, collapsed or substituted instructions."""
    n = len(z["instructions"])
    ids, mask = z["token_ids"], z["token_mask"]
    check_array(ids, (n,128), "token ids", np.int64)
    check_array(mask, (n,128), "token mask", np.bool_)
    need((ids >= 0).all() and mask.any(axis=1).all(), "Missing language tokens")
    out = {}
    for text, row, active in zip(z["instructions"], ids, mask, strict=True):
        # The initial robot state and image token grid are fixed across resets.
        sign = digest(row[active])
        need(out.setdefault(str(text), sign) == sign, "Tokenization changed for one instruction")
    need(len(set(out.values())) == len(out), "Different prompts have identical token sequences")
    return out


def check_normalized_size(test, z, rec, record):
    raw = test["features"][:,9]
    size = z["obstacle_size_normalized"]
    check_array(size, (N,), "normalized size", np.float32)
    fit = rec["obstacle_size_fit"]
    expected = (raw-np.float32(fit["train_mean"]))/np.float32(fit["train_scale"])
    need(np.allclose(size, expected, rtol=1.e-6, atol=1.e-6), "Hard feature re-fit or clipped")
    check_values(record["obstacle_size_rgb"], dict(**fit, clipped=False,
                 raw_range=[float(raw.min()), float(raw.max())],
                 normalized_range=[float(size.min()), float(size.max())],
                 outside_training_count=int(np.count_nonzero(raw))), "Hard feature receipt")


def predictions(run, model, data, test, rec):
    folder = run/"eval"/model
    file = folder/"predictions.npz"
    record = read(folder/"policy.json")
    hard = run.name == "hard"
    vla = model in VLA
    language = {}
    with np.load(file, allow_pickle=False) as z:
        for key in ("tasks", "seeds", "instructions"):
            need(np.array_equal(z[key], test[key]), f"Prediction panel order {key}")
        need(str(z["checkpoint_sha256"]) == rec["checkpoint_sha256"] and
             str(z["input_sha256"]) == test["sha"], "Wrong checkpoint or input in predictions")
        actions, raw = z["actions"], z["raw_relative"]
        need(("obstacle_size_normalized" in z) == hard, "Unexpected size receipt")
        if hard:
            check_normalized_size(test, z, rec, record)
        for key in ("token_ids", "token_mask"):
            need((key in z) == vla, f"Unexpected {key}")
            if vla:
                language[key+"_sha256"] = digest(z[key])
        if vla:
            tokens = token_map(z)
            if hard:
                need(set(tokens.values()).isdisjoint(rec["trained_tokens"].values()),
                     "Hard instruction token leakage")
            else:
                need(tokens == rec["trained_tokens"], "Easy instruction tokens differ from training")
    check_array(raw, (N,H,8), "relative output", np.float32)
    check_array(actions, (N,H,5), "predicted actions", np.float32)
    texts = json.dumps(test["instructions"].tolist(), ensure_ascii=False, separators=(",",":"))
    text_sha = hashlib.sha256(texts.encode()).hexdigest()
    check_values(record, dict(model=model, input_sha256=test["sha"], checkpoint_sha256=rec["checkpoint_sha256"],
                              source_sha256=rec["source_sha256"], output_sha256=sha(file),
                              actions_sha256=digest(actions), transfer=hard, training_variant="clean",
                              evaluation_variant=run.name, manifest_sha256=data["sha"],
                              normalization="clean_checkpoint", instruction_mode="tokenizer" if vla else "task_id",
                              instructions_sha256=text_sha, **language), folder)
    diff = np.abs(actions - independent.decoded(raw,test["features"],data["levels"]))
    need(diff.max() <= 1.e-7, "Predicted command decoding mismatch")
    return actions, record, dict(**rec, training_variant="clean", evaluation_variant=run.name,
                                 panel_sha256=test["sha"], predictions_sha256=record["output_sha256"],
                                 actions_sha256=record["actions_sha256"], instructions_sha256=text_sha,
                                 max_decoding_difference=float(diff.max()), **language)


def success_clock(row, physical):
    """Physical time of the first confirmed eight-tick hold, for final successes only."""
    elapsed = physical["first_success_step"]/20 if physical["success"] else None
    check_values(row, dict(completion_s=elapsed), "Completion time")
    return elapsed


def motion(raw, measured):
    if not measured["success"]:
        return dict(tcp_distance_mm=None, tcp_mean_mm_s=None, tcp_peak_mm_s=None, sustained_completion_s=None)
    end = measured["first_success_step"]
    track = raw["tcp"][:end+1]
    distances = [math.dist(a,b)*1000. for a,b in zip(track[:-1],track[1:],strict=True)]
    duration = end/20
    ticks = measured["metrics"]["stable_ticks"]
    sustained = (H-ticks+8)/20
    need(duration <= sustained <= H/20, "Inconsistent stable interval")
    return dict(tcp_distance_mm=math.fsum(distances), tcp_mean_mm_s=math.fsum(distances)/duration,
                tcp_peak_mm_s=20*max(distances), sustained_completion_s=sustained)


def summary(rows):
    out = independent.summarize(rows)
    times = [r["completion_s"] for r in rows if r["success"]]
    need(len(times)==out["successes"] and all(0 < t <= H/20 for t in times), "Completion sample count")
    return dict(**out, failures=out["n"]-out["successes"], timed=len(times), completion_s=math.fsum(times)/len(times) if times else None,
                median_s=float(np.median(times)) if times else None)


def level_summary(rows):
    return {str(k):summary([r for r in rows if r["level"]==k]) for k in sorted({r["level"] for r in rows})}


def videos(run, jobs, pool):
    streams = dict(pool.map(lambda job:independent.video_digest(run,job), jobs))
    need(len(streams) == len(jobs), "Duplicate video paths")
    return streams


def totals(variants, demos):
    stats = {k:sum(v["stats"][k] for v in variants.values()) for k in
             ("evaluations", "successes", "failures", "timed", "sensor_errors", "action_steps",
              "scenes", "videos", "decoded_frames")}
    need(set(variants) == set(CONDITIONS) and stats["evaluations"] ==
         stats["successes"]+stats["failures"] == 2*len(MODELS)*N and
         stats["successes"] == stats["timed"], "Incomplete policy denominators")
    need(variants["easy"]["panel_sha256"] != variants["hard"]["panel_sha256"], "Shared raw panels")
    for m in MODELS:
        easy, hard = (variants[v]["models"][m] for v in CONDITIONS)
        for key in ("checkpoint_sha256", "source_sha256", "manifest_sha256"):
            need(easy[key] == hard[key], f"Different Clean model or data for {m}")
        need(easy["predictions_sha256"] != hard["predictions_sha256"], "Predictions reused")
    stats.update(models=len(MODELS), demonstrations=demos, training=250, validation=25)
    stats["videos"] += demos
    stats["decoded_frames"] += 36*demos
    return stats
