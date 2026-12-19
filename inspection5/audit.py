"""Independent CPU checks for English or Korean assembly and camera inspection.

Rebuild the two inspection tasks from PhysX records and the actual inspection
frames. Assembly, command decoding, LoRA checks and replay decoding share the
established physical conventions. No simulator, actor, runtime scorer or
privileged demonstration policy is loaded. Results include every rollout.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from dynamic5 import audit as independent
from dynamic5.audit import (H, LEVELS, CHANNELS, FEATURES, adapter_norm, check_array,
                            check_values, digest, need, read, sha)
from hard5 import independent as physical
from hard5.audit import (aligned_rgb, check_assets, check_forces, guards, level_summary,
                         light_check, motion, predictions, success_clock, summary, token_map,
                         totals, videos)
from inspection5 import measure
from inspection5.provenance import evidence, verify_source
from inspection5.spec import (cases, scene, split, EVALUATIONS, EVAL_LIGHT, LANGUAGE,
                              MODELS, PROMPTS, PROTOCOL, TASKS)

ROOT = Path(__file__).resolve().parents[1]
PANEL = tuple(cases(True))
TRAIN_CASES = tuple(cases())
LAYOUT = ("task", "seed", "pick_xy", "goal_xy", "targets", "class_id", "left_class", "direction")
CONDITIONS = ("easy", "hard")
VLA = ("pi05", "groot")
N = EVALUATIONS * len(TASKS)
ABI = f"isaac5-inspection-{LANGUAGE}-v1"
FACES = {"inspect": ("front",), "rotate": ("left", "front", "right")}
ANGLES = {"left": -90., "front": 0., "right": 90.}


def original_evidence(base):
    originals = read(base/"source/original.json")
    need(originals == evidence(), "Prior assembly evidence missing or modified")
    return originals


def inspect_frames(raw):
    need("inspection" in raw, "Inspection exposures are required")
    frames = raw["inspection"]
    check_array(frames, (36,256,256,3), "inspection frames", np.uint8)
    need(np.array_equal(raw["rgb_steps"], np.arange(0,H,4)), "Inspection timing")
    return frames


def exposure(rgb, position, rotation, face, camera):
    """Locate a particular 3-D face and measure the colored tag and black stripe."""
    normal = {"front":rotation[:,0], "left":rotation[:,1], "right":-rotation[:,1]}[face]
    marker = position + (.0132*normal - .018*rotation[:,2])
    ray = camera-marker
    if ray[0] <= 0 or normal@ray < .94*np.linalg.norm(ray):
        return None
    pixel = 127.5 + 128/math.tan(math.pi/18)*np.array([-ray[1],ray[2]])/ray[0]
    x,y = np.rint(pixel).astype(int)
    if min(x,y) < 19 or max(x,y) >= 237:
        return None
    patch = rgb[y-18:y+19,x-18:x+19].astype(np.float32)
    r,g,b = np.moveaxis(patch,-1,0)
    if face == "front":
        active = (r>95) & (g>85) & (r>1.8*b) & (g>1.65*b)
    elif face == "left":
        active = (g>85) & (g>1.65*np.maximum(r,b))
    else:
        active = (r>95) & (b>75) & (b>1.65*g) & (r>1.8*g)
    marker_pixels = int(np.count_nonzero(active))
    stripe_pixels = int(np.all(patch[11:26,15:22]<75, axis=2).sum())
    if (marker_pixels < 320 or stripe_pixels < 30 or active[11:26,7:15].sum() < 55
            or active[11:26,22:30].sum() < 55):
        return None
    return dict(face=face, pixel_xy=pixel.tolist(), marker_pixels=marker_pixels, stripe_pixels=stripe_pixels)


def inspection_score(spec, raw):
    """Independent first-passage and sliding-window calculation on 20 Hz telemetry."""
    frames = inspect_frames(raw)
    for key,tail in (("part",(13,)),("contacts",(3,)),("post_n",()),("other_contact",())):
        check_array(raw[key],(H+1,*tail),key)
    need(np.isin(raw["contacts"],[0,1]).all() and not raw["contacts"][:,2].any()
         and not raw["other_contact"].any(),"Contact bits")
    physical.check_height(raw,spec,spec["seed"])
    part = np.asarray(raw["part"], dtype=np.float64)
    quat = part[:,3:7]
    norm = np.linalg.norm(quat,axis=1)
    need(np.max(np.abs(norm-1))<=.001,"Non-unit part orientation")
    w,x,y,z = (quat/norm[:,None]).T
    axes = np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],axis=1).reshape(-1,3,3)
    tilt = np.rad2deg(np.arccos(axes[:,2,2].clip(-1,1)))
    angle = np.rad2deg(np.arctan2(axes[:,1,0],axes[:,0,0]))
    floor = float(spec["table_z"])
    gx,gy = spec["goal_xy"]
    shift = np.array([gx-.566, gy-.084, floor-.200])
    camera = np.array([.960,.084,.323])
    local = part[:,:3]-shift
    horizontal = np.linalg.norm(part[:,:2]-[gx,gy],axis=1)*1000
    vertical = np.abs(local[:,2]-.341)*1000
    bottom = local[:,2]-np.abs(axes[:,2,:])@[.013,.013,.038]
    lift = 1000*(bottom-.200)
    held = raw["contacts"][:,:2].all(axis=1)
    still = (np.linalg.norm(part[:,7:10],axis=1)<.015) & (np.linalg.norm(part[:,10:],axis=1)<.35)
    aligned = held & (horizontal<=12) & (tilt<=10) & (vertical<=12)
    faces = FACES[spec["task"]]
    stages = ["grasp","lift","alignment",*faces,"stable"]
    events, views = {}, []
    cursor = 1
    for name, allowed in zip(stages[:3], (held,held & (lift>=55),aligned),strict=True):
        hits = np.flatnonzero(allowed[cursor:])
        if not hits.size:
            break
        cursor += int(hits[0])
        events[name] = cursor
    valid = np.zeros(H+1,bool)
    if "alignment" in events:
        for face in faces:
            good = aligned & still & (np.abs(angle-ANGLES[face])<=10)
            for step in range(4,H,4):
                if step-2 < cursor or not good[step-2:step+1].all():
                    continue
                view = exposure(frames[step//4],local[step],axes[step],face,camera)
                if view is None:
                    continue
                events[face] = step
                views.append(dict(**view, step=step, yaw_deg=float(angle[step])))
                cursor = step+1
                break
            else:
                break
        if len(views)==len(faces):
            valid[cursor-1:] = good[cursor-1:]
    history = np.zeros(H,bool)
    history[7:] = np.lib.stride_tricks.sliding_window_view(valid[1:],8).all(axis=1)
    won = bool(history[-1])
    if won:
        events["stable"] = H
    first = int(history.argmax())+1 if history.any() else None
    hits = np.flatnonzero(raw["post_n"]>1.e-5)
    metrics = dict(lateral_error_mm=float(horizontal[-1]),height_error_mm=float(vertical[-1]),
                   camera_xyz_m=(camera+shift).tolist(),
                   tilt_deg=float(tilt[-1]),part_yaw_deg=float(angle[-1]),
                   max_lift_mm=float(lift[1:][held[1:]].max(initial=0.)),two_pad_grasp="grasp" in events,
                   holding=bool(held[-1]),still=bool(still[-1]),views=views,required_views=len(faces),
                   stable_ticks=H-int(np.flatnonzero(~valid)[-1]))
    return dict(steps=H, stages=stages, events=events, success=won, first_success_step=first,
                ps=100.*len(events)/len(stages), reason="success" if won else "missing_"+stages[len(events)],
                obstacle_contact=bool(hits.size), first_obstacle_step=int(hits[0]) if hits.size else None,
                post_peak_n=float(raw["post_n"].max()), metrics=metrics, success_history=history)


def compare_views(saved, measured, label):
    need(len(saved)==len(measured), f"Missing inspection image {label}")
    for actual, expected in zip(saved,measured,strict=True):
        check_values(actual,{k:v for k,v in expected.items() if k!="pixel_xy"},label)
        need(np.asarray(actual["pixel_xy"]).shape==(2,) and
             np.allclose(actual["pixel_xy"],expected["pixel_xy"],atol=1.e-7,rtol=0),
             f"Inspection projection {label}")


def check_trajectory(spec, row, raw, prediction, label):
    if spec["task"] not in FACES:
        return physical.check_trajectory(spec,row,raw,prediction,label)
    for key in ("pick_xy","goal_xy"):
        need(np.array_equal(raw[key],spec[key]), f"Incorrect {key} {label}")
    reset = digest(raw["pick_xy"],raw["goal_xy"],raw["states"][0],raw["part"][0],raw["contacts"][0])
    need(reset==row["reset_sha256"] and not row.get("physics_only"), f"Reset or missing images {label}")
    physical.check_execution(raw,prediction,label)
    measured = inspection_score(spec,raw)
    need(np.array_equal(raw["success_history"],measured.pop("success_history")), f"History {label}")
    actual = row["metrics"]
    metrics = measured.pop("metrics")
    compare_views(actual["views"],metrics["views"],label)
    check_values(actual,{k:v for k,v in metrics.items() if k!="views"},label)
    check_values(row,measured,label)
    return dict(measured,metrics=metrics)


def source_signature(base):
    index = base / "source/SHA256.json"
    files = read(index)
    required = {f"inspection5/{name}.py" for name in
                ("spec", "physics", "worker", "scene", "score", "measure", "rollouts")}
    required.update(("dynamic5/spec.py","hard5/spec.py","ko5/prompts.py",
                     "runs/isaac_probe/assets/inspect.usdc", "runs/isaac_probe/assets/inspect.json"))
    need(required.issubset(files), "Missing acquisition code")
    from inspection5.rollouts import acquisition_files
    return verify_source(index, acquisition_files())


def check_layout(row, hard):
    t, seed = row["task"], row["seed"]
    expected = scene(t, seed, hard)
    check_values(row, expected, f"Scene {t}/{seed}")
    text = row["instruction"]
    need(text and any("가" <= c <= "힣" for c in text) == (LANGUAGE=="ko"), "Instruction language")
    need(len(row["targets"]) == 1 and row["targets"][0] == row["goal_xy"], "Target reference")
    light_check(row["lighting"])
    delta = row["table_offset_mm"]
    need(abs(delta) <= 30 and math.isclose(row["table_z"], .2+delta/1000, abs_tol=1.e-8),
         "Wrong table offset")
    if hard:
        text = " ".join(row["instruction"].lower().split())
        known = {" ".join(p.lower().split()) for p in PROMPTS.values()}
        need(text and text not in known and row["instruction_id"] > 0, "Hard instruction leakage")
        need(delta != 0 and row["lighting"] != EVAL_LIGHT and row["texture"]["id"] != "oak_veneer_01",
             "Missing Hard randomization")
    else:
        check_values(row, dict(table_offset_mm=0., instruction=PROMPTS[t], instruction_id=0,
                               lighting=EVAL_LIGHT), "Clean/Easy environment")
        need(row["texture"]["id"] == "oak_veneer_01", "Clean/Easy material")
    guards(row, hard)


def check_pairs(easy, hard):
    need(len(easy) == len(hard) == N and Counter(t for t, _ in PANEL) ==
         {t:EVALUATIONS for t in TASKS}, "Evaluation task counts")
    for a, b, (t, seed) in zip(easy, hard, PANEL, strict=True):
        check_values(a, dict(task=t, seed=seed), "Easy schedule")
        check_values(b, {k:a[k] for k in LAYOUT}, "Matched Easy/Hard scene")
        need(split(seed) == "eval", "Invalid evaluation seed")
    for t in TASKS:
        group = [r for r in hard if r["task"] == t]
        strata = [math.floor((r["table_offset_mm"]+30)*EVALUATIONS/60) for r in group]
        need(sorted(strata) == list(range(EVALUATIONS)), f"Unbalanced Hard table heights {t}")
        counts = Counter(r["instruction"] for r in group)
        need(len(counts) == min(20, EVALUATIONS) and max(counts.values())-min(counts.values()) <= 1,
             f"Hard prompts {t}")
        need(Counter(r["instruction_id"] for r in group) == {i:5 for i in range(1,21)},
             f"Prompt schedule {t}")
    sentences = [PROMPTS[t] for t in TASKS] + list({r["instruction"] for r in hard})
    need(len(set(sentences))==105,"Duplicate or missing instructions")
    for key in ("lighting", "texture"):
        need(len({json.dumps(r[key], sort_keys=True) for r in hard}) == N, f"Repeated Hard {key}")


def demo(run, row):
    """Validate provenance and training tensors without reclassifying demos."""
    t, s = row["task"], row["seed"]
    path = independent._path(run/"data", row, "path", f"{t}/{s}.npz")
    need(row["sha256"] == sha(path), f"Demonstration digest {path}")
    with np.load(path, allow_pickle=False) as z:
        state, observed, actions = z["states"], z["features"], z["actions"]
        check_array(state, (H, 18), "demo states")
        check_array(observed, (len(FEATURES),), "demo measurements")
        check_array(actions, (H, 5), "demo targets")
        check_array(z["terminal_state"], (18,), "demo final state")
        need(all(np.array_equal(z[k], row[k]) for k in ("pick_xy", "goal_xy")), f"Demo layout {path}")
        im = aligned_rgb(z, row)
        luma = round(float(np.mean(im.astype(float)@[.2126,.7152,.0722])),5)
        check_values(row,dict(rgb_luma_mean=luma),path)
        need(digest(im) == row["image_sha256"] and np.array_equal(measure.features(im, t), observed),
             f"Demonstration feature source {path}")
        need(digest(actions) == row["actions_sha256"], f"Demo action hash {path}")
        check_forces(z, row["level"])
        if t in FACES:
            inspect_frames(z)
    return state[0], observed, actions


def panel(run):
    path = run / "eval/inputs.npz"
    with np.load(path, allow_pickle=False) as z:
        x = dict(z)
    fields = {"rgb", "states", "features", "tasks", "seeds", "lighting", "instructions",
              "scenes", "sensor_errors"}
    need(set(x) == fields, "Panel field allowlist")
    need(tuple(zip(x["tasks"], x["seeds"], strict=True)) == PANEL, "Panel order")
    check_array(x["rgb"], (N, 192, 192, 3), "panel images", np.uint8)
    check_array(x["states"], (N, 18), "panel states")
    check_array(x["features"], (N, len(FEATURES)), "panel observations", np.float32)
    resets = path.with_suffix(".resets.json")
    fingerprints = read(resets)
    need(set(fingerprints) == {str(s) for _, s in PANEL}, "Incomplete evaluation reset list")
    specs = [json.loads(str(q)) for q in x["scenes"]]
    need(len(specs) == N and all(x[k].shape == (N,) for k in ("lighting", "instructions", "sensor_errors")),
         "Incomplete panel metadata")
    for i, (t, seed) in enumerate(PANEL):
        spec = specs[i]
        check_values(spec, dict(task=t, seed=seed), "Panel identity")
        check_layout(spec, run.name == "hard")
        need(json.loads(str(x["lighting"][i])) == spec["lighting"] and
             x["instructions"][i] == spec["instruction"], "Panel lighting or instruction")
        with np.load(path.parent/"resets"/f"{seed}.npz", allow_pickle=False) as original:
            need(str(original["fp"]) == fingerprints[str(seed)] and
                 json.loads(str(original["scene"])) == spec and
                 np.array_equal(original["rgb"], x["rgb"][i]) and
                 np.array_equal(original["state"], x["states"][i]), f"Panel reset changed {seed}")
        values, error = measure.observe(x["rgb"][i], t)
        need(np.array_equal(values, x["features"][i]) and error == x["sensor_errors"][i],
             f"Image measurements or error status {seed}")
    x.update(sha=sha(path), reset_sha=sha(resets), reset=fingerprints, specs=specs)
    return x


def training_data(run, source, test, pool):
    manifest = run / "data/manifest.json"
    stored = sha(manifest)
    doc = read(manifest)
    check_values(doc, dict(protocol=PROTOCOL, variant="clean", hz=20, frames=H,
                           per_task=55, training_per_task=50, validation_per_task=5,
                           counts={t:55 for t in TASKS}, source_sha256=source,
                           layout_randomization=["object_xy","target_xy"]), manifest)
    check_values(doc["renderer"], dict(engine="Isaac Lab", physics="PhysX", shader="RTX", spp=16,
                                       path_depth=8, observation=[192,192], video=[1440,272],
                                       view_names=["left","right","wrist"], fps=5), "camera setup")
    rows = doc["episodes"]
    need(tuple((r["task"],r["seed"]) for r in rows) == TRAIN_CASES, "Training panel changed")
    for r in rows:
        check_layout(r, False)
        check_values(r, dict(slot=r["seed"], split=split(r["seed"]), variant="clean",
                             success=True, steps=H), "Training split")
    for field in ("seed", "pick_xy", "goal_xy", "targets"):
        items = [json.dumps(r[field]) for r in rows + test["specs"]]
        need(len(set(items)) == len(rows)+N, f"Duplicate or leaked field {field}")
    need(len({r["sha256"] for r in rows}) == 275, "Duplicate training file")
    seeds = {s: {t: sorted(r["seed"] for r in rows if r["task"]==t and r["split"]==s)
                 for t in TASKS} for s in ("train","val")}
    need(all(len(v)==50 for v in seeds["train"].values()) and all(len(v)==5 for v in seeds["val"].values()),
         "Training denominators")
    state, measured, targets = [np.stack(samples) for samples in
                                zip(*pool.map(lambda r: demo(run,r), rows), strict=True)]
    mask = np.array([r["split"] == "train" for r in rows])
    stats = independent.normalizers(state[mask], measured[mask], targets[mask])
    levels = independent.command_levels(targets[mask,:,2:])
    need(np.array_equal(levels["yaw_levels"],np.asarray([-np.pi/2,0.,np.pi/2],np.float32)) and
         np.array_equal(levels["grip_levels"],[0.,1.]), "Signed inspection yaw or grasp levels")
    validation_carries = Counter(str(round(float(v)*1000)) for v in targets[~mask,49,2])
    info = dict(normalization={k:v.tolist() for k,v in stats.items()},
                command_levels={k:v.tolist() for k,v in levels.items()},
                training=250, validation=25, eval=N, overlap=0)
    need(stored == sha(manifest), "Manifest changed")
    return dict(rows=rows, sha=stored, seeds=seeds, stats=stats, levels=levels,
                split=info, validation_carries=validation_carries)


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


def checkpoint(run, model, data):
    folder = run/"models"/model
    metrics = read(folder/"RESULT.json")
    training = read(folder/"training.json")
    record = read(folder/"receipt.json")
    source = run/"source"/f"training_{model}"/"SHA256.json"
    hashes = read(source)
    engine = "vla" if model in VLA else "chunks"
    essential = {"inspection5/model_data.py","inspection5/policies.py","inspection5/spec.py",
                 "hard5/model_data.py","hard5/spec.py","ko5/prompts.py",
                 f"inspection5/{engine}.py", f"hard5/{engine}.py"}
    need(essential.issubset(hashes),
         "Missing training source")
    for key in ("inspection5/spec.py","hard5/spec.py","ko5/prompts.py"):
        need(hashes[key] == sha(run.parent/"source"/key), "Prompt and task registry changed")
    for key, expected in hashes.items():
        archived = (source.parent/key).resolve(strict=True)
        need(archived.is_relative_to(source.parent.resolve()) and sha(archived)==expected,
             f"Changed training source {key}")
    vla = model in ("pi05","groot")
    weight = folder/("model.safetensors" if vla else "model.pt")
    update = metrics["lora_delta_norms"]
    need(update and all(math.isfinite(x) and x>0 for x in update.values()), "Missing LoRA updates")
    identity = dict(model=model, abi=ABI, population=run.name, features=FEATURES, train=250,
                    manifest_sha256=data["sha"], checkpoint_sha256=sha(weight), adapter="LoRA",
                    rank=16 if vla else 8, alpha=32 if vla else 16, checkpoint_reload_passed=True,
                    optimizer_steps=900 if vla else 2380, batch_size=32 if vla else 256)
    check_values(metrics, dict(**identity, seeds=data["seeds"], validation_count=25, horizon=H,
                               channels=CHANNELS), folder)
    delta = metrics["lora_ablation_max_action_delta"]
    need(math.isfinite(delta) and delta > 0., "LoRA ablation unchanged")
    check_values(training, dict(**identity, language=LANGUAGE, validation=25, checkpoint=weight.name, container="ust",
                               nonzero_lora_updates=len(update), source_sha256=sha(source),
                               metrics_sha256=sha(folder/"RESULT.json"), validation_metrics=metrics["validation"],
                               lora_ablation_max_action_delta=delta, obstacle_size_fit=metrics["obstacle_size_fit"],
                               command_levels=metrics["command_levels"], size_probe=metrics["size_probe"]), folder)
    check_values(record, dict(**training, variant=run.name), folder)
    start, end = record["request_unix"], record["registered_unix"]
    need(0 < start < end and math.isfinite(end), "Training timeline")
    for k in LEVELS:
        need(np.array_equal(np.array(training["command_levels"][k],dtype=np.float32), data["levels"][k]),
             f"Command quantization differs from training targets {model}/{k}")
    val = metrics["validation"]
    need({k:v["n"] for k,v in val["by_task"].items()}=={k:5 for k in TASKS},
         f"Validation by task {model}")
    for key in ("gripper_accuracy","mean_abs_yaw_rad"):
        values = [v[key] for v in val["by_task"].values()]
        need(all(0 <= x <= (1 if key=="gripper_accuracy" else math.pi+.0001) for x in values)
             and math.isclose(math.fsum(values)/5, val[key], abs_tol=1.e-5), f"Validation {model} {key}")
    need({k:v["n"] for k,v in val["peak_z_by_demo_mm"].items()} == data["validation_carries"],
         "Validation carry distribution")
    language = {}
    if vla:
        training_tokens = folder/"training_language.npz"
        token_sha = sha(training_tokens)
        check_values(metrics, dict(prompts=PROMPTS, min_train_visits=115, max_train_visits=116,
                                   training_language_sha256=token_sha), folder)
        check_values(training, dict(training_language_sha256=token_sha), folder)
        with np.load(training_tokens, allow_pickle=False) as z:
            for key in ("task","seed","instruction"):
                need(np.array_equal(z[key+"s"], [r[key] for r in data["rows"]]), f"Training {key} order")
            need(z["train"].dtype == bool and
                 np.array_equal(z["train"], [r["split"]=="train" for r in data["rows"]]),
                 "Training language split")
            language = dict(training_language_sha256=token_sha, trained_tokens=token_map(z))
        names = dict(pi05="lerobot/pi05_base", groot="nvidia/GR00T-N1.7-3B")
        need(metrics["foundation"]["model"]==names[model] and metrics["min_train_visits"]>0 and
             metrics["validation_draws"]==0 and metrics["training_draws"]==32*900,
             f"VLA foundation or sampling {model}")
    else:
        check_values(metrics, dict(epochs=140, chunk=16, stride=8, windows=250*17), "Training windows")
        for phase, n in (("base",112),("lora",28)):
            check_values(metrics[phase], dict(epochs=n, steps=17*n), phase)
    check_adapter(weight, metrics, data["levels"], data["stats"])
    return dict(**identity, source_sha256=sha(source), metrics_sha256=training["metrics_sha256"],
                lora_updates=len(update), lora_ablation_max_action_delta=delta, obstacle_size_fit=metrics["obstacle_size_fit"],
                request_unix=start, registered_unix=end, **language)


def trial(run, model, test, receipt, index, row, command):
    t, s = PANEL[index]
    spec = test["specs"][index]
    label = f"{run.name}/{model}/{t}/{s}"
    check_values(row, spec, label)
    check_values(row, dict(variant=run.name, model=model, training_variant="clean", evaluation_variant=run.name,
                           sensor_error=str(test["sensor_errors"][index]),
                           checkpoint_sha256=receipt["checkpoint_sha256"], input_sha256=test["sha"],
                           actions_sha256=digest(command), image_sha256=digest(test["rgb"][index]),
                           reset_sha256=test["reset"][str(s)]), label)
    path = independent._path(run, row, "trace", f"eval/{model}/traces/{s}.npz")
    need(sha(path)==row["trace_sha256"] and row["video_sha256"], f"Missing or changed evidence {path}")
    with np.load(path, allow_pickle=False) as z:
        raw = dict(z)
    im = aligned_rgb(raw,row)
    mae = float(np.abs(im.astype(np.int16) - test["rgb"][index]).mean())
    luma = round(float(np.mean(test["rgb"][index].astype(float)@[.2126,.7152,.0722])),5)
    check_values(row, dict(rerender_sha256=digest(im), reset_rgb_mae=mae, rgb_luma_mean=luma), label)
    need(np.array_equal(raw["states"][0],test["states"][index]), f"Initial robot state {label}")
    peaks = check_forces(raw, spec["level"])
    measured = check_trajectory(spec,row,raw,command,label)
    duration = success_clock(row, measured)
    speed = motion(raw, measured)
    inspection = {}
    if t in FACES:
        m = measured["metrics"]
        inspection = dict(inspection_sha256=digest(raw["inspection"]), views=m["views"],
                          required_views=m["required_views"], captured_views=len(m["views"]))
    return dict(seed=s, level=spec["level"], **inspection, completion_s=duration, post_peaks_n=peaks,
                table_offset_mm=spec["table_offset_mm"], sensor_error=row["sensor_error"], **speed,
                trace_sha256=row["trace_sha256"], video_sha256=row["video_sha256"],
                **{k:measured[k] for k in ("success","first_success_step","ps","reason","obstacle_contact")})


def scheduled_rows(entries, task, index):
    start = EVALUATIONS*index
    expected = PANEL[start:start+EVALUATIONS]
    need(tuple((r["task"], r["seed"]) for r in entries) == expected and
         len(expected) == EVALUATIONS and expected[0][0] == task,
         f"Missing, duplicated or reordered policy rollouts for {task}")


def inspection_videos(run, jobs, pool):
    """The separate inspection MP4 is never a replacement for the scoring images."""
    import cv2

    def check(job):
        name,row = job
        relative = f"video/inspection/{name}/{row['task']}/{row['seed']}.mp4"
        path = independent._path(run,row,"inspection_video",relative)
        value = sha(path)
        need(value==row["inspection_video_sha256"],f"Changed inspection video {relative}")
        stream = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
        try:
            need(stream.isOpened() and stream.get(cv2.CAP_PROP_FPS)==5, f"Camera timing {relative}")
            for step in range(36):
                ok,frame = stream.read()
                need(ok and frame.shape==(256,256,3), f"Camera frame {step} {relative}")
            need(not stream.read()[0], f"Extra camera frames {relative}")
        finally:
            stream.release()
        return relative,value

    expected = [job for job in jobs if job[1]["task"] in FACES]
    streams = dict(pool.map(check, expected))
    need(len(streams)==len(expected),"Duplicate camera replay")
    return streams


def verify_variant(run, source, test, data, trained_models, pool):
    provenance = dict(training_variant="clean", evaluation_variant=run.name)
    models, results, ledgers = {}, {}, {}
    combined, movies = [], []
    for model in MODELS:
        commands, policy, rec = predictions(run,model,data,test,trained_models[model])
        models[model] = rec
        results[model] = {}
        tasks, jobs = {}, []
        for i,task in enumerate(TASKS):
            path = run/"eval"/model/(task+".json")
            doc = read(path)
            check_values(doc, dict(model=model, variant=run.name, task=task, source_sha256=source,
                                   policy=policy, **provenance), path)
            ledgers[str(path.relative_to(run))] = sha(path)
            entries = doc["rows"]
            scheduled_rows(entries, task, i)
            for j,row in enumerate(entries):
                jobs.append((EVALUATIONS*i+j,row))
                movies.append((model,row))
            tasks[task] = doc
        checked = list(pool.map(lambda job: trial(run,model,test,rec,job[0],job[1],commands[job[0]]), jobs))
        for i,task in enumerate(TASKS):
            rows = checked[EVALUATIONS*i:EVALUATIONS*(i+1)]
            actual = summary(rows)
            check_values(tasks[task], {k:actual[k] for k in ("n","successes","sr","ps")}, f"{model}/{task}")
            results[model][task] = dict(**actual,levels=level_summary(rows),rows=rows)
            if task in FACES:
                results[model][task].update(captured_views=sum(r["captured_views"] for r in rows),
                                            required_views=sum(r["required_views"] for r in rows))
            combined.extend(rows)
    need(len(combined)==len(MODELS)*N, "Per-condition denominator")
    streams = videos(run,movies,pool)
    cameras = inspection_videos(run,movies,pool)
    need(len(cameras)==800, "Expected 800 inspection policy replays per condition")
    stats = dict(**summary(combined), demonstrations=0, training=0, validation=0, scenes=N,
                 models=len(MODELS), reused_models=len(MODELS), evaluations=len(combined),
                 sensor_errors=sum(bool(r["sensor_error"]) for r in combined),
                 action_steps=len(combined)*H, videos=len(streams), decoded_frames=len(streams)*36)
    stats.update(inspection_videos=len(cameras),inspection_decoded_frames=len(cameras)*36,
                 all_videos=len(streams)+len(cameras))
    return dict(**provenance, stats=stats, inspection_video_sha256=cameras, split=data["split"], levels=level_summary(combined),
                models=models, results=results, manifest_sha256=data["sha"], source_sha256=source,
                panel_sha256=test["sha"], resets_sha256=test["reset_sha"], ledger_sha256=ledgers,
                panel_measurement=digest(test["features"]), video_sha256=streams)


def verify(base):
    """Read the sealed run without launching a simulator or loading any actor."""
    base = Path(base).resolve(strict=True)
    source = source_signature(base)
    need(base.name == "isaac_20261219_inspection5_"+LANGUAGE, "Wrong language or experiment directory")
    need(tuple(TASKS)==("fit","stack","panel","inspect","rotate") and
         set(MODELS)=={"act","diffusion","pi05","groot"} and EVALUATIONS==100, "Wrong protocol")
    originals = original_evidence(base)
    with ThreadPoolExecutor(max_workers=min(8,len(os.sched_getaffinity(0)))) as pool:
        panels = {v:panel(base/v) for v in CONDITIONS}
        check_pairs(panels["easy"]["specs"], panels["hard"]["specs"])
        data = training_data(base/"clean",source,panels["easy"],pool)
        assets = check_assets(data["rows"]+[r for p in panels.values() for r in p["specs"]])
        models = {m:checkpoint(base/"clean",m,data) for m in MODELS}
        timeline = sorted((r["request_unix"],r["registered_unix"]) for r in models.values())
        need(all(a[1] <= b[0] for a,b in zip(timeline,timeline[1:])), "Overlapping training times")
        demo_videos = videos(base/"clean",[("demo",r) for r in data["rows"]],pool)
        cameras = inspection_videos(base/"clean",[("demo",r) for r in data["rows"]],pool)
        need(len(cameras)==110,"Inspection demonstration replay count")
        variants = {v:verify_variant(base/v,source,panels[v],data,models,pool) for v in CONDITIONS}
    for v,test in panels.items():
        need(sha(base/v/"eval/inputs.npz")==test["sha"] and
             sha(base/v/"eval/inputs.resets.json")==test["reset_sha"], "Panel changed during audit")
    need(sha(base/"clean/data/manifest.json")==data["sha"], "Training manifest changed during audit")
    stats = totals(variants, len(demo_videos))
    need(stats["evaluations"]==4000 and stats["videos"]==4275 and
         all(v["stats"]["evaluations"]==2000 for v in variants.values()), "Coverage")
    count = len(cameras)+sum(v["stats"]["inspection_videos"] for v in variants.values())
    stats.update(inspection_videos=count, inspection_decoded_frames=count*36, all_videos=stats["videos"]+count)
    result = dict(status="pass",language=LANGUAGE,protocol=PROTOCOL,stats=stats,totals=stats,matched_evaluation_pairs=N,split=data["split"],
                  demo_inspection_video_sha256=cameras,
                  manifest_sha256=data["sha"], demo_video_sha256=demo_videos, texture_sha256=assets,
                  original_manifests=originals, source_sha256=source, auditor_sha256=sha(Path(__file__)),
                  shared_checks_sha256=sha(Path(independent.__file__)),
                  physical_checks_sha256=sha(Path(physical.__file__)), variants=variants)
    json.dumps(result, allow_nan=False)
    return result
