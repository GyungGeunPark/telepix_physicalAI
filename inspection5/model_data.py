"""Inputs and labels for three assembly and two in-hand inspection tasks.

One camera target per task. The two target slots coincide to retain the
previous model architecture. All grip, height and signed yaw levels are
learned exclusively from the training split. Decoding has no task schedule.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from inspection5.spec import TASKS, MODELS, PROMPTS, LANGUAGE, PROTOCOL
from hard5.model_data import (
    H, STATE, ACTION, VISUAL, REL, LEVELS, LEVEL_CAPS, REFS, CHANNELS, FEATURES,
    SIZE, TRAIN_PER_TASK, VALIDATION_PER_TASK, TOKEN_LENGTH, CARRY_WINDOW,
    sha, load, dump, emit, require, seed_training, instructions_digest, tensor_digest,
    relative, fit_stats, size_normalization, normalize, decode, peak_metrics, size_probe,
    transfer_observation, check_tokens, persist_prediction, prediction_root,
)

ABI = f'isaac5-inspection-{LANGUAGE}-v1'


def check_language(instructions,tasks,*,hard):
    require(instructions.shape==tasks.shape and instructions.dtype.kind=='U','Malformed instruction list')
    seen={' '.join(value.lower().split()) for value in PROMPTS.values()}
    for task,text in zip(tasks,instructions,strict=True):
        normalized=' '.join(text.lower().split())
        require(bool(normalized) and '\x00' not in text, 'Empty instruction')
        require(any('가'<=c<='힣' for c in text)==(LANGUAGE=='ko'), 'Wrong instruction language')
        if hard:
            require(normalized not in seen,'Hard instruction occurred in the clean prompt set')
        else:
            require(text==PROMPTS[task],f'Not the trained instruction for {task}')


def verify_manifest(root, *, dry_run=False):
    root = Path(root).resolve()
    doc = load(root/'manifest.json')
    rows = doc['episodes']
    counts = Counter((r['split'], r['task']) for r in rows)
    expected = Counter({(k,t): n for k,n in [('train',TRAIN_PER_TASK), ('val',VALIDATION_PER_TASK)] for t in TASKS})
    if dry_run:
        require(set(counts) == set(expected) and min(counts.values()) >= 1, 'incomplete dry split')
    else:
        require(counts == expected, f'Expected {TRAIN_PER_TASK} train + {VALIDATION_PER_TASK} validation trials per task, got {counts}')
        require(doc.get('protocol',PROTOCOL)==PROTOCOL, 'Wrong dataset protocol')
        population = doc['variant']
        require(population == 'clean' and population == root.parent.name and
                all(r['variant']==population for r in rows), 'Mixed or misplaced demonstration condition')
        require(all(r['level']==0 and r['obstacle'] is None and r['table_offset_mm']==0 and
                    r['instruction']==PROMPTS[r['task']] for r in rows),'Non-clean training row')
    files = [(root/r['path']).resolve() for r in rows]
    require(len(set(files)) == len(rows) and all(f.is_relative_to(root) for f in files),
            'Duplicate episode or path outside run/data')
    require(len(set(int(r['seed']) for r in rows)) == len(rows), 'Repeated demonstration seed')
    require(all(r['success'] and r.get('steps',H) == H for r in rows), 'Incomplete demonstration')
    return rows


def check_observations(rgb, states, features, tasks, seeds, sensor_errors=None):
    n = len(tasks)
    require(tasks.shape == (n,) and set(tasks) <= set(TASKS), 'Unknown task')
    require(seeds.shape == (n,) and seeds.dtype.kind in 'iu' and len(np.unique(seeds)) == n,
            'Repeated observation seed')
    require(rgb.shape == (n,192,192,3) and rgb.dtype==np.uint8, 'Invalid overhead camera dimensions')
    require(states.shape == (n,STATE) and np.isfinite(states).all(), 'Initial robot state')
    require(features.shape == (n,VISUAL) and np.isfinite(features).all(), 'Invalid RGB measurements')
    # This channel is measured optically. Do not turn a false positive or a
    # missed distractor into ground truth or silently discard its observation.
    require(np.all(features[:,SIZE]>=0),'Invalid measured size')
    if sensor_errors is None:
        sensor_errors=np.full(n,'')
    require(sensor_errors.shape==(n,) and sensor_errors.dtype.kind=='U','Malformed sensor flags')
    require(np.array_equal(features[:,2:4],features[:,4:6]), 'Expected one measured target')


def dataset(root, *, dry_run=False):
    from bench_gr.data import _initial_frame
    root = Path(root).resolve()
    digest = sha(root/'manifest.json')
    rows = verify_manifest(root,dry_run=dry_run)

    def episode(r):
        path = (root/r['path']).resolve()
        require(sha(path)==r['sha256'], f'Episode digest mismatch {path}')
        # Read only the first image, its measured features and robot state.
        with np.load(path,allow_pickle=False) as z:
            s, y = z['states'], z['actions']
            require(s.shape==(H,STATE) and y.shape==(H,ACTION), f'Invalid horizon {path}')
            return _initial_frame(path),s[0],z['features'],y

    with ThreadPoolExecutor(max_workers=8) as pool:
        rgb,state,visual,commands = [np.stack(z) for z in zip(*pool.map(episode,rows),strict=True)]
    tasks = np.array([r['task'] for r in rows])
    seeds = np.array([int(r['seed']) for r in rows])
    check_observations(rgb,state,visual,tasks,seeds)
    require(np.isfinite(commands).all() and sha(root/'manifest.json')==digest, 'Training data changed')
    population = 'clean'
    instructions = np.array([r.get('instruction',PROMPTS[r['task']]) for r in rows])
    check_language(instructions,tasks,hard=False)
    mask = np.asarray([r['split']=='train' for r in rows])
    indices = np.array([TASKS.index(t) for t in tasks])
    return dict(rgb=rgb,states=state.astype('f'),features=visual.astype('f'),actions=commands.astype('f'),
                tasks=tasks,instructions=instructions,seeds=seeds,train=mask,indices=indices,manifest_sha256=digest,population=population)


def read_panel(path):
    # The model sees only the optical measurements, RGB, proprioception and
    # its assigned task encoding. World settings, truth and sensor diagnostics
    # never enter the network or modify its command stream.
    path=Path(path).resolve()
    world=path.parents[1].name
    require(world in ('easy','hard'),'Unsupported evaluation panel')
    with np.load(path,allow_pickle=False) as z:
        rgb,states,visual,tasks,seeds,instructions = [z[k] for k in
                ('rgb','states','features','tasks','seeds','instructions')]
        errors=z['sensor_errors'] if 'sensor_errors' in z else None
    tasks = tasks.astype(str)
    check_observations(rgb,states,visual,tasks,seeds,errors)
    check_language(instructions,tasks,hard=world=='hard')
    return dict(rgb=rgb,states=states.astype('f'),features=visual.astype('f'),instructions=instructions,
                tasks=tasks,seeds=seeds,indices=np.array([TASKS.index(t) for t in tasks]))


def check_inference(kind, path, out, output, info, panel, *, transfer):
    require(info['abi']==ABI and info['model']==kind and info['features']==FEATURES,
            'Incorrect checkpoint for these RGB inputs')
    run=Path(out).resolve().parents[1]
    root=prediction_root(run,kind,path,info['population'],transfer=transfer)
    require(Path(out).resolve()==run/'models'/kind and
            Path(output).resolve().parent==root/'eval'/kind,'Incorrect evaluation destination')
    check_language(panel['instructions'],panel['tasks'],hard=transfer)


def split_stats(data):
    return {split:{t:sorted(data['seeds'][mask & (data['tasks']==t)].tolist()) for t in TASKS}
            for split,mask in [('train',data['train']),('val',~data['train'])]}


def metrics(output, features, commands, stats, tasks):
    """Held-out command error, distinct from physical rollout PS and SR."""
    import torch
    pred,_ = decode(output,features,stats)
    before,_ = decode(output,features,stats,quantize=False)
    ref,_ = relative(commands,features)
    selected = output[..., :3].argmax(-1)
    delta = (pred-commands).abs()
    mm = torch.linalg.norm(delta[...,:3],dim=-1)*1000
    per_task = {}
    for i,t in enumerate(TASKS):
        subset = tasks==i
        if not subset.any():
            continue
        part = dict(n=int(subset.sum()),mean_tcp_mm=float(mm[subset].mean()))
        part.update(gripper_accuracy=float((delta[subset,:,3] < .5).float().mean()),
                    mean_abs_yaw_rad=float(delta[subset,:,4].mean()))
        per_task[t]=part
    return dict(**peak_metrics(pred,commands),
                mean_tcp_error_mm=float(mm.mean()),p95_tcp_mm=float(torch.quantile(mm.flatten(),.95)),
                pre_quantization_mean_tcp_error_mm=float((before[...,:3]-commands[...,:3]).norm(dim=-1).mean()*1000),
                normalized_mae=float((delta/delta.new_tensor([.03,.03,.05,1.,1.])).mean()),
                gripper_accuracy=float((delta[...,3] < .5).float().mean()),
                mean_abs_yaw_rad=float(delta[...,4].mean()),
                reference_accuracy=float((selected==ref).float().mean()),by_task=per_task)
