"""Input contract, RGB-relative imitation targets and command decoding.

All three XY pairs, the three attributes and the obstacle measurement come
from the same first image.
Only the expert COMMANDS supervise the reference choice. No class, correct bin,
ground-truth position, post descriptor or generator seed enters a network.
"""
from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter

import numpy as np

TASKS = ('fit', 'stack', 'panel', 'color', 'size')
MODELS = ('act', 'diffusion', 'pi05', 'groot')
PROMPTS = dict(
    fit='Turn the keyed part a quarter turn and fit it into the matching slot. Release the part.',
    stack='Place the top part squarely onto the matching base part. Release the part.',
    panel='Seat the solar panel in the CubeSat chassis between the guides. Release the panel.',
    color='Sort the part by color into the bin with the matching color marker. Release the part.',
    size='Sort the part by size into the bin with the matching size marker. Release the part.',
)
H, STATE, ACTION, VISUAL, REL = 144, 18, 5, 10, 8
LEVELS = ('z_levels','grip_levels','yaw_levels')
LEVEL_CAPS = dict(z_levels=16,grip_levels=8,yaw_levels=8)
# Existing left/right names mean the first/second measured slot. With bins
# arranged vertically they are the lower/upper Y slot respectively.
REFS = ['part','target_left','target_right']
CHANNELS = [*REFS, 'dx_m', 'dy_m', 'z_m', 'grip', 'yaw_rad']
FEATURES = ['part_x','part_y','left_x','left_y','right_x','right_y',
            'part_attribute','left_attribute','right_attribute','obstacle_size_rgb']
SIZE = FEATURES.index('obstacle_size_rgb')
ABI = 'isaac5-clean50-hard-v1'
TRAIN_PER_TASK, VALIDATION_PER_TASK = 50, 5
TOKEN_LENGTH = 128


def instructions_digest(texts):
    payload=json.dumps(list(map(str,texts)),ensure_ascii=False,separators=(',',':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def tensor_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def check_language(instructions,tasks,*,hard):
    require(instructions.shape==tasks.shape and instructions.dtype.kind=='U','Malformed instruction list')
    seen={' '.join(value.lower().split()) for value in PROMPTS.values()}
    for task,text in zip(tasks,instructions,strict=True):
        normalized=' '.join(text.lower().split())
        require(bool(normalized) and '\x00' not in text, 'Empty instruction')
        if hard:
            require(normalized not in seen,'Hard instruction occurred in the clean prompt set')
        else:
            require(text==PROMPTS[task],f'Not the trained instruction for {task}')



def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def load(path):
    return json.loads(Path(path).read_bytes())


def dump(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(values, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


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
    single = ~np.isin(tasks, ('color','size'))
    require(np.all(features[single,2:4] == features[single,4:6]), 'Expected one assembly target')
    # Determine the axis only from the measured separation, not the motion
    # direction or the scene descriptor. Allow small cross-axis pixel errors.
    pair = features[~single,4:6] - features[~single,2:4]
    major = np.where(abs(pair[:,0])>=abs(pair[:,1]),pair[:,0],pair[:,1])
    require(np.all((major>0) | (sensor_errors[~single]!='')), 'Expected spatially ordered bins')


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


def prediction_root(run, model, inputs, training, *, transfer):
    """Both environments use the same frozen clean model and separate outputs."""
    require(type(transfer) is bool and model in MODELS,'Invalid prediction request')
    run = Path(run).resolve()
    target = run.parent/('hard' if transfer else 'easy')
    folder = target/'eval'/model
    require(run.name==training=='clean' and Path(inputs).resolve()==target/'eval/inputs.npz'
            and folder.resolve()==folder,'Wrong checkpoint, panel or evaluation folder')
    return target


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


def seed_training(seed):
    """Fixed model RNGs, independent of demonstration and evaluation scene IDs."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def emit(**kwargs):
    print(json.dumps(kwargs,ensure_ascii=False,allow_nan=False),flush=True)


def relative(actions, features):
    """Nearest measured 2-D anchor for each individual demonstration command."""
    import torch
    xy = actions[..., :2]
    candidates = features[:, :6].reshape(len(features), 3, 2)
    distances = (xy[:, :, None] - candidates[:, None]).square().sum(-1)
    ref = distances.argmin(-1)
    selected = torch.gather(candidates, 1, ref[..., None].expand(-1,-1,2))
    return ref,torch.cat((xy-selected, actions[..., 2:]),dim=-1)


def fit_stats(states, features, commands, train):
    """Only the training split contributes to normalization and actuator levels."""
    import torch
    s,f,c = (z[train] for z in (states,features,commands))
    _,r = relative(c,f)
    stats={}
    for key, a, floor in [('state',s,.01), ('visual',f,.005), ('action',c,.002),
                          ('control',r,[.006,.006,.04,.5,.5])]:
        x = a.reshape(-1,a.shape[-1])
        stats[key+'_mean'] = x.mean(0)
        sigma = x.std(0,unbiased=False)
        stats[key+'_scale'] = sigma.maximum(x.new_tensor(floor))
        if key=='visual' and sigma[SIZE]==0:
            # Fix the scale at fit time, never on an inference panel. The clean
            # size channel is always zero. Its unit scale keeps new measured
            # sizes in their original units instead of amplifying them 200x.
            stats['visual_scale'][SIZE] = 1.
    for j,name in enumerate(LEVELS,start=2):
        levels = c[...,j].unique(sorted=True)
        # Height has up to five distinct carries in addition to approach,
        # grasp and per-task seats. Derive every value from demonstrations.
        stats[name] = levels if len(levels)<=LEVEL_CAPS[name] else levels[:0]
    return stats


def size_normalization(stats):
    return dict(train_mean=float(stats['visual_mean'][SIZE]),train_scale=float(stats['visual_scale'][SIZE]))


def normalize(raw, key, stats):
    return (raw-stats[key+'_mean'])/stats[key+'_scale']


def decode(output, features, stats, *, quantize=True):
    """The network picks the member of the three measured XY pairs at each tick."""
    import torch
    idx = output[..., :3].argmax(-1)
    candidates = features[:, :6].reshape(len(features),3,2)
    anchor = torch.gather(candidates,1,idx[..., None].expand(-1,-1,2))
    reg = output[...,3:] * stats['control_scale'] + stats['control_mean']
    commands = torch.cat((anchor+reg[..., :2], reg[..., 2:]), dim=-1)
    if quantize:
        for j,name in enumerate(LEVELS,start=2):
            levels = stats[name]
            if levels.numel():
                commands[...,j] = levels[(commands[...,j,None]-levels).abs().argmin(-1)]
    return commands, torch.cat((output[..., :3], reg),dim=-1)


# For post-hoc validation only. The learner and action decoder have no
# access to this timing window, height classes or task-dependent schedules.
CARRY_WINDOW = slice(49,87)


def peak_metrics(predictions, commands):
    """Peak command error, without any generator-specific level labels."""
    ticks = predictions[:,CARRY_WINDOW,2]
    expected = commands[:,CARRY_WINDOW,2]
    actual = ticks.amax(dim=1)
    target = expected.amax(dim=1)
    delta = (actual-target).abs()
    correct = delta<1.e-6
    groups = {}
    for peak in target.unique(sorted=True):
        keep = peak==target
        groups[str(round(float(peak)*1000))] = dict(
            n=int(keep.sum()),exact=int(correct[keep].sum()),
            mean_predicted_mm=float(actual[keep].mean()*1000))
    return dict(carry_window=[CARRY_WINDOW.start,CARRY_WINDOW.stop],
                carry_all_exact=int(((ticks-expected).abs()<1.e-6).all(dim=1).sum()),
                peak_z_exact=int(correct.sum()),peak_z_mae_mm=float(delta.mean()*1000),
                peak_z_by_demo_mm=groups)


def size_probe(output, features, stats, tasks, predict):
    """Validation only. Reverse measured size ranks within each task.

    Raw camera pixels, instructions, robot state, target landmarks and any
    diffusion random draws stay fixed. This probes sensitivity to the scalar,
    not the total effect of rendering a different physical obstacle.
    """
    import torch
    swapped = features.clone()
    for task in tasks.unique():
        idx = torch.where(tasks==task)[0]
        order = idx[features[idx,SIZE].argsort(stable=True)]
        swapped[order,SIZE] = features[order.flip(0),SIZE]
    mask = swapped[:,SIZE]!=features[:,SIZE]
    row = dict(compared=int(mask.sum()),peak_changed=0,mean_abs_peak_change_mm=None,
               carry_window=[CARRY_WINDOW.start,CARRY_WINDOW.stop],
               method='reverse obstacle_size_rgb rank within held-out task, keep original RGB')
    if mask.any():
        before = decode(output,features,stats)[0][mask,CARRY_WINDOW,2].amax(1)
        after = decode(predict(swapped),swapped,stats)[0][mask,CARRY_WINDOW,2].amax(1)
        delta = (before-after).abs()
        row.update(peak_changed=int((delta>1.e-6).sum()),mean_abs_peak_change_mm=float(delta.mean()*1000))
    return row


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
        if t in ('color','size'):
            expected = ref[subset]
            dest = expected!=0
            # The expert's commanded anchor is used only for this metric.
            side = selected[subset]
            part['destination_ticks'] = int(dest.sum())
            part['correct_bin_ticks'] = int(((side==expected)&dest).sum())
            part['final_bin_correct'] = int(((side[:,-1]==expected[:,-1])&(expected[:,-1]!=0)).sum())
        per_task[t]=part
    return dict(**peak_metrics(pred,commands),
                mean_tcp_error_mm=float(mm.mean()),p95_tcp_mm=float(torch.quantile(mm.flatten(),.95)),
                pre_quantization_mean_tcp_error_mm=float((before[...,:3]-commands[...,:3]).norm(dim=-1).mean()*1000),
                normalized_mae=float((delta/delta.new_tensor([.03,.03,.05,1.,1.])).mean()),
                gripper_accuracy=float((delta[...,3] < .5).float().mean()),
                mean_abs_yaw_rad=float(delta[...,4].mean()),
                reference_accuracy=float((selected==ref).float().mean()),by_task=per_task)


def transfer_observation(features, stats):
    """Record the actual normalized obstacle signal from the frozen clean checkpoint."""
    import torch
    measured = normalize(features,'visual',stats)[:,SIZE]
    require(torch.isfinite(measured).all(),'Nonfinite normalized visual measurement')
    return measured.detach().cpu().numpy()


def check_tokens(tokens,n):
    ids,mask=tokens
    require(ids.shape==mask.shape==(n,TOKEN_LENGTH) and ids.dtype==np.int64 and mask.dtype==bool,
            'Malformed language receipt')
    require(mask.any(axis=1).all() and (ids>=0).all(),'Empty or negative token IDs')


def persist_prediction(path, inputs, checkpoint_sha, panel, actions, raw, *, transfer_size=None,tokens=None):
    require(actions.shape==(len(panel['tasks']),H,ACTION) and raw.shape==(len(actions),H,REL),
            'Wrong output dimensions')
    require(np.isfinite(actions).all() and np.isfinite(raw).all(),'Nonfinite prediction')
    extra = {} if transfer_size is None else {'obstacle_size_normalized':transfer_size}
    if tokens is not None:
        check_tokens(tokens,len(actions))
        extra.update(token_ids=tokens[0],token_mask=tokens[1])
    with path.open('xb') as f:
        np.savez_compressed(f,actions=actions.astype('f'),raw_relative=raw.astype('f'),**extra,
                           seeds=panel['seeds'],tasks=panel['tasks'],instructions=panel['instructions'],
                           input_sha256=sha(inputs),checkpoint_sha256=checkpoint_sha)
