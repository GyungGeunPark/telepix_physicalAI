"""Five-task ACT and clean-target diffusion heads on overlapping command chunks."""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import bench_policies as base
from hard5.model_data import (
    ABI, CHANNELS, FEATURES, H, STATE, TASKS, VISUAL, REL, LEVELS,
    dataset, decode, dump, emit, fit_stats, load, metrics, normalize, persist_prediction,
    read_panel, relative, require, sha, split_stats, size_probe, seed_training,
    check_inference, size_normalization, transfer_observation,
)

BATCH, STRIDE, CHUNK = base.BATCH, base.STRIDE, base.CHUNK
RANK, ALPHA = base.RANK, base.ALPHA
SEED = 7301
ADAPTED = ('visual.0','visual.2','hidden','readout')


def network(kind,device):
    # Retain the original CVAE and denoiser. The candidate set now has three
    # members, so both the visual encoder and the action projections are new.
    net = base.MODELS[kind](H,STATE)
    net.task = nn.Embedding(len(TASKS),base.WIDTH)
    net.visual = nn.Sequential(nn.Linear(VISUAL,base.WIDTH), nn.SiLU(), nn.Linear(base.WIDTH,base.WIDTH))
    net.readout = nn.Linear(base.WIDTH,REL)
    if kind=='act':
        net.action = nn.Linear(REL,base.WIDTH)
    else:
        net.noisy_action = nn.Linear(REL,base.WIDTH)
    return net.to(device)


def adapt(net):
    net.requires_grad_(False)
    modules = {}
    for name in ADAPTED:
        parent,_,field = name.rpartition('.')
        layer = base._LoRA(net.get_submodule(name))
        setattr(net.get_submodule(parent),field,layer)
        modules[name] = layer
    return modules


@contextmanager
def without_lora(modules):
    """Temporarily remove the learned update without mutating the saved policy."""
    with torch.no_grad():
        saved = [(mod.up.weight,mod.up.weight.clone()) for mod in modules.values()]
        try:
            for weight,_ in saved:
                weight.zero_()
            yield
        finally:
            for weight,original in saved:
                weight.copy_(original)


def observations(tasks,features,states,ticks,stats):
    n = len(ticks)
    return (tasks.repeat_interleave(n), normalize(features,'visual',stats).repeat_interleave(n,0),
            normalize(states,'state',stats).repeat_interleave(n,0), ticks.repeat(len(tasks),1))


def objective(kind,net,obs,target):
    if kind=='act':
        pred,kl = net(obs,target)
        reg = F.smooth_l1_loss(pred,target,beta=.025)+.25*F.mse_loss(pred,target)+base.KL_WEIGHT*kl
    else:
        step = torch.randint(base.DIFFUSION_STEPS,(len(target),),device=target.device)
        alpha = net.alpha_bar[step,None,None]
        noisy = alpha.sqrt()*target+(1-alpha).sqrt()*torch.randn_like(target)
        pred = net(obs,noisy,step)
        reg = F.mse_loss(pred,target)
    # The categorical term is trained on command-derived anchor labels only.
    ce = F.cross_entropy(pred[...,:3].flatten(0,1)*3,target[...,:3].argmax(-1).flatten())
    return reg + .1*ce


def sample(kind,net,obs,gen):
    if kind=='act':
        return net.sample(obs,gen)
    device = obs[0].device
    noisy = torch.randn((len(obs[0]),CHUNK,REL),generator=gen,device=device)
    grid = np.linspace(base.DIFFUSION_STEPS-1,0,base.DDIM_STEPS).round().astype(int)
    for i,t in enumerate(grid):
        level = torch.full((len(noisy),),int(t),device=device,dtype=torch.long)
        pred = net(obs,noisy,level)
        if i+1<len(grid):
            a,an = net.alpha_bar[int(t)],net.alpha_bar[int(grid[i+1])]
            noise = (noisy-a.sqrt()*pred)/(1-a).sqrt()
            noisy = an.sqrt()*pred+(1-an).sqrt()*noise
    return pred


@torch.no_grad()
def plan(kind,net,stats,tasks,features,states):
    # Fixed DDIM noise stream, independent of scene generation seeds.
    net.eval()
    ticks = base._ticks(H,features.device)
    gen = torch.Generator(device=features.device).manual_seed(SEED)
    obs = observations(tasks,features,states,ticks,stats)
    chunks = torch.cat([sample(kind,net,group,gen) for group in zip(*(x.split(BATCH) for x in obs))])
    full = chunks.new_zeros((len(tasks),H,REL))
    full.index_add_(1,ticks.flatten(),chunks.reshape(len(tasks),-1,REL))
    return full/torch.bincount(ticks.flatten(),minlength=H)[None,:,None]


def optimize(kind,model,stats,training,holdout,phase,epochs):
    lr = .0018 if phase=='base' else .0008
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)
    n = len(training[0])
    total = epochs*math.ceil(n/BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,total,eta_min=2e-5)
    tasks,features,states,labels = holdout
    best,history = None,[]
    for epoch in range(1,epochs+1):
        model.train()
        loss_total = features.new_zeros(())
        for ids in torch.randperm(n,device=features.device).split(BATCH):
            *obs,labels_batch = [x[ids] for x in training]
            opt.zero_grad(set_to_none=True)
            loss = objective(kind,model,obs,labels_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            loss_total += loss.detach()*len(ids)
        if epoch==1 or epoch%max(1,epochs//10)==0 or epoch==epochs:
            pred = plan(kind,model,stats,tasks,features,states)
            val = metrics(pred,features,labels,stats,tasks)
            record = dict(epoch=epoch,loss=float(loss_total/n),validation=val)
            history.append(record)
            if best is None or val['normalized_mae']<best['validation']['normalized_mae']:
                best = record
                weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            emit(model=kind,phase=phase,step=epoch,total=epochs,loss=record['loss'],
                 val_tcp_mm=val['mean_tcp_error_mm'],val_ref=val['reference_accuracy'])
    model.load_state_dict(weights,strict=True)
    return dict(epochs=epochs,steps=total,lr=lr,trainable=sum(x.numel() for x in params),
                best_epoch=best['epoch'],history=history,best_validation=best['validation'])


def restore(kind,path,device):
    data = torch.load(path,map_location='cpu',weights_only=True)
    require((data['abi'],data['model'],data['tasks'],data['channels'])==(ABI,kind,TASKS,CHANNELS),'ACT/DP ABI')
    require((data['rank'],data['alpha'])==(RANK,ALPHA),'ACT/DP LoRA scaling changed')
    net = network(kind,device)
    modules = adapt(net)
    net.load_state_dict(data['weights'],strict=True)
    norms = [module.delta_norm() for module in modules.values()]
    require(all(math.isfinite(v) and v>0 for v in norms),'Inactive ACT/DP LoRA checkpoint')
    require(base._base_digest(net)==data['base_sha256'],'Backbone hash changed')
    return net.eval().requires_grad_(False),{k:v.to(device) for k,v in data['stats'].items()}


def train(kind,root,out,device,*,epochs=140,dry_run=False):
    start = time.monotonic()
    require(epochs>=2,'At least one base epoch and one LoRA epoch are required')
    seed_training(SEED)
    data = dataset(root,dry_run=dry_run)
    tasks,features,states,y,mask = [torch.as_tensor(data[k],device=device) for k in
                                  ('indices','features','states','actions','train')]
    stats = fit_stats(states,features,y,mask)
    train_tasks,train_f,train_states,train_y = [z[mask] for z in (tasks,features,states,y)]
    holdout = tuple(z[~mask] for z in (tasks,features,states,y))
    ticks = base._ticks(H,device)
    reference,regression = relative(train_y,train_f)
    coded = torch.cat((2.*F.one_hot(reference,3).float()-1., normalize(regression,'control',stats)),dim=-1)
    windows = (*observations(train_tasks,train_f,train_states,ticks,stats),
               coded[:,ticks].reshape(-1,CHUNK,REL))
    model = network(kind,device)
    adapter_epochs = max(1,round(epochs*.2))
    first = optimize(kind,model,stats,windows,holdout,'base',epochs-adapter_epochs)
    digest = base._base_digest(model)
    modules = adapt(model)
    lora = optimize(kind,model,stats,windows,holdout,'lora',adapter_epochs)
    require(base._base_digest(model)==digest,'LoRA changed frozen backbone')
    updates = {name:mod.delta_norm() for name,mod in modules.items()}
    require(all(math.isfinite(v) and v>0 for v in updates.values()),'LoRA update missing')
    path = out/'model.pt'
    torch.save(dict(abi=ABI,model=kind,tasks=TASKS,channels=CHANNELS,rank=RANK,alpha=ALPHA,
                    weights=base._to_device(model.state_dict(),'cpu'),stats=base._to_device(stats,'cpu'),
                    base_sha256=digest,manifest_sha256=data['manifest_sha256']),path)
    check,normalizer = restore(kind,path,device)
    pred = plan(kind,model,stats,*holdout[:3])
    reread = plan(kind,check,normalizer,*holdout[:3])
    torch.testing.assert_close(pred,reread,rtol=1e-5,atol=1e-6)
    probe = size_probe(reread,holdout[1],normalizer,holdout[0],
                       lambda f:plan(kind,check,normalizer,holdout[0],f,holdout[2]))
    # Quantify the contribution of the low-rank stage on the held-out commands.
    with without_lora(modules):
        without = plan(kind,model,stats,*holdout[:3])
    changes = (decode(pred,holdout[1],stats)[0]-decode(without,holdout[1],stats)[0]).abs().max()
    require(float(changes)>0,'No observed change after disabling LoRA')
    info = dict(abi=ABI,model=kind,device=str(device),seed=SEED,train=int(mask.sum()),
                validation_count=int((~mask).sum()),seeds=split_stats(data),features=FEATURES,channels=CHANNELS,
                population=data['population'],size_probe=probe,obstacle_size_fit=size_normalization(stats),
                manifest_sha256=data['manifest_sha256'],checkpoint_sha256=sha(path),base_sha256=digest,
                checkpoint_reload_passed=True,checkpoint_reload_max_abs=float((pred-reread).abs().max()),
                lora_ablation_max_action_delta=float(changes),base=first,lora=lora,lora_delta_norms=updates,
                optimizer_steps=first['steps']+lora['steps'],epochs=epochs,windows=len(windows[0]),
                validation=lora['best_validation'],command_levels={k:stats[k].tolist() for k in LEVELS},
                adapter='LoRA',rank=RANK,alpha=ALPHA,batch_size=BATCH,horizon=H,chunk=CHUNK,stride=STRIDE,
                objective='CVAE regression + KL + 0.1 CE' if kind=='act' else 'x0 MSE + 0.1 CE',
                optimizer='AdamW cosine',weight_decay=1e-4,gradient_clip=1.,eta_min=2e-5,
                inference='first-view RGB measurements, task, initial robot state, open-loop 144 commands',
                architecture=(dict(latent=base.LATENT,kl=base.KL_WEIGHT) if kind=='act' else
                              dict(noise_steps=base.DIFFUSION_STEPS,ddim_steps=base.DDIM_STEPS)),
                elapsed_s=time.monotonic()-start)
    dump(out/'RESULT.json', info)


def predict(kind,path,out,output,device,*,transfer=False):
    panel = read_panel(path)
    checkpoint = out/'model.pt'
    info = load(out/'RESULT.json')
    check_inference(kind,path,out,output,info,panel,transfer=transfer)
    require(sha(checkpoint)==info['checkpoint_sha256'],'Changed model')
    net,stats = restore(kind,checkpoint,device)
    tasks,features,states = [torch.as_tensor(panel[k],device=device) for k in ('indices','features','states')]
    size = transfer_observation(features,stats) if transfer else None
    pred,raw = decode(plan(kind,net,stats,tasks,features,states),features,stats)
    persist_prediction(output,path,info['checkpoint_sha256'],panel,pred.cpu().numpy(),raw.cpu().numpy(),
                       transfer_size=size)

