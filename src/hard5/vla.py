"""LoRA fine-tuning of the native π0.5 expert and GR00T N1.7 DiT.

The foundation-specific code uses the same pinned modules as the earlier
workcell. Independent action heads learn three-way landmark selection from
the demonstration commands. The native velocity objective is auxiliary.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import time
from PIL import Image
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

from hard5.model_data import (
    ABI, CHANNELS, FEATURES, H, REL, VISUAL, LEVELS, PROMPTS,
    dataset, decode, dump, emit, fit_stats, load, metrics, normalize, persist_prediction,
    read_panel, relative, require, sha, split_stats, size_probe, seed_training,
    check_inference, size_normalization, transfer_observation, check_tokens, TOKEN_LENGTH,
)

RANK, ALPHA, BATCH = 16,32,32
SEEDS = {'pi05':615, 'groot':61215}


class Head(nn.Module):
    def __init__(self,channels,pack):
        super().__init__()
        n = H//pack
        self.local = nn.Sequential(nn.LayerNorm(channels),nn.Linear(channels,160),nn.GELU(),nn.LayerNorm(160))
        self.time = nn.Parameter(torch.randn(1,n,96))
        self.visual = nn.Sequential(nn.Linear(VISUAL,64),nn.SiLU(),nn.Linear(64,48))
        self.decoder = nn.Sequential(nn.Linear(160*2+96+48,256),nn.GELU(),
                                     nn.Linear(256,160),nn.GELU(),nn.Linear(160,pack*REL))

    def forward(self,hidden,features,stats):
        if 'embedding_mean' in stats:
            hidden = normalize(hidden,'embedding',stats)
        h = self.local(hidden)
        b,n,_ = h.shape
        v = self.visual(normalize(features,'visual',stats))
        full = torch.cat((h,h.mean(1,keepdim=True).expand_as(h),self.time.expand(b,-1,-1),
                          v[:,None].expand(-1,n,-1)),dim=-1)
        return self.decoder(full).reshape(b,H,REL)


class PiExpert:
    pack = 3
    adapter_lr, head_lr, weight_decay = 1.5e-4,1.e-3,.01
    scope = 'Gemma expert layers 0-17, Q and V'
    method = 'PaliGemma prefix and state text, Gemma expert at t=1, 48 tokens x 3 actions'

    def __init__(self,device):
        import bench_pi05 as pi
        self.pi = pi
        self.device = device
        self.model,count = pi.foundation(device)
        self.adapters = pi.install(self.model)
        self.factors = {name:(layer.lora_A,layer.lora_B) for name,layer in self.adapters.items()}
        self.channels = self.model.model.action_in_proj.out_features
        self.audit = dict(model='lerobot/pi05_base',revision=pi.REVISION,foundation_sha256=pi.SHA,
                          tokenizer_sha256=pi.TOKEN_SHA,strict_tensors=count)

    def cache(self,data,stats):
        import sentencepiece
        tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(self.pi.TOKENIZER))
        normalized = normalize(torch.tensor(data['states'],device=self.device),'state',stats)
        bins = ((normalized.clamp(-1,1)+1)*128).floor().long().clamp(0,255).cpu().tolist()
        ids = torch.zeros((len(bins),TOKEN_LENGTH),dtype=torch.long)
        mask = torch.zeros_like(ids,dtype=torch.bool)
        for i,(instruction,row) in enumerate(zip(data['instructions'],bins,strict=True)):
            text = f"Task: {instruction}, State: {' '.join(map(str,row))};\nAction: "
            enc = tokenizer.encode(text,add_bos=True)
            require(len(enc)<=ids.shape[1],'π0.5 input truncation')
            ids[i,:len(enc)] = torch.as_tensor(enc)
            mask[i,:len(enc)] = True
        self.tokens=(ids.numpy().copy(),mask.numpy().copy())
        check_tokens(self.tokens,len(bins))
        self.packed = self.pi.encode(self.model,data['rgb'],ids,mask,self.device)

    def prepare_training(self,stats,ids,states,target):
        packed = target.reshape(len(target),self.pi.CHUNK,5*self.pack)
        self.target = F.pad(packed,(0,self.model.config.max_action_dim-5*self.pack))

    def update(self,idx,pos):
        y = self.target[idx]
        noise = torch.randn_like(y)
        t = self.model.model.sample_time(len(y),self.device)
        noisy = torch.lerp(y,noise,t[:,None,None])
        h,v = self.pi.expert(self.model,self.packed,idx.repeat(2),
                            torch.cat((noisy,torch.zeros_like(y))),torch.cat((t,torch.ones_like(t))))
        velocity = F.mse_loss(v[:len(y),:,:5*self.pack],(noise-y)[:,:,:5*self.pack])
        return h[len(y):],velocity

    def inference(self,idx):
        z = torch.zeros((len(idx),self.pi.CHUNK,self.model.config.max_action_dim),device=self.device)
        return self.pi.expert(self.model,self.packed,idx,z,z.new_ones(len(idx)))[0]


class GrootDiT:
    pack = 4
    adapter_lr, head_lr, weight_decay = 1.e-4,1.5e-3,.001
    scope = 'action DiT blocks 28-31, Q K V and output'
    method = 'Cosmos visual-language prefix, state projector, action DiT at t=0, 36 tokens x 4 actions'

    def __init__(self,device):
        import bench_gr.engine as engine
        import bench_gr.native as native
        self.lib,self.native,self.device = engine,native,device
        self.model,self.ident,self.audit = native.foundation(device)
        self.adapters = native.adapt(self.model)
        self.factors = {name:(layer.A,layer.B) for name,layer in self.adapters.items()}
        self.channels = 1024

    @torch.no_grad()
    def cache(self,data,stats):
        model = self.model
        proc = model.collator.processor
        s = normalize(torch.as_tensor(data['states'],device=self.device),'state',stats)
        prefix, token_ids, token_masks = [], [], []
        for start in range(0,len(s),BATCH):
            sl = slice(start,min(start+BATCH,len(s)))
            images = [Image.fromarray(im).resize((256,256), Image.Resampling.BICUBIC) for im in data['rgb'][sl]]
            texts = [proc.apply_chat_template([{'role':'user','content':[
                {'type':'image'},{'type':'text','text':str(instruction)}]}],
                tokenize=False,add_generation_prompt=False) for instruction in data['instructions'][sl]]
            v = proc(text=texts,images=images,return_tensors='pt',padding='max_length',max_length=TOKEN_LENGTH,truncation=False)
            require(v.input_ids.shape[1]==TOKEN_LENGTH,'Unexpected Cosmos sequence length')
            token_ids.append(v['input_ids'].long().cpu())
            token_masks.append(v['attention_mask'].bool().cpu())
            x = {k:v[k].to(device=self.device,dtype=torch.bfloat16 if v[k].is_floating_point() else v[k].dtype)
                 for k in ('input_ids','attention_mask','pixel_values','image_grid_thw')}
            feed = model.action_head.process_backbone_output(model.backbone(x))
            prefix.append(self.native.action_prefix(model,self.ident,feed.backbone_features,
                          feed.backbone_attention_mask,feed.image_mask,s[sl]))
            emit(stage='groot_encode',done=sl.stop,total=len(s))
        self.tokens=(torch.cat(token_ids).numpy(),torch.cat(token_masks).numpy())
        check_tokens(self.tokens,len(s))
        self.packed = tuple(torch.cat(z) for z in zip(*prefix))
        for v in self.packed:
            if v.is_floating_point():
                require(torch.isfinite(v).all(),'Nonfinite GR00T backbone activation')

    @torch.no_grad()
    def prepare_training(self,stats,ids,states,target):
        self.flow = self.lib.flow_cache(self.model,self.ident,self.packed,ids,states,target,BATCH)
        h = torch.cat([self.inference(chunk) for chunk in ids.split(BATCH)])
        stats['embedding_mean'] = h.mean((0,1))
        std = h.std((0,1),unbiased=False)
        stats['embedding_scale'] = std.clamp(min=float(std.mean())*.2+1e-7)

    def update(self,idx,pos):
        hidden = self.inference(idx)
        x,t,y = self.lib.take(self.flow,pos)
        feed = (x,*self.lib.take(self.packed[1:4],idx),t)
        v = self.native.encode_tail(self.model,feed,self.ident)
        return hidden,F.mse_loss(v,y)

    def inference(self,idx):
        return self.native.encode_tail(self.model,self.lib.take(self.packed,idx))


def create(kind,device):
    require(kind in SEEDS,'Unsupported foundation')
    seed_training(SEEDS[kind])
    engine = (PiExpert if kind=='pi05' else GrootDiT)(device)
    library = engine.pi if kind=='pi05' else engine.native
    require((library.RANK,library.ALPHA)==(RANK,ALPHA),'VLA LoRA scaling changed')
    require(all(layer.enabled for layer in engine.adapters.values()),'Inactive VLA LoRA adapters')
    head = Head(engine.channels,engine.pack).to(device)
    return engine,head


@contextmanager
def without_lora(engine):
    """The validation comparison must not switch off future predictions."""
    saved = [(layer,layer.enabled) for layer in engine.adapters.values()]
    try:
        for layer,_ in saved:
            layer.enabled = False
        yield
    finally:
        for layer,enabled in saved:
            layer.enabled = enabled


def factors(engine):
    return {f'{name}.{key}':v for name,pair in engine.factors.items() for key,v in zip(('A','B'),pair)}


def checkpoint_state(engine,head,stats):
    return {f'{prefix}.{k}':value.detach().cpu().contiguous().clone()
            for prefix,values in [('lora',factors(engine)),('head',head.state_dict()),('stat',stats)]
            for k,value in values.items()}


@torch.no_grad()
def reload(path,engine,head):
    state = load_file(path,device=str(engine.device))
    arrays = {k.removeprefix('stat.'):v for k,v in state.items() if k.startswith('stat.')}
    expected = {f'{prefix}.{key}' for prefix,values in
                [('head',head.state_dict()),('lora',factors(engine)),('stat',arrays)] for key in values}
    require(set(state)==expected and all(torch.isfinite(v).all() for v in state.values()),'Bad VLA checkpoint')
    head.load_state_dict({k:state['head.'+k] for k in head.state_dict()},strict=True)
    for name,value in factors(engine).items():
        require(state['lora.'+name].shape==value.shape,name)
        value.copy_(state['lora.'+name])
    return arrays


@torch.no_grad()
def infer(engine,head,features,stats,ids):
    return torch.cat([head(engine.inference(ix),features[ix],stats) for ix in ids.split(BATCH)])


def train(kind,root,out,device,*,steps=900,dry_run=False):
    start = time.monotonic()
    data = dataset(root,dry_run=dry_run)
    tasks,features,states,y,mask = [torch.as_tensor(data[k],device=device) for k in
                                  ('indices','features','states','actions','train')]
    stats = fit_stats(states,features,y,mask)
    train_ids,val_ids = (x.nonzero().flatten() for x in (mask,~mask))
    train_count = len(train_ids)
    require(steps*BATCH>=train_count,'Insufficient training coverage')
    ref,commands = relative(y,features)
    target = normalize(commands,'control',stats)
    engine,head = create(kind,device)
    engine.cache(data,stats)
    language_path=out/'training_language.npz'
    with language_path.open('xb') as fout:
        np.savez_compressed(fout,instructions=data['instructions'],tasks=data['tasks'],seeds=data['seeds'],
                            train=data['train'],token_ids=engine.tokens[0],token_mask=engine.tokens[1])
    engine.prepare_training(stats,train_ids,normalize(states,'state',stats),normalize(y,'action',stats))
    params = list(factors(engine).values())
    require(set(params)=={p for p in engine.model.parameters() if p.requires_grad},'Unfrozen foundation')
    require(all(torch.count_nonzero(b)==0 for a,b in engine.factors.values()),'Nonzero initial LoRA B')
    trainable = params+list(head.parameters())
    opt = torch.optim.AdamW([dict(params=params,lr=engine.adapter_lr),dict(params=head.parameters(),lr=engine.head_lr)],
                           weight_decay=engine.weight_decay,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1.e-5)
    order = train_ids[:0]
    visits = torch.zeros_like(tasks)
    history = []
    def validate(pred):
        return metrics(pred,features[val_ids],y[val_ids],stats,tasks[val_ids])
    before = validate(infer(engine,head,features,stats,val_ids))
    emit(phase='before',model=kind,mean_tcp_error_mm=before['mean_tcp_error_mm'])
    with (out/'training.jsonl').open('x') as logfile:
        for step in range(1,steps+1):
            while len(order)<BATCH:
                order = torch.cat((order,torch.randperm(train_count,device=device)))
            pos,order = order[:BATCH],order[BATCH:]
            idx = train_ids[pos]
            visits.index_add_(0,idx,torch.ones_like(idx))
            opt.zero_grad(set_to_none=True)
            hidden,flow = engine.update(idx,pos)
            output = head(hidden,features[idx],stats)
            reference_loss = F.cross_entropy(output[...,:3].flatten(0,1),ref[idx].flatten())
            bc = F.mse_loss(output[...,3:],target[idx])
            direct = bc + .4*reference_loss
            if step==1:
                grads = torch.autograd.grad(direct,[b for a,b in engine.factors.values()],retain_graph=True)
                direct_grads = {k:float(v.norm()) for k,v in zip(engine.factors,grads)}
                require(all(v>0 and math.isfinite(v) for v in direct_grads.values()),'Disconnected LoRA')
            loss = direct + .2*flow
            loss.backward()
            nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            row = dict(model=kind,phase='optimize',step=step,total=steps,loss=float(loss.detach()),
                       reference_ce=float(reference_loss.detach()),bc=float(bc.detach()),flow=float(flow.detach()),
                       elapsed_s=round(time.monotonic()-start,3))
            if step==1 or step%max(1,steps//10)==0 or step==steps:
                held = infer(engine,head,features,stats,val_ids)
                row['validation'] = validate(held)
                history.append(row)
                emit(**row)
            elif step%20==0:
                emit(**row)
            logfile.write(json.dumps(row,allow_nan=False)+'\n')
            logfile.flush()
    require((visits[mask]>0).all() and (visits[~mask]==0).all(),'Invalid training coverage')
    with torch.no_grad():
        updates = {name:float(((b@a)*(ALPHA/RANK)).norm()) for name,(a,b) in engine.factors.items()}
    require(all(math.isfinite(v) and v>0 for v in updates.values()),'LoRA updates missing')
    path = out/'model.safetensors'
    data_state = checkpoint_state(engine,head,stats)
    save_file(data_state,path,metadata={'abi':ABI,'model':kind,'manifest_sha256':data['manifest_sha256']})
    with torch.no_grad():
        for p in trainable:
            p.zero_()
        stored = reload(path,engine,head)
        require(all(torch.equal(v,data_state[k]) for k,v in checkpoint_state(engine,head,stored).items()),
                'Checkpoint tensor round trip')
        after = infer(engine,head,features,stored,val_ids)
        torch.testing.assert_close(after,held,rtol=1e-5,atol=1.e-6)
        def predict_swapped(held_features):
            altered = features.clone()
            altered[val_ids] = held_features
            return infer(engine,head,altered,stored,val_ids)
        probe = size_probe(after,features[val_ids],stored,tasks[val_ids],predict_swapped)
        with without_lora(engine):
            no_adapter = infer(engine,head,features,stored,val_ids)
        restored = decode(after,features[val_ids],stored)[0]
        ablated = decode(no_adapter,features[val_ids],stored)[0]
        effect = float((restored-ablated).abs().max())
        require(math.isfinite(effect) and effect>0.,'No effect after disabling LoRA')
    info = dict(abi=ABI,model=kind,foundation=engine.audit,prompts=PROMPTS,device=str(device),seed=SEEDS[kind],
                training_language_sha256=sha(language_path),
                train=train_count,validation_count=len(val_ids),seeds=split_stats(data),features=FEATURES,channels=CHANNELS,
                population=data['population'],size_probe=probe,obstacle_size_fit=size_normalization(stats),
                manifest_sha256=data['manifest_sha256'],checkpoint_sha256=sha(path),checkpoint_reload_passed=True,
                checkpoint_reload_max_abs=float((held-after).abs().max()),lora_ablation_max_action_delta=effect,
                validation_without_lora=validate(no_adapter),validation_before=before,validation=history[-1]['validation'],
                lora_delta_norms=updates,first_direct_grad_norms=direct_grads,trainable_lora=sum(x.numel() for x in params),
                trainable_head=sum(x.numel() for x in head.parameters()),training_draws=int(visits.sum()),
                min_train_visits=int(visits[mask].min()),max_train_visits=int(visits[mask].max()),validation_draws=0,
                optimizer_steps=steps,batch_size=BATCH,history=history,
                command_levels={k:stats[k].tolist() for k in LEVELS},adapter='LoRA',rank=RANK,alpha=ALPHA,
                scope=engine.scope,method=engine.method,horizon=H,optimizer='AdamW cosine',lr_lora=engine.adapter_lr,
                lr_head=engine.head_lr,weight_decay=engine.weight_decay,eta_min=1.e-5,gradient_clip=1.,
                objective='normalized 5D MSE + 0.4 anchor CE + 0.2 native velocity MSE',
                inference='first RGB, measured candidates and attributes, instruction, initial state; open-loop',
                stock_flow_sampler=False,elapsed_s=time.monotonic()-start)
    dump(out/'RESULT.json',info)
    emit(phase='complete',model=kind,validation=info['validation'],effect=effect)


def predict(kind,path,out,output,device,*,transfer=False):
    panel = read_panel(path)
    info = load(out/'RESULT.json')
    check_inference(kind,path,out,output,info,panel,transfer=transfer)
    checkpoint = out/'model.safetensors'
    require(info['prompts']==PROMPTS and info['checkpoint_sha256']==sha(checkpoint),'Modified prompt or model')
    require((info['rank'],info['alpha'])==(RANK,ALPHA),'VLA checkpoint scaling changed')
    engine,head = create(kind,device)
    require(info['foundation']==engine.audit,'Changed foundation')
    stats = reload(checkpoint,engine,head)
    engine.cache(panel,stats)
    features = torch.as_tensor(panel['features'],device=device)
    ids = torch.arange(len(features),device=device)
    size = transfer_observation(features,stats) if transfer else None
    pred,raw = decode(infer(engine,head,features,stats,ids),features,stats)
    persist_prediction(output,path,info['checkpoint_sha256'],panel,pred.cpu().numpy(),raw.cpu().numpy(),
                       transfer_size=size,tokens=engine.tokens)

