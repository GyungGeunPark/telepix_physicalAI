"""One clean population, two fixed panels, four frozen model hashes."""
from collections import deque,Counter
import json,time
from pathlib import Path
import numpy as np
from bench_io import ROOT,log,status,dump,load,sha,arrayfile
from isaac_trials import fingerprint
from inspection5.rollouts import camera_clip,Queue,require,digest,snapshot,manifest
from inspection5.spec import TASKS,MODELS,VERSIONS,NAMES,TITLES,cases,scene,EVALUATIONS,SAMPLES,split
from inspection5.measure import features,observe
from inspection5 import policies
from inspection5.provenance import evidence
N=len(TASKS)*EVALUATIONS
TOTAL=N*len(MODELS)
SETTINGS={v:('clean',v) for v in ('easy','hard')}

def validate_split(base,v):
    require(v=='clean','Only one clean population can be trained')
    examples=manifest(base,v,snapshot(base))['episodes']
    expect={(t,s):n for t in TASKS for s,n in [('train',50),('val',5)]}
    require(Counter((r['task'],r['split']) for r in examples)==expect,'Need 50 train + 5 val per task')
    require(Counter((r['task'],r['slot']) for r in examples)==Counter(cases()),'Missing slot')
    require(all(r['variant']==v and r['split']==split(r['seed']) and r['success'] and all(r[k]==x for k,x in
             scene(r['task'],r['seed'],False).items()) for r in examples),'Inconsistent clean manifest')
    test=[scene(t,s,False) for t,s in cases(True)]
    for k in ('seed','pick_xy','goal_xy','targets'):
        train={json.dumps(r[k]) for r in examples}
        held={json.dumps(r[k]) for r in test}
        require(len(held)==N and len(train)==len(TASKS)*SAMPLES and not train&held,'Overlap '+k)
    require(load(base/'source/original.json')==evidence(), 'Prior evidence changed')

def paired_data(base,variants):
    require(tuple(variants)==('clean',),'Cannot fit any other population')
    validate_split(base,'clean')

def train(base,variants):
    paired_data(base,variants)
    for v in variants:
        dest=base/v
        for i,m in enumerate(MODELS):
            desc=f'{VERSIONS[v]} · {TITLES[m]}'
            log(base,f'순차 학습 · {desc} · {i+1}/4')
            status(base,'train',desc+' LoRA 학습 중',variant=v,model=m,total=4,done=i)
            start=time.time()
            rec=policies.train(dest,m)
            require((rec['train'],rec['validation'])==(250,25) and rec['adapter']=='LoRA' and
                    rec['optimizer_steps']>0 and rec['nonzero_lora_updates']>0,desc)
            seal=dest/'models'/m/'receipt.json'
            if not seal.exists():
                dump(seal,dict(**rec,variant=v,registered_unix=time.time(),request_unix=start))
            else:
                require(all(load(seal)[k]==val for k,val in rec.items()),'Registration mismatch')
            log(base,f"학습 확인 · {desc} · {rec['optimizer_steps']}회 갱신 · LoRA {rec['rank']} · {rec['elapsed_s']:.1f}초")
            status(base,'train',desc+' 학습 완료',variant=v,model=m,total=4,done=i+1,busy=False)
    log(base,'선택 조건의 학습과 체크포인트 재로딩 완료')

def stream(q,items,enqueue,n=8):
    pending=deque()
    for item in items:
        pending.append((item,enqueue(*item)))
        if len(pending)>=n:
            key,job=pending.popleft()
            yield key,q.take(job)
    while pending:
        key,job=pending.popleft()
        yield key,q.take(job)

def restore(item,p):
    with np.load(p,allow_pickle=False) as z:
        require(str(z['scene'])==json.dumps(item,sort_keys=True),'Different panel settings')
        return z['rgb'],z['state'],str(z['fp'])

def inputs(base,variants):
    """Precompute shared camera input once per world. Never discard a failed detection."""
    paths={v:base/v/'eval/inputs.npz' for v in variants}
    todo=[v for v,p in paths.items() if not p.exists()]
    panel=cases(True)
    item_path=lambda v,s:base/v/'eval/resets'/(str(s)+'.npz')
    if todo:
        ids=[(v,t,s) for t,s in panel for v in todo if not item_path(v,s).is_file()]
        if ids:
            status(base,'evaluate','공통 초기 관측 생성',variant=todo[0],done=0,total=len(ids))
            with Queue(base) as q:
                for j,((v,t,s),(im,raw)) in enumerate(stream(q,ids,lambda v,t,s:q.send5(v,t,s,'panel')),1):
                    item=scene(t,s,v=='hard')
                    require(np.isclose(float(raw['table_z']),item['table_z']),'Reset height mismatch')
                    arrayfile(item_path(v,s),rgb=im,state=raw['states'][0],fp=np.array(fingerprint(raw)),
                              scene=np.array(json.dumps(item,sort_keys=True)))
                    if j%20==0 or j==len(ids):
                        msg=f'공통 초기 영상 생성 · {j}/{len(ids)} · {v} · {s}'
                        log(base,msg)
                        status(base,'evaluate',msg,variant=v,task=t,done=j,total=len(ids))
        for v in todo:
            p=paths[v]
            items=[scene(t,s,v=='hard') for t,s in panel]
            rgb,st,fp=zip(*(restore(item,item_path(v,item['seed'])) for item in items),strict=True)
            feat,err=zip(*(observe(im,t) for im,(t,_) in zip(rgb,panel,strict=True)),strict=True)
            dump(p.with_suffix('.resets.json'),{str(s):h for (_,s),h in zip(panel,fp,strict=True)})
            arrayfile(p,rgb=np.stack(rgb),states=np.stack(st),features=np.stack(feat),
                      tasks=np.array([t for t,s in panel]),seeds=np.array([s for t,s in panel]),
                      instructions=np.array([r['instruction'] for r in items]),sensor_errors=np.array(err),
                      scenes=np.array([json.dumps(r,sort_keys=True) for r in items]),
                      lighting=np.array([json.dumps(r['lighting'],sort_keys=True) for r in items]))
            log(base,f'{v} · RGB 추출 미완료 {sum(bool(e) for e in err)}/{N} · 모두 포함')
    panels={}
    for v,p in paths.items():
        with np.load(p,allow_pickle=False) as src:x=dict(src)
        require(list(zip(x['tasks'],x['seeds']))==panel and x['rgb'].shape==(N,192,192,3),'Evaluation panel mismatch')
        x['reset']=load(p.with_suffix('.resets.json'))
        for i,(t,s) in enumerate(panel):
            item=scene(t,s,v=='hard')
            ft,err=observe(x['rgb'][i],t)
            require(np.array_equal(x['features'][i],ft) and err==x['sensor_errors'][i],'Image feature mismatch')
            require(item==json.loads(str(x['scenes'][i])) and item['instruction']==x['instructions'][i] and
                    item['lighting']==json.loads(str(x['lighting'][i])),'Incorrect optical or language condition')
            im,st,h=restore(item,item_path(v,s))
            require(h==x['reset'][str(s)] and np.array_equal(x['rgb'][i],im) and np.array_equal(x['states'][i],st),'Reset changed')
        x['sha256']=sha(p)
        panels[v]=x
    return panels

def evaluate(base,variants):
    require(variants and len(set(variants))==len(variants) and set(variants)<=set(SETTINGS),'Invalid panel')
    validate_split(base,'clean')
    src=snapshot(base)
    for m in MODELS:policies.receipt(base/'clean',m)
    log(base,f'정책평가 · 새 배치 {N}개 × {len(variants)}조건 × 모델 4개')
    panels=inputs(base,variants)
    pred={};info={};data={};paths={}
    counters={v:0 for v in variants}
    for v in variants:
        root=base/v
        for m in MODELS:
            status(base,'evaluate',TITLES[m]+' 입력 추론',variant=v,model=m,done=counters[v],total=TOTAL)
            trained,world=SETTINGS[v]
            obs=root/'eval/inputs.npz'
            commands,meta=policies.predict(base/'clean',m,obs,transfer=v=='hard')
            require(meta['checkpoint_sha256']==policies.receipt(base/'clean',m)['checkpoint_sha256'] and
                    meta['transfer']==(v=='hard') and meta['evaluation_variant']==world and
                    meta['training_variant']==trained,'Checkpoint provenance')
            require(meta['input_sha256']==panels[v]['sha256'] and digest(commands)==meta['actions_sha256'],'Input digest')
            pred[v,m]=commands
            info[v,m]=meta
            log(base,f'초기 RGB 기반 명령 확인 · {v} {m} · {len(commands)}개')
            for k,t in enumerate(TASKS):
                f=root/f'eval/{m}/{t}.json'
                expected=dict(model=m,variant=v,task=t,source_sha256=src,policy=meta,
                              training_variant=trained,evaluation_variant=world)
                doc=load(f) if f.exists() else dict(**expected,rows=[])
                require(all(doc[key]==val for key,val in expected.items()),'Evaluation provenance')
                saved=doc['rows']
                require(len(saved)<=EVALUATIONS,'Too many trials')
                for j,r in enumerate(saved):
                    require((t,r['seed'])==cases(True)[EVALUATIONS*k+j] and r['actions_sha256']==digest(commands[EVALUATIONS*k+j]) and
                           sha(root/r['trace'])==r['trace_sha256'] and sha(root/r['video'])==r['video_sha256'],'Stored trial changed')
                counters[v]+=len(saved)
                paths[v,m,t]=f;data[v,m,t]=doc
    ids=[(v,m,i,t,s) for m in MODELS for i,(t,s) in enumerate(cases(True)) for v in variants
         if i%EVALUATIONS>=len(data[v,m,t]['rows'])]
    if not ids:
        require(all(n==TOTAL for n in counters.values()),'Incomplete stored evaluation')
        return
    def submit(v,m,i,t,s):
        label=m
        return q.send5(SETTINGS[v][1],t,s,'policy',label,pred[v,m][i])
    status(base,'evaluate','PhysX 실행과 카메라 준비',variant=ids[0][0],done=counters[ids[0][0]],total=TOTAL)
    with Queue(base) as q:
        for (v,m,i,t,s),(row,arrays,temp) in stream(q,ids,submit):
            x=panels[v]
            trained,world=SETTINGS[v]
            require(row['variant']==world and (row['obstacle'] is not None)==(world=='hard')
                    and row['task']==t and row['seed']==s,'Worker environment mismatch')
            row.update(sensor_error=str(x['sensor_errors'][i]),variant=v,training_variant=trained,evaluation_variant=world, rgb_luma_mean=round(float(np.mean(x['rgb'][i].astype(float)@[.2126,.7152,.0722])),5))
            require(row['reset_sha256']==x['reset'][str(s)] and np.array_equal(arrays['states'][0],x['states'][i]),'Reset state mismatch')
            require(row['actions_sha256']==digest(pred[v,m][i]) and np.array_equal(arrays['actions'],pred[v,m][i]),'Policy replaced')
            require(all(row[k]==value for k,value in json.loads(str(x['scenes'][i])).items()),'Test settings changed')
            run=base/v
            trace=run/f'eval/{m}/traces/{s}.npz'
            video=run/f'video/{m}/{t}/{s}.mp4'
            video.parent.mkdir(exist_ok=True,parents=True)
            video0=arrays['rgb'][0]
            row.update(rerender_sha256=row['image_sha256'],image_sha256=digest(x['rgb'][i]),
                       reset_rgb_mae=float(np.abs(video0.astype(np.int16)-x['rgb'][i]).mean()),
                       model=m,trace=str(trace.relative_to(run)),video=str(video.relative_to(run)),
                       checkpoint_sha256=info[v,m]['checkpoint_sha256'],input_sha256=x['sha256'])
            arrayfile(trace,**arrays)
            camera_clip(run,temp,m,t,s,row)
            temp.replace(video)
            row.update(trace_sha256=sha(trace),video_sha256=sha(video))
            doc=data[v,m,t];doc['rows'].append(row)
            counters[v]+=1
            n=len(doc['rows'])
            require(n==1+i%EVALUATIONS,'Missing case')
            doc.update(n=n,successes=sum(r['success'] for r in doc['rows']),
                       ps=float(np.mean([r['ps'] for r in doc['rows']])))
            doc['sr']=100*doc['successes']/n
            dump(paths[v,m,t],doc)
            msg=f"{NAMES[t]} {n}/{EVALUATIONS} · 소품 {row['level']} · {s} · PS {row['ps']:.1f}% · {row['reason']}"
            log(base,f"평가 {v} {counters[v]}/{TOTAL} · {m} {msg}")
            if n==EVALUATIONS:log(base,f"{v} {m} {NAMES[t]} · PS {doc['ps']:.2f}% · SR {doc['sr']:.1f}%")
            status(base,'evaluate',msg,task=t,variant=v,model=m,done=counters[v],total=TOTAL)
    require(all(n==TOTAL for n in counters.values()),'Incomplete rollout panel')
    status(base,'evaluate','선택 조건의 정책평가 완료',variant=variants[-1],done=TOTAL,total=TOTAL,busy=False)
    log(base,'정책평가 완료 · '+str(counters))
