"""Select disjoint, paired held-out seeds. Freeze only initial observations, never prior actions."""
from collections import Counter, deque
import json

import numpy as np

from bench_io import arrayfile, dump, load, log, sha, status
from isaac_trials import fingerprint
from .model import require
from .registry import HEX, base, safe, worlds
from .environment import expected
from .queueing import modified, queue as new_queue


def stream(queue, items, submit):
    pending=deque()
    for item in items:
        pending.append((item,submit(*item)))
        if len(pending)>=8:
            key,ticket=pending.popleft()
            yield key,queue.take(ticket)
    while pending:
        key,ticket=pending.popleft()
        yield key,queue.take(ticket)


def selection(job,cfg,m):
    seen=Counter()
    panel=[]
    for task,seed in m.spec.cases(True):
        if task in cfg['tasks'] and seen[task]<cfg['per_task']:
            panel.append((task,seed))
            seen[task]+=1
    require(seen==Counter({t:cfg['per_task'] for t in cfg['tasks']}) and
            len({seed for _,seed in panel})==len(panel),'평가 시드 수 또는 중복 오류')
    train=m.model_data.verify_manifest(job/'clean/data')
    env=cfg.get('environment')
    scenes=[]
    for task,seed in panel:
        if 'mode' not in cfg:
            a,b=(m.spec.scene(task,seed,hard) for hard in (False,True))
            require(all(a[k]==b[k] for k in ('task','seed','pick_xy','goal_xy','targets'))
                    and a['obstacle'] is None and b['obstacle'] is not None,
                    '동일 시드의 Easy·Hard 배치 오류')
            scenes.append(a)
        else:
            scenes.append(expected(cfg['mode'],task,seed,env))
    for key,flag in (('seed',None),('pick_xy','object'),('goal_xy','target'),('targets','target')):
        original={json.dumps(r[key]) for r in train}
        heldout={json.dumps(r[key]) for r in scenes}
        # A deliberately fixed endpoint repeats within each task, never across train/test.
        variable=flag is None or env is None or env[flag]
        require(original.isdisjoint(heldout),'학습·평가 장면 중복 '+key)
        if variable:
            require(len(heldout)==len(scenes),'평가 시드 또는 배치 중복 '+key)
        else:
            require(all(len({json.dumps(r[key]) for r in scenes if r['task']==t})==1
                        for t in cfg['tasks']), '고정한 배치가 변경되었습니다. '+key)
    return panel


def _cached(m,src,world,panel):
    x=safe(src/world/'eval/inputs.npz')
    digest=sha(x)
    for name in m.spec.MODELS:
        policy=safe(x.parent/name/'policy.json')
        if policy.is_file():
            require(load(policy)['input_sha256']==digest,'기존 평가의 초기 관측 지문 불일치')
    lookup=load(safe(x.with_suffix('.resets.json')))
    with np.load(x,allow_pickle=False) as f:
        pairs=list(zip(f['tasks'].tolist(),f['seeds'].tolist(),strict=True))
        require(pairs==m.spec.cases(True),'기존 평가 입력 순서 불일치')
        indices={pair:index for index,pair in enumerate(pairs)}
        keep=[indices[pair] for pair in panel]
        arrays={key:f[key][keep] for key in ('rgb','states','features','instructions','scenes',
                                              'lighting','tasks','seeds','sensor_errors')}
    require(digest==sha(x),'읽는 동안 초기 입력이 변경되었습니다.')
    return arrays,{str(s):lookup[str(s)] for _,s in panel},digest


def _fresh(job,m,panel,missing,cfg):
    requests=[(v,t,s) for t,s in panel for v in missing]
    observations={v:[] for v in missing}
    with new_queue(job,m,cfg) as queue:
        def submit(v,t,s):
            return queue.send5(v,t,s,'panel')
        for index,((v,t,s),(image,raw)) in enumerate(stream(queue,requests,submit),1):
            spec=expected(v,t,s,cfg.get('environment'))
            require(float(raw['table_z'])==spec['table_z'] and
                    all(np.array_equal(raw[k],spec[k]) for k in ('pick_xy','goal_xy')) and
                    raw['post_forces_n'].shape==(1,spec['level']),'초기 관측의 높이·배치·방해물 불일치')
            feat,err=m.measure.observe(image,t)
            observations[v].append((image,raw['states'][0],feat,err,spec,fingerprint(raw)))
            if index%10==0 or index==len(requests):
                status(job,'evaluate',f'초기 카메라 관측 생성 {index}/{len(requests)}',done=0,total=len(panel)*len(worlds(cfg)))
    made={}
    for v,values in observations.items():
        images,states,feat,errors,scenes,fp=zip(*values,strict=True)
        arrays=dict(rgb=np.stack(images),states=np.stack(states),features=np.stack(feat),
                    tasks=np.array([t for t,s in panel]),seeds=np.array([s for t,s in panel]),
                    instructions=np.array([r['instruction'] for r in scenes]),sensor_errors=np.array(errors),
                    scenes=np.array([json.dumps(r,sort_keys=True) for r in scenes]),
                    lighting=np.array([json.dumps(r['lighting'],sort_keys=True) for r in scenes]))
        made[v]=(arrays,{str(s):h for (_,s),h in zip(panel,fp,strict=True)},None)
    return made


def prepare(job,scope,m,panel,cfg=None):
    cfg=cfg or {}
    origin=base(job.parent.parent,scope)
    missing=[v for v in worlds(cfg) if modified(cfg) or not safe(origin/v/'eval/inputs.npz').exists()]
    fresh=_fresh(job,m,panel,missing,cfg) if missing else {}
    for v in worlds(cfg):
        arrays,reset,original=fresh[v] if v in fresh else _cached(m,origin,v,panel)
        path=job/v/'eval/inputs.npz'
        arrayfile(path,**arrays)
        dump(path.with_suffix('.resets.json'),reset)
        dump(path.with_suffix('.origin.json'),dict(source='fixed_rgb' if original else 'new_rgb',
             environment=cfg.get('environment'),original_sha256=original,sha256=sha(path),reset_sha256=sha(path.with_suffix('.resets.json'))))
        log(job,f"{v} · 초기 RGB {len(panel)}개 · {'기존 공통 관측' if original else '새 초기 관측'}")


def read_panel(job,m,world,pairs,cfg=None):
    cfg=cfg or {}
    path=job/world/'eval/inputs.npz'
    receipt=load(path.with_suffix('.origin.json'))
    flags=path.with_suffix('.resets.json')
    require(sha(path)==receipt['sha256'] and sha(flags)==receipt['reset_sha256'],'입력 원장 지문 불일치')
    require(world in worlds(cfg) and receipt.get('environment')==cfg.get('environment')
            and (not modified(cfg) or (receipt['source']=='new_rgb' and receipt['original_sha256'] is None)),
            '선택한 평가 환경과 관측 출처 불일치')
    data=m.model_data.read_panel(path)
    data.update(sha256=receipt['sha256'],reset=load(flags))
    require(list(zip(data['tasks'],data['seeds'],strict=True))==pairs and
            set(data['reset'])=={str(seed) for _,seed in pairs},'정책 입력 시드 순서 또는 개수 오류')
    with np.load(path,allow_pickle=False) as f:
        texts,lights,errors=f['scenes'],f['lighting'],f['sensor_errors']
    data['sensor_errors']=errors
    for i,(task,seed) in enumerate(pairs):
        item=expected(world,task,seed,cfg.get('environment'))
        feature,error=m.measure.observe(data['rgb'][i],task)
        require(HEX.fullmatch(data['reset'][str(seed)]) and json.loads(str(texts[i]))==item
                and json.loads(str(lights[i]))==item['lighting'] and data['instructions'][i]==item['instruction']
                and np.array_equal(data['features'][i],feature) and errors[i]==error,
                f'{task} {seed} 관측 또는 언어 불일치')
    return data
