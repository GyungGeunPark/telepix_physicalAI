"""Persistent queue, immutable per-stage CAD and code, clean demonstrations."""
from collections import deque,Counter
import json,os,sys,subprocess,shutil,time,hashlib
from pathlib import Path
import numpy as np
from bench_io import ROOT, dump,load,sha,log,status,arrayfile
from isaac_pipeline import Pipeline,LAUNCH,CONFIG
from isaac_trials import fingerprint,TICKS
from inspection5.spec import LANGUAGE,CAMERA_TASKS,SAMPLES,TASKS,NAMES,MODELS,TITLES,VERSIONS,PROTOCOL,scene,split,cases,TRAIN,TEST
from inspection5.measure import features
from inspection5.provenance import evidence, verify_source
from inspection5.score import score

BASE=ROOT/('runs/isaac_20261219_inspection5_'+LANGUAGE)

def camera_clip(root,source,model,task,seed,row):
    if task not in CAMERA_TASKS:return
    video=root/'video'/'inspection'/model/task/f'{seed}.mp4'
    video.parent.mkdir(parents=True,exist_ok=True)
    source.with_suffix('.inspection.mp4').replace(video)
    row.update(inspection_video=str(video.relative_to(root)),inspection_video_sha256=sha(video))

def require(ok,text):
    if not ok: raise ValueError(text)
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def acquisition_files():
    files=['inspection5/'+name+'.py' for name in ('spec','scene','measure','worker','physics','score','rollouts')]
    files+=['hard5/'+name+'.py' for name in ('spec','light','background','scene','measure','physics','score')]
    files+=['ko5/prompts.py','isaac_score.py','runs/isaac_probe/assets/inspect.usdc','runs/isaac_probe/assets/inspect.json']
    files+=['isaac_'+x+'.py' for x in ('contact','arm','lighting','assets','views','trials','challenge','pipeline')]
    files+=['dynamic5/spec.py','bench_io.py','studio_render.py']
    files+=sorted(str(f.relative_to(ROOT)) for f in (ROOT/'assets/hard5').iterdir() if f.is_file())
    files+=['assets/studio/'+name for name in ('wood.jpg','wood_r.jpg','sources.json')]
    files.append('runs/isaac_probe/assets/fit.usdc')
    return files


def snapshot(base):
    return verify_source(base/'source/SHA256.json', acquisition_files(), write=True)


class Queue(Pipeline):
    def __init__(self,root):
        super().__init__(root,int(os.environ.get('FIVE_RENDERERS','3')))
        if not 1<=self.n<=4:raise ValueError('renderers')
    def __enter__(self):
        try:
            for key in ['physics0']+[f'render{i}' for i in range(self.n)]:
                f=(self.root/(key+'.log')).open('wb')
                self.logs.append(f)
                self.children[key]=subprocess.Popen(['bash',str(LAUNCH),'isaac','inspection5/worker.py',str(self.root),key],
                   cwd=ROOT,env=dict(os.environ,UV_OFFLINE='1',OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1'),
                   stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self
    def send5(self,v,task,seed,mode,model='demo',actions=None):
        i=self.number;self.number+=1
        w=i%self.n
        spec=scene(task,seed,v=='hard')
        job=dict(key=f'trial{i}',task=task,seed=int(seed),mode=mode,model=model,variant=v,
                 live=(w==(i//self.n)%self.n),spec=spec)
        if actions is not None:job['actions']=np.asarray(actions).tolist()
        dump(self.root/f'physics0_{i}.json',job)
        dump(self.root/f'render{w}_{i//self.n}.json',job)
        return job
    def take(self,job):
        raw,img,temp=self.fetch(job)
        spec=job['spec']
        require(json.loads(str(img['lighting']))==spec['lighting'],'RGB light mismatch')
        rgb=img['rgb']
        if job['mode']=='panel':
            return rgb,raw
        require(rgb.shape==(36,192,192,3) and temp.is_file(),'Missing views')
        if spec['task'] in CAMERA_TASKS:
            require(img['inspection'].shape==(36,256,256,3) and img['inspection'].dtype==np.uint8,'Missing inspection images')
            raw['inspection']=img['inspection']
        res=score(spec,raw)
        hist=np.array(res.pop('success_history'),bool)
        arrays=dict(**raw,rgb=rgb,rgb_steps=TICKS,lighting=img['lighting'],success_history=hist)
        row={**spec,**res,'reset_sha256':fingerprint(raw),'image_sha256':digest(rgb[0]),
            'actions_sha256':digest(raw['actions']),'variant':job['variant']}
        return row,arrays,temp

def fresh(v,seal):
    return dict(protocol=PROTOCOL,variant=v,source_sha256=seal,renderer=CONFIG,hz=20,frames=144,per_task=SAMPLES,training_per_task=50,validation_per_task=5,
        layout_randomization=['object_xy','target_xy'],
        counts={t:0 for t in TASKS},episodes=[],rejected=[])

def manifest(base,v,seal):
    p=base/v/'data/manifest.json'
    doc=load(p) if p.exists() else fresh(v,seal)
    require((doc['protocol'],doc['variant'],doc['source_sha256'])==(PROTOCOL,v,seal),'Data configuration changed')
    require(len(doc['episodes'])==sum(doc['counts'].values())==len(set(r['seed'] for r in doc['episodes'])),'Invalid saved count')
    return doc

def demo_commit(base,job,slot,res,doc):
    v,t=job['variant'],job['task']
    row,z,video=res
    seed=job['seed']
    label=f'{t}/{seed}'
    out=base/v/'data'/(label+'.npz')
    dest=base/v/'video/demo'/(label+'.mp4')
    dest.parent.mkdir(exist_ok=True,parents=True)
    row['rgb_luma_mean']=round(float(np.mean(z['rgb'][0].astype(float)@[.2126,.7152,.0722])),5)
    z['features']=features(z['rgb'][0],t)
    z['terminal_state']=z['states'][-1]
    z['states']=z['states'][:-1]
    arrayfile(out,**z)
    camera_clip(base/v,video,'demo',t,seed,row)
    video.replace(dest)
    row['video_sha256']=sha(dest)
    row.update(slot=int(slot),split=split(seed),path=f'{label}.npz',video=f'video/demo/{label}.mp4',sha256=sha(out))
    doc['episodes'].append(row)
    doc['counts'][t]+=1
    dump(base/v/'data/manifest.json',doc)
    n=len(doc['episodes'])
    msg=f"{VERSIONS[v]} · {NAMES[t]} {doc['counts'][t]}/55 · {row['split']} · 시드 {seed} · 조명 {row['lighting']['brightness_scale']:.3f}배 · WB {row['lighting']['wb_kelvin']}K"
    status(base,'collect',msg,task=t,variant=v,total=275,done=n)
    log(base,f'수집 {v} {n}/275 · {msg}')

def collect(base,variants):
    require(tuple(variants)==('clean',),'Only clean demonstrations are permitted')
    sources=evidence()
    seal=snapshot(base)
    source=base/'source/original.json'
    if source.exists():require(load(source)==sources,'Scene history changed')
    else:dump(source,sources)
    variants=tuple(variants)
    docs={v:manifest(base,v,seal) for v in variants}
    known={v:{r['slot']:r['seed'] for r in doc['episodes']} for v,doc in docs.items()}
    plan=[(t,s) for t,s in cases() if not all(s in known[v] for v in variants)]
    if not plan:return
    require(shutil.disk_usage(base).free>12*1024**3,'Less than 12 GiB available')
    log(base,'수집 시작 · 학습 250개 + 검증 25개 · 20 Hz 제어 + 500 Hz PhysX · RTX PathTracing 16 spp / 8 bounces')
    status(base,'collect','PhysX와 RTX 카메라 준비',variant=variants[0],done=len(known[variants[0]]),total=275)
    start=time.monotonic()
    with Queue(base) as q:
        def submit(t,s,attempt):
            pending=[v for v in variants if s not in known[v]]
            used={known[v][s] for v in variants if s in known[v]}
            require(len(used)<=1 and attempt<6,f'Unpaired scene slot {s}')
            seed=next(iter(used)) if used else s+attempt*1000
            return t,s,attempt,[q.send5(v,t,seed,'demo') for v in pending]
        queue=deque()
        for i,(t,s) in enumerate(plan):
            queue.append(submit(t,s,0))
            if len(queue)<2*q.n and i!=len(plan)-1:continue
            while queue:
                t,s,attempt,jobs=queue.popleft()
                results=[q.take(j) for j in jobs]
                if any(not r[0]['success'] for r in results):
                    for j,(r,z,file) in zip(jobs,results):
                        dump(base/'diagnostics'/f"expert_{j['variant']}_{s}.json",r)
                    raise RuntimeError(f'Expert did not complete original slot {s}: {[r[0]["reason"] for r in results]}')
                for j,r in zip(jobs,results):demo_commit(base,j,s,r,docs[j['variant']])
                if i!=len(plan)-1:break
    for v,d in docs.items():
        require(d['counts']=={t:55 for t in TASKS},'Incomplete expert collection')
    log(base,f'수집 완료 · {time.monotonic()-start:.1f}초')
    status(base,'collect','시범 수집 완료',variant=variants[-1],done=275,total=275,busy=False)

