"""Read the exact policy commands the audited camera-task rows executed."""
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
from bench_io import dump
from dynamic5.report import csvdata, ensure
from inspection5.spec import MODELS, cases

TASKS = ('inspect','rotate')


def assess(row, actions):
    """Report command intent separately from measured two-finger contact."""
    cmd=np.ascontiguousarray(actions)
    ensure(cmd.shape==(144,5) and np.isfinite(cmd).all()
           and hashlib.sha256(cmd.tobytes()).hexdigest()==row['actions_sha256'],
           'Command digest mismatch')
    ensure(row['task'] in TASKS and set(np.unique(cmd[:,3]))<={0,1},'Unexpected gripper commands')
    yaw=np.rad2deg(cmd[:,4].astype(float))
    left=np.flatnonzero(abs(yaw+90)<=10)
    return dict(min_command_z_mm=round(1000*float(cmd[:,2].min()),3),
                last_open=int(cmd[-1,3]==0),
                open_in_last_8=int(np.any(cmd[-8:,3]==0)),
                holding=int(row['metrics']['holding']),
                left_tick=int(left[0]+1) if left.size else None,
                missing_left_command=int(not left.size) if row['task']=='rotate' else None,
                success=int(row['success']),reason=row['reason'])


def check(bases,pairs,out):
    samples=[]
    lookup={key:i for i,key in enumerate(cases(True))}
    groups=defaultdict(list)
    for j,(lang,b) in enumerate(zip(('en','ko'),bases,strict=True)):
        for v in ('easy','hard'):
            for m in MODELS:
                with np.load(b/v/'eval'/m/'predictions.npz',allow_pickle=False) as z:
                    seq=z['actions']
                    ensure(list(zip(z['tasks'],z['seeds']))==list(lookup),'Prediction order')
                for pair in pairs:
                    row=pair[j]
                    t=row['task']
                    if t not in TASKS or row['variant']!=v or row['model']!=m:
                        continue
                    seed=row['seed']
                    s=dict(language=lang,variant=v,model=m,task=t,seed=seed,
                           instruction_id=row['instruction_id'],table_offset_mm=row['table_offset_mm'],command_sha256=row['actions_sha256'],
                           **assess(row,seq[lookup[t,seed]]))
                    groups[lang,v,m,t].append(s)
                    samples.append(s)
    ensure(len(samples)==3200 and len(groups)==32 and all(len(records)==100 for records in groups.values()),
           'Need 100 recorded cases per inspection group')
    dump(Path(out),csvdata(samples))
    return groups

