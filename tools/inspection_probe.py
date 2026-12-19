"""Test the two camera tasks on both sides of a renderer switch. Isolated from training."""
import sys,os
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1] / 'src')]
from inspection5.rollouts import Queue,require,features,camera_clip
from lab_core.locking import lock
from bench_io import dump
root=Path(sys.argv[1]).absolute()
root.mkdir(parents=True,exist_ok=False)
with lock(root.parent/'.robust.lock'), Queue(root) as queue:
    jobs=[queue.send5('clean',task,seed,'demo') for task,seed in [
        ('fit',601000),('stack',611000),('inspect',631000),('rotate',641000),('inspect',631046),('rotate',641053),('panel',621000)]]
    for job in jobs:
        row,arrays,mp4=queue.take(job)
        seed=row['seed']
        print(row['task'],seed,row['success'],row['reason'],str(row['metrics'])[:300])
        dump(root/f'{seed}.json',row)
        camera_clip(root,mp4,'demo',row['task'],seed,row)
        mp4.replace(root/f'{seed}.mp4')
        print(features(arrays['rgb'][0],row['task']))

