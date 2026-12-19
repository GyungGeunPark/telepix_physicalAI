"""Offline diagnostic. Interchange two prompts without changing pixels, robot state or calibration."""
from pathlib import Path
import numpy as np
from bench_io import arrayfile, sha, dump, load, log

KEYS=("states","features","seeds","rgb","lighting")
WINDOWS=((76,86),(99,110),(125,140))

def audit_pair(folder):
    base=folder.parent/'inputs.npz'
    alternate=folder/'prompt_inputs.npz'
    opposite=folder/'prompt_predictions.npz'
    ordinary=folder/'predictions.npz'
    meta=load(folder/'policy.json')
    if sha(base)!=meta["input_sha256"] or sha(ordinary)!=meta["output_sha256"]:
        raise ValueError("Original test observation or policy changed")
    with (np.load(base,allow_pickle=False) as src,np.load(alternate,allow_pickle=False) as extra,
          np.load(ordinary,allow_pickle=False) as normal,np.load(opposite,allow_pickle=False) as other):
        mask=np.isin(src["tasks"],["inspect","rotate"])
        primary=src["tasks"][mask]
        swapped=np.where(primary=="rotate","inspect","rotate")
        if (mask.sum()!=40 or not all(np.array_equal(extra[k],src[k][mask]) for k in KEYS)
                or not np.array_equal(extra["tasks"],swapped) or not np.array_equal(extra["tasks"],other["tasks"])
                or not np.array_equal(extra["seeds"],other["seeds"]) or str(other["input_sha256"])!=sha(alternate)
                or str(other["checkpoint_sha256"])!=meta["checkpoint_sha256"]):
            raise ValueError("The counterfactual inputs are not matched")
        yaw0=normal['actions'][mask,:,4]
        yaw1=other['actions'][:,:,4]
        if yaw1.shape!=(40,144) or not np.isfinite(yaw1).all():raise ValueError("Unexpected command shape")
        angles=np.where((primary=='rotate')[:,None],yaw0,yaw1)
        steady=np.where((primary=='inspect')[:,None],yaw0,yaw1)
        def match(yaw,required):
            tol=np.deg2rad(10)
            return np.logical_and.reduce([np.all(np.abs(yaw[:,s:e]-target)<=tol,axis=1)
                        for (s,e),target in zip(WINDOWS,required,strict=True)])
        a=match(angles,(-np.pi/2,0.,np.pi/2))
        b=match(steady,(0.,0.,0.))
        return dict(n=40,rotate=int(a.sum()),front=int(b.sum()),paired=int((a&b).sum()),
                    failed_seeds=extra["seeds"][~(a&b)].tolist(),tolerance_deg=10,intervals=WINDOWS,
                    input_sha256=sha(alternate),output_sha256=sha(opposite),checkpoint_sha256=meta['checkpoint_sha256'])

