"""Shared queue lifecycle and frame transport for the inspection workers."""
from pathlib import Path
import os, subprocess, time, shutil
import numpy as np
from bench_io import ROOT

SPP=16
CONFIG=dict(engine="Isaac Lab",physics="PhysX",shader="RTX",spp=SPP,path_depth=8,denoiser="OptiX",
            observation=[192,192],video=[1440,272],view_names=["left","right","wrist"],fps=5)
LAUNCH=ROOT.parent/"3humanoid/UBTech_walker_S2/simulation/python.sh"

def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)

class Pipeline:
    def __init__(self,run,n):
        self.run=run
        self.root=run/f".spool_{time.time_ns()}"
        self.root.mkdir()
        self.number=0
        self.physical=0
        self.n=n
        self.children={}
        self.logs=[]
        if os.environ.get('TELEPIX_IN_UST')!='1':raise RuntimeError("Requires ust")
    def __exit__(self,exc,value,tb):
        (self.root/'stop').touch()
        for key,p in self.children.items():
            try:p.wait(timeout=45 if exc is None else 5)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        for f in self.logs:f.close()
        if not exc:
            for key,p in self.children.items():
                if p.returncode or not (self.root/(key+".done")).exists():
                    raise RuntimeError(f"{key} abnormal exit: see {self.root}")
            saved=self.run/'logs'/self.root.name[1:]
            saved.mkdir(parents=True,exist_ok=True)
            for path in self.root.glob('*.log'):path.replace(saved/path.name)
            shutil.rmtree(self.root)
    def fetch(self,job):
        path=self.root/job["key"]
        deadline=time.monotonic()+360
        while not path.with_suffix(".rgb.npz").exists():
            for k,p in self.children.items():
                if p.poll() is not None or (self.root/(k+'.failed')).exists():
                    raise RuntimeError(f"{k} failed. See {self.root}/{k}.log")
            if time.monotonic()>deadline:raise TimeoutError(str(path))
            time.sleep(.04)
        raw=read(path.with_suffix('.npz'))
        images=read(path.with_suffix('.rgb.npz'))
        for suffix in ('.npz','.rgb.npz'):path.with_suffix(suffix).unlink()
        return raw,images,path.with_suffix('.mp4')
