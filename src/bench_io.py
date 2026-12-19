"""Shared I/O and calibrated RGB observation of the TelePIX tabletop."""
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable]="1"
os.environ.setdefault("MUJOCO_GL","egl")
import json, time, hashlib, datetime as dt
from pathlib import Path
import cv2
import numpy as np

cv2.setNumThreads(1)
SIDE=192
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dump(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.part')
    if isinstance(data,bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1,
                                  default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+"\n")
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def log(run,message):
    row=f"{time.strftime('%H:%M:%S')}  {message}"
    with open(run/"progress.log","a",encoding="utf-8") as f:
        print(row,file=f,flush=True)
    print(row,flush=True)


def status(run,phase,message,*,task="",model="",done=0,total=0,busy=True,**fields):
    dump(run/"status.json",dict(phase=phase,task=task,model=model,done=done,total=total,
         message=message,busy=busy,updated=dt.datetime.now().astimezone().isoformat(),**fields))


def features(rgb,task):
    """Locate fixture and part from visible material edges, not simulation coordinates."""
    if rgb.shape!=(SIDE,SIDE,3) or rgb.dtype!=np.uint8:
        raise ValueError("Expected 192x192 RGB image")
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    cx=(SIDE-1)/2
    focal=(SIDE/2)/np.tan(np.deg2rad(25.5)/2)
    out=[]
    for i,(mask,top) in enumerate((( (r>82)&(r>1.8*g)&(r>1.65*b),.276),
                 ((b>65)&(b>1.58*g)&(b>1.9*r),.232 if task in ("peg","fit") else .201))):
        mask[:,:44]=False
        mask[:,153:]=False
        if i:
            mask[95:]=False
        else:
            mask[:96]=False
        ys,xs=np.nonzero(mask)
        if len(xs)<60:
            raise ValueError(f"Missing visual marker {i}: {len(xs)} visible pixels")
        # The two saturated finishes are confined to the cap and fixture rim.
        # Back-project each visible marker onto its machined top surface.
        x,y=(xs.min()+xs.max())*.5,(ys.min()+ys.max())*.5
        z=top
        out.extend([.55+(x-cx)*(1.10-z)/focal,(cx-y)*(1.10-z)/focal])
    return np.array(out,np.float32)


def panel(env):
    """Two fixed views and a wrist-relative exposure from the same physics tick."""
    return np.concatenate([env.render(480,272,n) for n in ("left","right","wrist")],axis=1)


def save_movie(path,frames):
    import imageio_ffmpeg as ff
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".part.mp4")
    gen=ff.write_frames(str(tmp),(1440,272),fps=5,codec="libx264",quality=8,
                        output_params=["-threads","2","-preset","veryfast","-movflags","+faststart"])
    next(gen)
    try:
        for frame in frames:gen.send(frame)
    finally:
        gen.close()
    if tmp.stat().st_size<1000:raise RuntimeError("video encoding failed")
    tmp.replace(path)


def arrayfile(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".part")
    with open(tmp,'wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)


