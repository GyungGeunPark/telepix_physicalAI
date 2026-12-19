"""Static optical fixture test, rendered under bracketed USD lights."""
import sys, json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base),str(base / 'src')]
from isaac_lighting import CONFIG,apply,profile
from isaac_views import Renderer,start_app,close_app
from isaac_arm import Arm
from isaac_score import _image_check
app=start_app()
try:
    sys.path.append(str(base/'.venv/lib/python3.12/site-packages'))
    from bench_io import features,dump
    from PIL import Image
    a=Arm("rotate")
    r=Renderer(a,spp=16,depth=8)
    out=Path(sys.argv[-1])
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    views=[]
    for j,(bracket,temp) in enumerate([(0,0),(1,1),(0,1),(1,0),(0,0)]):
        rig={k:CONFIG[k][bracket] for k in ('dome','key','fill')}
        rig['kelvin']=CONFIG["kelvin"][temp]
        apply(r.stage,rig)
        a.reset()
        a.data.xpos[a.peg_body]=[.55,-.124,.238]
        a.data.xmat[a.peg_body]=np.eye(3).ravel()
        a.data.xpos[a.socket_body]=[.57,.084,.2]
        r.draw(a)
        f=r.draw(a)
        views.append(np.hstack([f[n] for n in ('left','right','wrist')]))
        err=np.linalg.norm((features(f["bench"],"rotate")-[.55,-.124,.57,.084]).reshape(2,2),axis=1)*1000
        row=dict(rig=rig,mean=[float(f[k].mean()) for k in ('left','right','wrist','bench')],error_mm=err.tolist(),markers=[])
        for name,yaw in [('left',-np.pi/2),('front',0.),('right',np.pi/2)]:
            a.move([.57,.084,.357],yaw,.026)
            a.data.xpos[a.peg_body]=[.57,.084,.341]
            c,s=np.cos(yaw),np.sin(yaw)
            a.data.xmat[a.peg_body]=[c,-s,0.,s,c,0.,0.,0.,1.]
            row["markers"].append(_image_check(r.draw(a)['inspection'],name,[127.5,127.5]))
        print('OPTICAL',row,flush=True)
        records.append(row)
    delta=[float(np.abs(views[0][:,i:i+480].astype(float)-views[1][:,i:i+480]).mean()) for i in (0,480,960)]
    Image.fromarray(np.vstack(views[:2])).save(out/'lights.jpg', quality=94)
    dump(out/'check.json',dict(test="static optical fixture, not scored trials",records=records,mean_absolute_rgb_delta=delta))
    assert min(delta)>4 and all(m[0] for row in records for m in row['markers'])
    r.close()
finally:
    close_app(app)
