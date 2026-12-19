"""A single persistent Isaac application per worker, separate dynamics and RTX stages."""
from pathlib import Path
import os,sys,time,json,traceback
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root / 'src')]
import numpy as np
from inspection5.spec import scene,wb_lut,CAMERA_TASKS
from isaac_trials import Arm,pose,TICKS

def write_npz(path,**fields):
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:np.savez(f,**fields)
    tmp.replace(path)

def serve(work,role):
    if role=='physics0':
        from inspection5.physics import Physics,run
        
        engine=Physics()
    else:
        from isaac_views import start_app,Renderer
        from hard5.light import apply
        from hard5.background import apply as texture_apply
        from inspection5.scene import render_obstacle
        from inspection5.scene import prepare
        engine=start_app()
    sys.path.append(str(root/'.venv/lib/python3.12/site-packages'))
    import cv2
    from bench_io import dump,save_movie
    arm=None
    renderer=None
    i=0
    dump(work/(role+'.ready'),dict(pid=os.getpid()))
    try:
        while True:
            job=work/f'{role}_{i}.json'
            if not job.exists():
                if (work/'stop').exists():break
                time.sleep(.018);continue
            p=json.loads(job.read_text())
            prefix=work/p['key']
            spec=scene(p['task'],p['seed'],p['variant']=='hard')
            if spec!=p['spec']:raise ValueError('Scene protocol changed')
            rig = 'inspect' if spec['task'] in CAMERA_TASKS else 'fit'
            if arm is None or arm.task != rig:
                if renderer is not None:
                    renderer.close()
                    renderer=None
                arm=Arm(rig)
            path=prefix.with_suffix('.npz')
            if role=='physics0':
                cmd=np.array(p['actions'],np.float32) if 'actions' in p else None
                if (p['mode']=='policy')!=(cmd is not None):raise ValueError('Policy command provenance')
                if p['mode']=='panel':
                    raw=run(engine,arm,spec,initial=True)
                else:
                    raw=run(engine,arm,spec,actions=cmd)
                write_npz(path,**raw)
            else:
                while not path.exists():
                    if (work/'stop').exists():return
                    time.sleep(.025)
                with np.load(path,allow_pickle=False) as z:raw=dict(z)
                pose(arm,raw,0)
                if renderer is None:
                    renderer=Renderer(arm,names=['left','right','wrist','bench']+(['inspection'] if rig=='inspect' else []),spp=16,depth=8)
                prepare(renderer,spec)
                render_obstacle(renderer.stage,spec['obstacle'])
                texture_apply(renderer.stage,spec['texture'])
                settings=dict(spec['lighting'])
                lut=wb_lut(settings.pop('wb_kelvin'))
                apply(renderer.stage,settings)
                renderer.draw(arm,['bench'])
                settings=np.array(json.dumps(spec['lighting'],sort_keys=True))
                if p['mode']=='panel':
                    f=renderer.draw(arm,['bench'])['bench']
                    write_npz(prefix.with_suffix('.rgb.npz'),rgb=cv2.LUT(f,lut),lighting=settings)
                else:
                    frames=[];rgb=[];inspection=[]
                    for tick in TICKS:
                        pose(arm,raw,tick)
                        frame=renderer.draw(arm)
                        rgb.append(cv2.LUT(frame['bench'],lut))
                        if rig=='inspect':
                            inspection.append(cv2.LUT(frame['inspection'],lut))
                        panel=cv2.LUT(np.concatenate([frame[c] for c in ('left','right','wrist')],axis=1),lut)
                        frames.append(panel)
                        if p['live'] and tick%8==0:
                            folder=work.parent
                            dump(folder/'live.jpg',cv2.imencode('.jpg',panel[:,:,::-1],[1,92])[1].tobytes())
                            dump(folder/'live.json',dict(**spec,variant=p['variant'],
                                step=int(tick),model=p['model'],label=p['model']))
                    save_movie(prefix.with_suffix('.mp4'),frames)
                    extra={}
                    if inspection:
                        extra['inspection']=inspection
                        import imageio_ffmpeg as ff
                        stream=ff.write_frames(str(prefix.with_suffix('.inspection.mp4')), (256,256), fps=5,
                                               codec='libx264', quality=8, output_params=['-threads','1','-preset','veryfast','-movflags','+faststart'])
                        next(stream)
                        try:
                            for image in inspection:stream.send(image)
                        finally:stream.close()
                    write_npz(prefix.with_suffix('.rgb.npz'),rgb=rgb,lighting=settings,**extra)
            i+=1
        dump(work/(role+'.done'),dict(count=i))
    except BaseException:
        (work/(role+'.failed')).write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        if renderer is not None:renderer.close()
        if role=='physics0':engine.close()
        else:engine.close(exit_code=int(sys.exc_info()[0] is not None))

if __name__=='__main__':
    w=Path(sys.argv[1]);role=sys.argv[2]
    try:serve(w,role)
    except BaseException:
        (w/(role+'.failed')).write_text(traceback.format_exc())
        raise
