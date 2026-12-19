"""Headless Isaac Lab path-tracing worker for sequences of actual robot poses.

Use a separate process from physics. One app owns the stage. Reuse one Renderer
across a task, call close() before changing tasks, and finally close the app.
The deployment must include the recorded USD assets.

For a camera-only check using Arm, run isaac_views.py --calibrate --spp 16.
The comparison benchmark replays old MuJoCo expert poses solely for visual
parity. Neither diagnostic counts as a PhysX rollout or policy evaluation.
"""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from isaac_assets import CACHE, SIZES, TASKS, body_matrix, optical_pose


def start_app():
    """Launch once in ust. All geometry and textures are local files."""
    os.environ.pop('DISPLAY',None)
    from isaaclab.app import AppLauncher
    return AppLauncher(headless=True,enable_cameras=True,visualizer=[],
        kit_args='--/app/extensions/registryEnabled=false --/app/fastShutdown=true').app


def close_app(app):
    """Call once from a finally block. Kit fast shutdown exits the process."""
    import traceback
    error = sys.exception()
    if error is not None:
        traceback.print_exception(error)
    if isinstance(error, SystemExit):
        code = error.code if isinstance(error.code,int) else int(error.code is not None)
    else:
        code = 130 if isinstance(error, KeyboardInterrupt) else int(error is not None)
    app.close(exit_code=code)


class Renderer:
    def __init__(self, env, *, spp=32, depth=8, names=None, realtime=False):
        import carb.settings
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom

        self.app = omni.kit.app.get_app()
        self.task = env.task
        if self.task not in TASKS or spp <= 0 or depth <= 0:
            raise ValueError('Invalid task or render settings')
        self.names = (names,) if isinstance(names,str) else tuple(names or SIZES)
        if set(self.names) - SIZES.keys() or len(self.names) != len(set(self.names)):
            raise ValueError(f'Unknown or duplicate camera names {self.names}')
        path = CACHE / f'{self.task}.usdc'
        if not path.is_file():
            raise FileNotFoundError(f'{path} missing. Restore the original USD files from the runtime package.')
        meta = json.loads(path.with_suffix('.json').read_text())
        self.ctx = omni.usd.get_context()
        if not self.ctx.open_stage(str(path)):
            raise RuntimeError(f'Could not open stage {path}')
        self.stage = self.ctx.get_stage()
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport:
            viewport.updates_enabled = False
        settings = carb.settings.get_settings()
        self.cfg = {'/rtx/rendermode':'PathTracing','/rtx/pathtracing/spp':spp,
               '/rtx/pathtracing/totalSpp':spp,'/rtx/pathtracing/clampSpp':spp,
               '/rtx/pathtracing/maxBounces':depth,'/rtx/pathtracing/optixDenoiser/enabled':True,
               '/rtx/domeLight/visibleInPrimaryRay':True}
        if realtime:
            self.cfg = {'/rtx/rendermode':'RealTimePathTracing','/rtx/rtpt/maxBounces':3,
                        '/rtx/post/dlss/execMode':2,'/rtx/domeLight/visibleInPrimaryRay':True}
        for key,value in self.cfg.items():
            settings.set(key,value)
        rep.orchestrator.set_capture_on_play(False)
        def xform(path):
            return UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
        self.bodies = [(env.model.body(n).id,xform(p)) for n,p in meta['bodies'].items() if n!='world']
        self.wrist = xform('/World/wrist')
        self.products = {}
        for n in self.names:
            rp = rep.create.render_product('/World/'+n, SIZES[n], name='TelePIX_'+n)
            annot = rep.AnnotatorRegistry.get_annotator('rgb')
            annot.attach([rp])
            self.products[n] = (rp,annot)
        self._sync(env)
        for _ in range(16):
            self.app.update()

    def _sync(self,env):
        for i,op in self.bodies:
            op.Set(body_matrix(env,i))
        self.wrist.Set(optical_pose(env,'wrist')[0])

    def draw(self, env, names=None):
        """Update every link and optical pose and copy all requested RGB images."""
        import numpy as np
        if self.task != env.task or self.stage is None:
            raise ValueError("Renderer closed or task changed")
        self._sync(env)
        self.app.update()
        images = {}
        requested = (names,) if isinstance(names,str) else names or self.names
        for name in requested:
            data = self.products[name][1].get_data()
            if isinstance(data,dict):
                data = data['data']
            w,h = SIZES[name]
            if data.shape[:2] != (h,w) or data.dtype != np.uint8:
                raise RuntimeError(f'Invalid {name} annotator output {data.shape} {data.dtype}')
            images[name] = data[:,:,:3].copy()
        return images

    def close(self):
        if self.stage is None:
            return
        for rp,annot in self.products.values():
            annot.detach([rp])
            rp.destroy()
        self.products.clear()
        self.bodies.clear()
        self.wrist = None
        self.stage = None
        self.ctx.close_stage()
        self.app.update()


def calibrate(spp):
    """Check optical alignment with known poses. No episode or dynamics."""
    import numpy as np
    from PIL import Image
    from isaac_arm import Arm
    from isaac_score import _image_check
    sys.path.append(str(ROOT / '.venv/lib/python3.12/site-packages'))
    from bench_io import features

    out = CACHE.parent / 'arm'
    out.mkdir(parents=True,exist_ok=True)
    arm = Arm('rotate')
    arm.data.xpos[arm.peg_body] = [.55, -.124, .238]
    arm.data.xpos[arm.socket_body] = [.57, .084, .2]
    r = Renderer(arm, spp=spp)
    try:
        features_xy = features(r.draw(arm, 'bench')['bench'], arm.task)
        nominal = np.array([.55, -.124, .57, .084])
        error = np.linalg.norm((features_xy - nominal).reshape(2, 2), axis=1)
        report = dict(test='Synthetic optical calibration only, no dynamics', spp=spp,
                      features=features_xy.tolist(), error_mm=(error * 1000).tolist(), markers={})
        for name, yaw in [('left', -np.pi/2), ('front', 0.), ('right', np.pi/2)]:
            arm.move([.57, .084, .357], yaw, .026)
            arm.data.xpos[arm.peg_body] = [.57, .084, .341]
            c, s = np.cos(yaw), np.sin(yaw)
            arm.data.xmat[arm.peg_body] = [c, -s, 0., s, c, 0., 0., 0., 1.]
            frames = r.draw(arm)
            valid, pixels, stripe = _image_check(frames['inspection'], name, [127.5,127.5])
            report['markers'][name] = dict(ok=valid, pixels=pixels, stripe=stripe)
            Image.fromarray(np.hstack([frames[n] for n in ('left','right','wrist')])).save(out/(name+'.png'))
            Image.fromarray(frames['inspection']).save(out/(name+'_inspection.png'))
        report['ok'] = all(v['ok'] for v in report['markers'].values())
        (out/'check.json').write_text(json.dumps(report,indent=2)+'\n')
        print('RESULT',report,flush=True)
        if not report['ok']:
            raise RuntimeError('Optical marker check failed')
    finally:
        r.close()
