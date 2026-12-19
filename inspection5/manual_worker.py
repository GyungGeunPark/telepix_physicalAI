"""Headless worker for custom manual scenes. Never accepts policy or evaluation jobs."""
from pathlib import Path
import json
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np

from inspection5.manual_environment import scene, expert_actions
from inspection5.spec import CAMERA_TASKS, LANGUAGE, wb_lut
from inspection5.worker import write_npz
from isaac_trials import Arm, TICKS, pose


def checked_scene(request):
    if (request['mode'] != 'demo' or request['model'] != 'demo' or request['variant'] != 'clean'
            or request['language'] != LANGUAGE or 'actions' in request):
        raise ValueError('Unexpected manual demonstration request')
    row = scene(request['task'], request['seed'], request['environment'])
    if row != request['spec']:
        raise ValueError('Manual scene changed in transit')
    return row


def _render(renderer, arm, raw, row, request, path):
    import cv2
    from bench_io import dump, save_movie
    from hard5.background import apply as apply_texture
    from hard5.light import apply as apply_lighting
    from inspection5.scene import prepare, render_obstacle
    prepare(renderer, row)
    render_obstacle(renderer.stage, row['obstacle'])
    apply_texture(renderer.stage, row['texture'])
    lights = dict(row['lighting'])
    lut = wb_lut(lights.pop('wb_kelvin'))
    apply_lighting(renderer.stage, lights)
    renderer.draw(arm, ['bench'])
    frames, overhead, camera = [], [], []
    for t in TICKS:
        pose(arm, raw, t)
        image = renderer.draw(arm)
        overhead.append(cv2.LUT(image['bench'], lut))
        if row['task'] in CAMERA_TASKS:
            camera.append(cv2.LUT(image['inspection'], lut))
        strip = cv2.LUT(np.concatenate([image[c] for c in ('left', 'right', 'wrist')], axis=1), lut)
        frames.append(strip)
        if request['live'] and t % 8 == 0:
            root = path.parent.parent
            dump(root / 'live.jpg', cv2.imencode('.jpg', strip[:, :, ::-1], [1, 92])[1].tobytes())
            dump(root / 'live.json', dict(row, variant='manual', environment=request['environment'],
                                         step=int(t), model='demo', label='demo'))
    save_movie(path.with_suffix('.mp4'), frames)
    extra = {}
    if camera:
        import imageio_ffmpeg as ff
        stream = ff.write_frames(str(path.with_suffix('.inspection.mp4')), (256, 256), fps=5,
                                 codec='libx264', quality=8,
                                 output_params=['-threads','1','-preset','veryfast','-movflags','+faststart'])
        next(stream)
        try:
            for image in camera:
                stream.send(image)
        finally:
            stream.close()
        extra['inspection'] = camera
    write_npz(path.with_suffix('.rgb.npz'), rgb=overhead,
              lighting=np.array(json.dumps(row['lighting'], sort_keys=True)), **extra)


def serve(work, role):
    physics = role == 'physics0'
    if physics:
        from inspection5.physics import Physics, run
        engine = Physics()
    else:
        from isaac_views import start_app, Renderer
        engine = start_app()
    sys.path.append(str(ROOT / '.venv/lib/python3.12/site-packages'))
    from bench_io import dump
    arm = renderer = None
    count = 0
    dump(work / (role + '.ready'), dict(pid=os.getpid()))
    try:
        while True:
            job = work / f'{role}_{count}.json'
            if not job.is_file():
                if (work / 'stop').exists():
                    break
                time.sleep(.018)
                continue
            request = json.loads(job.read_bytes())
            row = checked_scene(request)
            rig = 'inspect' if row['task'] in CAMERA_TASKS else 'fit'
            if arm is None or arm.task != rig:
                if renderer is not None:
                    renderer.close()
                    renderer = None
                arm = Arm(rig)
            path = work / (request['key'] + '.npz')
            if physics:
                write_npz(path, **run(engine, arm, row, actions=expert_actions(row)))
            else:
                while not path.is_file():
                    if (work / 'stop').exists():
                        return
                    time.sleep(.025)
                with np.load(path, allow_pickle=False) as file:
                    raw = dict(file)
                if float(raw['table_z']) != row['table_z'] or not np.array_equal(raw['actions'], expert_actions(row)):
                    raise ValueError('Physics and rendering settings differ')
                pose(arm, raw, 0)
                if renderer is None:
                    views = ['left', 'right', 'wrist', 'bench'] + (['inspection'] if rig == 'inspect' else [])
                    renderer = Renderer(arm, names=views, spp=16, depth=8)
                _render(renderer, arm, raw, row, request, path)
            count += 1
        dump(work / (role + '.done'), dict(count=count))
    finally:
        if renderer is not None:
            renderer.close()
        if physics:
            engine.close()
        else:
            engine.close(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == '__main__':
    folder, worker = Path(sys.argv[1]), sys.argv[2]
    try:
        serve(folder, worker)
    except BaseException:
        (folder / (worker + '.failed')).write_text(traceback.format_exc())
        raise
