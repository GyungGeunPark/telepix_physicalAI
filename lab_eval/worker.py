"""Isolated Hard worker. Only verified evaluation resets and policy commands are allowed."""
from pathlib import Path
import json
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np

from inspection5.spec import CAMERA_TASKS, LANGUAGE, MODELS, wb_lut
from inspection5.worker import write_npz
from isaac_trials import Arm, pose
from lab_eval.environment import expected


def checked_scene(request, config):
    panel = request['mode'] == 'panel'
    if (request['variant'] != 'hard' or config.get('mode') != 'hard'
            or request['language'] != LANGUAGE or request['task'] not in config['tasks']
            or request['environment'] != config['environment']
            or request['mode'] not in ('panel', 'policy')
            or request['model'] != ('demo' if panel else config['model'])
            or config['model'] not in MODELS or ('actions' in request) == panel):
        raise ValueError('Invalid Hard evaluation request')
    row = expected('hard', request['task'], request['seed'], config['environment'])
    if row != request['spec']:
        raise ValueError('Hard scene changed in transit')
    return row


def panel_image(renderer, arm, row, path):
    import cv2
    from hard5.background import apply as texture
    from hard5.light import apply
    from inspection5.scene import prepare, render_obstacle

    prepare(renderer, row)
    render_obstacle(renderer.stage, row['obstacle'])
    texture(renderer.stage, row['texture'])
    light = dict(row['lighting'])
    lut = wb_lut(light.pop('wb_kelvin'))
    apply(renderer.stage, light)
    renderer.draw(arm, ['bench'])
    frame = renderer.draw(arm, ['bench'])['bench']
    write_npz(path.with_suffix('.rgb.npz'), rgb=cv2.LUT(frame, lut),
              lighting=np.array(json.dumps(row['lighting'], sort_keys=True)))


def serve(work, role):
    config = json.loads((work.parent/'request.json').read_bytes())['config']
    physics = role == 'physics0'
    if physics:
        from inspection5.physics import Physics, run
        engine = Physics()
    else:
        from isaac_views import Renderer, start_app
        from inspection5.manual_worker import _render
        engine = start_app()
    sys.path.append(str(ROOT/'.venv/lib/python3.12/site-packages'))
    from bench_io import dump
    arm = renderer = None
    i = 0
    try:
        while True:
            ticket = work / f'{role}_{i}.json'
            if not ticket.exists():
                if (work/'stop').exists():
                    break
                time.sleep(.018)
                continue
            request = json.loads(ticket.read_bytes())
            row = checked_scene(request, config)
            rig = 'inspect' if row['task'] in CAMERA_TASKS else 'fit'
            if arm is None or arm.task != rig:
                if renderer is not None:
                    renderer.close()
                    renderer = None
                arm = Arm(rig)
            path = work / (request['key'] + '.npz')
            panel = request['mode'] == 'panel'
            actions = None if panel else np.asarray(request['actions'], dtype=np.float32)
            if physics:
                write_npz(path, **run(engine, arm, row, actions=actions, initial=panel))
            else:
                while not path.exists():
                    if (work/'stop').exists():
                        return
                    time.sleep(.025)
                with np.load(path, allow_pickle=False) as data:
                    raw = dict(data)
                if (float(raw['table_z']) != row['table_z'] or
                        (not panel and not np.array_equal(raw['actions'], actions))):
                    raise ValueError('Hard physics and rendering inputs differ')
                pose(arm, raw, 0)
                if renderer is None:
                    views = ['left', 'right', 'wrist', 'bench'] + (['inspection'] if rig == 'inspect' else [])
                    renderer = Renderer(arm, names=views, spp=16, depth=8)
                if panel:
                    panel_image(renderer, arm, row, path)
                else:
                    # Use the same multiview encoder as manual collection, never its expert.
                    _render(renderer, arm, raw, row, request, path)
            i += 1
        dump(work/(role+'.done'), dict(count=i))
    finally:
        if renderer is not None:
            renderer.close()
        if physics:
            engine.close()
        else:
            engine.close(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == '__main__':
    work, role = Path(sys.argv[1]), sys.argv[2]
    try:
        serve(work, role)
    except BaseException:
        (work/(role+'.failed')).write_text(traceback.format_exc())
        raise
