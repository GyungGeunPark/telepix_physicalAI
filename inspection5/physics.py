"""Shared 20 Hz servo, plus a free industrial test piece for the two camera tasks."""
import numpy as np

from hard5 import physics as base
from hard5.physics import H, POST_PATHS, SEAT_HEIGHT, TABLE_Z, guard_posts, table_height
from isaac_contact import _pads, _stage
from isaac_trials import reference as inspection_reference

INSPECTION = ('inspect', 'rotate')
ASSEMBLY = ('fit', 'stack', 'panel')


def reference(spec):
    task = spec['task']
    if task in ASSEMBLY:
        return base.reference(spec)
    if task not in INSPECTION:
        raise ValueError(task)
    if spec.get('obstacle') is not None or table_height(spec) != TABLE_Z:
        raise ValueError('Demonstrations must use the Clean condition')
    # Allow the full 24-tick approach for the expanded XY workspace. Turn while
    # transferring, then settle at each face before the 5 Hz camera exposures.
    plan = inspection_reference(task, spec['pick_xy'], spec['goal_xy'])
    plan[:24, 2] = .397
    plan[64:, :2] = spec['goal_xy']
    if task == 'rotate':
        plan[64:96, 4] = -np.pi / 2
        plan[96:116, 4] = 0.
        plan[116:, 4] = np.pi / 2
    return plan


def stage_for(spec, pads):
    if spec['task'] in ASSEMBLY:
        return base.stage_for(spec, pads)
    if spec['task'] not in INSPECTION:
        raise ValueError(spec['task'])
    from pxr import Gf, Sdf

    z = table_height(spec)
    posts = guard_posts(spec['obstacle'], z)
    # The camera reference is a painted reticle, not an insertion fixture.
    stage = _stage('inspect', spec['pick_xy'], spec['goal_xy'], pads, posts[0] if posts else None)
    for path in ('/Table', '/Part'):
        move = stage.GetPrimAtPath(path).GetAttribute('xformOp:translate')
        if not move.Set(move.Get() + Gf.Vec3d(0, 0, z - TABLE_Z)):
            raise RuntimeError(f'Cannot update height of {path}')
    layer = stage.GetRootLayer()
    for i, post in enumerate(posts[1:], 1):
        # Copy the first collider with its physics material and contact offsets.
        if not Sdf.CopySpec(layer, Sdf.Path(POST_PATHS[0]), layer, Sdf.Path(POST_PATHS[i])):
            raise RuntimeError('Could not create extra inspection prop')
        prim = stage.GetPrimAtPath(POST_PATHS[i])
        if not (prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*post['center'])) and
                prim.GetAttribute('xformOp:scale').Set(Gf.Vec3f(*post['half']))):
            raise RuntimeError('Could not position inspection prop')
    return stage


class Physics(base.Physics):
    """Same contact solver, pad motion and prop forces, without a fictitious seat."""

    def reset(self, spec, pad_poses):
        self.inspection = spec['task'] in INSPECTION
        if not self.inspection:
            return super().reset(spec, pad_poses)
        import omni.physics.tensors as tensors

        if self.app is None:
            raise RuntimeError('Closed PhysX engine')
        self._last = _pads(pad_poses)
        self._release()
        self.peaks = np.zeros(len(guard_posts(spec['obstacle'], table_height(spec))), dtype=float)
        self.sorting = False
        self._stage = stage_for(spec, self._last)
        stage_id = self._cache.Insert(self._stage).ToLongInt()
        self._sim.attach_stage(stage_id)
        self._time = 0.
        self._step()
        self._view = tensors.create_simulation_view('numpy', stage_id=stage_id)
        self._part = self._view.create_rigid_body_view('/Part')
        self._pads = self._view.create_rigid_body_view('/Pad*')
        filters = ['/Pad0', '/Pad1']
        if self._pads.prim_paths != filters or self._part.count != 1:
            raise RuntimeError('Unexpected inspection actor order')
        filters.extend(POST_PATHS[:len(self.peaks)])
        self._contacts = self._view.create_rigid_contact_view('/Part', filters)
        if self._contacts.sensor_count != 1 or self._contacts.filter_count != len(filters):
            raise RuntimeError('Missing inspection contact filters')
        for _ in range(59):
            self._step()
        return self._read()

    def _read(self):
        part, hits, other, forces = super()._read()
        if self.inspection:
            hits = np.array([hits[0], hits[1], False])
        return part, hits, other, forces


def run(engine, arm, spec, actions=None, initial=False):
    if actions is None and not initial:
        actions = reference(spec)
    return base.run(engine, arm, spec, actions=actions, initial=initial)
