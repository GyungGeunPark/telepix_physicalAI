"""Synchronize the reticle, calibrated inspection camera and its physical housing."""
import numpy as np

from hard5 import scene as assembly
from hard5.scene import render_obstacle
from inspection5.physics import ASSEMBLY, INSPECTION, guard_posts, table_height
from inspection5.score import camera_offset


def _move_station(renderer, shift):
    """The tilt and optical calibration stay fixed as the station moves between scenes."""
    from pxr import Gf, UsdGeom, Vt
    cached = getattr(renderer, '_inspection_station', None)
    if cached is None:
        camera = UsdGeom.Camera.Get(renderer.stage, '/World/inspection')
        op = camera.GetOrderedXformOps()[0]
        original = op.Get()
        if not np.allclose(original.ExtractTranslation(), [.960, .084, .323], atol=1.e-7, rtol=0):
            raise ValueError('Unexpected inspection lens origin')
        # The static studio asset groups the bench and the bracket by material.
        # Only the final range in each batch belongs to the inspection camera.
        housing = []
        for i, (_, _, start, end) in enumerate(assembly._STATIC_RANGES):
            if start == end:
                continue
            mesh = UsdGeom.Mesh.Get(renderer.stage, f'/World/Body00/Batch{i:03d}')
            xyz = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
            if xyz.shape != (end, 3):
                raise ValueError('Unexpected inspection camera geometry')
            housing.append((mesh, start, xyz[start:].copy()))
        cached = renderer._inspection_station = op, original, housing
    op, original, housing = cached
    pose = Gf.Matrix4d(original)
    pose.SetTranslateOnly(original.ExtractTranslation() + Gf.Vec3d(*map(float, shift)))
    if not op.Set(pose) or op.Get() != pose:
        raise RuntimeError('Inspection lens pose rejected')
    for mesh, start, points in housing:
        xyz = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        xyz[start:] = points + shift
        extent = np.stack((xyz.min(axis=0), xyz.max(axis=0)))
        if not (mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz)) and
                mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))):
            raise RuntimeError('Inspection bracket pose rejected')


def prepare(renderer, spec):
    if spec['task'] in ASSEMBLY:
        return assembly.prepare(renderer, spec)
    if spec['task'] not in INSPECTION or renderer.task not in INSPECTION:
        raise ValueError('Inspection requires the tagged inspection USD')
    from pxr import UsdGeom
    z = table_height(spec)
    guard_posts(spec['obstacle'], z)
    # Original inspect.usdc supplies all three colored tags, registration
    # stripes and the blue reticle. The reticle rides on the physical table.
    camera = UsdGeom.Camera.Get(renderer.stage, '/World/bench')
    camera.GetFocalLengthAttr().Set(float(18 / np.tan(np.deg2rad(35.5) / 2)))
    bodies = assembly._mounted(renderer.stage)
    assembly._table_offset(bodies['socket'], z - .200)
    assembly._workbench(renderer, z - .200)
    _move_station(renderer, camera_offset(spec))
