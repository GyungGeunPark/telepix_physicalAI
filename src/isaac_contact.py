"""Headless Isaac Lab / PhysX contacts for the four TelePIX workcell tasks.

Only the two 2F-85 pad targets are driven. The workpiece is a free rigid
body. All poses in the public interface use metres and (w, x, y, z).
"""
import os

import numpy as np


PAD_HALF = (.011, .004, .01875)
TABLE_Z = .200
DT = .002
SUBSTEPS = 25
_ID = np.arange(2, dtype=np.uint32)
_ALPHA = (np.arange(1, SUBSTEPS + 1, dtype=np.float32) / SUBSTEPS)[:, None, None]


def _pads(poses):
    a = np.asarray(poses, dtype=np.float32)
    if a.shape != (2, 7) or not np.isfinite(a).all():
        raise ValueError("Expected two finite xyz, wxyz poses for the left and right pad")
    q = np.linalg.norm(a[:, 3:], axis=1)
    if np.any(abs(q - 1) > .001):
        raise ValueError("Pad rotations must be unit quaternions")
    out = np.ascontiguousarray(a[:, [0, 1, 2, 4, 5, 6, 3]])
    out[:, 3:] /= q[:, None]
    return out


def _stage(task, pick, goal, pads, obstacle=None):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene = UsdPhysics.Scene.Define(stage, '/PhysicsScene')
    scene.CreateGravityDirectionAttr((0., 0., -1.))
    scene.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.CreateEnableGPUDynamicsAttr(False)
    px.CreateBroadphaseTypeAttr('MBP')
    px.CreateSolverTypeAttr('TGS')
    px.CreateEnableEnhancedDeterminismAttr(True)
    px.CreateEnableStabilizationAttr(False)
    px.CreateTimeStepsPerSecondAttr(round(1. / DT))
    px.CreateFrictionOffsetThresholdAttr(.0004)
    px.CreateFrictionCorrelationDistanceAttr(.002)

    def material(name, friction, pad=False):
        mat = UsdShade.Material.Define(stage, '/Materials/' + name)
        phys = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        phys.CreateStaticFrictionAttr(friction)
        phys.CreateDynamicFrictionAttr(friction)
        phys.CreateRestitutionAttr(0.)
        if pad:
            # Finite compliance approximates compression of the rubber covers.
            p = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            p.CreateFrictionCombineModeAttr("min")
            p.CreateCompliantContactStiffnessAttr(2500.)
            p.CreateCompliantContactDampingAttr(12.)
        return mat

    def box(path, pos, half, mat):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        shape.AddScaleOp().Set(Gf.Vec3f(*map(float, half)))
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateRestOffsetAttr(0.)
        collision.CreateContactOffsetAttr(.00025)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        return prim

    def actor(path, xyz, quat, kinematic):
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
        obj.AddOrientOp().Set(Gf.Quatf(float(quat[3]), *map(float, quat[:3])))
        prim = obj.GetPrim()
        body = UsdPhysics.RigidBodyAPI.Apply(prim)
        body.CreateKinematicEnabledAttr(kinematic)
        return prim

    box('/Table', (.555, 0, .170), (.275, .275, .030), material('Wood', 1.))
    if task in ('peg', 'fit'):
        base = UsdGeom.Xform.Define(stage, '/Fixture')
        base.AddTranslateOp().Set(Gf.Vec3d(float(goal[0]), float(goal[1]), TABLE_Z))
        seat = material('Seat', .6)
        def wall(name, x, y, sx, sy):
            box('/Fixture/' + name, (x, y, .016), (sx, sy, .016), seat)
        r = .030 if task == 'peg' else .036
        box('/Fixture/Seat', (0, 0, .0015), (r, r, .0015), seat)
        for i, sign in enumerate((-1, 1)):
            if task == 'peg':
                wall(f'X{i}', sign*.025, 0, .005, .030)
                wall(f'Y{i}', 0, sign*.025, .020, .005)
            else:
                wall(f'Side{i}', sign*.027, 0, .009, .036)
                wall(f'Key{i}', sign*.014, .024, .004, .006)
        if task == 'fit':
            wall('Back', 0, .033, .018, .003)
            wall('Front', 0, -.027, .018, .009)

    if obstacle:
        box('/CarryPost', obstacle['center'], obstacle['half'], material('Post', .55))
    distal = material('Distal', .7, pad=True)
    proximal = material('Proximal', .6, pad=True)
    for i, pad in enumerate(pads):
        actor(f'/Pad{i}', pad[:3], pad[3:], True)
        # Same two 18.75 mm pads and friction coefficients as robot.xml.
        half = (*PAD_HALF[:2], PAD_HALF[2] / 2)
        for j, mat in enumerate((proximal, distal)):
            box(f'/Pad{i}/Rubber{j}', (0., 0., (2*j - 1)*half[2]), half, mat)

    part = actor('/Part', (*pick, TABLE_Z + .0383), (0., 0., 0., 1.), False)
    core = box('/Part/Body', (0., 0., 0.), (.013, .013, .038), material('Body', 1.1))
    UsdPhysics.MassAPI.Apply(core).CreateMassAttr(.042)
    if task == 'fit':
        lug = box('/Part/Lug', (.019, 0., -.026), (.006, .005, .012), material('Lug', .9))
        UsdPhysics.MassAPI.Apply(lug).CreateMassAttr(.004)
    phys = PhysxSchema.PhysxRigidBodyAPI.Apply(part)
    phys.CreateSolverPositionIterationCountAttr(16)
    phys.CreateSolverVelocityIterationCountAttr(4)
    phys.CreateSleepThresholdAttr(0.)
    PhysxSchema.PhysxContactReportAPI.Apply(part).CreateThresholdAttr(0.)
    return stage


class Physics:
    """One Kit session with a fresh in-memory PhysX stage per reset.

    Both reset and advance return the part's centre pose (position in m,
    quaternion wxyz), centre of mass linear velocity in m/s, world angular
    velocity in rad/s and the final substep's left, right and seat contacts.
    The input has two rows ordered left, right. Each pose is the midpoint
    of a 2F-85 pad pair in the same xyz, wxyz convention as Arm.pads().
    """

    def __init__(self, app=None):
        self._own_app = app is None
        if app is None:
            from isaaclab.app import AppLauncher
            os.environ.pop('DISPLAY', None)
            # Fast shutdown terminates the calling process even after a failed
            # experiment. Allow the caller to finish writing results and exit.
            app = AppLauncher(headless=True, enable_cameras=False, device='cpu', visualizer=[],
                              fast_shutdown=False,
                              kit_args='--/app/extensions/registryEnabled=false --/app/fastShutdown=false').app
        from omni.physx import get_physx_simulation_interface
        from pxr import UsdUtils

        self.app = app
        self._sim = get_physx_simulation_interface()
        self._cache = UsdUtils.StageCache.Get()
        self._stage = None
        self._view = None

    def _release(self):
        if self._stage is not None:
            self._pads = self._part = self._contacts = None
            if self._view is not None:
                self._view.invalidate()
                self._view = None
            self._sim.detach_stage()
            self._cache.Erase(self._stage)
            self._stage = None

    def close(self):
        """Detach the current physics stage and release an internally owned Kit app."""
        self._release()
        if self.app is not None and self._own_app:
            self.app.close()
        self.app = None

    def reset(self, task, pick_xy, goal_xy, pad_poses, *, obstacle=None):
        """Create the fixture and drop a free part 0.3 mm onto the table."""
        import omni.physics.tensors as tensors

        if self.app is None:
            raise RuntimeError('Physics has already been closed')
        if task not in ('peg', 'fit', 'inspect', 'rotate'):
            raise ValueError(task)
        if np.shape([pick_xy, goal_xy]) != (2, 2) or not np.isfinite([pick_xy, goal_xy]).all():
            raise ValueError('Expected two finite xy positions')
        self._last = _pads(pad_poses)
        self._release()
        self._stage = _stage(task, pick_xy, goal_xy, self._last, obstacle)
        self.post=obstacle
        self.seat=task in ('peg','fit')
        stage_id = self._cache.Insert(self._stage).ToLongInt()
        self._sim.attach_stage(stage_id)
        self._time = 0.
        self._step()
        self._view = tensors.create_simulation_view('numpy', stage_id=stage_id)
        self._part = self._view.create_rigid_body_view('/Part')
        self._pads = self._view.create_rigid_body_view('/Pad*')
        filters = ['/Pad0', '/Pad1']
        if self._pads.prim_paths != filters or self._part.count != 1:
            raise RuntimeError("Unexpected PhysX body order")
        if task in ('peg', 'fit'):
            filters.append('/Fixture/Seat')
        if obstacle:filters.append('/CarryPost')
        self._contacts = self._view.create_rigid_contact_view('/Part', filters)
        if self._contacts.sensor_count != 1 or self._contacts.filter_count != len(filters):
            raise RuntimeError("Missing PhysX contacts")
        self.hit=0.
        for _ in range(59):
            self._step()
        return self._read()

    def _step(self):
        self._sim.simulate(DT, self._time)
        self._sim.fetch_results()
        self._time += DT

    def advance(self, pad_poses):
        """Simulate 50 ms. Only pad poses receive kinematic targets."""
        if self._stage is None:
            raise RuntimeError('Call reset() first')
        end = _pads(pad_poses)
        reverse = np.sum(self._last[:, 3:] * end[:, 3:], axis=1) < 0
        end[reverse, 3:] *= -1
        targets = self._last + _ALPHA * (end - self._last)
        targets[:, :, 3:] /= np.linalg.norm(targets[:, :, 3:], axis=2, keepdims=True)
        self.hit=0.
        for pose in targets:
            self._pads.set_kinematic_targets(pose, _ID)
            self._step()
            if self.post:
                force=self._contacts.get_contact_force_matrix(dt=DT)[0,-1]
                self.hit=max(self.hit,float(np.linalg.norm(force)))
        self._last = end
        return self._read()

    def _read(self):
        pos = self._part.get_transforms()[0].astype(float)
        vel = self._part.get_velocities()[0].astype(float)
        forces = self._contacts.get_contact_force_matrix(dt=DT)[0]
        hits = np.linalg.norm(forces, axis=-1) > 1e-5
        return dict(position=pos[:3], quaternion=pos[[6, 3, 4, 5]], linear_velocity=vel[:3],
                    angular_velocity=vel[3:], left_contact=bool(hits[0]), right_contact=bool(hits[1]),
                    seat_contact=bool(self.seat and hits[2]), post_n=self.hit)
