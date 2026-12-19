"""Five-task workcell with a freely moving part and two kinematic 2F-85 pads.

The original A0912 servo, PhysX materials, substepping, keyed assembly fixture
and table are shared with the December 15 benchmark. Dimensions are in metres.
"""
import numpy as np

from isaac_arm import HOME
from isaac_contact import Physics as WorkcellPhysics, DT, TABLE_Z, _pads, _stage, _ALPHA, _ID
from isaac_trials import H, OPEN, CLOSED, move_by


SORTING = ("color", "size")
SEAT_HEIGHT = {"fit": .003, "stack": .040, "panel": .024, "color": .004, "size": .004}


def table_height(spec):
    """Table plane in world coordinates, never an input to the action controller."""
    height = float(spec.get("table_z", TABLE_Z))
    if not np.isfinite(height) or abs(height-TABLE_Z) > .03000001:
        raise ValueError("Table height must remain within 30 mm of nominal")
    return height


def reference(spec):
    """Privileged expert. No evaluation command goes through this function."""
    if spec.get("obstacle") is not None or abs(table_height(spec) - TABLE_Z) > 1e-9:
        raise ValueError("The clean demonstrator cannot operate on a randomized table")
    plan = np.zeros((H, 5), np.float32)
    # At 20 Hz the loaded arm reaches its highest carry command in 13
    # ticks. Allow two settling ticks, then 23 ticks for translation and
    # rotation before the descent. All levels and both conditions use this
    # same clock. The last 25 actions withdraw the gripper to 361 mm.
    plan[:64, :2] = spec["pick_xy"]
    plan[64:, :2] = spec["goal_xy"]
    plan[:, 2] = .361
    # A fully open finger passes above the guard on the approach to
    # some picks. Keep the same approach clearance even without a guard.
    # A corner pick may be 376 mm from HOME. At the same servo limits
    # as the carry this needs 24 ticks, followed by 10 to reach the stem.
    plan[:24, 2] = .397
    plan[24:49, 2] = .254
    # Seat top plus the grasp offset and 1 mm of release clearance.
    plan[87:119, 2] = .255 + SEAT_HEIGHT[spec["task"]]
    plan[35:106, 3] = 1.
    if spec["task"] == "fit":
        plan[64:, 4] = np.pi / 2
    return plan


POST_PATHS = ("/CarryPost", "/CarryPost1", "/CarryPost2")


def guard_posts(obstacle, table_z=None):
    """Physical and visual slots follow the column order in post_forces_n."""
    if obstacle is None:
        return ()
    posts = obstacle["posts"]
    if not 1 <= len(posts) <= len(POST_PATHS):
        raise ValueError("An obstructed scene must contain one to three guards")
    for post in posts:
        bounds = np.asarray([post["center"], post["half"]], dtype=float)
        if (bounds.shape != (2, 3) or not np.isfinite(bounds).all() or
                (bounds[1] <= 0).any() or post["kind"] not in ("case", "pack", "block") or
                not np.allclose(2000*bounds[1], [post[k] for k in ("width_mm","depth_mm","height_mm")],
                                rtol=0, atol=1e-5) or
                (table_z is not None and abs(bounds[0, 2]-bounds[1, 2]-table_z) > 1e-6)):
            raise ValueError("Invalid or unsupported guard envelope")
    return posts


def stage_for(spec, pads):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    pick, goal, task = spec["pick_xy"], spec["goal_xy"], spec["task"]
    # The bare inspection scene supplies a single free body with no fixture.
    table_z = table_height(spec)
    posts = guard_posts(spec["obstacle"], table_z)
    stage = _stage("fit" if task == "fit" else "inspect", pick, goal, pads, posts[0] if posts else None)
    # The shared builder uses the nominal table. Shift only the table, workpiece
    # and keyed fixture. Distractor centres are already absolute world coordinates.
    for path in ("/Table", "/Part", "/Fixture") if task == "fit" else ("/Table", "/Part"):
        attr = stage.GetPrimAtPath(path).GetAttribute("xformOp:translate")
        if not attr.Set(attr.Get()+Gf.Vec3d(0.,0.,table_z-TABLE_Z)):
            raise RuntimeError(f"Rejected height change for {path}")

    def box(path, pos, half, mat):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
        shape.AddScaleOp().Set(Gf.Vec3f(*half))
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateRestOffsetAttr(0.)
        collision.CreateContactOffsetAttr(.00025)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        return prim

    # _stage creates the first stop. Extra boxes use the same fixed collider
    # material and their own filter paths, also for the keyed fixture.
    for slot, post in enumerate(posts[1:], 1):
        box(POST_PATHS[slot], post["center"], post["half"], UsdShade.Material.Get(stage, "/Materials/Post"))
    if task == "fit":
        return stage
    seat = UsdShade.Material.Define(stage, "/Materials/Seat")
    material = UsdPhysics.MaterialAPI.Apply(seat.GetPrim())
    material.CreateStaticFrictionAttr(.6)
    material.CreateDynamicFrictionAttr(.6)
    material.CreateRestitutionAttr(0.)
    body = UsdShade.Material.Get(stage, "/Materials/Body")

    def flange(a, b, h, mass):
        # Split the rigid body into stem and flange without overlapping volumes.
        core = stage.GetPrimAtPath("/Part/Body")
        core.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 0, h/2))
        core.GetAttribute("xformOp:scale").Set(Gf.Vec3f(.013, .013, .038 - h/2))
        UsdPhysics.MassAPI(core).GetMassAttr().Set(.042 * (1 - h/.076))
        added = box("/Part/Flange", (0., 0., -.038 + h/2), (a, b, h/2), body)
        UsdPhysics.MassAPI.Apply(added).CreateMassAttr(mass)

    def support(path, xy, a, b, top, *, guide=None):
        base = UsdGeom.Xform.Define(stage, path)
        base.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), table_z))
        box(path + "/Seat", (0., 0., top/2), (a, b, top/2), seat)
        if guide:
            x, y, thickness, height = guide
            h = (height - top)/2
            w = thickness/2
            for i, side in enumerate((-1., 1.)):
                box(path + f"/X{i}", (side*(x+w), 0., top+h), (w, y+thickness, h), seat)
                box(path + f"/Y{i}", (0., side*(y+w), top+h), (x, w, h), seat)

    if task == "stack":
        flange(.021, .021, .010, .010)
        support("/Fixture", goal, .026, .026, SEAT_HEIGHT[task])
    elif task == "panel":
        flange(.038, .031, .008, .014)
        support("/Fixture", goal, .045, .038, SEAT_HEIGHT[task], guide=(.0425, .0355, .004, .036))
    elif task in SORTING:
        if task == "size":
            r = (.017, .027)[spec["class_id"]]
            flange(r, r, .012, (.008, .014)[spec["class_id"]])
        bins = spec["targets"]
        target = int(spec["class_id"] != spec["left_class"])
        if len(bins) != 2 or not np.array_equal(goal, bins[target]):
            raise ValueError("Class and target position disagree")
        for name, xy in (("/Fixture", bins[target]), ("/Other", bins[1-target])):
            support(name, xy, .042, .042, SEAT_HEIGHT[task], guide=(.037, .037, .005, .022))
    else:
        raise ValueError(task)
    return stage


class Physics(WorkcellPhysics):
    """Use the original TGS contact solver and rubber pad interpolation."""

    def reset(self, spec, pad_poses):
        import omni.physics.tensors as tensors

        if self.app is None:
            raise RuntimeError("Closed PhysX engine")
        self._last = _pads(pad_poses)
        self._release()
        self.peaks = np.zeros(len(guard_posts(spec["obstacle"], table_height(spec))), dtype=float)
        self.sorting = spec["task"] in SORTING
        self._stage = stage_for(spec, self._last)
        stage_id = self._cache.Insert(self._stage).ToLongInt()
        self._sim.attach_stage(stage_id)
        self._time = 0.
        self._step()
        self._view = tensors.create_simulation_view("numpy", stage_id=stage_id)
        self._part = self._view.create_rigid_body_view("/Part")
        self._pads = self._view.create_rigid_body_view("/Pad*")
        if self._pads.prim_paths != ["/Pad0", "/Pad1"] or self._part.count != 1:
            raise RuntimeError("Unexpected PhysX actor paths")
        # Keep the guards last, in physical slot order.
        filters = ["/Pad0", "/Pad1", "/Fixture/Seat"]
        if self.sorting:
            filters.append("/Other/Seat")
        filters.extend(POST_PATHS[:len(self.peaks)])
        self._contacts = self._view.create_rigid_contact_view("/Part", filters)
        if self._contacts.sensor_count != 1 or self._contacts.filter_count != len(filters):
            raise RuntimeError("Missing PhysX contact filters")
        for _ in range(59):
            self._step()
        return self._read()

    def advance(self, pad_poses):
        """One 20 Hz command. Record every stop's peak part force at 500 Hz."""
        if self._stage is None:
            raise RuntimeError("Call reset() first")
        end = _pads(pad_poses)
        reverse = np.sum(self._last[:, 3:] * end[:, 3:], axis=1) < 0
        end[reverse, 3:] *= -1
        targets = self._last + _ALPHA * (end - self._last)
        targets[:, :, 3:] /= np.linalg.norm(targets[:, :, 3:], axis=2, keepdims=True)
        self.peaks.fill(0.)
        count = len(self.peaks)
        for pose in targets:
            self._pads.set_kinematic_targets(pose, _ID)
            self._step()
            if count:
                guards = self._contacts.get_contact_force_matrix(dt=DT)[0, -count:]
                np.maximum(self.peaks, np.linalg.norm(guards, axis=1), out=self.peaks)
        self._last = end
        return self._read()

    def _read(self):
        pos = self._part.get_transforms()[0]
        vel = self._part.get_velocities()[0]
        forces = self._contacts.get_contact_force_matrix(dt=DT)[0]
        hits = np.linalg.norm(forces, axis=-1) > 1e-5
        return (np.concatenate([pos[:3], pos[[6, 3, 4, 5]], vel]), hits[:3],
                bool(self.sorting and hits[3]), self.peaks.copy())


def run(engine, arm, spec, actions=None, initial=False):
    """Execute all commands without consulting the expert during a policy trial.

    Index 0 contains the settled reset. Index t+1 is the state after action t.
    """
    if initial:
        if actions is not None:
            raise ValueError("Reset-only requests must not carry policy commands")
        actions = np.empty((0, 5), np.float32)
    else:
        if actions is None:
            actions = reference(spec)
        actions = np.asarray(actions)
        if actions.shape != (H, 5) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite sequence of 144 five-dimensional actions")
    arm.reset()
    now = engine.reset(spec, arm.pads())
    n = len(actions) + 1
    part = np.empty((n, 13))
    contacts = np.empty((n, 3), bool)
    other = np.empty(n, bool)
    states = np.empty((n, 18), np.float32)
    tcp = np.empty((n, 3))
    gap, yaw = np.empty((2, n))
    post_forces_n = np.empty((n, len(guard_posts(spec["obstacle"], table_height(spec)))))
    joints = np.empty((n, 14))
    pads = np.empty((n, 2, 7))
    prev = arm.q.copy()
    xyz = HOME.copy()
    vel = np.zeros(3)
    turn = 0.
    width = OPEN
    for i in range(n):
        if i:
            # This servo is identical for all policies, tasks and conditions.
            command = actions[i - 1]
            err = np.clip(command[:3], [.37, -.230, .216], [.73, .230, .45]) - xyz
            speed = min(.017, np.sqrt(.010 * np.linalg.norm(err)))
            vel += move_by(move_by(err, speed) - vel, .006)
            if np.linalg.norm(vel) > np.linalg.norm(err):
                vel = err.copy()
            xyz += vel
            turn += float(np.clip(np.clip(command[4], -1.58, 1.58) - turn, -.140, .140))
            width += float(np.clip(OPEN + (CLOSED - OPEN) * np.clip(command[3], 0., 1.) - width, -.006, .006))
            arm.move(xyz, turn, width)
            now = engine.advance(arm.pads())
        part[i], contacts[i], other[i], post_forces_n[i] = now
        pads[i] = arm.pads()
        gap[i], yaw[i], tcp[i] = width, turn, arm.data.site_xpos[0]
        states[i, :6] = arm.q
        states[i, 6:12] = (arm.q - prev) * 20
        states[i, 12:] = [(OPEN - width) / (OPEN - CLOSED), *tcp[i], turn, i / H]
        joints[i] = arm.data.qpos
        prev[:] = arm.q
    post_n = post_forces_n.max(axis=1, initial=0.)
    if not np.isfinite(part).all() or not np.isfinite(states).all() or not np.isfinite(post_n).all():
        raise ValueError("PhysX emitted non-finite telemetry")
    return dict(table_z=np.asarray(table_height(spec)), pick_xy=np.asarray(spec["pick_xy"]), goal_xy=np.asarray(spec["goal_xy"]),
                part=part, contacts=contacts, other_contact=other, states=states,
                tcp=tcp, gap=gap, yaw=yaw, actions=actions, joints=joints, pads=pads,
                post_n=post_n, post_forces_n=post_forces_n)
