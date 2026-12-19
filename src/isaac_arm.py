"""TelePIX A0912 + Robotiq 2F-85 kinematics for an Isaac Lab workcell.

Metres, radians, world Z up. The six revolute joints come from the Doosan
URDF. The mounted gripper's linkage dimensions and pinch site come from the
assembled XML. This module solves poses only. Physics is delegated to PhysX.
"""
from __future__ import annotations

from functools import lru_cache
from math import acos, asin, atan2, cos, hypot, isfinite, pi, sin, sqrt
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
HOME = np.array([.407, -.015, .395])
DOWN = np.diag([1., -1., -1.])
PAD_HALF_SIZE = np.array([.011, .004, .01875])
PAD_OFFSET = np.array([0., -.0026, .01875])
SIDES = ("left", "right")


def _rx(t):
    c, s = cos(t), sin(t)
    return np.array(((1., 0., 0.), (0., c, -s), (0., s, c)))


def _ry(t):
    c, s = cos(t), sin(t)
    return np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c)))


def _rz(t):
    c, s = cos(t), sin(t)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


def _vec(node, key="pos"):
    return np.fromstring(node.attrib[key], sep=" ")


@lru_cache(maxsize=1)
def _geometry():
    urdf = ET.parse(ASSETS / "upstream/a0912.urdf").getroot()
    xyz, frame, limits = [], [], []
    for i in range(1, 7):
        joint = urdf.find(f"joint[@name='joint_{i}']")
        if joint.get("type") != "revolute" or not np.array_equal(_vec(joint.find("axis"), "xyz"), [0, 0, 1]):
            raise ValueError("Expected the A0912 six-axis URDF")
        origin = joint.find("origin")
        roll, pitch, yaw = _vec(origin, "rpy")
        frame.append(_rz(yaw) @ _ry(pitch) @ _rx(roll))
        xyz.append(_vec(origin, "xyz"))
        lim = joint.find("limit")
        limits.append([float(lim.get(k)) for k in ("lower", "upper")])

    robot = ET.parse(ASSETS / "robot.xml").getroot()
    bodies = {b.get("name"): b for b in robot.iter("body")}
    mount = _vec(bodies["base_mount"])
    base = _vec(bodies["base"])
    tip = _vec(bodies["base"].find("site[@name='pinch']"))
    if not np.array_equal(_vec(bodies["base"], "quat"), [1., 0., 0., -1.]):
        raise ValueError("Unexpected gripper mounting orientation")
    follower_joint = _vec(robot.find(".//default[@class='follower']/joint"))
    return SimpleNamespace(xyz=np.array(xyz), frame=np.array(frame), limits=np.array(limits),
                           mount=mount, base=base, tip=tip, offset=mount + base + tip,
                           names=("world", *bodies, "socket", "peg"), pivot=follower_joint,
                           driver=_vec(bodies["right_driver"]), coupler=_vec(bodies["right_coupler"]),
                           spring=_vec(bodies["right_spring_link"]), follower=_vec(bodies["right_follower"]),
                           pad=_vec(bodies["right_pad"]))


def _fk(q, g):
    """Joint origins and world rotations, indexed from joint 1 through joint 6."""
    p, r = np.empty((6, 3)), np.empty((6, 3, 3))
    p[0], r[0] = g.xyz[0], g.frame[0] @ _rz(q[0])
    for i in range(1, 6):
        p[i] = p[i-1] + r[i-1] @ g.xyz[i]
        r[i] = r[i-1] @ g.frame[i] @ _rz(q[i])
    return p, r


@lru_cache(maxsize=2048)
def _solve(x, y, z):
    """Elbow-positive analytic seed, corrected for the URDF's rounded RPY angles."""
    g = _geometry()
    side, upper, fore = g.xyz[1, 1], g.xyz[2, 0], -g.xyz[3, 1]
    radial2 = x*x + y*y - side*side
    height = z - g.xyz[5, 1] + g.offset[2] - g.xyz[0, 2]
    elbow_cos = (radial2 + height*height - upper*upper - fore*fore) / (2 * upper * fore)
    if radial2 <= 0 or not -1 < elbow_cos < 1:
        raise ValueError(f"A0912 TCP outside workspace: {(x, y, z)}")
    elbow = acos(elbow_cos)
    shoulder = atan2(sqrt(radial2), height) - atan2(fore*sin(elbow), upper + fore*elbow_cos)
    swivel = atan2(y, x) - asin(side/hypot(x, y))
    q = np.array([swivel, shoulder, elbow, 0., pi-shoulder-elbow, swivel-pi/2])
    target = np.array((x, y, z))
    for _ in range(5):
        p, r = _fk(q, g)
        point = p[-1] + r[-1] @ g.offset
        rot = DOWN @ (r[-1] @ _rz(-pi/2)).T
        skew = (rot - rot.T) * .5
        error = np.empty(6)
        error[:3] = target - point
        error[3:] = skew[2, 1], skew[0, 2], skew[1, 0]
        if np.max(np.abs(error)) < 1e-11:
            if np.any((q < g.limits[:, 0]) | (q > g.limits[:, 1])):
                raise ValueError("A0912 joint limit exceeded")
            return q, p, r
        axes = r[:, :, 2]
        jac = np.vstack((np.cross(axes, point - p).T, axes.T))
        q += np.linalg.solve(jac, error)
    raise ValueError(f"A0912 IK did not converge at {(x, y, z)}")


@lru_cache(maxsize=512)
def _linkage(gap):
    """Close the 2F-85 four-bar in its local YZ plane with the coupler at its stop.

    For the unloaded linkage the coupler rests at its 0-rad upper stop. The
    driver locates the follower origin. Its offset pivot must lie on the circle
    swept by the spring link. Solve that triangle, then invert the gap measured
    at the middle of the opposing inner faces. The pads have a small real tilt.
    """
    g = _geometry()
    d, s, j = g.driver, g.spring, g.pivot
    lever = s + g.follower - d
    spring_arm = g.follower + j
    inner = g.pad + PAD_OFFSET - [0., PAD_HALF_SIZE[1], 0.]
    max_gap = 2 * (s + g.follower + inner)[1]
    if not 0 <= gap <= max_gap + 1e-12:
        raise ValueError(f"2F-85 gap must be in [0, {max_gap:.6f}] metres")
    radius2 = float(spring_arm @ spring_arm)
    j2 = float(j @ j)
    j_angle = atan2(j[2], j[1])
    arm_angle = atan2(spring_arm[2], spring_arm[1])
    lo, hi = 0., .8
    for _ in range(40):
        driver = (lo + hi) / 2
        c, t = cos(driver), sin(driver)
        fy = d[1] + c * lever[1] - t * lever[2]
        fz = d[2] + t * lever[1] + c * lever[2]
        by, bz = fy - s[1], fz - s[2]
        b2 = by*by + bz*bz
        phi = atan2(bz, by) - j_angle + acos((radius2 - b2 - j2) / (2*sqrt(b2*j2)))
        half = fy + cos(phi) * inner[1] - sin(phi) * inner[2]
        if half > .5 * gap:
            lo = driver
        else:
            hi = driver
    rf, rd = _rx(phi), _rx(driver)
    p = np.array([0., fy, fz])
    lever_s = p + rf @ j - s
    spring = atan2(lever_s[2], lever_s[1]) - arm_angle
    joints = np.array((driver, 0., spring, phi - spring))
    pad = p + rf @ g.pad
    links = (("driver", d, rd), ("coupler", d + rd @ g.coupler, rd),
             ("spring_link", s, _rx(spring)), ("follower", p, rf),
             ("pad", pad, rf), ("silicone_pad", pad, rf))
    return joints, links, pad + rf @ PAD_OFFSET, phi


def _index(names):
    table = {name: SimpleNamespace(id=i, name=name) for i, name in enumerate(names)}
    items = tuple(table.values())
    return lambda key: table[key] if isinstance(key, str) else items[key]


class Arm:
    """Pose provider for the Isaac scene. External physics owns peg and socket poses."""
    def __init__(self, task):
        if task not in ("peg", "fit", "inspect", "rotate"):
            raise ValueError(f"Unknown task {task!r}")
        self.task = task
        g = _geometry()
        n = len(g.names)
        self.model = SimpleNamespace(nbody=n, body=_index(g.names), camera=_index(("bench", "inspection")),
                                     site=_index(("pinch",)), cam_fovy=np.array([25.5, 20.]))
        self.ik = SimpleNamespace(site=0, limits=g.limits.copy(), q=np.arange(6))
        self.data = SimpleNamespace(xpos=np.zeros((n, 3)), xmat=np.tile(np.eye(3).ravel(), (n, 1)),
                                    site_xpos=np.zeros((1, 3)), site_xmat=np.zeros((1, 9)),
                                    cam_xpos=np.array([[.55, 0., 1.10], [.96, .084, .323]]),
                                    cam_xmat=np.array([[1., 0., 0., 0., 1., 0., 0., 0., 1.],
                                                       [0., 0., 1., 1., 0., 0., 0., 1., 0.]]),
                                    qpos=np.zeros(14))
        self.q = self.data.qpos[:6]
        self._rot = self.data.xmat.reshape(n, 3, 3)
        self._pads = np.empty((2, 7))
        self._ids = {name: i for i, name in enumerate(g.names)}
        self.peg_body, self.socket_body = self._ids["peg"], self._ids["socket"]
        self.reset()

    def reset(self):
        self.move(HOME, 0., .085)

    def move(self, xyz, yaw, gap):
        """Update the world poses for a downward TCP with a world-Z yaw in radians."""
        xyz = np.asarray(xyz, dtype=float)
        yaw, gap = float(yaw), float(gap)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not isfinite(yaw):
            raise ValueError("Expected finite TCP xyz and yaw")
        joints, links, center, tilt = _linkage(gap)
        q, p, r = _solve(*map(float, xyz))
        wrist = q[-1] - yaw
        if not self.ik.limits[-1, 0] <= wrist <= self.ik.limits[-1, 1]:
            raise ValueError("A0912 wrist yaw exceeds joint limits")
        self.q[:] = q
        self.q[-1] = wrist
        self.data.qpos[6:10] = self.data.qpos[10:14] = joints
        self.gap, self.yaw = gap, yaw
        g, ids, pos, rot = _geometry(), self._ids, self.data.xpos, self._rot
        pos[2:8], rot[2:8] = p, r
        rot[7] = r[5] @ _rz(-yaw)
        mount = ids["base_mount"]
        base = ids["base"]
        pos[mount], rot[mount] = p[5] + rot[7] @ g.mount, rot[7]
        pos[base], rot[base] = pos[mount] + rot[mount] @ g.base, rot[mount] @ _rz(-pi/2)
        self.data.site_xpos[0] = pos[base] + rot[base] @ g.tip
        self.data.site_xmat[0] = rot[base].ravel()
        for i, side in enumerate(SIDES):
            parent = rot[base] @ np.diag([-1., -1., 1.]) if i == 0 else rot[base]
            for link, local, basis in links:
                k = ids[side + "_" + link]
                pos[k], rot[k] = pos[base] + parent @ local, parent @ basis
            self._pads[i, :3] = pos[base] + parent @ center
            # Rz(world yaw) Rx(pi) [Rz(pi) for left] Rx(tilt), in wxyz order.
            az, ax = .5 * (yaw - pi if i == 0 else yaw), .5 * (pi + tilt)
            self._pads[i, 3:] = cos(az)*cos(ax), cos(az)*sin(ax), sin(az)*sin(ax), sin(az)*cos(ax)
        return self.q.copy()

    def pads(self):
        """Left and right collision centres, world XYZ (m) and unit quaternion WXYZ."""
        return self._pads.copy()
