"""Render meshes for the TelePIX cell and the articulated A0912/2F-85.

The bench top lies on the MuJoCo contact plane. Its overhang, supports,
tool tray and camera housing are fixed set dressing with no colliders.
Dimensions for fabricated components below are in mm. All outputs use m.
"""
from collections import defaultdict
from functools import lru_cache

import mujoco
import numpy as np
import trimesh as tm


# sRGB, metallic fraction, roughness. The renderer textures the wood surface.
WOOD = ((1., 1., 1.), 0., -1.)
ALUMINUM = ((.76, .78, .80), .84, .34)
STEEL = ((.53, .55, .57), .91, .28)
SILVER = ((.83, .84, .84), .89, .24)
CHARCOAL = ((.17, .19, .21), .45, .38)
RUBBER = ((.085, .092, .105), .01, .68)
RECESS = ((.044, .049, .058), .05, .51)
ENAMEL = ((.89, .9, .89), .14, .32)
TRAY = ((.69, .72, .74), .02, .43)
ORANGE = ((.91, .39, .09), .01, .43)
LENS = ((.041, .14, .17), .53, .088)

CAD_MATERIALS = {
    'doosan_blue': ((.27, .307, .369), .23, .30),
    'doosan_metal': ALUMINUM,
    'doosan_sky_blue': ((.08, .71, .83), .09, .28),
    'gray': STEEL,
    'black': ((.15, .16, .17), .38, .32),
    'pad': CHARCOAL,
    'silicone': RUBBER,
}


@lru_cache(maxsize=4)
def _robot(model):
    """Undo MuJoCo's per-mesh centering and principal-axis rotation once.

    Visuals on the arm and hand are in groups 1 and 2. Geom poses already
    include CAD scale/alignment corrections. Animation only applies the
    body's current xmat and xpos to the resulting body-local geometry.
    """
    pieces = []
    rot = np.empty(9)
    for i in range(model.ngeom):
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[i] not in (1, 2):
            continue
        k = int(model.geom_dataid[i])
        body = model.body(model.geom_bodyid[i])
        material = model.material(model.geom_matid[i]).name if model.geom_matid[i] >= 0 else 'pad'
        if 'silicone' in model.mesh(k).name:
            material = 'silicone'
        vi, fi = model.mesh_vertadr[k], model.mesh_faceadr[k]
        verts = model.mesh_vert[vi:vi + model.mesh_vertnum[k]]
        faces = model.mesh_face[fi:fi + model.mesh_facenum[k]]
        # MuJoCo snaps near-coincident frames to the exact body or inertia
        # frame. Use that same transform for the gripper's fine linkage.
        frame, mode = model.geom_sameframe[i], mujoco.mjtSameFrame
        offset = model.geom_pos[i]
        if frame in (mode.mjSAMEFRAME_INERTIA, mode.mjSAMEFRAME_INERTIAROT):
            mujoco.mju_quat2Mat(rot, body.iquat)
            if frame == mode.mjSAMEFRAME_INERTIA:
                offset = body.ipos
        elif frame in (mode.mjSAMEFRAME_BODY, mode.mjSAMEFRAME_BODYROT):
            rot[:] = np.eye(3).ravel()
            if frame == mode.mjSAMEFRAME_BODY:
                offset = 0.
        else:
            mujoco.mju_quat2Mat(rot, model.geom_quat[i])
        local = verts @ rot.reshape(3, 3).T + offset
        mesh = tm.Trimesh(vertices=local, faces=faces.copy(), process=False)
        # Split machining edges without faceting the cast housings.
        mesh = tm.graph.smooth_shade(mesh, angle=.62, facet_minarea=None)
        pieces.append((body.name, mesh, *CAD_MATERIALS[material]))
    return tuple(pieces)


@lru_cache(maxsize=128)
def _block(size, fillet):
    """Round edges in 3D, keeping each broad face and its normals planar."""
    half = np.asarray(size, float) / 2
    if fillet == 0:
        mesh = tm.creation.box(extents=size)
        mesh.unmerge_vertices()
        return mesh.vertices, mesh.faces, np.repeat(mesh.face_normals, 3, axis=0)
    r = min(fillet, .98 * half.min())
    core = half - r
    patches, faces, normals = [], [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        def edges(a):
            p = np.linspace(core[a], half[a], 3)
            return np.r_[-p[::-1], p]
        x, y = np.meshgrid(edges(u), edges(v))
        idx = np.arange(x.size).reshape(x.shape)
        a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
        tris = np.vstack([np.c_[a, a+1, b+1], np.c_[a, b+1, b]])
        for sign in (-1, 1):
            p = np.empty((x.size, 3))
            p[:, axis], p[:, u], p[:, v] = sign * half[axis], x.ravel(), y.ravel()
            center = np.clip(p, -core, core)
            n = p - center
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            faces.append(tris[:, ::sign] + len(patches) * len(p))
            normals.append(n)
            patches.append(center + r * n)
    return np.vstack(patches), np.vstack(faces), np.vstack(normals)


@lru_cache(maxsize=128)
def _cylinder(radius, height, count):
    mesh = tm.creation.cylinder(radius=radius, height=height, sections=count)
    mesh = tm.graph.smooth_shade(mesh, angle=.65, facet_minarea=None)
    return mesh.vertices, mesh.faces, mesh.vertex_normals


class _Cell:
    def __init__(self):
        self.parts = defaultdict(list)

    def add(self, material, shape, center, rotation=None):
        verts, faces, normals = shape
        if rotation is not None:
            verts, normals = verts @ rotation.T, normals @ rotation.T
        self.parts[material].append((verts + center, faces, normals))

    def block(self, material, pos, size, fillet=0, yaw=0):
        rot = tm.transformations.rotation_matrix(yaw, (0, 0, 1))[:3, :3] if yaw else None
        self.add(material, _block(tuple(size), fillet), pos, rot)

    def round(self, material, pos, r, h, axis=2, n=24):
        rot = np.roll(np.eye(3), axis - 2, axis=0) if axis != 2 else None
        self.add(material, _cylinder(r, h, n), pos, rot)

    def screw(self, x, y, z, r=5):
        # Countersink rim, bright machined head, dark hex drive.
        self.round(CHARCOAL, (x, y, z + .08), r * 1.1, .28)
        self.round(SILVER, (x, y, z + .29), r, .34)
        self.round(RECESS, (x, y, z + .48), r * .44, .08, n=6)

    def build(self):
        # One draw per finish. Preserve analytic normals at box fillets.
        for material, parts in self.parts.items():
            offset = 0
            verts, faces, norms = [], [], []
            for v, f, n in parts:
                verts.append(v)
                faces.append(f + offset)
                norms.append(n)
                offset += len(v)
            mesh = tm.Trimesh(vertices=np.vstack(verts) * .001, faces=np.vstack(faces),
                              vertex_normals=np.vstack(norms), process=False)
            yield ('world', mesh, *material)


def _bench(c):
    # Solid laminated hardwood over a recessed slotted extrusion frame.
    c.block(WOOD, (550, 0, 181), (700, 700, 38), 4)
    for s in (-1, 1):
        c.block(ALUMINUM, (550, 305*s, 137), (570, 40, 50), 1.5)
        c.block(ALUMINUM, (550+305*s, 0, 137), (40, 570, 50), 1.5)
        for z in (126, 148):
            c.block(CHARCOAL, (550, 325*s, z), (569, 1, 6))
            c.block(CHARCOAL, (550+325*s, 0, z), (1, 569, 6))
        for x in (245, 855):
            y = s * 305
            c.screw(x, y, 200, 6)
            c.block(ALUMINUM, (x, y, -244), (40, 40, 812), 1.4)
            for t in (-1, 1):
                c.block(CHARCOAL, (x+20*t, y, -244), (1, 7, 808))
                c.block(CHARCOAL, (x, y+20*t, -244), (7, 1, 808))
            c.block(CHARCOAL, (x, y, -651), (41, 41, 6), 1.4)
            c.round(STEEL, (x, y, -664), 7, 20)
            c.round(STEEL, (x, y, -675), 13, 8, n=6)
            c.round(RUBBER, (x, y, -689), 28, 22)


def _pedestal(c):
    # The arm base is at world z=0, below the work surface.
    c.block(ENAMEL, (0, 0, -341), (274, 300, 638), 8)
    c.block(CHARCOAL, (0, 0, -21), (281, 309, 6), 2)
    c.block(ENAMEL, (28, 0, -9), (400, 488, 18), 3)
    c.block(STEEL, (0, 0, -673), (302, 335, 26), 2)
    for x in (-119, 119):
        for y in (-131, 131):
            c.screw(x, y, 0, 8)
            c.round(RUBBER, (x, y, -693), 25, 14)
    for s in (-1, 1):
        c.block(CHARCOAL, (0, 150*s, -328), (234, 2, 558), .7)
        c.block(ENAMEL, (0, 152*s, -328), (229, 3, 553), 1.3)
        for z0 in (-133, -524):
            for i in range(8):
                c.block(CHARCOAL, (0, 154*s, z0-i*9), (155, 2, 4), .9)
        for x in (-93, 93):
            for z in (-73, -575):
                c.round(STEEL, (x, 154*s, z), 4.3, 3, axis=1)
        c.block(ALUMINUM, (201, 92*s, -157), (130, 38, 40), 1.7)
    for z in (-245, -295):
        c.round(CHARCOAL, (140, 0, z), 15, 10, axis=0)
        c.round(RUBBER, (200, 0, z), 6, 110, axis=0)
    c.block(CHARCOAL, (245, 0, -224), (25, 41, 224), 2)

    # Raised, two-piece powder-coated collar around the fixed lower casting.
    # Leave the moving J1/J2 housings above 115 mm entirely unobstructed.
    # The rear extension remains visible behind the elevated hardwood top.
    for s in (-1, 1):
        for x in (-136, 148):
            y = s * 205
            c.round(ALUMINUM, (x, y, 43), 24, 86, n=40)
            for z in (4, 82):
                c.round(STEEL, (x, y, z), 28, 8, n=40)
            c.screw(x, y, 103, 9)
        c.block(ENAMEL, (19, 164*s, 94.5), (362, 156, 17), 3)
        c.block(ALUMINUM, (187, 196*s, 130), (26, 56, 57), 2)
        c.block(ENAMEL, (213, 196*s, 156), (78, 64, 12), 2)
        c.screw(-100, 145*s, 103, 7)
        c.screw(134, 145*s, 103, 7)
    c.block(ENAMEL, (-124, 0, 94.5), (76, 172, 17), 2)
    c.block(ENAMEL, (143, 0, 94.5), (114, 172, 17), 2)
    c.screw(-130, 0, 103, 8)
    flange = tm.creation.annulus(r_min=82, r_max=119, height=5, sections=80)
    flange = tm.graph.smooth_shade(flange, angle=.65, facet_minarea=None)
    c.add(ALUMINUM, (flange.vertices, flange.faces, flange.vertex_normals), (0, 0, 105.5))
    for angle in np.arange(8) * np.pi / 4:
        c.screw(102 * np.cos(angle), 102 * np.sin(angle), 108, 6)


def _tool_tray(c):
    # Fixed shallow parts organizer, well outside the ±200 mm work envelope.
    c.block(TRAY, (494, 282, 203), (228, 100, 6), 2.5)
    c.block(CHARCOAL, (494, 282, 206.5), (219, 91, 1), .3)
    for s in (-1, 1):
        c.block(TRAY, (494, 282+s*48, 217), (227, 4, 32), 1.8)
        c.block(TRAY, (494, 282+s*48, 232), (230, 7, 4), 1.8)
        c.block(TRAY, (494+s*112, 282, 217), (4, 94, 32), 1.8)
        c.block(TRAY, (494+s*112, 282, 232), (7, 98, 4), 1.8)
    c.block(TRAY, (541, 282, 218), (3, 94, 26), 1.3)
    # Insulated nut driver, knurled grip, nickel-plated shaft and hex bit.
    c.round(ORANGE, (434, 263, 218), 10.6, 72, axis=0)
    for x in (401, 407, 413, 419, 425, 431, 437, 443, 449, 455, 466):
        c.round(CHARCOAL, (x, 263, 218), 11, 3, axis=0)
    c.round(CHARCOAL, (472, 263, 218), 8, 7, axis=0)
    c.round(SILVER, (501, 263, 218), 3, 51, axis=0)
    c.round(STEEL, (531, 263, 218), 3.3, 10, axis=0, n=6)
    for x, y, length in ((398, 300, 111), (411, 314, 105)):
        c.round(STEEL, (x+length/2, y, 210), 3, length, axis=0, n=6)
        c.round(STEEL, (x, y-9, 210), 3, 22, axis=1, n=6)
    for x, y in ((558, 248), (580, 256), (565, 275), (585, 290), (563, 311)):
        c.round(STEEL, (x, y, 209), 8, 4, n=6)
        c.round(RECESS, (x, y, 211.05), 3.7, .12)


def _inspection_camera(c):
    # +X edge bracket. Lens starts just BEHIND the optical center at
    # (960,84,323) mm, looking along -X, so the housing never masks a shot.
    c.block(ALUMINUM, (940, 84, 156), (181, 48, 12), 2)
    c.block(CHARCOAL, (1008, 84, 225), (23, 26, 134), 1.8)
    c.block(ALUMINUM, (1008, 84, 294), (42, 42, 12), 1.6)
    c.block(CHARCOAL, (1010, 84, 323), (48, 46, 46), 2)
    for s in (-1, 1):
        for z in range(308, 343, 5):
            c.block(RECESS, (1011, 84+s*23, z), (35, 1, 2))
        for z in (305, 341):
            c.round(ALUMINUM, (986, 84+s*18, z), 1.7, 2, axis=0, n=12)
        c.screw(1024, 84+s*17, 162, 3)
    for x, r, width, finish in [(983, 16, 6, STEEL), (971, 15, 19, RUBBER),
                                 (979, 15.5, 2, ORANGE), (962, 16, 2, CHARCOAL),
                                 (961, 12, .6, LENS)]:
        c.round(finish, (x, 84, 323), r, width, axis=0, n=40)
    c.round(STEEL, (1038, 84, 323), 6.5, 8, axis=0, n=12)
    c.round(RUBBER, (1046, 84, 323), 5.7, 8, axis=0)
    c.round(RUBBER, (1050, 84, 240), 3, 170, axis=2)
    c.round(RUBBER, (957, 84, 157), 3, 188, axis=0)


@lru_cache(maxsize=1)
def _static():
    cell = _Cell()
    _bench(cell)
    _pedestal(cell)
    _tool_tray(cell)
    _inspection_camera(cell)
    return tuple(cell.build())


def scene(env):
    """Return (MuJoCo body, immutable mesh, sRGB, metallic, roughness) batches."""
    return [*_static(), *_robot(env.model)]
