"""Manufactured workpiece and fixture visuals in the two MuJoCo body frames.

All design dimensions below are millimetres. Only the returned vertices are
in metres. Cosmetic seams, printing and fasteners have no contact geometry.
"""
from collections import defaultdict
from functools import lru_cache

import numpy as np
import trimesh


# sRGB, metallic fraction, perceptual roughness
CAP = ((.96, .205, .055), .04, .34)
BLUE = ((.035, .285, .875), .38, .32)
NAVY = ((.102, .155, .225), .61, .32)
ALLOY = ((.73, .755, .785), .88, .30)
SATIN = ((.49, .515, .55), .78, .37)
BLACK = ((.065, .070, .081), .05, .49)
RUBBER = ((.135, .145, .156), .03, .62)
BLACKOX = ((.225, .242, .256), .74, .33)
WHITE = ((.89, .91, .89), .13, .48)
GOLD = ((.89, .715, .35), .83, .29)
GLASS = ((.052, .139, .155), .41, .11)
STRIPE = ((.025, .025, .025), .0, .87)
TAGS = ((.96, .83, .035), (.08, .85, .18), None, (.96, .07, .80))


def _rectangle(x, y, radius):
    """Rounded rectangle perimeter, CCW viewed from +Z."""
    centers = np.array([[x-radius, y-radius], [-x+radius, y-radius],
                        [-x+radius, -y+radius], [x-radius, -y+radius]])
    t = np.pi / 2 * (np.arange(4)[:, None] + np.linspace(0, 1, 5))
    return (centers[:, None, :] + radius * np.stack([np.cos(t), np.sin(t)], -1)).reshape(-1, 2)


def _loft(profiles, capped=True):
    """Loft chamfered shoulders. Reverse along the cavity for a hollow section."""
    count = len(profiles[0][0])
    v = np.vstack([np.c_[xy, np.full(count, z)] for xy, z in profiles])
    i = np.arange(count)
    j = (i + 1) % count
    side = np.vstack((np.c_[i, j, j+count], np.c_[i, j+count, i+count]))
    faces = [side + k * count for k in range(len(profiles) - 1)]
    if capped:
        bottom = np.c_[np.zeros(count-2, dtype=int), i[2:], i[1:-1]]
        faces += [bottom, bottom[:, ::-1] + (len(profiles) - 1) * count]
    else:
        faces.append((side + (len(profiles) - 1) * count) % len(v))
    return trimesh.Trimesh(v, np.vstack(faces), process=False)


@lru_cache(maxsize=256)
def _solid(size, radius, bevel):
    x, y, z = np.array(size) / 2
    if radius <= 0:
        return trimesh.creation.box(extents=size)
    assert 0 < radius < min(x, y) and 0 <= bevel < min(z, radius)
    outer = _rectangle(x, y, radius)
    profiles = [(outer, -z+bevel), (outer, z-bevel)]
    if bevel:
        edge = _rectangle(x-bevel, y-bevel, radius-bevel)
        profiles = [(edge, -z)] + profiles + [(edge, z)]
    return _loft(profiles)


class _Parts:
    def __init__(self):
        self.surfaces = defaultdict(list)
        self.body = 'peg'
        self.frame = np.eye(3)

    def face(self, index=None):
        """Lay out face ornaments in their own horizontal/vertical plane."""
        if index is None:
            self.frame = np.eye(3)
        else:
            x, y = ((1, 0), (0, 1), (-1, 0), (0, -1))[index]
            self.frame = np.array([[-y, 0, x], [x, 0, y], [0, 1, 0]])

    def add(self, mat, mesh, p=(0, 0, 0), yaw=0.):
        verts = mesh.vertices
        if yaw:
            c, s = np.cos(yaw), np.sin(yaw)
            verts = verts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        self.surfaces[self.body, mat].append(((verts + p) @ self.frame.T, mesh.faces))

    def box(self, mat, p, size, r=0., bevel=0., yaw=0.):
        self.add(mat, _solid(tuple(size), r, bevel), p, yaw)

    def disc(self, mat, p, radius, h, inner=0., n=20):
        shape = (trimesh.creation.annulus(r_min=inner, r_max=radius, height=h, sections=n)
                 if inner else trimesh.creation.cylinder(radius=radius, height=h, sections=n))
        self.add(mat, shape, p)

    def screw(self, x, y, surface, r):
        # Black counterbore, turned head, inner bevel and hex socket.
        for frac, mat, height, n in [(1., BLACK, .01, 16), (.79, ALLOY, .035, 16),
                                     (.67, SATIN, .052, 16), (.37, BLACK, .068, 6)]:
            self.disc(mat, (x, y, surface + r * height), r * frac, r * .02, n=n)

    def build(self):
        result = []
        for (group, mat), segments in self.surfaces.items():
            verts, faces = [], []
            offset = 0
            for v, f in segments:
                verts.append(v)
                faces.append(f + offset)
                offset += len(v)
            mesh = trimesh.Trimesh(np.vstack(verts) * .001, np.vstack(faces), process=False)
            result.append((group, mesh, *mat))
        return result


def _body(a, task):
    # Floating steel pilot and impact-resistant housing. The 2F-85 pads meet
    # the flat 26 mm wide grip band above the identification marks.
    sensor = task in ('inspect', 'rotate')
    a.box(BLACKOX, (0, 0, 0), (24.4, 24.4, 75), 2, .7)
    if sensor:
        a.box(SATIN, (0, 0, -35.5), (25.6, 25.6, 5), 2.5, .75)
        a.box(BLACKOX, (0, 0, -17.3), (26, 26, 30.3), 2.5, .55)
        for k, tag in enumerate(TAGS):
            a.face(k)
            if tag:
                # Inspection overlays match the optically measured features
                # of bench_sim._fixture, including their 0.4 mm thickness.
                a.box(BLACK, (0, -18, 13.03), (20.5, 20.5, .10), 1.6, .04)
                a.box(WHITE, (0, -18, 13.10), (19.6, 19.6, .09), 1.3, .03)
                a.box((tag, .0, .73), (0, -18, 13.2), (18, 18, .4), .85, .12)
                a.box(STRIPE, (0, -18, 13.50), (3.2, 12, .20), .26, .06)
            else:
                for rr, h, mat in [(9, .06, BLACK), (8.3, .15, SATIN), (7.9, .22, BLACKOX),
                                   (6, .31, BLACK), (5.3, .4, GLASS), (3.8, .45, BLACK)]:
                    a.disc(mat, (0, -18, 13+h), rr, .1, n=28)
            for i in (-1, 1):
                a.screw(i * 8.35, -5.2, 13, 1.22)
            for i in range(-3, 4):
                a.box(BLACK, (i*1.86, -30.5, 13.04), (.85, 2.35, .1), .34)
        a.face()
    else:
        # Machined shaft, insertion-depth witness bands and flat abutment.
        a.box(ALLOY, (0, 0, -21), (26, 26, 34), 1.75, 1.25)
        for h in (-32., -30.8, -11.5):
            a.box(SATIN, (0, 0, h), (26.04, 26.04, .43), 1.78, .12)
        if task == 'fit':
            a.box(SATIN, (19, 0, -26), (12, 10, 24), 1.2, .68)
            a.box(GOLD, (19, 0, -14.05), (9.5, 7.5, .16), .72, .06)
            a.face(0)
            for h in (-20.2, -31.8):
                a.screw(0, h, 25, 2.2)
            a.face()
    # Machine-turned shoulders and recessed side contact strips.
    a.box(NAVY, (0, 0, -2.7), (25.95, 25.95, 4.2), 1.85, .5)
    a.box(GOLD if task == 'fit' else ALLOY, (0, 0, .18), (25.8, 25.8, 1.35), 1.76, .3)
    a.box(RUBBER, (0, 0, 15.25), (25.8, 25.8, 28.25), 2.15, .63)
    for k in range(4):
        a.face(k)
        a.box(BLACK, (0, 15.8, 12.91), (19, 22.4, .045), 1.35)
        for j in range(10):
            a.box(RUBBER, (0, 6.7+j*2, 12.96), (17, 1.2, .08), .5, .03)
    a.face()
    a.box(SATIN, (0, 0, 30.8), (25.96, 25.96, 2.6), 2.09, .36)
    a.box(BLACK, (0, 0, 32.65), (25.35, 25.35, 1.05), 2.12, .15)
    a.box(CAP, (0, 0, 35.6), (25.7, 25.7, 4.8), 2.7, .83)
    # Stamped chevron and locating bars on the orange end cap.
    for i in (-1, 1):
        a.box(WHITE, (1.2, i*2.25, 38.015), (6.95, .93, .04), yaw=-i*.76)
        a.box(WHITE, (-4.2, i*2.45, 38.015), (1.13, 5.1, .04))
        for j in (-1, 1):
            a.screw(i*8.45, j*8.45, 38, 1.32)


def _dock(a, task):
    # Nominal aperture profiles are those of the collision walls. Small
    # chamfers remove material from the lip without obstructing the bore.
    keyed = task == 'fit'
    half = 36 if keyed else 30
    bore = 18 if keyed else 20
    a.box(SATIN, (0, 0, 1.5), (2*half, 2*half, 3), 3., .65)
    a.box(BLACK, (0, 0, 2.99), (2*bore, 2*bore, .021), 1.7)
    # Four-piece anodised fixture with stepped shoulder and polished entry.
    bars = [((i*(half+bore)/2, 0), (half-bore, 2*half)) for i in (-1,1)]
    bars.append(((0, -(half+bore)/2), (2*bore, half-bore)))
    if keyed:
        bars += [((i*14, 24), (8, 12)) for i in (-1, 1)]
        bars += [((0, 33), (36, 6))]
    else:
        bars += [((0, 25), (40, 10))]
    for (x, y), (w, d) in bars:
        for z, h, mat, fillet, bevel in (
                (4.5, 3, BLACKOX, 1, .47), (14.65, 17.3, BLUE, 1.45, .63),
                (23.75, .9, SATIN, .7, .19), (28.1, 7.8, BLUE, 1.05, .72)):
            a.box(mat, (x, y, z), (w, d, h), fillet, bevel)
    for i in (-1,1):
        for j in (-1,1):
            x, y = i*(half-5.25), j*(half-5.25)
            a.screw(x, y, 32, 3.13)
        for j in range(-4,5):
            a.box(WHITE, (i*(half-3.7), j*4, 32.018),
                  (4.2 if j%2==0 else 2.1, .41, .046))
        a.box(WHITE, (i*2.5, -half+4.8, 32.016), (6.7, 1.05, .048), yaw=-i*.76)
        a.face(1 if i == 1 else 3)
        a.box(BLACKOX, (0,14,half+.06), (28,10,.15), .93)
        a.box(GOLD, (0,14,half+.17), (26.9,8.6,.11), .75)
        for k in range(12):
            a.box(BLACKOX, (-7.45+1.32*k,14,half+.25),
                  (.32+.18*((7*k)%4),5.2,.07))
        for j in (-1,1):
            a.screw(j*11,14,half+.24,1.07)
        a.face()


def _target(a):
    a.box(SATIN, (0,0,.28), (56,56,.56), 3.75, .22)
    a.box(BLUE, (0,0,.76), (55.95,55.95,.48), 3.75, .2)
    for rr, w in ((21,1.15),(18,.35),(10,.67),(3,.9)):
        a.disc(WHITE, (0,0,1.03), rr, .035, inner=rr-w, n=54)
    for j in range(32):
        angle = j*np.pi/16
        a.box(WHITE, (23*np.cos(angle),23*np.sin(angle),1.03),
              (3.1 if not j%4 else 1.54,.5,.035),yaw=angle)
    for j in range(2):
        a.box(WHITE, (0,0,1.1), (36,2,.095),yaw=j*np.pi/2)
    for i in (-1,1):
        for j in (-1,1):
            a.screw(i*22.2,j*22.2,1.,2.7)


@lru_cache(maxsize=4)
def parts(task):
    """Return cached (body, mesh in metres, sRGB, metallic, roughness) tuples.

    Transform these meshes with the body's world pose when rendering. The
    cached vertices are shared across episodes and should remain immutable.
    """
    if task not in ('peg','fit','inspect','rotate'):
        raise ValueError(task)
    a = _Parts()
    _body(a, task)
    a.body = 'socket'
    if task in ('inspect','rotate'):
        _target(a)
    else:
        _dock(a, task)
    return a.build()
