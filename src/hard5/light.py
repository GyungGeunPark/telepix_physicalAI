"""Move the two USD softboxes above the table and aim them at its centre.

Positions are lamp centres in metres in the robot base frame. Incidence and
ideal specular reflection refer to the centre ray and horizontal tabletop,
never to a measured gloss angle on a moving part. Intensities are USD values.
"""
from hashlib import sha256
from math import atan2, cos, degrees, dist, hypot, radians, sin

from isaac_lighting import LIGHTS

TARGET = (.555, 0., .200)

# The six URDF link translations total 1.434 m. The fixed pinch offset is
# 0.1558 m. Leave room above both, even at the lower edge of a tilted lamp.
BOUNDS = {"key": (1.84, 1.98), "fill": (2.20, 2.34)}
# Central-ray inverse-square and obliquity compensation relative to the
# original workcell. Area, shadows, BRDF and indirect light remain in RTX.
REFERENCE = {"key": (4100., 1.28, 51.), "fill": (1950., 1.23, 47.)}


def _parameters(key, fill, scale, wb):
    out = dict(dome=round(750 * scale), kelvin=5700, wb_kelvin=wb,
               brightness_scale=scale, target_xyz_m=list(TARGET))
    for name, pos in (("key", key), ("fill", fill)):
        dx, dy, dz = (a - b for a, b in zip(pos, TARGET))
        angle = degrees(atan2(hypot(dx, dy), dz))
        out[name + "_xyz_m"] = list(pos)
        out[name + "_azimuth_deg"] = round(degrees(atan2(dy, dx)), 7)
        out[name + "_elevation_deg"] = round(90 - angle, 7)
        out[name + "_incidence_deg"] = out[name + "_reflection_deg"] = round(angle, 7)
        base, radius, elevation = REFERENCE[name]
        out[name] = round(base * scale * (dist(pos, TARGET) / radius)**2 *
                          sin(radians(elevation)) / cos(radians(angle)))
    return out


def lighting(seed, hard=False):
    """Clean training and Easy share the fixed rig. Hard varies at every seed."""
    seed = int(seed)
    if not hard:
        return _parameters((.726, -.192, 1.91), (.384, .192, 2.27), 1., 5700)
    raw = sha256(f"quant5-light-v1:{seed}".encode("ascii")).digest()

    def sample(i, lo, hi):
        return lo + int.from_bytes(raw[i*4:i*4+4], "big") % (hi - lo + 1)

    # Alternate sides so that both signs of the Y component occur for each lamp.
    side = -1 if raw[0] & 1 else 1
    key = (sample(0, 300, 810)/1000, side*sample(1, 55, 255)/1000, sample(2, 1840, 1980)/1000)
    fill = (sample(3, 300, 810)/1000, -side*sample(4, 55, 255)/1000, sample(5, 2200, 2340)/1000)
    return _parameters(key, fill, sample(6, 7500, 12500)/10000, sample(7, 4600, 6600))


def apply(stage, settings):
    """Write and read back the actual USD transforms before path tracing."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    scale = settings["brightness_scale"]
    expected = _parameters(settings["key_xyz_m"], settings["fill_xyz_m"], scale, 5700)
    expected.pop("wb_kelvin")
    if not .75 <= scale <= 1.25 or settings != expected:
        raise ValueError("Inconsistent illumination parameters")
    for name, path in LIGHTS.items():
        prim = stage.GetPrimAtPath(path)
        light = UsdLux.LightAPI(prim)
        if not light:
            raise RuntimeError(f"Missing USD light at {path}")
        attrs = [(light.GetIntensityAttr(), float(settings[name]))]
        if name != "dome":
            pos = settings[name + "_xyz_m"]
            lo, hi = BOUNDS[name]
            if not (.300 <= pos[0] <= .810 and abs(pos[1]) <= .255 and lo <= pos[2] <= hi):
                raise ValueError(f"Lamp centre outside overhead limits at {path}")
            rect = UsdLux.RectLight(prim)
            if not rect:
                raise RuntimeError(f"Expected rectangular emitter at {path}")
            z = (Gf.Vec3d(*pos) - Gf.Vec3d(*TARGET)).GetNormalized()
            x = Gf.Cross(Gf.Vec3d(0., 0., 1.), z).GetNormalized()
            y = Gf.Cross(z, x)
            if pos[2] - abs(y[2])*rect.GetHeightAttr().Get()/2 <= 1.60:
                raise ValueError("Low edge of emitter below arm clearance")
            # USD uses row vectors. The local -Z axis points at the table.
            world = Gf.Matrix4d(*x, 0., *y, 0., *z, 0., *pos, 1.)
            xf = UsdGeom.Xformable(prim)
            ops = xf.GetOrderedXformOps()
            op = ops.pop() if ops and ops[-1].GetOpName() == "xformOp:transform:overhead" else None
            time = Usd.TimeCode.Default()
            base = xf.GetLocalTransformation(ops) * xf.ComputeParentToWorldTransform(time)
            if op is None:
                op = xf.AddTransformOp(opSuffix="overhead")
            if not op.Set(world * base.GetInverse()) or not Gf.IsClose(
                    xf.ComputeLocalToWorldTransform(time), world, 1.e-7):
                raise RuntimeError(f"Rejected lamp transform at {path}")
            attrs += [(light.CreateEnableColorTemperatureAttr(), True),
                      (light.CreateColorTemperatureAttr(), float(settings["kelvin"]))]
        for attr, value in attrs:
            if not attr.Set(value) or attr.Get() != value:
                raise RuntimeError(f"Rejected lamp attribute at {path}")
