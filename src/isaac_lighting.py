"""An independent, deterministic light rig per episode, shared by all sensors."""
from hashlib import sha256
from math import cos, dist, radians, sin

CONFIG = dict(version="workshop-v2", sampler="first four big-endian u32 of sha256(telepix-light-v2:<seed>), modulo inclusive ranges",
              dome=[525,975], key=[2665,5535], fill=[1268,2632], kelvin=[4400,7000],
              unit="USD intensity, Kelvin", temperature_applies_to=["key","fill"],
              constant_within_episode=True)
LIGHTS = {"dome":"/World/Workshop","key":"/World/Lamp0","fill":"/World/Lamp1"}
OPTIONS = ["object_xy", "goal_xy", "lighting"]

# Workbench centre, with the source-to-centre distances of the original CAD rig.
# Separate azimuth sectors keep the two full-size softboxes clear of each other.
TARGET = (.55, 0., .20)
RADII = {"key": dist(TARGET, (.85, -.45, 1.36)), "fill": dist(TARGET, (.75, .75, 1.15))}
ANGLES = {"key_azimuth_deg": [-96, -55], "key_elevation_deg": [43, 58],
          "fill_azimuth_deg": [60, 100], "fill_elevation_deg": [40, 54]}


def settings(angled=False):
    if not angled:
        return CONFIG
    return dict(CONFIG, version="workshop-v3", **ANGLES, target_m=list(TARGET), radius_m=RADII,
                angle_sampler="last four big-endian u32 of the v2 hash, inclusive 0.01 deg steps",
                angle_order=list(ANGLES), azimuth="CCW from +X toward +Y",
                elevation="above XY from target to lamp centre, incidence to +Z is 90 minus elevation",
                aim="RectLight local -Z toward target")


def options(angled=False):
    return OPTIONS + ["light_direction"] if angled else OPTIONS


def profile(seed, *, angled=False):
    digest = sha256(f"telepix-light-v2:{int(seed)}".encode("ascii")).digest()
    out = {}
    for i, key in enumerate((*LIGHTS, "kelvin")):
        lo, hi = CONFIG[key]
        out[key] = lo + int.from_bytes(digest[i*4:i*4+4],"big") % (hi-lo+1)
    if angled:
        for i, (key, (lo, hi)) in enumerate(ANGLES.items(), start=4):
            tick = int.from_bytes(digest[4*i:4*i+4], "big") % ((hi-lo)*100+1)
            out[key] = (lo*100 + tick) / 100
    return out


def _aim(light, name, values):
    """Move the light in USD, preserving the authored pose for v2 replay."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    xf = UsdGeom.Xformable(light.GetPrim())
    ops = xf.GetOrderedXformOps()
    op = ops.pop() if ops and ops[-1].GetOpName() == "xformOp:transform:incidence" else None
    angled = "key_elevation_deg" in values
    if not angled and op is None:
        return  # No transform edits during ordinary v2 runs.
    if not light.GetPrim().IsA(UsdLux.RectLight):
        raise ValueError(f"Expected a RectLight at {LIGHTS[name]}")
    time = Usd.TimeCode.Default()
    base = xf.GetLocalTransformation(ops) * xf.ComputeParentToWorldTransform(time)
    if angled:
        az = radians(values[name + "_azimuth_deg"])
        elev = radians(values[name + "_elevation_deg"])
        # USD uses row vectors. The softbox horizontal axis is tangent to the
        # azimuth circle and local -Z points from the light to the workspace.
        z = Gf.Vec3d(cos(az)*cos(elev), sin(az)*cos(elev), sin(elev))
        x = Gf.Vec3d(-sin(az), cos(az), 0.)
        y = Gf.Cross(z, x)
        pos = Gf.Vec3d(*TARGET) + RADII[name]*z
        expected = Gf.Matrix4d(*x, 0., *y, 0., *z, 0., *pos, 1.)
        if op is None:
            op = xf.AddTransformOp(opSuffix="incidence")
        relative = expected * base.GetInverse()
    else:
        expected, relative = base, Gf.Matrix4d(1.)
    if not op.Set(relative) or not Gf.IsClose(xf.ComputeLocalToWorldTransform(time), expected, 1.e-7):
        raise RuntimeError(f"USD light pose rejected at {LIGHTS[name]}")


def apply(stage, values):
    """Use actual USD light parameters before RTX integration. No postprocessing."""
    from pxr import UsdLux
    fields = {*LIGHTS, "kelvin"}
    limits = {**CONFIG, **ANGLES}
    if set(values) not in (fields, fields | ANGLES.keys()) or any(
        not limits[k][0] <= v <= limits[k][1] for k, v in values.items()
    ):
        raise ValueError("Invalid light rig")
    for name, path in LIGHTS.items():
        light = UsdLux.LightAPI(stage.GetPrimAtPath(path))
        if not light:
            raise RuntimeError(f"No USD light at {path}")
        attrs=[(light.GetIntensityAttr(),float(values[name]))]
        if name != 'dome':
            _aim(light, name, values)
            attrs.extend([(light.CreateEnableColorTemperatureAttr(),True),
                          (light.CreateColorTemperatureAttr(),float(values['kelvin']))])
        for attr,value in attrs:
            if not attr.Set(value) or attr.Get()!=value:
                raise RuntimeError(f"USD light parameter rejected at {path}")
