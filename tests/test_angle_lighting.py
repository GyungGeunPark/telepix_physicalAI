"""CPU-only checks of the v2 source settings and v3 light-direction transforms."""
import json
import math
import unittest
from importlib.util import find_spec

from isaac_lighting import ANGLES, CONFIG, LIGHTS, OPTIONS, RADII, TARGET, apply, options, profile, settings


class DirectionSampler(unittest.TestCase):
    def test_fixed_reference_and_metadata(self):
        expected = dict(dome=604, key=5351, fill=1864, kelvin=4562)
        self.assertEqual(profile(801000), expected)
        self.assertEqual(settings(), CONFIG)
        self.assertEqual(options(), OPTIONS)
        self.assertEqual(profile(801000, angled=True),
                         dict(expected, key_azimuth_deg=-64.09, key_elevation_deg=53.59,
                              fill_azimuth_deg=73.44, fill_elevation_deg=43.46))
        self.assertEqual(options(True), [*OPTIONS, "light_direction"])
        self.assertEqual(settings(True)["version"], "workshop-v3")
        self.assertEqual(json.loads(json.dumps(settings(True))), settings(True))

    def test_paired_demos_and_held_out_seeds(self):
        directions = set()
        for start, count in [(301000, 150), (801000, 20)]:
            for task in range(4):
                for j in range(count):
                    seed = start + 10000*task + j
                    values = profile(seed, angled=True)
                    self.assertEqual({k:v for k,v in values.items() if k not in ANGLES}, profile(seed))
                    for key, (lo, hi) in ANGLES.items():
                        self.assertTrue(lo <= values[key] <= hi)
                    directions.add(tuple(values[k] for k in ANGLES))
        self.assertEqual(len(directions), 680)


@unittest.skipUnless(find_spec("pxr"), "OpenUSD Python bindings required for stage tests")
class LightTransforms(unittest.TestCase):
    def setUp(self):
        from pxr import Usd, UsdGeom, UsdLux
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(self.stage, "/World")
        UsdLux.DomeLight.Define(self.stage, LIGHTS["dome"])
        self.lamps = {}
        for name, pos in (("key", (.85, -.45, 1.36)), ("fill", (.75, .75, 1.15))):
            lamp = UsdLux.RectLight.Define(self.stage, LIGHTS[name])
            lamp.AddTranslateOp().Set(pos)
            self.lamps[name] = UsdGeom.Xformable(lamp)

    def test_physical_pose_and_restore(self):
        from pxr import Gf
        original = {k: lamp.GetLocalTransformation() for k, lamp in self.lamps.items()}
        for seed in (301000, 801000, 301000):
            values = profile(seed, angled=True)
            apply(self.stage, values)
            for k, lamp in self.lamps.items():
                self.assertEqual(len(lamp.GetOrderedXformOps()), 2)
                matrix = lamp.GetLocalTransformation()
                delta = matrix.ExtractTranslation() - Gf.Vec3d(*TARGET)
                self.assertAlmostEqual(delta.GetLength(), RADII[k])
                self.assertAlmostEqual(math.degrees(math.atan2(delta[1], delta[0])), values[k+"_azimuth_deg"])
                self.assertAlmostEqual(math.degrees(math.asin(delta[2]/delta.GetLength())), values[k+"_elevation_deg"])
                self.assertAlmostEqual(matrix.GetDeterminant(), 1.)
                forward = matrix.TransformDir(Gf.Vec3d(0, 0, -1))
                self.assertLess((forward + delta.GetNormalized()).GetLength(), 1e-8)
        apply(self.stage, profile(301000))
        self.assertEqual({k: v.GetLocalTransformation() for k,v in self.lamps.items()}, original)

    def test_reject_invalid_rig(self):
        full = profile(301000, angled=True)
        for v in (dict(profile(301000), key_azimuth_deg=-60),
                  dict(full, fill_elevation_deg=90), dict(full, key_azimuth_deg=math.nan)):
            with self.assertRaises(ValueError):
                apply(self.stage, v)
