"""Run inside ust with simulation/python.sh isaac tests/test_isaac_contact.py."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1] / 'src')]
from isaac_arm import Arm
from isaac_contact import Physics
from isaac_trials import layout, reference, run


@unittest.skipUnless(find_spec('isaaclab'), 'Run via the Isaac Lab launcher inside ust')
class PhysicsTests(unittest.TestCase):
    seed = 301000

    @classmethod
    def setUpClass(cls):
        cls.physics = Physics()
        cls.addClassCleanup(cls.physics.close)

    def test_dual_pad_transport_and_seating(self):
        for task in ('peg', 'fit'):
            with self.subTest(task=task):
                r = run(self.physics, Arm(task), self.seed)
                held = r['contacts'][:, :2].all(axis=1)
                self.assertGreater(r['part'][held, 2].max(), .33)
                self.assertFalse(r['contacts'][-8:, :2].any())
                self.assertTrue(r['contacts'][-8:, 2].all())
                np.testing.assert_allclose(r['part'][-1, :3], [*r['goal_xy'], .241], atol=.001)
                self.assertLess(np.linalg.norm(r['part'][-1, 7:10]), .015)

    def test_misaligned_lug_is_blocked(self):
        actions = reference('fit', *layout(self.seed))
        actions[:, 4] = 0.
        r = run(self.physics, Arm('fit'), self.seed, actions)
        self.assertFalse(r['contacts'][:, 2].any())
        self.assertTrue(r['contacts'][:, :2].all(axis=1).any())

    def test_three_orientations_while_held(self):
        r = run(self.physics, Arm('rotate'), self.seed)
        for t, expected in [(91, -90.), (114, 0.), (143, 90.)]:
            self.assertTrue(r['contacts'][t, :2].all())
            self.assertFalse(r['contacts'][t, 2])
            p = r['part'][t]
            self.assertAlmostEqual(p[2], .341, delta=.012)
            self.assertAlmostEqual(np.rad2deg(2*np.arctan2(p[6], p[3])), expected, delta=1.)

    def test_opening_at_height_causes_free_fall(self):
        actions = reference('inspect', *layout(self.seed))
        actions[91:, 3] = 0.
        r = run(self.physics, Arm('inspect'), self.seed, actions)
        self.assertTrue(r['contacts'][91, :2].all())
        self.assertFalse(r['contacts'][92:, :2].any())
        vz = r['part'][92:95, 9]
        np.testing.assert_allclose(np.diff(vz) / .05, -9.81, atol=.02)
        self.assertAlmostEqual(r['part'][-1, 2], .238, delta=.0001)

    def test_open_pads_cannot_transport_part(self):
        actions = reference('inspect', *layout(self.seed))
        actions[:, 3] = 0.
        r = run(self.physics, Arm('inspect'), self.seed, actions)
        self.assertFalse(r['contacts'].any())
        np.testing.assert_allclose(r['part'][-1, :3], [*r['pick_xy'], .238], atol=.0001)

    def test_weak_compression_allows_slip(self):
        actions = reference('inspect', *layout(self.seed))
        # At a 26.65 mm centre gap the tilted pad tips alone touch the part.
        actions[35:, 3] = (.085 - .02665) / (.085 - .0255)
        r = run(self.physics, Arm('inspect'), self.seed, actions)
        self.assertTrue(r['contacts'][90:, :2].all())
        self.assertLess(np.ptp(r['tcp'][90:, 2]), .00001)
        self.assertGreater(r['part'][90, 2] - r['part'][-1, 2], .001)

    def test_invalid_orientation_and_sign_equivalence(self):
        arm = Arm('peg')
        pads = arm.pads()
        start = self.physics.reset('peg', *layout(self.seed), pads)
        with self.assertRaises(ValueError):
            self.physics.advance(np.zeros((2, 7)))
        pads[:, 3:] *= -1
        end = self.physics.advance(pads)
        np.testing.assert_allclose(end['position'], start['position'], atol=.00001)


if __name__ == '__main__':
    unittest.main(verbosity=2)
