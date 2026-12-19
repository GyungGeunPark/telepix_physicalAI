"""CPU boundary tests for the production camera tasks, without Kit or policy inference."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from hard5 import physics as prior
from hard5.measure import FOCAL
from inspection5 import measure, physics, score
from inspection5.spec import cases, scene
from isaac_trials import TICKS


def example(task, hard=False):
    seed = (1081000 if hard else 631000) + (10000 if task == 'rotate' else 0)
    spec = scene(task, seed, hard)
    part = np.zeros((145, 13))
    part[:, :3] = [*spec['goal_xy'], spec['table_z'] + .141]
    theta = np.zeros(145)
    if task == 'rotate':
        theta[:9], theta[17:] = -np.pi / 2, np.pi / 2
    part[:, 3], part[:, 6] = np.cos(theta / 2), np.sin(theta / 2)
    images = np.zeros((len(TICKS), 256, 256, 3), np.uint8)
    for i, tick in enumerate(TICKS):
        color = (19, 220, 10) if theta[tick] < 0 else (230, 7, 196) if theta[tick] else (232, 204, 16)
        images[i, 112:144, 112:144] = color
        images[i, 116:140, 125:131] = 0
    return spec, dict(part=part, tcp=np.zeros((145, 3)), gap=np.full(145, .0255),
                      yaw=np.zeros(145), inspection=images, rgb_steps=TICKS,
                      post_n=np.zeros(145), contacts=np.tile([True, True, False], (145, 1)),
                      table_z=np.array(spec['table_z']), pick_xy=np.array(spec['pick_xy']),
                      goal_xy=np.array(spec['goal_xy']))


class TestInspectionPhysics(TestCase):
    def test_expert_and_assembly_parity(self):
        for task, seed in cases():
            spec = scene(task, seed)
            commands = physics.reference(spec)
            self.assertEqual(commands.shape, (144, 5))
            self.assertEqual(commands.dtype, np.float32)
            if task in physics.ASSEMBLY:
                np.testing.assert_array_equal(commands, prior.reference(spec))
                continue
            self.assertTrue((commands[35:, 3] == 1).all())
            np.testing.assert_allclose(commands[-1, :2], spec['goal_xy'])
            angles = [-90., 0., 90.] if task == 'rotate' else [0., 0., 0.]
            np.testing.assert_allclose(np.degrees(commands[[92, 112, 140], 4]), angles)
        with self.assertRaises(ValueError):
            physics.reference(scene('rotate', 1091000, True))

    def test_policy_does_not_call_expert(self):
        spec = scene('rotate', 1091000, True)
        cmd = np.zeros((144, 5), np.float32)
        with patch.object(prior, 'run') as execute, patch.object(physics, 'reference') as expert:
            physics.run(None, None, spec, actions=cmd)
            self.assertIs(execute.call_args.kwargs['actions'], cmd)
            physics.run(None, None, spec, initial=True)
            self.assertTrue(execute.call_args.kwargs['initial'])
            expert.assert_not_called()

    def test_ordered_photos_and_timing(self):
        for task, frames in [('inspect', [4]), ('rotate', [4, 12, 20])]:
            for hard in (False, True):
                spec, raw = example(task, hard)
                raw['post_n'][2] = 1.
                original = raw['part'].copy()
                row = score.score(spec, raw)
                self.assertTrue(row['success'])
                self.assertEqual(row['ps'], 100.)
                self.assertEqual(row['first_obstacle_step'], 2)
                self.assertEqual([v['step'] for v in row['metrics']['views']], frames)
                self.assertEqual(row['completion_s'], (frames[-1] + 7) / 20)
                self.assertEqual(row['first_success_step'], frames[-1] + 7)
                np.testing.assert_array_equal(raw['part'], original)
                np.testing.assert_allclose(row['metrics']['camera_xyz_m'],
                                           np.r_[spec['goal_xy'], spec['table_z']] + [.394, 0., .123])

    def test_physical_pose_alone_never_certifies_inspection(self):
        spec, raw = example('rotate')
        raw['inspection'][:3] = raw['inspection'][3]
        row = score.score(spec, raw)
        self.assertEqual(row['reason'], 'missing_left')
        self.assertEqual(row['ps'], 100 * 3 / 7)
        self.assertIsNone(row['completion_s'])
        raw.pop('inspection')
        with self.assertRaisesRegex(ValueError, 'camera'):
            score.score(spec, raw)
        spec, raw = example('inspect')
        raw['inspection'][:, 112:144, 112:144] = (230, 206, 12)
        self.assertEqual(score.score(spec, raw)['reason'], 'missing_front')

    def test_drop_and_wrong_height(self):
        spec, raw = example('rotate')
        raw['contacts'][-1] = False
        dropped = score.score(spec, raw)
        self.assertFalse(dropped['success'])
        self.assertEqual(dropped['reason'], 'missing_stable')
        self.assertIsNone(dropped['completion_s'])
        raw['part'][:, 2] += .013
        self.assertEqual(score.score(spec, raw)['reason'], 'missing_alignment')
        wrong = deepcopy(spec)
        wrong['goal_xy'][0] += .01
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            score.score(wrong, raw)

    def test_calibrated_first_frame_features(self):
        rgb = np.zeros((192, 192, 3), np.uint8)
        rgb[120:128, 73:81] = (238, 35, 20)
        rgb[54:70, 106:122] = (14, 58, 210)
        for task in physics.INSPECTION:
            x = measure.features(rgb, task)
            self.assertEqual(x.shape, (10,))
            self.assertEqual(x.dtype, np.float32)
            np.testing.assert_array_equal(x[2:4], x[4:6])
            np.testing.assert_allclose(x[2:4], [.55 + 18 * .899 / FOCAL, 34 * .899 / FOCAL])
            neutral, err = measure.observe(np.zeros_like(rgb), task)
            self.assertTrue(err)
            self.assertEqual(neutral.shape, (10,))
