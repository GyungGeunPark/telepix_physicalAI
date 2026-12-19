"""CPU-only tests for paired manual scenes and worker dispatch in the existing runtime."""
from itertools import product
import json
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from inspection5 import spec as protocol
from inspection5.physics import SEAT_HEIGHT, guard_posts, reference
from inspection5.manual_environment import DEFAULT, scene, settings, expert_actions
from inspection5.manual_collect import ManualQueue
from inspection5.manual_worker import _render, checked_scene

OFF = dict.fromkeys(DEFAULT, False)
ON = dict.fromkeys(DEFAULT, True)


class ManualScenes(unittest.TestCase):
    def test_strict_settings(self):
        self.assertEqual(settings(DEFAULT), DEFAULT)
        self.assertIsNot(settings(DEFAULT), DEFAULT)
        for value in (None, {}, [], [('object', True)], dict(DEFAULT, height=1),
                      dict(DEFAULT, target='true'), dict(DEFAULT, unlisted=False)):
            with self.assertRaises(ValueError):
                settings(value)
        with self.assertRaises(ValueError):
            scene('fit', 641000, DEFAULT)

    def test_original_and_fixed_scenes(self):
        for task, seed in protocol.cases():
            spec = scene(task, seed, DEFAULT)
            self.assertEqual(spec, protocol.scene(task, seed))
            self.assertTrue(np.array_equal(expert_actions(spec), reference(spec)))
            anchor = protocol.scene(task, protocol.TRAIN + protocol.TASKS.index(task) * 10000)
            self.assertEqual(scene(task, seed, OFF), dict(anchor, seed=seed))
        spec['targets'][0][0] = -50
        self.assertNotEqual(spec, scene(task, seed, DEFAULT))

    def test_all_64_settings_for_every_manual_seed(self):
        for task, seed in protocol.cases():
            anchor = scene(task, seed, OFF)
            active = scene(task, seed, ON)
            layouts = {}
            for flags in product((False, True), repeat=len(DEFAULT)):
                cfg = dict(zip(DEFAULT, flags, strict=True))
                spec = scene(task, seed, cfg)
                self.assertEqual(spec['instruction'], protocol.PROMPTS[task])
                self.assertEqual(spec['instruction_id'], 0)
                for key in ('lighting', 'texture'):
                    self.assertEqual(spec[key], (active if cfg[key] else anchor)[key])
                self.assertEqual(spec['table_z'], (active if cfg['height'] else anchor)['table_z'])
                self.assertAlmostEqual(spec['table_z'], .2 + spec['table_offset_mm'] / 1000)
                self.assertLessEqual(abs(spec['table_offset_mm']), 30.)
                self.assertEqual(spec['table_offset_mm'] != 0, cfg['height'])
                self.assertEqual(spec['obstacle'] is not None, cfg['clutter'])
                pair = (cfg['object'], cfg['target'])
                layout = [spec[k] for k in ('pick_xy', 'targets', 'class_id', 'left_class', 'goal_xy')]
                self.assertEqual(layouts.setdefault(pair, layout), layout)
                if not cfg['object']:
                    for key in ('pick_xy', 'class_id'):
                        self.assertEqual(spec[key], anchor[key])
                if not cfg['target']:
                    for key in ('targets', 'goal_xy', 'left_class'):
                        self.assertEqual(spec[key], anchor[key])
                self.assertEqual(spec['goal_xy'], spec['targets'][spec['left_class'] ^ spec['class_id']])
                for q in spec['targets']:
                    self.assertTrue(.170 <= dist(spec['pick_xy'], q) <= .343)
                z = spec['table_z']
                posts = guard_posts(spec['obstacle'], z)
                self.assertEqual(len(posts), spec['level'])
                self.assertTrue(1 <= len(posts) <= 3 if cfg['clutter'] else not posts)
                reserved = [(p, (.058, .054)) for p in [spec['pick_xy'], *spec['targets']]]
                for p in posts:
                    centre, half = p['center'], p['half']
                    for q, extent in reserved:
                        self.assertTrue(any(abs(q[i] - centre[i]) >= extent[i] + half[i] + .015
                                            for i in range(2)))
                    reserved.append((centre, half))
                commands = expert_actions(spec)
                self.assertAlmostEqual(commands[24, 2], z + .054)
                if task in protocol.CAMERA_TASKS:
                    self.assertAlmostEqual(commands[-1, 2], z + .161)
                    self.assertEqual(commands[-1, 3], 1.)
                else:
                    self.assertAlmostEqual(commands[87, 2], z + .055 + SEAT_HEIGHT[task])
                self.assertTrue(all(commands[64, 2] > p['center'][2] + p['half'][2] + .054
                                    for p in posts))
                self.assertTrue(np.array_equal(commands[0, :2], np.float32(spec['pick_xy'])))
                self.assertTrue(np.array_equal(commands[-1, :2], np.float32(spec['goal_xy'])))

    def test_randomized_attributes(self):
        for task in protocol.TASKS:
            specs = [scene(t, s, ON) for t, s in protocol.cases() if t == task]
            self.assertEqual(len({r['table_z'] for r in specs}), protocol.SAMPLES)
            self.assertGreater(len({r['texture']['id'] for r in specs}), 1)
            for key in ('wb_kelvin', 'brightness_scale', 'key_incidence_deg'):
                self.assertGreater(len({r['lighting'][key] for r in specs}), 1)
            self.assertEqual({r['level'] for r in specs}, {1, 2, 3})

    def test_worker_dispatch_without_launch(self):
        with TemporaryDirectory() as directory:
            queue = ManualQueue(Path(directory).resolve(), ON)
            for i in range(7):
                request = queue.send5('clean', 'rotate', 641000 + i, 'demo')
                physics = json.loads((queue.root / f'physics0_{i}.json').read_bytes())
                render = json.loads((queue.root / f'render{i % queue.n}_{i // queue.n}.json').read_bytes())
                self.assertEqual(physics, render)
                self.assertEqual(checked_scene(physics), request['spec'])
            physics['spec']['table_z'] += .001
            with self.assertRaises(ValueError):
                checked_scene(physics)
            with self.assertRaises(ValueError):
                queue.send5('clean', 'rotate', 641000, 'policy', actions=np.zeros((144, 5)))
            self.assertFalse(queue.children)

    def test_renderer_applies_scene_without_launch(self):
        spec = scene('panel', 621000, ON)
        renderer = Mock()
        renderer.draw.return_value = {key: np.zeros((4, 4, 3), np.uint8)
                                      for key in ('left', 'right', 'wrist', 'bench')}
        prepare = self.enterContext(patch('inspection5.scene.prepare'))
        clutter = self.enterContext(patch('inspection5.scene.render_obstacle'))
        texture = self.enterContext(patch('hard5.background.apply'))
        lights = self.enterContext(patch('hard5.light.apply'))
        self.enterContext(patch('inspection5.manual_worker.pose'))
        self.enterContext(patch('bench_io.save_movie'))
        output = self.enterContext(patch('inspection5.manual_worker.write_npz'))
        dump = self.enterContext(patch('bench_io.dump'))
        _render(renderer, None, None, spec, {'live': True, 'environment': ON}, Path('temp/test.npz'))
        live = [call.args[1] for call in dump.call_args_list if call.args[0].name == 'live.json']
        self.assertTrue(live)
        self.assertTrue(all(frame['variant'] == 'manual' and frame['environment'] == ON for frame in live))
        prepare.assert_called_once_with(renderer, spec)
        clutter.assert_called_once_with(renderer.stage, spec['obstacle'])
        texture.assert_called_once_with(renderer.stage, spec['texture'])
        lights.assert_called_once_with(renderer.stage, {k: v for k, v in spec['lighting'].items()
                                                        if k != 'wb_kelvin'})
        self.assertEqual(len(output.call_args.kwargs['rgb']), 36)
        self.assertEqual(json.loads(str(output.call_args.kwargs['lighting'])), spec['lighting'])


if __name__ == '__main__':
    unittest.main()
