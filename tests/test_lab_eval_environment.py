"""Read-only contract checks for manual policy evaluation. No server, runs or model worker."""
from itertools import product
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from inspection5 import manual_environment, spec
from lab_core.environment import DEFAULT
from lab_core.http import RequestError
from lab_eval import registry, web
from lab_eval.environment import scene


OFF = dict.fromkeys(DEFAULT, False)
ON = dict.fromkeys(DEFAULT, True)
BODY = dict(model='act', source='baseline', tasks=['fit', 'rotate'])
SEEDS = {task: [seed for t, seed in spec.cases(True) if t == task] for task in spec.TASKS}


class EvaluationSettings(unittest.TestCase):
    def test_legacy_pairs_and_individual_easy_and_hard_modes(self):
        self.assertEqual(registry.WORLDS, ('easy', 'hard'))
        for scope in ('inspection5_en', 'inspection5_ko'):
            for request in (BODY, dict(BODY, per_task=1), dict(BODY, per_task=100)):
                expected = dict(BODY, per_task=request.get('per_task', 100))
                count = len(expected['tasks']) * expected['per_task']
                paired = registry.config(scope, request)
                self.assertEqual(paired, expected)
                self.assertEqual(registry.worlds(paired), ('easy', 'hard'))
                self.assertEqual(registry.total_trials(paired), 2 * count)
                easy = registry.config(scope, dict(request, mode='easy'))
                self.assertEqual(easy, dict(expected, mode='easy'))
                self.assertEqual(registry.worlds(easy), ('easy',))
                self.assertEqual(registry.total_trials(easy), count)
                hard = registry.config(scope, dict(request, mode='hard'))
                self.assertEqual(hard, dict(expected, mode='hard', environment=ON))
                for options in (DEFAULT, OFF, ON):
                    body = dict(request, mode='hard', environment=options.copy())
                    cfg = registry.config(scope, body)
                    self.assertEqual(cfg, dict(expected, mode='hard', environment=options))
                    self.assertEqual(registry.worlds(cfg), ('hard',))
                    self.assertEqual(registry.total_trials(cfg), count)
                    self.assertIsNot(cfg['environment'], body['environment'])

    def test_only_explicit_hard_accepts_environment(self):
        invalid = [dict(BODY, environment=ON), dict(BODY, mode='easy', environment=OFF),
                   dict(BODY, mode='easy', environment=None)]
        invalid.extend(dict(BODY, mode=m) for m in (None, '', 'custom', 'both', 'Hard', False, ['easy', 'hard']))
        for body in invalid:
            with self.subTest(body=body), self.assertRaises(RequestError):
                registry.config('inspection5_en', body)

    def test_bad_flags_and_unsupported_overrides_are_rejected(self):
        self.assertEqual(set(DEFAULT), {'object', 'target', 'lighting', 'height', 'texture', 'clutter'})
        invalid = [None, False, [], {}, 'hard', list(DEFAULT.items()), dict(DEFAULT, instruction=True)]
        for key in DEFAULT:
            invalid.append({k: v for k, v in DEFAULT.items() if k != key})
            invalid.extend({**DEFAULT, key: v} for v in (0, 1, 0.0, 'true', None))
        for options in invalid:
            with self.subTest(options=options):
                with self.assertRaises(RequestError):
                    registry.config('inspection5_en', dict(BODY, mode='hard', environment=options))
                with self.assertRaises(ValueError):
                    scene('fit', SEEDS['fit'][0], options)
        for override in (dict(variants=['easy']), dict(seeds=[SEEDS['fit'][0]]),
                         dict(per_task=101), dict(per_task=True), dict(tasks=['fit', 'fit'])):
            with self.subTest(override=override), self.assertRaises(RequestError):
                registry.config('inspection5_ko', {**BODY, 'mode': 'hard', 'environment': ON, **override})

    def test_failures_count_in_sr_and_ps_but_not_completion_time(self):
        tasks = ['fit', 'rotate']
        rows = [
            dict(task='fit', success=True, ps=100, completion_s=4., reason='success'),
            dict(task='fit', success=False, ps=50, completion_s=None, reason='miss'),
            dict(task='rotate', success=False, ps=0, completion_s=None, reason='drop'),
            dict(task='rotate', success=False, ps=10, completion_s=None, reason='drop'),
        ]
        paired = web.summarize([dict(r, variant=v) for v in ('easy', 'hard') for r in rows], tasks)
        self.assertEqual(tuple(paired), ('easy', 'hard'))
        for mode in ('easy', 'hard'):
            trials = [dict(r, variant=mode) for r in rows]
            result = web.summarize(trials, tasks, variants=(mode,))
            self.assertEqual(tuple(result), (mode,))
            total = result[mode]
            self.assertEqual(paired[mode], total)
            self.assertEqual((total['n'], total['successes'], total['failures']), (4, 1, 3))
            self.assertEqual((total['sr'], total['ps'], total['completion_s']), (25, 40, 4.))
            self.assertEqual(total['reasons'], {'miss': 1, 'drop': 2})
            failed = total['tasks']['rotate']
            self.assertEqual((failed['sr'], failed['ps'], failed['completion_s']), (0, 5, None))


class EvaluationScenes(unittest.TestCase):
    def test_only_the_exact_held_out_task_and_seed_are_accepted(self):
        collected, held_out = spec.cases(), spec.cases(True)
        self.assertEqual((len(collected), len(held_out)), (275, 500))
        self.assertTrue({s for _, s in collected}.isdisjoint(s for _, s in held_out))
        for task, seed in collected:
            with self.assertRaises(ValueError):
                scene(task, seed, DEFAULT)
        for task, seed in held_out:
            with self.assertRaises(ValueError):
                manual_environment.scene(task, seed, DEFAULT)
        seed = SEEDS['fit'][0]
        for task, invalid in (('stack', seed), ('unknown', seed), ('fit', seed - 1),
                              ('fit', seed + 100), ('fit', str(seed)), ('fit', float(seed))):
            with self.subTest(task=task, seed=invalid), self.assertRaises(ValueError):
                scene(task, invalid, DEFAULT)

    def test_default_and_fixed_layouts_and_full_hundred_height_strata(self):
        for task, seeds in SEEDS.items():
            self.assertEqual(len(seeds), 100)
            anchor = spec.scene(task, seeds[0])
            offsets = set()
            for seed in seeds:
                easy = spec.scene(task, seed)
                hard = spec.scene(task, seed, True)
                prompt = dict(instruction=hard['instruction'], instruction_id=hard['instruction_id'])
                self.assertNotIn(prompt['instruction'], spec.PROMPTS.values())
                self.assertTrue(1 <= prompt['instruction_id'] <= 20)
                self.assertEqual(scene(task, seed, DEFAULT), dict(easy, environment=DEFAULT, **prompt))
                self.assertEqual(scene(task, seed, OFF), dict(anchor, seed=seed, environment=OFF, **prompt))
                row = scene(task, seed, ON)
                self.assertEqual(row, dict(hard, environment=ON))
                offsets.add(row['table_offset_mm'])
            self.assertEqual(len(offsets), 100)
            self.assertTrue(all(0 < abs(mm) <= 30 for mm in offsets))

    def test_all_64_combinations_for_each_task_across_the_collection_limit(self):
        self.assertEqual(len(SEEDS), 5)
        for task, seeds in SEEDS.items():
            anchor = spec.scene(task, seeds[0])
            previous = {}
            # Attempts 55 and 56 straddle the end of the shorter collection schedule.
            for seed in (seeds[54], seeds[55]):
                easy, hard = spec.scene(task, seed), spec.scene(task, seed, True)
                layouts = {}
                for flags in product((False, True), repeat=6):
                    opts = dict(zip(DEFAULT, flags, strict=True))
                    with self.subTest(task=task, seed=seed, options=opts):
                        row = scene(task, seed, opts)
                        self.assertEqual((row['task'], row['seed'], row['environment']), (task, seed, opts))
                        self.assertEqual(row['instruction'], hard['instruction'])
                        self.assertEqual(row['instruction_id'], hard['instruction_id'])
                        pair = (opts['object'], opts['target'])
                        layout = tuple(row[k] for k in ('pick_xy', 'goal_xy', 'targets', 'direction'))
                        self.assertEqual(layouts.setdefault(pair, layout), layout)
                        if pair in previous:
                            self.assertEqual(layout[0] != previous[pair][0], opts['object'])
                            self.assertEqual(layout[1] != previous[pair][1], opts['target'])
                        self.assertEqual(row['pick_xy'] != anchor['pick_xy'], opts['object'])
                        self.assertEqual(row['goal_xy'] != anchor['goal_xy'], opts['target'])
                        self.assertEqual(row['targets'], [row['goal_xy']])
                        self.assertTrue(.175 <= dist(row['pick_xy'], row['goal_xy']) <= .343)
                        for key in ('lighting', 'texture'):
                            self.assertEqual(row[key], (hard if opts[key] else easy)[key])
                        height = hard if opts['height'] else easy
                        self.assertEqual(row['table_offset_mm'], height['table_offset_mm'])
                        self.assertEqual(row['table_z'], height['table_z'])
                        expected = spec.clutter(seed, row, row['table_z']) if opts['clutter'] else None
                        self.assertEqual(row['obstacle'], expected)
                        self.assertEqual(row['level'], expected['count'] if expected else 0)
                previous = layouts


class EvaluationTransport(unittest.TestCase):
    def test_modified_hard_never_reads_default_camera_images(self):
        from lab_eval import panels
        scope = 'inspection5_' + spec.LANGUAGE
        selections = [('fit', SEEDS['fit'][0])]
        with TemporaryDirectory() as directory:
            runs = Path(directory).resolve()
            job = runs / 'manual' / 'job'
            for mode in registry.WORLDS:
                saved = registry.base(runs, scope) / mode / 'eval/inputs.npz'
                saved.parent.mkdir(parents=True)
                saved.touch()
            for flag in ON:
                cfg = registry.config(scope, dict(BODY, mode='hard', environment=dict(ON, **{flag: False})))
                with self.subTest(flag=flag), patch.object(panels, '_cached') as cached, \
                        patch.object(panels, '_fresh', side_effect=InterruptedError) as fresh:
                    with self.assertRaises(InterruptedError):
                        panels.prepare(job, scope, None, selections, cfg)
                    cached.assert_not_called()
                    fresh.assert_called_once_with(job, None, selections, ['hard'], cfg)
            for mode in registry.WORLDS:
                cfg = registry.config(scope, dict(BODY, mode=mode))
                with self.subTest(mode=mode), patch.object(panels, '_fresh') as fresh, \
                        patch.object(panels, '_cached', side_effect=InterruptedError) as cached:
                    with self.assertRaises(InterruptedError):
                        panels.prepare(job, scope, None, selections, cfg)
                    fresh.assert_not_called()
                    cached.assert_called_once_with(None, registry.base(runs, scope), mode, selections)

    def test_physics_and_camera_reject_changed_scene_or_missing_commands(self):
        from lab_eval.environment import expected
        from lab_eval.worker import checked_scene
        t, seed = 'rotate', SEEDS['rotate'][1]
        env = dict(ON, target=False, height=False)
        config = registry.config('inspection5_' + spec.LANGUAGE, dict(BODY, mode='hard', environment=env))
        request = dict(variant='hard', model='demo', mode='panel', language=spec.LANGUAGE,
                       task=t, seed=seed, spec=expected('hard', t, seed, env), environment=env)
        self.assertEqual(checked_scene(request, config), request['spec'])
        for change in (dict(environment=ON), dict(variant='easy'), dict(spec=spec.scene(t, seed, True)),
                       dict(mode='demo'), dict(actions=[]), dict(mode='policy', model='act'),
                       dict(task='stack'), dict(seed=spec.TRAIN)):
            with self.subTest(keys=tuple(change)), self.assertRaises(ValueError):
                checked_scene(dict(request, **change), config)
