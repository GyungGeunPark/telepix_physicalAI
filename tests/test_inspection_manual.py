"""Isolated CPU tests. The model selector, policy training and Isaac workers are stubbed."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bench_io import dump, load, sha
from lab_core.http import RequestError
from lab_core import manual_agent
from lab_core.locking import lock
from inspection5 import manual_collect as collection, manual_environment as env
from inspection5 import manual_run, manual_train, manual_web as web, manual_worker, spec
from inspection5.physics import reference

LANG = spec.LANGUAGE
OTHER = 'ko' if LANG == 'en' else 'en'
ON = dict.fromkeys(env.DEFAULT, True)
OFF = dict.fromkeys(env.DEFAULT, False)


class SyntheticQueue:
    def __init__(self, job, environment=env.DEFAULT):
        self.job, self.environment = job, environment
        self.failed, self.interrupt = set(), None
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *ignored):
        pass

    def send5(self, variant, task, seed, mode):
        if (variant, mode) != ('clean', 'demo'):
            raise AssertionError('production trial requested')
        self.sent.append(seed)
        return dict(task=task, seed=seed)

    def take(self, request):
        seed, task = request['seed'], request['task']
        if self.interrupt == seed:
            raise RuntimeError('test interruption')
        src = self.job / 'synthetic.mp4'
        src.write_bytes(b'overview')
        if task in spec.CAMERA_TASKS:
            src.with_suffix('.inspection.mp4').write_bytes(b'inspection')
        success = seed not in self.failed
        row = dict(**env.scene(task, seed, self.environment), success=success, variant='clean',
                   ps=100. if success else 60., reason='success' if success else 'missing_front',
                   completion_s=5.5 if success else None, metrics=dict(views=[]), steps=144)
        arrays = dict(rgb=np.zeros((1, 192, 192, 3), np.uint8), states=np.zeros((145, 18), np.float32))
        return row, arrays, src


def choose(state):
    seeds = [x['seed'] for x in reversed(state['candidates'])][:state['take']]
    decision = dict(seeds=seeds, goal='후보를 역순으로 선택')
    manual_agent.validate_choice(decision, state)
    return decision


class ManualFixture:
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runs = self.root / 'runs'
        self.runs.mkdir()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(manual_run, 'ROOT', self.root))
        self.enterContext(patch.object(collection, 'JOBS', web.folder(self.runs, LANG)))
        self.enterContext(patch.object(collection.rollouts, 'snapshot', return_value='source'))
        self.requests = self.enterContext(patch.object(manual_agent, 'ask', side_effect=choose))
        self.clean = self.enterContext(patch.object(collection, 'Queue', side_effect=SyntheticQueue))
        self.custom = self.enterContext(patch.object(collection, 'ManualQueue', side_effect=SyntheticQueue))

    def launch(self, body, language=LANG):
        with patch.object(web.subprocess, 'Popen') as spawn, patch.object(web.threading, 'Thread'):
            spawn.return_value.pid = 10
            result = web.launch(self.root, self.runs, language, body)
            self.assertEqual(spawn.call_args.args[0],
                             ['bash', 'tools/lab.sh', '-m', 'inspection5.manual_run', result['id']])
            self.assertEqual(spawn.call_args.kwargs['env']['TELEPIX_LANG'], language)
        job = web.get_job(self.runs, language, result['id'])
        self.assertEqual(load(job / 'request.json')['language'], language)
        return job


class TestManualWeb(ManualFixture, unittest.TestCase):
    def test_custom_replay_both_cameras_and_language_isolation(self):
        job = self.launch(dict(stage='collect', tasks=['inspect', 'rotate', 'stack'],
                               per_task=1, batch=1, environment=ON))
        fake = SyntheticQueue(job, ON)
        fake.failed = {631054}
        self.custom.side_effect = None
        self.custom.return_value = fake
        manual_run.execute(job)
        self.clean.assert_not_called()
        self.assertEqual(self.requests.call_count, 3)
        status = web.status(self.runs, LANG)
        info = status['jobs'][0]
        self.assertEqual(info['status']['phase'], 'complete')
        self.assertFalse(info['dataset_ready'])
        self.assertEqual(len(info['replays']), 3)
        self.assertFalse(info['replays'][0]['success'])
        self.assertEqual(web.status(self.runs, OTHER)['jobs'], [])
        for row in info['replays']:
            args = self.runs, LANG, job.name, row['task'], str(row['seed'])
            self.assertEqual(row['environment'], ON)
            self.assertEqual(row['variant'], 'manual')
            self.assertEqual(web.video(*args).read_bytes(), b'overview')
            if row['task'] in spec.CAMERA_TASKS:
                self.assertEqual(web.video(*args, inspection=True).read_bytes(), b'inspection')
                self.assertEqual(row['inspection_video'], row['video'][:-4] + '-inspection.mp4')
            else:
                self.assertNotIn('inspection_video', row)
                with self.assertRaises(RequestError):
                    web.video(*args, inspection=True)
        with self.assertRaises(RequestError):
            web.video(self.runs, OTHER, job.name, 'inspect', '631054')
        with self.assertRaises(RequestError):
            web.validate(self.runs, LANG, dict(stage='train', dataset=job.name, model='act', params={}))

    def test_full_clean_and_training_receipt(self):
        job = self.launch(dict(stage='collect', tasks=list(reversed(spec.TASKS)), per_task=55, batch=55,
                               environment=env.DEFAULT))
        manual_run.execute(job)
        self.clean.assert_called_once_with(job)
        self.custom.assert_not_called()
        self.assertTrue(web.status(self.runs, LANG)['jobs'][0]['dataset_ready'])
        rows = manual_train._check_dataset(job / 'clean/data')
        self.assertEqual([(r['task'], r['seed']) for r in rows], spec.cases())
        self.assertTrue(all(r['instruction'] == spec.PROMPTS[r['task']] for r in rows))
        train = self.launch(dict(stage='train', dataset=job.name, model='act', params={}))
        model = train / 'clean/models/act'
        dump(model / 'model.pt', b'fixture')
        rec = dict(language=LANG, model='act', optimizer_steps=2, checkpoint='model.pt',
                   checkpoint_sha256=sha(model / 'model.pt'), validation_metrics={'mean_tcp_error_mm': 1.})
        dump(model / 'training.json', rec)
        with patch.object(manual_train, 'train', return_value=rec):
            manual_run.execute(train)
        self.assertEqual(load(model / 'receipt.json'), rec)
        result = load(train / 'result.json')
        self.assertEqual(result['request_sha256'], sha(train / 'request.json'))
        self.assertEqual(result['checkpoint_sha256'], rec['checkpoint_sha256'])
        self.assertEqual(load(train / 'status.json')['phase'], 'complete')
        with self.assertRaises(ValueError):
            manual_run.execute(train)

    def test_training_parameter_grid(self):
        defaults, limits = manual_train.defaults(), manual_train.limits()
        self.assertEqual(set(defaults), set(spec.MODELS))
        for model in spec.MODELS:
            self.assertEqual(defaults[model], manual_train.validate(model, {}))
            self.assertEqual(set(limits[model]), set(defaults[model]))
            for key, value in defaults[model].items():
                self.assertEqual(manual_train.validate(model, {key: value}), defaults[model])
                lo, hi, step = limits[model][key]
                for wrong in (False, True, None, '8', lo-step, hi+step, lo+step/2, float('nan'), float('inf')):
                    with self.subTest(model=model, key=key, value=wrong), self.assertRaises(ValueError):
                        manual_train.validate(model, {key: wrong})
        for model, params in [('act', {'steps': 30}), ('pi05', {'epochs': 30}), ('groot', {'adapter': 'DoRA'}),
                              ('pi05', {'steps': 8, 'batch_size': 28}), ('act', []), ('bad', {}), ([], {})]:
            with self.assertRaises(ValueError):
                manual_train.validate(model, params)
        self.assertEqual(manual_train.validate('groot', {'steps': 8})['steps'], 8)
        defaults['act']['rank'] = 0
        self.assertEqual(manual_train.defaults()['act']['rank'], 8)

    def test_training_progress_and_stale_job(self):
        job = self.launch(dict(stage='train', dataset='baseline', model='groot', params={}))
        log = job / 'clean/models/groot.log'
        log.parent.mkdir(parents=True)
        with lock(job / 'bench.lock'):
            log.write_text('{"stage":"vla_encode","done":3,"total":9}\n')
            state = web.summary(job, LANG)['status']
            self.assertEqual((state['done'], state['total']), (3, 9))
            self.assertIn('인코딩', state['message'])
            log.write_text('{"phase":"lora","step":37,"total":900,"loss":0.3}\n')
            state = web.summary(job, LANG)['status']
            self.assertEqual((state['done'], state['total']), (37, 900))
            self.assertIn('LoRA', state['message'])
        self.assertEqual(web.summary(job, LANG)['status']['phase'], 'error')
        with self.assertRaises(RequestError):
            web.validate(self.runs, LANG, dict(stage='report'))

    def test_resume_keeps_attempts_and_plan(self):
        job = self.launch(dict(stage='collect', tasks=['rotate'], per_task=3, batch=2))
        fake = SyntheticQueue(job)
        fake.interrupt = 641053
        self.clean.side_effect = None
        self.clean.return_value = fake
        with self.assertRaisesRegex(RuntimeError, 'test interruption'):
            manual_run.execute(job)
        fake.interrupt = None
        manual_run.execute(job)
        self.assertEqual(fake.sent.count(641054), 1)
        self.assertEqual(self.requests.call_count, 2)
        self.assertEqual(len(web.summary(job, LANG)['replays']), 3)

    def test_request_guard_and_private_language(self):
        body = dict(stage='collect', tasks=['inspect'], per_task=1, batch=1)
        for change in (dict(tasks=['size']), dict(per_task=True), dict(batch=56),
                       dict(environment=dict(ON, texture=1)), dict(language=OTHER)):
            with self.subTest(change=change), self.assertRaises(RequestError):
                web.validate(self.runs, LANG, {**body, **change})
        job = self.launch(body, OTHER)
        with self.assertRaises(RequestError):
            manual_run.execute(job)
        with self.assertRaises(RequestError):
            web.get_job(self.runs, OTHER, '../' + job.name)
        self.clean.assert_not_called()
        self.custom.assert_not_called()
        self.requests.assert_not_called()


class TestManualScene(unittest.TestCase):
    def test_camera_option_matrix(self):
        for task, seed in [('inspect', 631001), ('rotate', 641001), ('fit', 601001)]:
            fixed = env.scene(task, seed, OFF)
            baseline = spec.scene(task, seed)
            self.assertEqual(env.scene(task, seed, env.DEFAULT), baseline)
            np.testing.assert_array_equal(env.expert_actions(baseline), reference(baseline))
            for flags in product([False, True], repeat=6):
                cfg = dict(zip(ON, flags, strict=True))
                row = env.scene(task, seed, cfg)
                self.assertEqual(row['instruction'], spec.PROMPTS[task])
                if not cfg['object']:
                    self.assertEqual(row['pick_xy'], fixed['pick_xy'])
                if not cfg['target']:
                    self.assertEqual(row['goal_xy'], fixed['goal_xy'])
                self.assertEqual(bool(row['obstacle']), cfg['clutter'])
                self.assertEqual(row['table_z'] != .2, cfg['height'])
                plan = env.expert_actions(row)
                self.assertAlmostEqual(plan[24, 2], row['table_z'] + .054)
                if task in spec.CAMERA_TASKS:
                    self.assertAlmostEqual(plan[-1, 2], row['table_z'] + .161)
                    self.assertEqual(plan[-1, 3], 1.)
                request = dict(task=task, seed=seed, mode='demo', variant='clean', model='demo',
                               environment=cfg, spec=row, language=LANG)
                self.assertEqual(manual_worker.checked_scene(request), row)
                with self.assertRaises(ValueError):
                    manual_worker.checked_scene(dict(request, language=OTHER))
