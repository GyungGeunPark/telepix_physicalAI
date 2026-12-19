"""CPU regressions for manual assembly/inspection plans, replay and isolation."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bench_io import dump, load, sha
from inspection5 import manual_collect as collection, manual_environment as env
from inspection5 import manual_run, manual_train, manual_web as web, spec
from lab_core import manual_agent as agent
from lab_core.http import RequestError
from tests.test_inspection_manual import LANG, ON, ManualFixture, SyntheticQueue

REQUEST = dict(stage='collect', tasks=['fit'], per_task=3, batch=2)


class Collection(ManualFixture, unittest.TestCase):
    def test_request_schema_and_default_plan(self):
        for options in [None, [], {}, dict(env.DEFAULT, clutter=1), dict(env.DEFAULT, target='false'),
                        dict(env.DEFAULT, unrecognized=False), dict(object=True)]:
            with self.subTest(options=options), self.assertRaises(RequestError):
                web.validate(self.runs, LANG, dict(REQUEST, environment=options))
        job = self.launch(REQUEST)
        manual_run.execute(job)
        self.custom.assert_not_called()
        self.assertEqual(load(job / 'plans/fit_001.json')['request']['environment'], env.DEFAULT)
        self.assertEqual(load(job / 'clean/data/manifest.json')['environment'], env.DEFAULT)
        summary = web.summary(job, LANG)
        self.assertEqual(summary['config']['environment'], env.DEFAULT)
        self.assertEqual(summary['environment'], env.DEFAULT)
        self.assertEqual(summary['replays'][0]['environment'], env.DEFAULT)
        self.assertIn('275', summary['dataset_reason'])

    def test_selector_records_scene_and_both_outcomes(self):
        job = self.launch(dict(REQUEST, environment=ON))
        queue = SyntheticQueue(job, ON)
        queue.failed.add(601053)
        self.custom.side_effect = None
        self.custom.return_value = queue
        manual_run.execute(job)
        self.custom.assert_called_once_with(job, ON)
        self.clean.assert_not_called()
        state = load(job / 'plans/fit_002.json')['request']
        self.assertEqual(state['environment'], ON)
        self.assertEqual([r['success'] for r in state['recent']], [True, False])
        candidate = state['candidates'][0]
        scene = env.scene('fit', candidate['seed'], ON)
        self.assertEqual(candidate['table_offset_mm'], scene['table_offset_mm'])
        self.assertEqual(candidate['texture_id'], scene['texture']['id'])
        self.assertEqual(candidate['clutter_count'], len(scene['obstacle']['posts']))
        self.assertEqual(candidate['wb_kelvin'], scene['lighting']['wb_kelvin'])
        doc = load(job / 'clean/data/manifest.json')
        self.assertFalse(doc['clean_compatible'])
        self.assertEqual((doc['variant'], doc['requested_tasks'], doc['per_task']), ('manual', ['fit'], 3))
        self.assertEqual((doc['training_per_task'], doc['validation_per_task']), (0, 0))
        self.assertTrue(all(row['split'] == 'manual' for row in doc['episodes'] + doc['rejected']))
        self.assertEqual(doc['language'], LANG)
        self.assertEqual(doc['environment'], ON)
        info = web.status(self.runs, LANG)['jobs'][0]
        self.assertFalse(info['dataset_ready'])
        self.assertIn('맞춤 환경', info['dataset_reason'])
        self.assertEqual([r['seed'] for r in info['replays']], queue.sent)
        self.assertEqual([r['success'] for r in info['replays']], [True, False, True])
        for row in info['replays']:
            scene = env.scene('fit', row['seed'], ON)
            for key in ('pick_xy', 'goal_xy', 'targets', 'table_z', 'lighting', 'texture', 'obstacle', 'instruction'):
                self.assertEqual(row[key], scene[key])
            self.assertEqual((row['environment'], row['variant']), (ON, 'manual'))
            self.assertTrue(row['video'].startswith(f'/inspection/{LANG}/manual/replay/'))
            movie = web.video(self.runs, LANG, job.name, 'fit', str(row['seed']))
            self.assertEqual(movie.read_bytes(), b'overview')
        source = load(job / 'source/original.json')
        self.assertTrue({'lab_core/collect.py', 'lab_core/worker.py', 'lab_core/environment.py',
                         'lab_core/manual_agent.py', 'inspection5/manual_worker.py'} <= source.keys())
        self.assertTrue(all(sha(job / 'source' / name) == digest for name, digest in source.items()))

    def test_wrong_scene_and_changed_resume_fail_before_commit(self):
        job = self.launch(dict(REQUEST, environment=ON))
        self.custom.side_effect = None
        self.custom.return_value = SyntheticQueue(job, env.DEFAULT)
        with self.assertRaisesRegex(ValueError, '장면이 다릅니다'):
            manual_run.execute(job)
        path = job / 'clean/data/manifest.json'
        self.assertFalse(load(path)['episodes'])
        cfg = load(job / 'request.json')['config']
        with self.assertRaisesRegex(ValueError, '기존 수집 설정과 다릅니다'):
            collection.collect(job, dict(cfg, environment=dict(ON, lighting=False)), self.fail)
        data = load(path)
        data['clean_compatible'] = True
        dump(path, data)
        with self.assertRaisesRegex(ValueError, '기존 수집 설정과 다릅니다'):
            collection.collect(job, cfg, self.fail)

    def test_partial_batch_resume_preserves_plan_and_every_attempt(self):
        job = self.launch(dict(REQUEST, environment=ON))
        queue = SyntheticQueue(job, ON)
        queue.interrupt = 601053
        self.custom.side_effect = None
        self.custom.return_value = queue
        with self.assertRaisesRegex(RuntimeError, 'test interruption'):
            manual_run.execute(job)
        plan = job / 'plans/fit_001.json'
        old = sha(plan)
        queue.interrupt = None
        manual_run.execute(job)
        self.assertEqual(sha(plan), old)
        self.assertEqual(queue.sent.count(601054), 1)
        rows = web.summary(job, LANG)['replays']
        self.assertEqual([r['seed'] for r in rows], [601054, 601053, 601052])
        self.assertEqual([r['attempt_index'] for r in rows], [1, 2, 3])
        done = job / 'result.json'
        fingerprint = sha(done)
        with self.assertRaises(ValueError):
            manual_run.execute(job)
        self.assertEqual(sha(done), fingerprint)

    def test_full_custom_collection_can_replay_but_cannot_train(self):
        job = self.launch(dict(REQUEST, tasks=list(spec.TASKS), per_task=55,
                               batch=20, environment=dict(env.DEFAULT, lighting=True)))
        manual_run.execute(job)
        summary = web.summary(job, LANG)
        self.assertEqual(summary['status']['phase'], 'complete')
        self.assertEqual(len(summary['replays']), 275)
        self.assertFalse(summary['dataset_ready'])
        doc = load(job / 'clean/data/manifest.json')
        self.assertEqual(doc['variant'], 'manual')
        self.assertEqual((doc['training_per_task'], doc['validation_per_task']), (0, 0))
        body = dict(stage='train', dataset=job.name, model='act', params={'epochs': 2})
        self.assertIn('맞춤 환경', summary['dataset_reason'])
        with self.assertRaises(ValueError):
            manual_train._check_dataset(job / 'clean/data')
        result = load(job / 'result.json')
        dump(job / 'result.json', dict(result, dataset_ready=True))
        with self.assertRaises(RequestError):
            web.validate(self.runs, LANG, body)


class ManualPlanner(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.job = self.root / 'job_20261219_182006_deadbeef'
        self.job.mkdir()
        self.enterContext(redirect_stdout(io.StringIO()))
        # Bound both the Codex turn and the optional version query to a local stub.
        self.turn = self.enterContext(patch.object(agent.subprocess, 'run', side_effect=self.respond))
        self.version = self.enterContext(patch.object(agent.subprocess, 'check_output', return_value='codex-test'))
        self.enterContext(patch.object(agent.tempfile, 'tempdir', str(self.root)))
        self.state = dict(task='fit', round=1, take=2, recent=[],
                          candidates=[{'seed':n} for n in (601000,601001,601002)])
        self.answer = dict(seeds=[601002,601000],goal='다른 방향부터 수집')
        self.events = [{'type':'thread.started','thread_id':'test_id'},
                       {'type':'turn.completed','usage':{'output_tokens':14}}]
        self.returncode = 0

    def respond(self, cmd, **kwargs):
        scratch = Path(kwargs['cwd'])
        self.assertEqual(scratch.parent, self.root)
        schema = Path(cmd[cmd.index('--output-schema')+1])
        reply = Path(cmd[cmd.index('-o')+1])
        self.assertEqual((schema.parent,reply.parent),(scratch,scratch))
        self.assertEqual(load(schema),agent.SCHEMA)
        self.assertEqual(cmd[cmd.index('-s')+1],'read-only')
        self.assertEqual(cmd[cmd.index('-m')+1],'gpt-6.3-astra')
        self.assertIn('model_reasoning_effort="ultra"',cmd)
        self.assertIn('--ephemeral',cmd)
        self.assertEqual(json.loads(kwargs['input'].splitlines()[-1]),self.state)
        if self.answer is not None:
            dump(reply,self.answer)
        return subprocess.CompletedProcess(cmd,self.returncode,
                                           stdout='\n'.join(map(json.dumps,self.events)),stderr='')

    def test_only_distinct_offered_integer_seeds_and_a_text_goal(self):
        self.assertEqual(agent.validate_choice(self.answer,self.state),[601002,601000])
        invalid = ([], [601000], [601000,601000], [601000,611000], [601000,1051000],
                   [601000,True], [601000,601001.0], [601000,'601001'], '601000,601001')
        for seeds in invalid:
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                agent.validate_choice(dict(self.answer,seeds=seeds),self.state)
        for value in (None, {}, dict(self.answer,commands=[]),dict(self.answer,goal='  '),
                      dict(self.answer,goal='a\nb'),dict(self.answer,goal='X'*221)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                agent.validate_choice(value,self.state)

    def test_success_record_and_resume_do_not_modify_an_existing_plan(self):
        choose = agent.selector(self.job)
        self.assertEqual(choose(self.state),self.answer['seeds'])
        plan = self.job/'plans/fit_001.json'
        frozen = plan.read_bytes()
        record = load(plan)
        self.assertEqual(record['request'],self.state)
        self.assertEqual(record['decision']['thread_id'],'test_id')
        self.assertEqual(record['decision']['usage']['output_tokens'],14)
        self.assertEqual((record['model'],record['effort']),('gpt-6.3-astra','ultra'))
        self.assertEqual(choose(self.state),self.answer['seeds'])
        with self.assertRaises(RuntimeError):
            choose(dict(self.state,take=1))
        self.assertEqual(self.turn.call_count,1)
        self.assertEqual(plan.read_bytes(),frozen)
        record['decision']['seeds'] = [601000,601000]
        dump(plan,record)
        with self.assertRaises(ValueError):
            choose(self.state)
        self.assertEqual(self.turn.call_count,1)

    def test_incomplete_turn_wrong_thread_or_tool_use_is_not_a_plan(self):
        start, end = self.events
        bad_events = [[],[start],[end],[start,start,end],
                      [dict(start,thread_id=' '),end],[dict(start,thread_id=10),end],
                      [start,{'type':'turn.failed'}]]
        for tool in ('command_execution','mcp_tool_call','web_search'):
            bad_events.append([start,{'type':'item.completed','item':{'type':tool}},end])
        for events in bad_events:
            self.events = events
            with self.subTest(events=events), self.assertRaises(RuntimeError):
                agent.ask(self.state)
        self.events = [start,end]
        self.returncode = 1
        with self.assertRaises(RuntimeError):
            agent.ask(self.state)
        self.returncode = 0
        self.answer = None
        with self.assertRaises(RuntimeError):
            agent.ask(self.state)
        self.assertFalse(list(self.root.glob('telepix-plan-*')))
        self.assertFalse((self.job/'plans').exists())

    def test_bad_output_or_timeout_never_falls_back_to_a_local_seed(self):
        choose = agent.selector(self.job)
        self.answer['seeds']=[601000,601000]
        with self.assertRaises(ValueError):
            choose(self.state)
        self.assertEqual(self.turn.call_count,2)
        self.turn.side_effect = subprocess.TimeoutExpired('mock',1)
        with self.assertRaises(subprocess.TimeoutExpired):
            choose(self.state)
        self.assertEqual(self.turn.call_count,4)
        self.assertFalse(list((self.job/'plans').iterdir()))
        self.assertFalse(list(self.root.glob('telepix-plan-*')))

    def test_plan_directory_and_round_links_are_rejected(self):
        outside = self.root/'other_job'
        outside.mkdir()
        plans = self.job/'plans'
        plans.symlink_to(outside,target_is_directory=True)
        with self.assertRaises(ValueError):
            agent.selector(self.job)
        plans.unlink()
        choose = agent.selector(self.job)
        target = outside/'old.json'
        target.write_text('unchanged')
        (plans/'fit_001.json').symlink_to(target)
        with self.assertRaises(ValueError):
            choose(self.state)
        self.assertEqual(target.read_text(),'unchanged')
        self.turn.assert_not_called()
