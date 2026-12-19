"""Do not require a paid key or a live API to exercise the web authentication boundary."""
from contextlib import redirect_stdout
from email.message import Message
import io
import json
from pathlib import Path
import secrets
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bench_io import load
from inspection5 import manual_run, manual_web
from tests.test_inspection_manual import ManualFixture
from lab_core import manual_agent as agent, server
from lab_core.http import RequestError


class AgentAuthentication(unittest.TestCase):
    def setUp(self):
        self.key = 'sk-' + secrets.token_hex(22)
        self.job = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.state = dict(task='fit', round=1, take=1, candidates=[dict(seed=601000)])
        self.answer = dict(seeds=[601000], goal='초기 위치 분산')
        self.message = dict(type='message', role='assistant',
                            content=[dict(type='output_text', text=json.dumps(self.answer))])
        self.payload = dict(id='resp_test', status='completed', output=[self.message],
                            usage=dict(output_tokens=10, private=self.key[:8]))
        self.https = self.enterContext(patch.object(agent.http.client, 'HTTPSConnection'))
        self.connection = self.https.return_value
        self.result = self.connection.getresponse.return_value
        self.result.status = 200
        self.result.read.side_effect = lambda size: json.dumps(self.payload).encode()
        self.log = self.enterContext(redirect_stdout(io.StringIO()))
        self.handler = object.__new__(server.Handler)
        self.headers = self.handler.headers = Message()
        self.headers['Host'] = '127.0.0.1:8770'

    def test_response_format_prompt_and_storage(self):
        select = agent.selector(self.job, self.key)
        self.assertEqual(select(self.state), [601000])
        self.assertEqual(select(self.state), [601000])
        self.https.assert_called_once_with('api.openai.com', timeout=145)
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ('POST', '/v1/responses'))
        self.assertEqual(kwargs['headers']['Authorization'], 'Bearer ' + self.key)
        body = json.loads(kwargs['body'])
        self.assertFalse(body['store'])
        self.assertEqual(body['model'], agent.MODEL)
        self.assertEqual(body['text']['format']['schema'], agent.SCHEMA)
        self.assertEqual(json.loads(body['input']), self.state)
        self.assertNotIn(self.key, str(body))
        self.assertNotIn(self.key, self.log.getvalue())
        self.assertTrue(self.connection.close.called)
        for p in self.job.rglob('*'):
            if p.is_file():
                self.assertNotIn(self.key.encode(), p.read_bytes())
        record = load(self.job / 'plans/fit_001.json')
        self.assertEqual(record['provider'], 'openai')
        self.assertEqual(record['decision']['usage'], {'output_tokens': 10})
        with self.assertRaises(RuntimeError):
            agent.selector(self.job)(self.state)

    def test_bad_credentials_no_fallback_or_retry(self):
        for status in [301, 401, 403, 404, 429, 500]:
            self.result.status = status
            with self.subTest(status=status), patch.object(agent, 'ask') as cli:
                with self.assertRaises(agent.PlannerFailure) as err:
                    agent.selector(self.job, self.key)(self.state)
                self.assertNotIn(self.key, str(err.exception))
                cli.assert_not_called()
        self.assertEqual(self.https.call_count, 6)
        self.result.read.assert_not_called()
        self.assertEqual(list((self.job / 'plans').iterdir()), [])

    def test_invalid_choices_and_unsupported_outputs_fail_closed(self):
        for bad in (dict(status='incomplete'), dict(output=[]),
                    dict(output=[self.message, {'type':'function_call'}]),
                    dict(id=self.key), dict(output=[dict(self.message, content=[dict(type='refusal')])]),
                    dict(output=[dict(self.message, content=[dict(type='output_text',
                         text=json.dumps(dict(self.answer, seeds=[9])))])])):
            with self.subTest(fields=list(bad)),patch.dict(self.payload, bad),self.assertRaises(agent.PlannerFailure):
                agent.ask_api(self.state, self.key)
        self.connection.request.side_effect = TimeoutError(self.key)
        with self.assertRaises(agent.PlannerFailure) as e:
            agent.ask_api(self.state, self.key)
        self.assertNotIn(self.key, str(e.exception))

    def test_header_choice_and_local_only(self):
        for value in ['', 'Bearer ', 'Bearer abc', 'Bearer ' + 'a'*513]:
            self.headers['Authorization'] = value
            with self.assertRaises(RequestError):
                self.handler._collection_key()
            del self.headers['Authorization']
        self.headers['Authorization'] = 'Bearer ' + self.key
        self.assertEqual(self.handler._collection_key(), self.key)
        self.headers['X-Telepix-Planner'] = 'codex'
        with self.assertRaises(RequestError):
            self.handler._collection_key()
        del self.headers['Authorization']
        with patch.object(agent, 'codex_available', return_value=True):
            self.assertIsNone(self.handler._collection_key())
        with patch.object(agent, 'codex_available', return_value=False), self.assertRaises(RequestError):
            self.handler._collection_key()
        del self.headers['X-Telepix-Planner']
        self.headers['Authorization'] = 'Bearer ' + self.key
        self.headers.replace_header('Host', 'untrusted.example')
        with self.assertRaises(RequestError):
            self.handler._collection_key()

    def test_only_private_pipe_receives_key(self):
        runs = self.job / 'runs'
        runs.mkdir()
        req = dict(stage='collect', tasks=['fit'], per_task=1, batch=1)
        with patch.object(manual_web.subprocess, 'Popen') as popen, patch.object(manual_web.threading, 'Thread'):
            popen.return_value.pid = 7
            reply = manual_web.launch(self.job, runs, 'ko', req, api_key=self.key)
            self.assertIs(popen.call_args.kwargs['stdin'], subprocess.PIPE)
            self.assertNotIn(self.key, repr(popen.call_args))
            popen.return_value.stdin.__enter__.return_value.write.assert_called_once_with(self.key.encode())
            self.assertNotIn(self.key, str(reply))
        for path in runs.rglob('*'):
            if path.is_file():
                self.assertNotIn(self.key.encode(), path.read_bytes())
        with self.assertRaises(RequestError):
            manual_web.validate(runs, 'ko', dict(req, api_key=self.key))




class SeedBeforeSimulation(ManualFixture, unittest.TestCase):
    def _run(self, status):
        key = 'sk-' + secrets.token_hex(20)
        job = self.launch(dict(stage='collect', tasks=['fit'], per_task=1, batch=1))
        with patch.object(agent.http.client, 'HTTPSConnection') as network, \
             patch.object(manual_run.sys, 'argv', ['manual_run', job.name, '--openai-stdin']), \
             patch.object(manual_run.sys, 'stdin', io.TextIOWrapper(io.BytesIO(key.encode()))):
            reply = network.return_value.getresponse.return_value
            reply.status = status
            reply.read.return_value = json.dumps(dict(
                id='resp_trial', status='completed',
                output=[dict(type='message', role='assistant', content=[dict(
                    type='output_text', text=json.dumps(dict(seeds=[601000],goal='부품 배치')))])])).encode()
            if status == 200:
                manual_run.main()
                self.clean.assert_called_once()
                self.assertEqual(load(job/'result.json')['provider'], 'openai')
                self.assertEqual(load(job/'plans/fit_001.json')['decision']['response_id'], 'resp_trial')
            else:
                with self.assertRaises(agent.PlannerFailure):
                    manual_run.main()
                self.clean.assert_not_called()
                self.custom.assert_not_called()
                self.assertEqual(load(job / 'status.json')['phase'], 'error')
                self.assertFalse((job / 'result.json').exists())
            self.requests.assert_not_called()
            self.assertEqual(network.call_count, 1)
            for f in job.rglob('*'):
                if f.is_file():
                    self.assertNotIn(key.encode(), f.read_bytes())

    def test_single_authenticated_seed(self):
        self._run(200)

    def test_declined_before_renderer(self):
        self._run(401)
