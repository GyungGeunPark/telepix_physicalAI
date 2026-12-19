"""CPU regression: feed archived commands/traces into temporary jobs, never update original runs."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bench_io import ROOT, dump, load, sha
from inspection5.spec import LANGUAGE
from lab_core.http import RequestError
from lab_eval import ledger, model, panels, registry, runner, web


class Replay(unittest.TestCase):
    def check_archive(self,scope):
        source=registry.base(ROOT/'runs',scope)
        if not (source/'easy/eval/act/panel.json').is_file():
            self.skipTest('Needs local camera and trace fixtures from the completed baseline')
        lang=registry.language(scope)
        if lang!=LANGUAGE:
            # Both languages share a package bound to one language per worker.
            test='tests.test_lab_eval_replay.Replay.'+self._testMethodName
            subprocess.run([sys.executable,'-B','-m','unittest',test],cwd=ROOT,check=True,
                           env=dict(os.environ,TELEPIX_LANG=lang,CUDA_VISIBLE_DEVICES=''))
            return
        runs=Path(self.enterContext(TemporaryDirectory())).resolve()/'runs'
        root=runs.parent
        clean=registry.base(runs,scope)/'clean'
        for name in ('training.json','model.pt','receipt.json'):
            path=Path('models/act')/name
            (clean/path).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/'clean'/path,clean/path)
        req=dict(model='act',source='baseline',tasks=['panel','rotate'],per_task=3)
        with patch.object(web.subprocess,'Popen') as process, \
                patch.object(web,'threading',SimpleNamespace(Thread=Mock())), \
                patch.object(web.shutil,'disk_usage',return_value=SimpleNamespace(free=50*1024**3)):
            run=web.launch(root,runs,scope,req)
            self.assertEqual(process.call_args.kwargs['env']['TELEPIX_LANG'],lang)
        job=registry.job_path(runs,scope,run['id'])
        # Recreate the historical request format using only the temporary fixture.
        legacy=load(job/'request.json')
        self.assertEqual(legacy['config'].pop('mode'),'easy')
        dump(job/'request.json',legacy)
        self.enterContext(patch.dict(os.environ,TELEPIX_LANG=lang))
        modules=model.modules(scope)

        def commands(job,scope,v,model_name,m):
            path=job/v/'eval/inputs.npz'
            x=m.model_data.read_panel(path)
            with np.load(source/v/'eval/act/predictions.npz',allow_pickle=False) as original:
                indices=[list(original['seeds']).index(s) for s in x['seeds']]
                m.model_data.persist_prediction(job/v/'eval/act/predictions.npz',path,
                    str(original['checkpoint_sha256']),x,original['actions'][indices],
                    original['raw_relative'][indices],transfer_size=None if v=='easy' else
                    original['obstacle_size_normalized'][indices])

        class ArchiveQueue:
            def __init__(self,folder):
                if folder!=job:
                    raise ValueError('wrong job')
            def __enter__(self):
                return self
            def __exit__(self,*unused):
                pass
            def send5(self,v,t,s,mode,m,actions):
                if mode!='policy' or m!='act':
                    raise ValueError('expected policy')
                return v,t,s,actions
            def take(self,ticket):
                v,t,s,actions=ticket
                old=load(source/v/'eval/act'/f'{t}.json')
                row=next(r for r in old['rows'] if r['seed']==s)
                with np.load(source/v/row['trace'],allow_pickle=False) as z:
                    arrays=dict(z)
                if not np.array_equal(actions,arrays['actions']):
                    raise ValueError('replaced actions')
                row['image_sha256']=row['rerender_sha256']
                movie=job/'sim.mp4'
                shutil.copyfile(source/v/row['video'],movie)
                if t=='rotate':
                    shutil.copyfile(source/v/row['inspection_video'],movie.with_suffix('.inspection.mp4'))
                return row,arrays,movie

        with patch.object(model,'clean_path',return_value=source/'clean'), \
                patch.object(panels,'base',return_value=source), \
                patch.object(model,'launch_model',side_effect=commands), \
                patch.object(modules.policies,'serial',return_value=nullcontext()), \
                patch.object(modules.rollouts,'Queue',ArchiveQueue), redirect_stdout(StringIO()):
            result=runner.execute(runs,scope,job.name)
            with self.assertRaises(ValueError):
                runner.execute(runs,scope,job.name)
        self.assertEqual((result['trials'],result['paired_seeds'],result['videos']),(12,6,18))
        record=web.status(runs,scope)['jobs'][0]
        self.assertEqual(record['summary'],result['summary'])
        self.assertTrue(record['verified'])
        self.assertEqual(len(record['replays']),12)
        for v in ('easy','hard'):
            combined=[]
            for task in req['tasks']:
                expected=load(source/v/'eval/act'/f'{task}.json')['rows'][:3]
                combined.extend(expected)
                self.assertEqual(result['summary'][v]['tasks'][task],web._stats(expected))
                for original in expected:
                    args=(runs,scope,job.name,v,task,str(original['seed']))
                    self.assertEqual(sha(web.video(*args)),original['video_sha256'])
                    if task=='rotate':
                        extra=web.video(*args,inspection=True)
                        self.assertEqual(sha(extra),original['inspection_video_sha256'])
            self.assertLess(result['summary'][v]['sr'],100)
            self.assertEqual({k:x for k,x in result['summary'][v].items() if k!='tasks'},web._stats(combined))
        player=record['replays'][0]
        path=web.video(runs,scope,job.name,'easy','panel',str(player['seed']))
        self.assertFalse(path.is_symlink())
        path.write_bytes(b'changed')
        with self.assertRaises(RequestError):
            web.video(runs,scope,job.name,'easy','panel',str(player['seed']))
        original=job/'hard/eval/act/panel.json'
        bad=load(original)
        bad['rows']=[r for r in bad['rows'] if r['success']]
        dump(original,bad)
        self.assertFalse(web.status(runs,scope)['jobs'][0]['verified'])

    def test_english_records(self):
        self.check_archive('inspection5_en')

    def test_korean_records(self):
        self.check_archive('inspection5_ko')
