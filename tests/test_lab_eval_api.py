"""Pure HTTP adapter tests. No socket, model worker, simulator or GPU."""
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bench_io import dump, load, sha
from lab_core.http import RequestError
from lab_eval import registry as reg, web

EN,KO='inspection5_en','inspection5_ko'
NAME='job_20261219_180000_abcd1234'
BODY=dict(model='act',source='baseline',tasks=['fit'])


class LabEvaluationAPI(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runs=self.root/'runs'
        self.runs.mkdir()
        self.enterContext(patch.dict(os.environ,TELEPIX_IN_UST='1'))
        self.spawn=self.enterContext(patch.object(web.subprocess,'Popen'))
        self.spawn.return_value.pid=1234
        self.enterContext(patch.object(web,'threading',SimpleNamespace(Thread=Mock())))
        self.disk=self.enterContext(patch.object(web.shutil,'disk_usage'))
        self.disk.return_value.free=60*1024**3

    def checkpoint(self,scope,model='act',source='baseline'):
        clean=reg.clean_path(self.runs,scope,source)
        folder=clean/'models'/model
        name='model.pt' if model in ('act','diffusion') else 'model.safetensors'
        dump(folder/name,(scope+model+source).encode('utf-8'))
        lang=reg.language(scope)
        rec=dict(abi=f'isaac5-inspection-{lang}-v1',language=lang,
                 model=model,checkpoint=name,checkpoint_sha256=sha(folder/name))
        for file in ('receipt.json','training.json'):
            dump(folder/file,rec)
        if source!='baseline':
            job=clean.parent
            dump(job/'request.json',dict(stage='train',language=reg.language(scope),config={'model':model}))
            dump(job/'status.json',dict(phase='complete'))
            dump(job/'result.json',dict(checkpoint_sha256=rec['checkpoint_sha256'],
                                        request_sha256=sha(job/'request.json')))
        return folder/name

    def test_removed_experiments_cannot_run_or_serve_data(self):
        self.assertEqual(set(reg.SCOPES),{EN,KO})
        for scope in ('en','ko','hard','hard5','ko5','inspection5','../','',None,[]):
            with self.subTest(scope=scope):
                with self.assertRaises(RequestError):
                    web.status(self.runs,scope)
                with self.assertRaises(RequestError):
                    web.launch(self.root,self.runs,scope,BODY)
                with self.assertRaises(RequestError):
                    web.video(self.runs,scope,NAME,'easy','fit','1')
        self.assertEqual(list(self.runs.iterdir()),[])
        self.spawn.assert_not_called()

    def test_wrong_experiment_or_language_checkpoint_excluded(self):
        for scope in (EN,KO):
            for file in ('training.json','receipt.json'):
                for key,value in [('abi','isaac5-clean50-hard-v1'),('language', 'en' if scope==KO else 'ko')]:
                    with self.subTest(scope=scope,file=file,key=key):
                        path=self.checkpoint(scope).parent/file
                        dump(path,{**load(path),key:value})
                        self.assertEqual(web.status(self.runs,scope)['sources'],[])
                        with self.assertRaises(RequestError):
                            web.launch(self.root,self.runs,scope,BODY)
        self.spawn.assert_not_called()

    def test_scope_dispatch_and_default_easy_count(self):
        for scope in reg.SCOPES:
            for m in reg.MODELS:
                self.checkpoint(scope,m)
            self.checkpoint(scope,'act',NAME)
            info=web.status(self.runs,scope)
            self.assertEqual(tuple(info['tasks']),('fit','stack','panel','inspect','rotate'))
            self.assertEqual(len(info['sources']),5)
            self.assertEqual(info['jobs'],[])
            body=dict(BODY,source=NAME,tasks=list(info['tasks']))
            reply=web.launch(self.root,self.runs,scope,body)
            call=self.spawn.call_args
            self.assertEqual(call.args[0],['bash','tools/lab.sh','-m','lab_eval.runner',scope,reply['id']])
            self.assertEqual(call.kwargs['env']['TELEPIX_LANG'],reg.language(scope))
            self.assertTrue(call.kwargs['pass_fds'])
            job=reg.job_path(self.runs,scope,reply['id'])
            req=load(job/'request.json')
            self.assertEqual((req['scope'],req['config']['per_task']),(scope,100))
            self.assertEqual(req['checkpoint_sha256'],info['sources'][-1]['checkpoint_sha256'])
            self.assertEqual(req['config']['mode'],'easy')
            self.assertEqual(load(job/'status.json')['total'],500)
            self.assertFalse(web.status(self.runs,scope)['jobs'][0]['verified'])

    def test_bad_settings_rejected_before_spawning(self):
        self.checkpoint(EN)
        cases=[{}, [], None, dict(BODY,model='foreign'),dict(BODY,tasks=['color']),dict(BODY,tasks=['fit','size']),
               dict(BODY,tasks=[]),dict(BODY,tasks=['fit','fit']),dict(BODY,tasks='fit'),
               dict(BODY,variants=['easy']),dict(BODY,seeds=[601000]),dict(BODY,source='../x'),
               dict(BODY,source=NAME),dict(BODY,model='pi05'),dict(BODY,source=False)]
        cases+=[dict(BODY,per_task=value) for value in [True,1.0,0,-1,101,'20',None]]
        for body in cases:
            with self.subTest(body=body),self.assertRaises(RequestError):
                web.launch(self.root,self.runs,EN,body)
        with self.assertRaises(RequestError):
            web.launch(self.root,self.runs,KO,BODY)
        self.spawn.assert_not_called()

    def test_old_job_cannot_supply_foreign_or_corrupt_weights(self):
        ckpt=self.checkpoint(KO,'groot',NAME)
        self.assertEqual(len(web.status(self.runs,KO)['sources']),1)
        self.assertEqual(web.status(self.runs,EN)['sources'],[])
        with self.assertRaises(RequestError):
            web.launch(self.root,self.runs,KO,dict(BODY,source=NAME))
        ckpt.write_bytes(b'altered')
        self.assertFalse(web.status(self.runs,KO)['sources'])
        ckpt.unlink()
        ckpt.symlink_to(self.checkpoint(EN))
        self.assertFalse(web.status(self.runs,KO)['sources'])
        self.spawn.assert_not_called()

    def test_busy_and_space_checks(self):
        self.checkpoint(EN)
        for name in ('.web-job.lock','.robust.lock','.five-model.lock'):
            with (self.runs/name).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                with self.assertRaises(RequestError):
                    web.launch(self.root,self.runs,EN,BODY)
        self.disk.return_value.free=0
        with self.assertRaises(RequestError):
            web.launch(self.root,self.runs,EN,BODY)
        self.spawn.assert_not_called()

    def test_video_requires_exact_ledger_file_and_language(self):
        scope='inspection5_ko'
        self.checkpoint(scope)
        body=dict(BODY,tasks=['inspect'],per_task=1,mode='hard')
        name=web.launch(self.root,self.runs,scope,body)['id']
        job=reg.job_path(self.runs,scope,name)
        path=job/'hard/video/inspection/act/inspect/1081000.mp4'
        dump(path,b'private')
        args=(self.runs,scope,name,'hard','inspect','1081000')
        with self.assertRaises(RequestError):
            web.video(*args,inspection=True)
        row=dict(seed=1081000,task='inspect',model='act',variant='hard',
                 inspection_video=str(path.relative_to(job/'hard')), inspection_video_sha256=sha(path),
                 checkpoint_sha256=load(job/'request.json')['checkpoint_sha256'])
        dump(job/'hard/eval/act/inspect.json',dict(rows=[row]))
        self.assertEqual(web.video(*args,inspection=True),path)
        for n,bad in ((1,'inspection5_en'),(2,'..'),(3,'clean'),(3,'easy'),(4,'fit'),(5,'../1081000')):
            altered=list(args)
            altered[n]=bad
            with self.assertRaises(RequestError):
                web.video(*altered,inspection=True)
        path.unlink()
        path.symlink_to(self.checkpoint(KO))
        with self.assertRaises(RequestError):
            web.video(*args,inspection=True)

    def test_failure_denominator_and_time(self):
        rows=[dict(variant='easy',task='fit',ps=100.,success=True,completion_s=6.,reason='success'),
              dict(variant='easy',task='fit',ps=50.,success=False,completion_s=None,reason='missing_release'),
              dict(variant='hard',task='fit',ps=0.,success=False,completion_s=None,reason='missing_grasp')]
        info=web.summarize(rows,['fit'])
        self.assertEqual((info['easy']['sr'],info['easy']['ps'],info['easy']['completion_s']),(50,75,6))
        self.assertEqual((info['hard']['n'],info['hard']['sr'],info['hard']['completion_s']),(1,0,None))
        self.assertEqual(info['hard']['tasks']['fit']['reasons'],dict(missing_grasp=1))
