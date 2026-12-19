"""CPU-only model reload and paired RGB checks against local reference files."""
from contextlib import redirect_stdout
from io import StringIO
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bench_io import ROOT, dump, load, sha
from inspection5.spec import LANGUAGE
from lab_eval import model, panels, registry
from lab_eval.infer import infer, main as worker_main


class ModelChecks(unittest.TestCase):
    def test_paired_runtimes(self):
        for scope in registry.SCOPES:
            with self.subTest(scope=scope), patch.dict(os.environ,TELEPIX_LANG=registry.language(scope)):
                # Each interpreter loads the language used by its own job.
                code=("from lab_eval.model import modules; "
                      "from lab_eval.registry import tasks,language; "
                      f"s={scope!r}; m=modules(s); "
                      "assert m.spec.LANGUAGE==language(s); "
                      "assert tuple(m.spec.TASKS)==tuple(tasks(s)); "
                      "assert len(m.spec.cases(True))==500; "
                      "assert all(m.spec.scene(t,s,True)['goal_xy']==m.spec.scene(t,s,False)['goal_xy'] "
                      "for t,s in m.spec.cases(True))")
                subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))

    def test_private_worker_rejects_old_or_wrong_language_runs_before_loading_torch(self):
        for name in ('hard5','ko5','inspection5_ko'):
            path=ROOT/'runs'/f'isaac_20261219_{name}_manual_eval/job_20261219_180000_abcd1234'
            args=['infer.py','act',str(path),'easy']
            with self.subTest(name=name),patch.dict(os.environ,TELEPIX_LANG='en'), \
                    patch.object(sys,'argv',args),self.assertRaisesRegex(SystemExit,'Invalid manual'):
                worker_main()

    @staticmethod
    def _rank_four_fixture(job):
        """Truncate only a temporary ACT copy. No manual training archive is required."""
        import torch
        folder=job/'clean/models/act'
        path=folder/'model.pt'
        data=torch.load(path,map_location='cpu',weights_only=True)
        for key,weight in data['weights'].items():
            if key.endswith('.down.weight'):
                data['weights'][key]=weight[:4].clone()
            elif key.endswith('.up.weight'):
                data['weights'][key]=weight[:,:4].clone()
        data.update(rank=4,alpha=8)
        torch.save(data,path)
        entry=load(folder/'training.json')
        entry.update(rank=4,alpha=8,params=dict(rank=4,alpha=8),checkpoint_sha256=sha(path))
        dump(folder/'training.json',entry)
        metrics=load(folder/'RESULT.json')
        metrics.update(rank=4,alpha=8,checkpoint_sha256=sha(path))
        dump(folder/'RESULT.json',metrics)
        return entry

    def test_cpu_reload_restores_non_default_lora(self):
        import torch
        scope='inspection5_'+LANGUAGE
        original=registry.base(ROOT/'runs',scope)
        if not (original/'hard/eval/inputs.npz').is_file():
            self.skipTest('Needs completed local ACT reference run')
        info=registry.source_info(ROOT/'runs',scope,'baseline','act')
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(3)
        results={}
        m=model.modules(scope)
        cfg=dict(source='baseline',model='act',tasks=['fit','rotate'],per_task=1)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch.object(model,'source_info',return_value=info), \
                patch.object(model,'clean_path',return_value=original/'clean'), \
                patch.object(panels,'base',return_value=original):
            job=Path(tmp).resolve()/'reference'
            baseline=model.freeze(job,scope,dict(config=cfg,**info),m)
            self.assertEqual(baseline['rank'],8)
            pairs=panels.selection(job,cfg,m)
            panels.prepare(job,scope,m,pairs)
            fixture=job.with_name('rank4')
            shutil.copytree(job,fixture)
            for test_job,rec in ((fixture,self._rank_four_fixture(fixture)),(job,baseline)):
                results[rec['rank']]={}
                for world in registry.WORLDS:
                    data=panels.read_panel(test_job,m,world,pairs)
                    (test_job/world/'eval/act').mkdir()
                    infer('act',test_job,world,torch.device('cpu'))
                    output=test_job/world/'eval/act/predictions.npz'
                    commands=m.policies.inspect_predictions(output,data,'act',rec,data['sha256'],
                                                            transfer=world=='hard')
                    self.assertEqual(commands.shape,(2,144,5))
                    results[rec['rank']][world]=commands
        self.assertEqual(set(results),{4,8})
        for world in registry.WORLDS:
            self.assertFalse(np.array_equal(results[4][world],results[8][world]))
