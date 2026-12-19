"""Offline checks of the new logging contract. No simulation, weights or replay assets needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from isaac_lighting import profile
import numpy as np
from tests.pair_contract import audit_pair
from bench_io import arrayfile, dump, sha
from isaac_trials import TASKS, layout, reference, OPEN, CLOSED, Arm
import bench_gr.data as gr

class Bundle(unittest.TestCase):
    def test_episode_shape(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"episode.npz"
            x=np.zeros((36,192,192,3),np.uint8)
            x[0]=61
            arrayfile(p,rgb=x)
            np.testing.assert_array_equal(gr._initial_frame(p),x[0])

    def test_arm_and_teaching(self):
        for task in TASKS:
            arm=Arm(task)
            poses=layout(960007)
            acts=reference(task,*poses)
            self.assertEqual(acts.shape,(144,5))
            for x,y,z,grip,turn in acts[::10]:
                arm.move((x,y,z),turn,CLOSED if grip else OPEN)
                self.assertLess(np.linalg.norm(arm.data.site_xpos[0]-[x,y,z]),1e-6)
                self.assertTrue((arm.q>=arm.ik.limits[:,0]).all() and (arm.q<=arm.ik.limits[:,1]).all())

    def test_language_pair_and_intervention(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            dst=root/"model"
            order=np.repeat(["inspect","rotate"],20)
            arrays=dict(seeds=np.arange(40),lighting=np.array([json.dumps(profile(i),sort_keys=True) for i in range(40)]),features=np.zeros((40,4)),states=np.zeros((40,18)),
                        rgb=np.zeros((40,2,2,3),np.uint8))
            for folder,base,prefix,tasks in [(root,'inputs','',order),(dst,'prompt_inputs','prompt_',order[::-1])]:
                src=folder/(base+'.npz')
                arrayfile(src,tasks=tasks,**arrays)
                acts=np.stack([reference(t,*layout(970000+i)) for i,t in enumerate(tasks)])
                arrayfile(dst/(prefix+'predictions.npz'),actions=acts,input_sha256=sha(src),tasks=tasks,
                          seeds=arrays['seeds'],checkpoint_sha256="test")
            dump(dst/'policy.json',dict(input_sha256=sha(root/'inputs.npz'),checkpoint_sha256='test',
                                    output_sha256=sha(dst/'predictions.npz')))
            self.assertEqual(audit_pair(dst)['paired'],40)
            arrays['rgb'][2,1,1,0]=1
            arrayfile(dst/"prompt_inputs.npz",tasks=order[::-1],**arrays)
            with self.assertRaises(ValueError):audit_pair(dst)
if __name__=='__main__':unittest.main()
