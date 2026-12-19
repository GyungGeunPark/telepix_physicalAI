"""Offline synthetic fixtures, always outside the experiment tree."""
from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

from bench_io import dump, sha
from inspection5 import report
from inspection5.spec import CAMERA_TASKS, LANGUAGE, MODELS, PROTOCOL, TASKS, cases, scene, split


def _clip(path, size):
    codec=cv2.VideoWriter_fourcc(*'mp4v')
    stream=cv2.VideoWriter(str(path),codec,5,size)
    try:
        assert stream.isOpened()
        image=np.zeros((size[1],size[0],3),np.uint8)
        cv2.putText(image,'SYNTHETIC TEST',(20,100),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
        for _ in range(36):
            stream.write(image)
    finally:
        stream.release()
    return path.read_bytes(),sha(path)


def _models(base,manifest_hash):
    models={}
    for m in MODELS:
        vla=m in ('groot','pi05')
        record=dict(model=m,adapter='LoRA',train=250,validation_count=25,checkpoint_reload_passed=True,
                    checkpoint_sha256='fixture-'+m,manifest_sha256=manifest_hash,
                    rank=16 if vla else 8,alpha=32 if vla else 16,batch_size=32 if vla else 256,
                    optimizer_steps=900 if vla else 2380,seed=7301,weight_decay=.001,
                    lora_delta_norms={'sample':1.},elapsed_s=200.,
                    validation=dict(mean_tcp_error_mm=10,p95_tcp_mm=14,gripper_accuracy=.99,mean_abs_yaw_rad=.01))
        if vla:
            record.update(lr_lora=.0001,lr_head=.001)
        else:
            record.update(chunk=16,stride=8,base=dict(epochs=112,lr=.0018,best_epoch=110),
                          lora=dict(epochs=28,lr=.0008,best_epoch=26),
                          architecture=dict(latent=8,noise_steps=64,ddim_steps=8))
        path=base/'clean/models'/m/'RESULT.json'
        dump(path,record)
        models[m]=dict(metrics_sha256=sha(path),checkpoint_sha256=record['checkpoint_sha256'])
    return models


def _fixture(base):
    """All five tasks and both conditions, with zero-success and all-success cells."""
    clips={'video':_clip(base.parent/'fixture.mp4',(1440,272)),
           'inspection_video':_clip(base.parent/'lens.mp4',(256,256))}
    placed=set()
    def row(s,v,m,ok=True):
        t,seed=s['task'],s['seed']
        r=dict(s,variant=v,model=m,success=ok,ps=100 if ok else 40,
               rgb_luma_mean=132.2,image_sha256='test-image')
        for name,(payload,digest) in clips.items():
            if name=='inspection_video' and t not in CAMERA_TASKS:
                continue
            sub='video/' if name=='video' else 'video/inspection/'
            r[name]=f'{sub}{m}/{t}/{seed}.mp4'
            r[name+'_sha256']=digest
            first=(v,m,t,name,ok)
            if first not in placed:
                dump(base/v/r[name],payload)
                placed.add(first)
        views=[]
        faces=('left','front','right') if t=='rotate' else ('front',)
        if t in CAMERA_TASKS:
            for face in faces if ok else ():
                views.append(dict(face=face,step={'left':80,'front':104,'right':128}[face],
                                  marker_pixels=440,stripe_pixels=42,pixel_xy=[128.,128.],
                                  yaw_deg={'left':-90.,'front':0.,'right':90.}[face]))
        r['metrics']=dict(views=views,required_views=len(faces)) if t in CAMERA_TASKS else {}
        if v=='clean':
            r.update(path=f'{t}/{seed}.npz',sha256='test-demo',split=split(seed),reason='success')
        else:
            r.update(evaluation_variant=v,training_variant='clean',checkpoint_sha256='fixture-'+m,
                     steps=144,first_success_step=136 if ok else None,completion_s=6.8 if ok else None,
                     reason='success' if ok else 'missing_alignment',stages=['grasp','lift','alignment'],
                     events={'grasp':9,'lift':18},sensor_error='',trace=f'eval/{m}/traces/{seed}.npz',
                     trace_sha256='test-trace',obstacle_contact=False,first_obstacle_step=None,
                     post_peak_n=0.,input_sha256='test-input',actions_sha256='test-action')
        return r
    demos=[row(scene(t,s),'clean','demo') for t,s in cases()]
    file=base/'clean/data/manifest.json'
    dump(file,dict(episodes=demos,protocol=PROTOCOL,hz=20))
    models=_models(base,sha(file))
    audit=dict(status='pass',language=LANGUAGE,protocol=PROTOCOL,manifest_sha256=sha(file),
               stats=dict(evaluations=4000),variants={})
    for v in report.CONDS:
        verified=dict(models=models,results={},ledger_sha256={})
        all_rows=[]
        for t in TASKS:
            scenes=[scene(k,s,v=='hard') for k,s in cases(True) if k==t]
            for m in MODELS:
                records=[]
                physics=[]
                for i,s in enumerate(scenes):
                    ok=v=='easy' or (m!='diffusion' and i%2==0)
                    r=row(s,v,m,ok)
                    records.append(r)
                    evidence={k:r[k] for k in ('seed','success','ps','reason','level','completion_s','first_success_step',
                              'obstacle_contact','trace_sha256','video_sha256','sensor_error')}
                    evidence.update({k:1. if ok else None for k in report.MOTION})
                    evidence.update(post_peaks_n=[0.]*r['level'])
                    if t in CAMERA_TASKS:
                        evidence.update(captured_views=len(r['metrics']['views']),required_views=r['metrics']['required_views'])
                    physics.append(evidence)
                path=f'eval/{m}/{t}.json'
                dump(base/v/path,dict(rows=records))
                verified['ledger_sha256'][path]=sha(base/v/path)
                verified['results'].setdefault(m,{})[t]=dict(rows=physics)
                all_rows.extend(records)
        verified['stats']=report.metric(all_rows)
        audit['variants'][v]=verified
    dump(base/'audit.json',audit)


class InspectionReport(unittest.TestCase):
    def setUp(self):
        tmp=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base=tmp/report.BASE_NAME
        self.base.mkdir()

    def test_wrong_language_and_incomplete_audit(self):
        for status,language in (('fail',LANGUAGE),('pass','en' if LANGUAGE=='ko' else 'ko')):
            dump(self.base/'audit.json',dict(status=status,language=language,protocol=PROTOCOL))
            with self.assertRaises(ValueError):
                report.publish(self.base)
        self.assertFalse((self.base/'SUMMARY.pdf').exists())

    def test_publish_and_mutation(self):
        base=self.base
        _fixture(base)
        result=report.publish(base)
        self.assertEqual((result['pages'],result['trial_count'],result['scene_count']),(9,4000,1275))
        self.assertEqual(result['conditions']['hard']['failures'],1250)
        self.assertEqual(result['comparison']['all']['loss'],1250)
        self.assertIsNone(result['model_summary']['diffusion']['hard']['mean_s'])
        self.assertEqual(result['language'],LANGUAGE)
        self.assertTrue((base/'SUMMARY.pdf').read_bytes().startswith(b'%PDF-'))
        content=(base/'REPORT.md').read_text()
        self.assertIn(report.LANG+' 지시문',content)
        self.assertIn('검사 대상 회전',content)
        for name,digest in result['hashes'].items():
            self.assertEqual(digest,sha(base/name))
        with zipfile.ZipFile(base/'EXAMPLES.zip') as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(len([n for n in z.namelist() if n.endswith('.mp4')]),result['videos'])
            self.assertIn('clean/video/inspection/demo/rotate/641000.mp4',z.namelist())
            self.assertEqual(z.read('REPORT.md'),(base/'REPORT.md').read_bytes())
        with (base/'scenes.csv').open(encoding='utf-8-sig',newline='') as f:
            scenes=list(csv.DictReader(f))
        self.assertEqual(Counter(r['environment'] for r in scenes),dict(clean=275,easy=500,hard=500))
        self.assertTrue(all(r['key_reflection_deg'] and r['brightness_scale'] for r in scenes))
        with (base/'trials.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),4000)
        self.assertEqual(sum(r['success']=='False' for r in rows),1250)
        self.assertTrue(all(not r['completion_s'] for r in rows if r['success']=='False'))
        self.assertEqual(sum(r['view_right_step']=='128' for r in rows),550)
        file=base/'hard/eval/act/fit.json'
        file.write_text(file.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'Changed after audit'):
            report.publish(base)
        self.assertEqual(sha(base/'SUMMARY.pdf'),result['hashes']['SUMMARY.pdf'])
