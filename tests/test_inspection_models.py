"""CPU-only inspection policy contract. No physical rollout or model weights.

Run each language via TELEPIX_LANG=en or ko bash tools/lab.sh -m unittest discover
-s tests -p test_inspection_models.py. INSPECTION_TOKENS=1 enables both
installed VLA processors without loading either model.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import os
import random
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from inspection5 import manual_train as manual, model_data as md, policies, spec


def _panel(path, hard):
    path.parent.mkdir(parents=True,exist_ok=True)
    tasks = np.asarray(md.TASKS)
    n = len(tasks)
    visual = np.zeros((n,10),np.float32)
    visual[:,:6] = [.53,-.07,.57,.12,.57,.12]
    if hard:
        visual[-1,9]=.03
    seeds = np.arange(n)*10000+spec.TEST
    payload = dict(rgb=np.zeros((n,192,192,3),np.uint8),states=np.zeros((n,18),np.float32),
                   tasks=tasks,features=visual,seeds=seeds,sensor_errors=np.full(n,''),
                   instructions=np.asarray([spec.scene(t,s,hard)['instruction'] for t,s in zip(tasks,seeds)]),
                   scenes=np.asarray(['unused']*n))
    np.savez_compressed(path,**payload)
    return payload


def _tokenizer(kind):
    """Run the actual cached preprocessing and stop at the model boundary."""
    import torch
    from tests.processor_contract import check_padding, groot_collator
    from inspection5 import vla
    from inspection5.manual_model_worker import configured
    torch.set_num_threads(2)
    expert=vla.PiExpert if kind=='pi05' else vla.GrootDiT
    before=(vla.RANK,vla.ALPHA,vla.BATCH,expert.adapter_lr,expert.head_lr)
    with configured(kind,dict(rank=4,alpha=8,batch_size=16,lr_lora=.0003,lr_head=.002)):
        assert (vla.RANK,vla.ALPHA,vla.BATCH,expert.adapter_lr,expert.head_lr)==(4,8,16,.0003,.002)
    assert (vla.RANK,vla.ALPHA,vla.BATCH,expert.adapter_lr,expert.head_lr)==before
    texts = [*md.PROMPTS.values(),*(prefix+body for task in md.TASKS
             for prefix in spec.PREFIXES for body in spec.PARAPHRASES[task])]
    n = len(texts)
    assert len(set(texts))==n==105
    inputs = dict(rgb=np.zeros((n,192,192,3),np.uint8),states=np.zeros((n,18),np.float32),
                  instructions=np.asarray(texts))
    stats = dict(state_mean=torch.zeros(18),state_scale=torch.ones(18))
    if kind=='pi05':
        from bench_pi05 import TOKENIZER, FOUNDATION
        from src.lerobot.policies.pi05.modeling_pi05 import PI05Policy
        assert PI05Policy.__name__=='PI05Policy'
        assert TOKENIZER.is_file() and FOUNDATION.is_file()
        agent = vla.PiExpert.__new__(vla.PiExpert)
        agent.model = None
        agent.pi = SimpleNamespace(TOKENIZER=TOKENIZER,encode=lambda model,rgb,ids,mask,device:(ids,mask))
        side,pad='right',0
    else:
        collator = groot_collator()
        processor = collator.processor.tokenizer
        side,pad=processor.padding_side,processor.pad_token_id
        agent = vla.GrootDiT.__new__(vla.GrootDiT)
        head = SimpleNamespace(process_backbone_output=lambda x:SimpleNamespace(
            backbone_features=x['input_ids'],backbone_attention_mask=x['attention_mask'],image_mask=None))
        agent.model = SimpleNamespace(collator=collator,backbone=lambda x:x,action_head=head)
        agent.native = SimpleNamespace(action_prefix=lambda model,ident,ids,mask,image,state:(ids,mask))
        agent.ident = 0
    agent.device = torch.device('cpu')
    agent.cache(inputs,stats)
    ids,mask = agent.tokens
    check_padding(ids,mask,side,pad)
    np.testing.assert_array_equal(agent.packed[0].numpy(),ids)
    np.testing.assert_array_equal(agent.packed[1].numpy(),mask)
    assert len(np.unique(ids,axis=0))==n
    print(kind,spec.LANGUAGE,n,'sequences, length',int(mask.sum(1).min()),'to',
          int(mask.sum(1).max()),'of',md.TOKEN_LENGTH,'padding',side,flush=True)


class InspectionModels(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_task_and_language(self):
        self.assertEqual(md.TASKS,('fit','stack','panel','inspect','rotate'))
        self.assertEqual(md.ABI,'isaac5-inspection-'+spec.LANGUAGE+'-v1')
        self.assertEqual((md.H,md.ACTION,md.STATE,md.VISUAL,md.REL),(144,5,18,10,8))
        self.assertEqual(manual.BASE.name,'isaac_20261219_inspection5_'+spec.LANGUAGE)
        self.assertEqual(manual.JOBS.name,manual.BASE.name+'_manual')
        self.assertEqual((policies.EPOCHS,policies.VLA_STEPS),(140,900))
        for m in md.MODELS:
            params=manual.validate(m,{})
            self.assertEqual(manual.defaults()[m],params)
            self.assertEqual((params['rank'],params['alpha'],params['batch_size']),
                             (16,32,32) if m in policies.VLA else (8,16,256))
            prefix,environment=policies.runtime(m)
            self.assertTrue(prefix)
            self.assertEqual(environment['TELEPIX_LANG'],spec.LANGUAGE)
            self.assertEqual(environment['HF_HUB_OFFLINE'],'1')
            stamp=policies.source_index(self.base,m,write=True)
            self.assertEqual(stamp,policies.source_index(self.base,m))
        self.assertEqual(manual._manual_source(self.base,write=True),manual._manual_source(self.base))

    def test_clean_split(self):
        root=self.base/'clean/data'
        rows=[dict(task=t,seed=s,split=spec.split(s),path=f'{s}.npz',success=True,variant='clean',
                   level=0,obstacle=None,table_offset_mm=0.,instruction=md.PROMPTS[t]) for t,s in spec.cases()]
        manifest=dict(variant='clean',episodes=rows,protocol=spec.PROTOCOL)
        md.dump(root/'manifest.json',manifest)
        data=md.verify_manifest(root)
        self.assertEqual((len(data),sum(r['split']=='train' for r in data)),(275,250))
        self.assertFalse({r['seed'] for r in data} & {s for _,s in spec.cases(True)})
        rows[-1]['task']='size'
        md.dump(root/'manifest.json',manifest)
        with self.assertRaises(ValueError):
            md.verify_manifest(root)

    def test_panels_keep_all_rows(self):
        for world in ('easy','hard'):
            panel=self.base/world/'eval/inputs.npz'
            payload=_panel(panel,world=='hard')
            observed=md.read_panel(panel)
            self.assertEqual(set(observed),{'rgb','states','features','instructions','tasks','seeds','indices'})
            np.testing.assert_array_equal(observed['indices'],np.arange(5))
            np.testing.assert_array_equal(observed['instructions'],payload['instructions'])
            self.assertEqual(md.prediction_root(self.base/'clean','act',panel,'clean',
                                               transfer=world=='hard'),panel.parents[1])
            payload['instructions'][3]='정면 유지' if spec.LANGUAGE=='en' else 'Hold still'
            np.savez_compressed(panel,**payload)
            with self.assertRaises(ValueError):
                md.read_panel(panel)

    def test_signed_yaw_and_grasp_decode(self):
        import torch
        from inspection5.physics import reference
        scenes=[spec.scene(t,s) for t,s in spec.cases() if s%10000==1000]
        self.assertEqual([s['task'] for s in scenes],list(md.TASKS))
        commands=torch.tensor(np.stack([reference(s) for s in scenes]))
        features=torch.zeros((5,10))
        for i,s in enumerate(scenes):
            features[i,:6]=torch.tensor([*s['pick_xy'],*s['goal_xy'],*s['goal_xy']])
        train=torch.ones(5,dtype=torch.bool)
        stats=md.fit_stats(torch.zeros((5,18)),features,commands,train)
        torch.testing.assert_close(stats['yaw_levels'],torch.tensor([-np.pi/2,0.,np.pi/2]))
        torch.testing.assert_close(stats['grip_levels'],torch.tensor([0.,1.]))
        refs,relative=md.relative(commands,features)
        raw=torch.cat((torch.nn.functional.one_hot(refs,3).float(),md.normalize(relative,'control',stats)),dim=2)
        decoded,_=md.decode(raw,features,stats)
        torch.testing.assert_close(decoded,commands,atol=1e-6,rtol=0.)
        self.assertTrue(torch.all(decoded[-2:,66:,3]==1))
        self.assertTrue(torch.all(decoded[:3,-1,3]==0))
        self.assertTrue(torch.all(decoded[-2,66:,4]==0))
        torch.testing.assert_close(decoded[-1,66:,4].unique_consecutive(),stats['yaw_levels'])
        checks=md.metrics(raw,features,commands,stats,torch.arange(5))
        self.assertEqual(set(checks['by_task']),set(md.TASKS))
        self.assertEqual(checks['by_task']['rotate']['gripper_accuracy'],1.)
        self.assertEqual(checks['by_task']['rotate']['mean_abs_yaw_rad'],0.)

    def test_private_cpu_chunk_adapters(self):
        import torch
        from inspection5 import chunks
        from inspection5.manual_model_worker import configured
        old=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(2)
        init=(chunks.BATCH,chunks.RANK,chunks.ALPHA,chunks.LEARNING_RATES)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(chunks.SEED)
            for model in ('act','diffusion'):
                with configured(model,dict(rank=4,alpha=9,batch_size=16,lr_base=.001,lr_lora=.0007)) as engine:
                    self.assertEqual(engine.LEARNING_RATES,dict(base=.001,lora=.0007))
                    self.assertEqual((engine.RANK,engine.ALPHA,engine.BATCH),(4,9,16))
                    net=engine.network(model,torch.device('cpu'))
                    self.assertEqual(net.task.num_embeddings,len(md.TASKS))
                    layers=engine.adapt(net)
                    self.assertTrue(all(layer.up.weight.shape[1]==4 for layer in layers.values()))
                    net.train()
                    ticks=torch.arange(engine.CHUNK).repeat(2,1)
                    obs=(torch.tensor([3,4]),torch.randn((2,10)),torch.randn((2,18)),ticks)
                    loss=engine.objective(model,net,obs,torch.randn((2,engine.CHUNK,8)))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(all(layer.up.weight.grad.abs().sum()>0 for layer in layers.values()))
                self.assertEqual((chunks.BATCH,chunks.RANK,chunks.ALPHA,chunks.LEARNING_RATES),init)

    def test_synthetic_cpu_reload_and_prediction(self):
        """Ten disposable synthetic trajectories. No simulation, GPU or shared ledgers."""
        import torch
        from inspection5.physics import reference
        from inspection5.manual_model_worker import configured
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        self.addCleanup(random.setstate,random.getstate())
        self.addCleanup(np.random.set_state,np.random.get_state())
        clean=self.base/'clean'
        data=clean/'data'
        data.mkdir(parents=True)
        images=np.zeros((36,192,192,3),np.uint8)
        states=np.zeros((md.H,18),np.float32)
        rows=[]
        for task,seed in spec.cases():
            if seed%10000 not in (1000,1009):
                continue
            x=spec.scene(task,seed)
            demo=data/f'{seed}.npz'
            visual=np.zeros(md.VISUAL,np.float32)
            visual[:6]=[*x['pick_xy'],*x['goal_xy'],*x['goal_xy']]
            np.savez_compressed(demo,rgb=images,states=states,actions=reference(x),features=visual)
            rows.append(dict(task=task,seed=seed,success=True,split=spec.split(seed),path=demo.name,
                             instruction=x['instruction'],sha256=md.sha(demo)))
        md.dump(data/'manifest.json',dict(episodes=rows))
        for model in ('act','diffusion'):
            weights=clean/'models'/model
            weights.mkdir(parents=True)
            params=dict(epochs=2,rank=4,alpha=9,batch_size=128,lr_base=.001,lr_lora=.0007)
            with configured(model,params) as engine,torch.random.fork_rng(devices=[]),redirect_stdout(StringIO()):
                engine.train(model,data,weights,torch.device('cpu'),epochs=2,dry_run=True)
                rec=md.load(weights/'RESULT.json')
                self.assertEqual((rec['train'],rec['validation_count']),(5,5))
                self.assertEqual((rec['base']['lr'],rec['lora']['lr']),(.001,.0007))
                self.assertEqual(rec['abi'],md.ABI)
                self.assertTrue(rec['checkpoint_reload_passed'])
                np.testing.assert_allclose(rec['command_levels']['yaw_levels'],[-np.pi/2,0,np.pi/2])
                for world in ('easy','hard'):
                    source=self.base/world/'eval/inputs.npz'
                    _panel(source,world=='hard')
                    output=source.parent/model/'predictions.npz'
                    output.parent.mkdir()
                    engine.predict(model,source,weights,output,torch.device('cpu'),transfer=world=='hard')
                    actions=policies.inspect_predictions(output,md.read_panel(source),model,rec,
                                                         md.sha(source),transfer=world=='hard')
                    self.assertEqual(actions.shape,(5,144,5))
                    self.assertTrue(np.isin(actions[...,4],rec['command_levels']['yaw_levels']).all())

    @unittest.skipUnless(os.getenv('INSPECTION_TOKENS')=='1','Offline tokenizer check is optional')
    def test_vla_processors(self):
        code=('import sys; sys.path[:0]=sys.argv[1:4]; '
              'from test_inspection_models import _tokenizer; _tokenizer(sys.argv[4])')
        for model in policies.VLA:
            prefix,env=policies.runtime(model)
            env['CUDA_VISIBLE_DEVICES']=''
            root=policies.ROOT
            subprocess.run([*prefix,'-c',code,str(root),str(root/'src'),str(root/'tests'),model],
                           cwd=root,env=env,check=True,timeout=180,stdin=subprocess.DEVNULL)


if __name__=='__main__':
    unittest.main()
