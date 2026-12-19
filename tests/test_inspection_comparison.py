"""Pure paired statistics plus a disposable preflight of the Korean print layout."""
from datetime import date
import unittest

from inspection5.comparison import MODELS,TASKS,WORLD,render,stats,matched_interval,deltas


def sample(wins,i=0):
    return dict(actions_sha256='same',image_sha256='same',success=wins,ps=100.0 if wins else 25.,completion_s=5.15 if wins else None,
                reason='success' if wins else 'missing_alignment',level=1+i%3,seed=1051000+i)


class JointReport(unittest.TestCase):
    def test_denom_and_sign(self):
        a,b=sample(True),sample(False)
        self.assertIsNone(stats([b])['seconds'])
        self.assertEqual(stats([a,b])['sr'],50.)
        self.assertEqual(stats([a,b])['ps'],62.5)
        self.assertEqual(deltas([(b,a),(a,a)]),(1,0,50.))
        panel=[(dict(b,task=t),dict(a,task=t)) for t in TASKS for _ in range(100)]
        self.assertEqual(list(matched_interval(panel)),[100.,100.])
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            render([],date.today().isoformat())

    def test_print_layout(self):
        panel=[tuple(dict(sample((i+lang)%4!=0,i),task=t,model=m,variant=v)
                     for lang in (0,1)) for v in WORLD for m in MODELS for t in TASKS for i in range(100)]
        doc,summary=render(panel,date.today().isoformat())
        self.assertEqual(doc.number,7)
        self.assertEqual(summary['en']['hard']['groot']['ok'],375)
        self.assertTrue(doc.pdf().startswith(b'%PDF'))
        case=dict(n=100, original_successes=75,diff_successes=77, gained=3, lost=1)
        mock=dict(groups={l:{v:{m:{t:case for t in TASKS[3:]} for m in MODELS} for v in WORLD}
                          for l in ('en','ko')},
                  overall=dict(original_successes=2400,diff_successes=2464))
        sample_model=(dict(optimizer_steps=2380,nonzero_lora_updates=36,checkpoint_sha256='f'*64),
                      dict(validation=dict(mean_tcp_error_mm=1.2)))
        train={l:{m:sample_model for m in MODELS} for l in mock['groups']}
        signal=dict(success=1,last_open=0,holding=1,missing_left_command=0)
        signals={(l,v,m,t):[dict(signal,table_offset_mm=-29.7+.6*k,min_command_z_mm=254) for k in range(100)] for l in train for v in WORLD for m in MODELS for t in TASKS[3:]}
        inputs={v:dict(changed=0,mean=0,maximum=0,features=0) for v in WORLD}
        full,_=render(panel,date.today().isoformat(),sensitivity=mock,training=train,signals=signals,inputs=inputs)
        self.assertEqual(full.number,12)
        self.assertTrue(full.pdf().startswith(b'%PDF'))

