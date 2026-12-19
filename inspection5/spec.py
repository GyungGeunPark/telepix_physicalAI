"""One physical protocol for both languages. No layout information enters the policy."""
import os
import numpy as np
from hard5 import spec as english
from ko5 import prompts as korean
from hard5.spec import (TRAIN, TEST, SAMPLES, EVALUATIONS, MODELS, TITLES, VERSIONS,
                        split, clutter, lighting, wb_lut, EVAL_LIGHT)
from hard5.background import texture
from dynamic5.spec import scene as layout

LANGUAGE = os.getenv('TELEPIX_LANG', 'en')
if LANGUAGE not in ('en','ko'):
    raise ValueError('TELEPIX_LANG must be en or ko')
PROTOCOL = 'telepix-inspection5-clean50-hard-'+LANGUAGE+'-v1'
TASKS = ('fit','stack','panel','inspect','rotate')
NAMES = {**{k:english.NAMES[k] for k in TASKS[:3]}, 'inspect':'카메라 앞 검사','rotate':'검사 대상 회전'}
CAMERA_TASKS = frozenset(TASKS[3:])
BANK = korean if LANGUAGE == 'ko' else english
PREFIXES = BANK.PREFIXES
PROMPTS = {k:BANK.PROMPTS[k] for k in TASKS[:3]}
PARAPHRASES = {k:BANK.PARAPHRASES[k] for k in TASKS[:3]}
if LANGUAGE == 'ko':
    PROMPTS.update(inspect='부품을 들어 검사 카메라 앞에 정면이 보이도록 잡고 계세요.',
                   rotate='부품을 들어 검사 카메라 앞에서 양쪽 면과 정면을 차례로 보여 주세요.')
    PARAPHRASES.update(inspect=(
        '검사 렌즈 앞에 부품의 앞면을 맞추고 가만히 잡아 주세요.',
        '부품을 집어 카메라를 향해 정면을 고정하세요.',
        '검사할 물체를 들어 올려 정면이 카메라에 보이도록 유지하세요.',
        '집은 물체의 앞면을 검사 위치에서 카메라 쪽으로 향하게 하세요.'),
        rotate=('검사 위치에서 부품을 돌려 두 옆면과 정면을 보여 주세요.',
                '카메라 앞에 부품을 가져가 세 방향으로 돌려 가며 관찰하게 하세요.',
                '부품을 놓지 말고 검사 카메라에 앞면과 양옆을 모두 비추세요.',
                '검사 렌즈가 세 면을 찍을 수 있도록 물체를 집어 회전시키세요.'))
else:
    PROMPTS.update(inspect='Lift the part and hold its front face steady in front of the inspection camera.',
                   rotate='Lift and rotate the part to show both sides and the front to the inspection camera.')
    PARAPHRASES.update(inspect=(
        'Bring the part to the inspection lens and keep its front face still.',
        'Pick up the workpiece and present its front to the camera without moving it.',
        'Hold the component at the inspection station with its front facing the camera.',
        'Raise the piece and keep the front surface in view for inspection.'),
        rotate=('Turn the part to expose both sides and its front at the inspection station.',
                'Present three orientations of the component to the camera while holding it.',
                'Show the inspection camera the front and both sides without releasing the piece.',
                'Grasp the object and rotate it so the lens can record all three faces.'))

def cases(test=False):
    return [(task,(TEST if test else TRAIN)+i*10000+j) for i,task in enumerate(TASKS)
            for j in range(EVALUATIONS if test else SAMPLES)]

def scene(task,seed,hard=False):
    seed=int(seed)
    idx=TASKS.index(task)
    if hard and seed<TEST:
        raise ValueError('Hard is reserved for evaluation')
    # Inspection uses a single physical datum with an independent seed range.
    s=layout('fit' if task in CAMERA_TASKS else task,seed,False)
    s['task']=task
    delta, iid, text = 0., 0, PROMPTS[task]
    if hard:
        j=seed%1000
        order=np.random.default_rng([idx,60212]).permutation(EVALUATIONS)
        u=np.random.default_rng([seed,7123]).uniform(.05,.95)
        delta=round(float(-30+60*(order[j]+u)/EVALUATIONS),3)
        iid=int(np.random.default_rng([idx,8723,j//20]).permutation(20)[j%20])+1
        text=PREFIXES[(iid-1)//4]+PARAPHRASES[task][(iid-1)%4]
        if not 0<abs(delta)<=30 or text in PROMPTS.values():
            raise ValueError('Invalid Hard scene')
    z=round(.200+delta/1000,6)
    obstacles=clutter(seed,s,z) if hard else None
    s.update(level=obstacles['count'] if obstacles else 0,obstacle=obstacles,
             table_z=z,table_offset_mm=delta,texture=texture(seed,hard),lighting=lighting(seed,hard),
             instruction=text,instruction_id=iid)
    return s
