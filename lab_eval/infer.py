"""Private model process. Its runtime may not have the server's OpenCV stack."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]


def infer(model,job,variant,device):
    """Restore the exact adapter configuration before constructing or loading a model."""
    from inspection5.spec import LANGUAGE, MODELS
    if model not in MODELS or variant not in ('easy','hard'):
        raise ValueError('Invalid evaluation model or condition')
    out=job/'clean/models'/model
    entry=json.loads((out/'training.json').read_text())
    if (entry.get('language')!=LANGUAGE or entry.get('abi')!=f'isaac5-inspection-{LANGUAGE}-v1'
            or entry.get('model')!=model):
        raise ValueError('Invalid inspection model or language')
    if 'params' in entry:
        from inspection5 import manual_model_worker as worker
        engine=worker.configured(model,entry['params'])
    else:
        if model in ('pi05','groot'):
            from inspection5 import vla as module
        else:
            from inspection5 import chunks as module
        engine=nullcontext(module)
    with engine as native:
        folder=job/variant/'eval'
        predictions=folder/model/'predictions.npz'
        if predictions.exists():
            raise ValueError('Existing predictions are immutable')
        native.predict(model,folder/'inputs.npz',out,predictions,device,transfer=variant=='hard')


def main():
    if len(sys.argv)!=4:
        raise SystemExit('Invalid manual evaluation arguments')
    model,job,world=sys.argv[1:]
    lang=os.environ.get('TELEPIX_LANG')
    job=Path(job)
    if (os.environ.get('TELEPIX_IN_UST')!='1' or not Path('/.dockerenv').is_file()
            or lang not in ('en','ko') or world not in ('easy','hard')
            or model not in ('act','diffusion','pi05','groot')
            or job.parent!=ROOT/'runs'/f'isaac_20261219_inspection5_{lang}_manual_eval'
            or not re.fullmatch(r'job_[0-9]{8}_[0-9]{6}_[0-9a-f]{8}',job.name)
            or job.resolve()!=job):
        raise SystemExit('Invalid manual evaluation process')
    import torch
    torch.set_num_threads(6)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    infer(model,job,world,torch.device('cuda:0'))


if __name__=='__main__':
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    main()
