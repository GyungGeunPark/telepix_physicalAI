"""One private process per manual training request, with the original engines.

No model module is configured in the web server. Only this child imports
torch and the selected model's native LoRA implementation.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'src')]

from inspection5 import manual_train as manual, policies as pol
from inspection5.model_data import emit, load, require, sha


@contextmanager
def _setting(module, name, value):
    previous = getattr(module, name)
    try:
        setattr(module, name, value)
        yield
    finally:
        setattr(module, name, previous)


@contextmanager
def configured(model, params):
    """Configure both the training engine and actual adapter constructors."""
    params = manual.validate(model, params)
    with ExitStack() as scope:
        def bind(target, key, value):
            scope.enter_context(_setting(target, key, value))
        if model in pol.VLA:
            from inspection5 import vla as engine
            if model == 'pi05':
                import bench_pi05 as native
                expert = engine.PiExpert
            else:
                import bench_gr.native as native
                expert = engine.GrootDiT
            bind(expert, 'adapter_lr', params['lr_lora'])
            bind(expert, 'head_lr', params['lr_head'])
        else:
            from inspection5 import chunks as engine
            native = engine.base
            bind(engine, 'LEARNING_RATES', {'base':params['lr_base'],'lora':params['lr_lora']})
        bind(engine, 'BATCH', params['batch_size'])
        for module in (engine, native):
            bind(module, 'RANK', params['rank'])
            bind(module, 'ALPHA', params['alpha'])
        yield engine


def main():
    require(os.environ.get('TELEPIX_IN_UST') == '1' and Path('/.dockerenv').exists(), 'Use ust')
    job = manual._job(Path(sys.argv[1]))
    clean = job/'clean'
    request = load(clean/'manual.json')
    require(request['language']==manual.LANGUAGE, 'Changed training language')
    config = manual._settings(request['config'])
    model = config['model']
    params = config['params']
    data = manual._dataset(config['dataset'])
    out = Path(sys.argv[2])
    require(out.resolve() == out and out.parent == clean/'models' and
            out.name.startswith(f'.{model}.training-') and not any(out.iterdir()), 'Unexpected output folder')
    require(sha(data/'manifest.json') == request['manifest_sha256'] == sha(clean/'data/manifest.json'),
            'Training data changed')
    require(manual._manual_source(clean) == request['manual_source_sha256'] and
            pol.source_index(clean, model) == request['source_sha256'], 'Training code changed')
    import torch
    torch.set_num_threads(6)
    require(torch.cuda.is_available(), 'ust CUDA unavailable')
    duration = 'steps' if model in pol.VLA else 'epochs'
    with configured(model, params) as engine:
        emit(phase='manual_training', model=model, params=params, dataset=config['dataset'])
        engine.train(model, data, out, torch.device('cuda:0'), **{duration:params[duration]})


if __name__ == '__main__':
    main()
