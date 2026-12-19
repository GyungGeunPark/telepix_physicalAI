"""Serial, offline training and inference in the existing three ust runtimes.

Parent scripts import train(run, model) and predict(run, model, inputs). Each
model receives its own child process. This keeps incompatible transformer
versions isolated and releases accelerator memory before the next job.

Only the clean population is trained. Both Easy and Hard predictions use
the frozen clean normalizer and command levels. The location of the panel
selects the recording directory only. The two VLAs tokenize the panel's
actual instruction, and the two task-ID policies receive their usual ID.
"""
from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
if __name__ == '__main__':
    # The GR00T wrapper supplies its own PYTHONPATH and working directory.
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from inspection5.spec import LANGUAGE
from hard5.policies import checkpoint_name, inspect_predictions, policy_record
from inspection5.model_data import (
    ABI, FEATURES, TASKS, MODELS, dump, load, read_panel, require, sha,
    prediction_root, verify_manifest, TRAIN_PER_TASK, VALIDATION_PER_TASK,
)

WALKER = ROOT.parent/'3humanoid/UBTech_walker_S2'
PYTHON = ROOT.parent/'.venvs/lerobot/bin/python'
GROOT = WALKER/'runtime/groot17_python.sh'
VLA = ('pi05','groot')
EPOCHS = 140
VLA_STEPS = 900


def source_files(model):
    """Record both the inspection-specific modules and the shared model code."""
    require(model in MODELS, 'Unknown model')
    engine = 'vla' if model in VLA else 'chunks'
    files = ['inspection5/'+name+'.py' for name in ('__init__','spec','policies','model_data',engine)]
    files += ['hard5/'+name+'.py' for name in ('__init__','policies','model_data',engine)]
    files += ['bench_gr/data.py', 'tools/lab.sh', 'hard5/spec.py', 'ko5/prompts.py',
              'dynamic5/spec.py', 'hard5/light.py', 'hard5/background.py']
    files.append('isaac_lighting.py')
    if model=='groot':
        files.extend(['bench_gr/engine.py','bench_gr/native.py'])
    else:
        files.append('bench_pi05.py' if model=='pi05' else 'bench_policies.py')
    return files


def source_index(run, model, *, write=False):
    from inspection5.provenance import verify_source
    index = run/'source'/('training_'+model)/'SHA256.json'
    return verify_source(index, source_files(model), write=write)


@contextmanager
def serial(model):
    require(os.environ.get('TELEPIX_IN_UST')=='1' and Path('/.dockerenv').exists(),'Use bash tools/lab.sh in ust')
    require(model in MODELS, 'Unknown model')
    with (ROOT/'runs/.five-model.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('A five-task model is already using the accelerator') from e
        yield


def runtime(model):
    require(model in MODELS, 'Unknown model')
    env = dict(os.environ,TELEPIX_LANG=LANGUAGE,TELEPIX_IN_UST='1',OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='1',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               PYTHONNOUSERSITE='1',UV_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',
               PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',TRANSFORMERS_VERBOSITY='error')
    prefix = [str(PYTHON),'-Bu']
    if model=='pi05':
        rt = WALKER/'runtime'
        env['PYTHONPATH'] = ':'.join(map(str,[rt/'release_20261117/python_packages',
            rt/'python_packages',WALKER/'GlobalHumanoidRobotChallenge_2026_Baseline']))
    elif model=='groot':
        env['PATH'] = '/root/.local/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin'
        prefix = ['bash',str(GROOT)]
    return prefix,env


def command(run,model,mode,output,inputs=None):
    prefix,env = runtime(model)
    argv = prefix+[str(HERE),mode,model,str(run),str(output)]
    if inputs is not None:
        argv.append(str(inputs))
    if mode in ('predict','transfer'):
        # Both evaluation conditions have their own output folders. Do not modify model logs.
        print(' '.join(argv),flush=True)
        subprocess.run(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,check=True)
        return
    log = run/'models'/f'{model}.log'
    with log.open('a',encoding='utf-8') as stream:
        print(' '.join(argv),file=stream,flush=True)
        with subprocess.Popen(argv,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1,stdin=subprocess.DEVNULL) as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if line.strip():
                    print(line.rstrip(),flush=True)
        require(proc.returncode==0,f'{model} {mode} exited {proc.returncode}, see {log}')


def receipt(run,model):
    folder = run/'models'/model
    rec = load(folder/'training.json')
    require(rec['abi']==ABI and rec['language']==LANGUAGE and rec['model']==model and rec['checkpoint']==checkpoint_name(model)
            and rec['population']==run.name and rec['features']==FEATURES
            and rec['checkpoint_sha256']==sha(folder/checkpoint_name(model))
            and rec['source_sha256']==source_index(run,model)
            and rec['metrics_sha256']==sha(folder/'RESULT.json')
            and rec['manifest_sha256']==sha(run/'data/manifest.json')
            and rec['checkpoint_reload_passed'] and rec['nonzero_lora_updates']>0,
            f'Incomplete or changed model {model}')
    if model in VLA:
        require(rec['training_language_sha256']==sha(folder/'training_language.npz'),
                'Changed training language inputs')
    return rec


def train(run:Path,model:str):
    run = Path(run).resolve()
    with serial(model):
        folder = run/'models'/model
        if (folder/'training.json').is_file():
            return receipt(run,model)
        require(not folder.exists(),f'Unexpected partial model directory {folder}')
        verify_manifest(run/'data')
        digest = sha(run/'data/manifest.json')
        source = source_index(run,model,write=True)
        tmp = folder.with_name(f'.{model}.training-{time.time_ns()}')
        tmp.mkdir(parents=True)
        start = time.monotonic()
        command(run,model,'train',tmp)
        info = load(tmp/'RESULT.json')
        weights = checkpoint_name(model)
        require(info['checkpoint_sha256']==sha(tmp/weights) and info['model']==model and
                info['manifest_sha256']==digest==sha(run/'data/manifest.json') and
                info['abi']==ABI and info['adapter']=='LoRA' and info['checkpoint_reload_passed'] and
                info['features']==FEATURES and info['population']==run.name and
                info['train']==TRAIN_PER_TASK*len(TASKS) and
                info['validation_count']==VALIDATION_PER_TASK*len(TASKS) and source==source_index(run,model),
                'Training or checkpoint provenance problem')
        delta = info['lora_delta_norms']
        require(delta and all(math.isfinite(x) and x>0 for x in delta.values()),'Missing LoRA update')
        rec = {k:info[k] for k in ('abi','model','manifest_sha256','checkpoint_sha256','train','rank',
                                    'alpha','optimizer_steps','adapter','checkpoint_reload_passed',
                                    'command_levels','batch_size','seed','lora_ablation_max_action_delta',
                                    'population','features','size_probe','obstacle_size_fit')}
        rec.update(language=LANGUAGE, checkpoint=weights,validation=info['validation_count'],metrics_sha256=sha(tmp/'RESULT.json'),
                   source_sha256=source,elapsed_s=time.monotonic()-start,container='ust',
                   nonzero_lora_updates=len(delta),validation_metrics=info['validation'])
        if model in VLA:
            rec['training_language_sha256']=info['training_language_sha256']
            require(rec['training_language_sha256']==sha(tmp/'training_language.npz'),'Training token receipt')
        dump(tmp/'training.json',rec)
        tmp.rename(folder)
        return receipt(run,model)


def predict(run:Path,model:str,inputs:Path,*,transfer=False):
    """Use the same clean checkpoint and panel order for Easy and Hard."""
    from inspection5.spec import cases
    run,inputs = Path(run).resolve(),Path(inputs).resolve()
    with serial(model):
        rec = receipt(run,model)
        digest = sha(inputs)
        panel = read_panel(inputs)
        held = set(map(int,panel['seeds']))
        require(list(zip(panel['tasks'],panel['seeds'],strict=True))==cases(True),
                'Wrong evaluation sample count, order or scene IDs')
        require(held.isdisjoint(int(r['seed']) for r in verify_manifest(run/'data')),'Evaluation leakage')
        root = prediction_root(run,model,inputs,rec['population'],transfer=transfer)
        folder = root/'eval'/model
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/'predictions.npz'
        policy = folder/'policy.json'
        if not policy.exists():
            tmp = folder/f'.predictions-{time.time_ns()}.npz'
            try:
                command(run,model,'transfer' if transfer else 'predict',tmp,inputs)
                actions = inspect_predictions(tmp,panel,model,rec,digest,transfer=transfer)
                require(sha(inputs)==digest and receipt(run,model)==rec,'Input changed during inference')
                record = policy_record(model,rec,panel,digest,tmp,actions,transfer=transfer)
                tmp.replace(path)
                dump(policy,record)
            finally:
                tmp.unlink(missing_ok=True)
        meta = load(policy)
        actions = inspect_predictions(path,panel,model,rec,digest,transfer=transfer)
        require(meta==policy_record(model,rec,panel,digest,path,actions,transfer=transfer),
                'Prediction ledger mismatch')
        return actions,meta


def worker():
    parser = argparse.ArgumentParser(description='Private child process of inspection5.policies')
    parser.add_argument('mode',choices=['train','predict','transfer'])
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('inputs',type=Path,nargs='?')
    opt = parser.parse_args()
    require(os.environ.get('TELEPIX_IN_UST')=='1' and Path('/.dockerenv').exists(),'Run in ust')
    import torch
    torch.set_num_threads(6)
    require(torch.cuda.is_available(),'CUDA unavailable in ust')
    device = torch.device('cuda:0')
    if opt.model in VLA:
        from inspection5 import vla as engine
        params = dict(steps=VLA_STEPS)
    else:
        from inspection5 import chunks as engine
        params = dict(epochs=EPOCHS)
    if opt.mode=='train':
        engine.train(opt.model,opt.run/'data',opt.output,device,**params)
    else:
        engine.predict(opt.model,opt.inputs,opt.run/'models'/opt.model,opt.output,device,
                       transfer=opt.mode=='transfer')


if __name__=='__main__':
    worker()
