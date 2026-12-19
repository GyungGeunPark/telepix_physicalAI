"""Prediction format and tensor checks shared by the inspection policies."""
import numpy as np
from hard5.model_data import (H, REL, SIZE, sha, require, check_tokens,
                              instructions_digest, tensor_digest)

VLA = ('pi05', 'groot')


def checkpoint_name(model):
    return 'model.safetensors' if model in VLA else 'model.pt'


def inspect_predictions(dest,panel,model,rec,input_sha,*,transfer=False):
    n=len(panel['tasks'])
    with np.load(dest,allow_pickle=False) as data:
        require(str(data['checkpoint_sha256'])==rec['checkpoint_sha256'] and str(data['input_sha256'])==input_sha,
                'Prediction provenance mismatch')
        require(all(np.array_equal(data[k],panel[k]) for k in ('tasks','seeds','instructions')),'Panel order changed')
        require(('obstacle_size_normalized' in data)==transfer,'Prediction mode mismatch')
        for key in ('token_ids','token_mask'):
            require((key in data)==(model in VLA),'Inconsistent language receipt')
        if model in VLA:
            check_tokens((data['token_ids'],data['token_mask']),n)
        if transfer:
            size=data['obstacle_size_normalized']
            fit=rec['obstacle_size_fit']
            expected=(panel['features'][:,SIZE]-np.float32(fit['train_mean']))/np.float32(fit['train_scale'])
            require(size.dtype==np.float32 and size.shape==(n,) and np.allclose(size,expected,rtol=1.e-6,atol=1.e-6),
                    'Modified normalized obstacle measurement')
        actions,raw = data['actions'],data['raw_relative']
    require(actions.shape==(n,H,5) and raw.shape==(n,H,REL) and actions.dtype==raw.dtype==np.float32 and
            np.isfinite(actions).all() and np.isfinite(raw).all(),'Broken policy output')
    return actions


def policy_record(model,rec,panel,digest,path,actions,*,transfer):
    record = dict(model=model,input_sha256=digest,output_sha256=sha(path),
                  checkpoint_sha256=rec['checkpoint_sha256'],source_sha256=rec['source_sha256'],
                  actions_sha256=tensor_digest(actions),transfer=transfer,training_variant='clean',
                  evaluation_variant='hard' if transfer else 'easy',manifest_sha256=rec['manifest_sha256'],
                  normalization='clean_checkpoint',
                  instruction_mode='tokenizer' if model in VLA else 'task_id',
                  instructions_sha256=instructions_digest(panel['instructions']))
    with np.load(path,allow_pickle=False) as z:
        if model in VLA:
            record.update(token_ids_sha256=tensor_digest(z['token_ids']),
                          token_mask_sha256=tensor_digest(z['token_mask']))
        if transfer:
            raw=panel['features'][:,SIZE]
            measured=z['obstacle_size_normalized']
            record.update(obstacle_size_rgb=dict(**rec['obstacle_size_fit'],clipped=False,
                          raw_range=[float(raw.min()),float(raw.max())],
                          normalized_range=[float(measured.min()),float(measured.max())],
                          outside_training_count=int(np.count_nonzero(raw))))
    return record
