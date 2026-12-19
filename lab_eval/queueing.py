"""Run a modified Hard environment in its own workers without altering benchmark code."""
import os
import subprocess
import sys

import numpy as np

from bench_io import ROOT, dump
from inspection5 import rollouts, spec
from .environment import expected
from .model import require
from .registry import HARD_DEFAULT


def modified(cfg):
    return cfg.get('mode') == 'hard' and cfg['environment'] != HARD_DEFAULT


def queue(job, m, cfg):
    if modified(cfg):
        return HardQueue(job, cfg)
    return m.rollouts.Queue(job)


class HardQueue(rollouts.Queue):
    def __init__(self, job, cfg):
        super().__init__(job)
        self.cfg = cfg
        self.n = min(self.n, len(cfg['tasks']) * cfg['per_task'])

    def __enter__(self):
        try:
            for role in ['physics0', *(f'render{i}' for i in range(self.n))]:
                out = (self.root / f'{role}.log').open('wb')
                self.logs.append(out)
                self.children[role] = subprocess.Popen(
                    ['bash', str(rollouts.LAUNCH), 'isaac', 'lab_eval/worker.py', str(self.root), role],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    env=dict(os.environ, TELEPIX_LANG=spec.LANGUAGE, UV_OFFLINE='1',
                             OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='1'))
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def send5(self, v, task, seed, mode, model='demo', actions=None):
        require(v == 'hard' and task in self.cfg['tasks'] and
                ((mode == 'panel' and model == 'demo' and actions is None) or
                 (mode == 'policy' and model == self.cfg['model'] and actions is not None)),
                'Hard 평가 요청 또는 정책 명령을 확인하세요.')
        env = self.cfg['environment']
        i = self.number
        slot, worker = divmod(i, self.n)
        request = dict(key=f'trial{i}', task=task, seed=seed, mode=mode, model=model, variant=v,
                       live=False, spec=expected(v, task, seed, env), language=spec.LANGUAGE, environment=env)
        if actions is not None:
            request['actions'] = np.asarray(actions).tolist()
        dump(self.root / f'physics0_{i}.json', request)
        dump(self.root / f'render{worker}_{slot}.json', request)
        self.number += 1
        return request
