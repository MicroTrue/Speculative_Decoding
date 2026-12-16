"""Coordinate the two assigned GPUs after scoring and the one-card diagnostics."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('runs/recovery')
GPU=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert len(GPU)==2 and GPU[0].startswith('GPU-dfb2449a') and GPU[1].startswith('GPU-c62a3b14')


def execute(job,cmd,gpus):
    path=ROOT/(job+'.log')
    with path.open('x') as f:
        begin=time.monotonic()
        print('start',job,time.time(),flush=True)
        code=subprocess.call([sys.executable,'-um','experiments.b8b_'+cmd[0],*cmd[1:]],
                             env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(gpus)),
                             stdout=f,stderr=subprocess.STDOUT)
        print('exit',job,code,time.monotonic()-begin,time.time(),flush=True)
        return code


def worker(i):
    for name in [('M2','M3-Random'),('M3','M-Entropy')][i]:
        if execute(name,['train',name],[GPU[i]]):
            raise RuntimeError(name)


def validate(i):
    if execute('validation'+str(i),['validate',str(i)],[GPU[i]]):
        raise RuntimeError('validation failed')


def main():
    with (ROOT/'gpu.csv').open('x') as f:
        monitor=subprocess.Popen(['nvidia-smi','-i',','.join(GPU),
            '--query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.free,power.draw',
            '--format=csv,noheader,nounits','-l','10'],stdout=f)
        try:
            for pid in sys.argv[1:]:
                while Path('/proc',pid).exists():
                    time.sleep(5)
            if not (ROOT/'score0.json').exists():
                raise RuntimeError('scoring incomplete')
            if not (ROOT/'fp32-sdpa.json').exists():
                execute('fp32diag',['diagnose','fp32','sdpa'],GPU)
            if not (ROOT/'manifest.json').exists():
                raise RuntimeError('training gate incomplete')
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                list(pool.map(worker,range(2)))
                list(pool.map(validate,range(2)))
            print('training and validation complete',flush=True)
        finally:
            monitor.terminate()
            monitor.wait()


if __name__=='__main__':
    main()
