"""Require complete validation, then gate timing on every trained draft's output."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R=Path('runs/recovery')
GPUS=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert len(GPUS)==2


def launch(stage):
    jobs=[]
    for i,gpu in enumerate(GPUS):
        with (R/f'{stage}{i}.log').open('x') as out:
            jobs.append(subprocess.Popen([sys.executable,'-um','experiments.b8b_deploy',str(i),stage],
                        stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)))
    codes=[job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError((stage,codes))
    rows=[]
    for i in range(2):
        rec=json.loads((R/f'{stage}{i}.json').read_text())
        assert rec['complete']
        rows.extend(rec['rows'])
    assert len({(x['sample'],x['method'],x['k']) for x in rows})==len(rows)==272
    print(stage,len(rows),sum(x['exact'] for x in rows),flush=True)
    return all(x['exact'] for x in rows)


if __name__=='__main__':
    if len(sys.argv)>1:
        while Path('/proc',sys.argv[1]).exists():
            time.sleep(15)
    assert all((R/f'validation{i}.json').exists() for i in range(2))
    subprocess.run([sys.executable,'-um','experiments.b8b_summary'],check=True)
    if launch('parity'):
        assert launch('timing')
    else:
        print('Parity failed. No timing run.')
