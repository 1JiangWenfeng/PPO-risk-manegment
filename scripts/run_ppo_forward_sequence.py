"""Serial foreground workers: every stage exits before the next acquires memory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib

import psutil

REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'artifacts/multiasset-ppo'


def main():
    evidence=ROOT/'forward-sequence-v1'
    evidence.mkdir(exist_ok=False)
    status=dict(status='running',completed=[])
    def save():
        (evidence/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    save()
    stages=[]
    for year in range(2019,2023):
        folder=ROOT/f'forward-{year}-v1'
        stages.extend([(year,'prepare',None,folder/'prepared.json'),(year,'audit-source',None,folder/'source-audit.json')])
        for model in ('LightGBM','XGBoost','MLP'):
            stages.extend([(year,'train',model,folder/model/'trained.json'),(year,'predict',model,folder/model/'predicted.json')])
    stages.append((0,'assemble',None,ROOT/'forward-complete-v1/complete.json'))
    env=dict(os.environ,PYTHONPATH=str(REPO/'src'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONIOENCODING='utf-8')
    for year,phase,model,marker in stages:
        name=f'{year}-{phase}-{model or "all"}'
        if marker.exists():
            status['completed'].append(dict(stage=name,reused=True,marker=str(marker)))
            save()
            continue
        available=psutil.virtual_memory().available
        # Actual first-stage matrix sizes plus runtime; stop rather than compete with another job.
        if available<3*2**30 or psutil.disk_usage('E:/').free<12*2**30:
            status.update(status='resource_blocked',stage=name,available_bytes=available)
            save(); raise RuntimeError('Less than 3 GiB RAM or 12 GiB disk for serial supervision stage')
        args=[sys.executable,str(REPO/'scripts/prepare_ppo_forward.py'),phase]
        if phase=='assemble':
            args+=['--out',str(ROOT/'forward-complete-v1'),'--years',*[str(ROOT/f'forward-{y}-v1') for y in range(2019,2023)]]
        else:
            args+=['--out',str(ROOT/f'forward-{year}-v1')]
        if phase=='prepare':
            args+=['--source','D:/AI风险管理/q5-stock-bond-gold/research-d-v1',
                   '--bundle',str(REPO/'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'),'--year',str(year)]
        if model:args+=['--model',model]
        source=REPO/'src/cvar_portfolio/multiasset_ppo/forward.py'
        source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
        start=time.monotonic(); peak=private=0
        status.update(status='running',stage=name);save()
        print(f'START {name}',flush=True)
        with (evidence/(name+'.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen(args,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    memory=psutil.Process(proc.pid).memory_info()
                    peak=max(peak,memory.rss,getattr(memory,'peak_wset',0))
                    private=max(private,getattr(memory,'private',0),getattr(memory,'peak_pagefile',0))
                except psutil.NoSuchProcess:pass
                time.sleep(.5)
        record=dict(stage=name,exit_code=proc.returncode,seconds=time.monotonic()-start,
                    peak_rss=peak,peak_private=private,source_sha256=source_hash,
                    source_unchanged=source_hash==hashlib.sha256(source.read_bytes()).hexdigest())
        status['completed'].append(record)
        if proc.returncode or not marker.exists() or not record['source_unchanged']:
            status.update(status='failed',stage=name);save()
            raise RuntimeError(f'{name} failed; see {evidence}')
        save();print(f'DONE {name}: {record["seconds"]:.1f}s',flush=True)
    status.update(status='complete');save()


if __name__=='__main__':main()
