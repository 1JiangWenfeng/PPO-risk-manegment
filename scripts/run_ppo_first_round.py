"""One finite, sequential paired PPO run; no recurring automation or trading."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

REPO=Path(__file__).resolve().parents[1]
BASE=REPO/'artifacts/multiasset-ppo'


def main():
    folder=BASE/'first-round-v1';folder.mkdir(exist_ok=False)
    status=dict(status='waiting_for_forward_data',arms={},pid=os.getpid())
    def save():
        temporary=folder/'status.tmp'
        temporary.write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(folder/'status.json')
    save()
    while True:
        source=json.loads((BASE/'forward-sequence-v1/status.json').read_text(encoding='utf-8'))
        if source['status']=='complete':break
        if source['status'] in ('failed','resource_blocked'):
            status.update(status='blocked_by_forward_data',source=source);save();return 1
        time.sleep(5)
    env=dict(os.environ,PYTHONPATH=str(REPO/'src'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONIOENCODING='utf-8')
    for arm in ('soft','cvar'):
        if psutil.virtual_memory().available<3*2**30 or psutil.disk_usage('E:/').free<6*2**30:
            status.update(status='resource_blocked',active_arm=arm);save();return 1
        status.update(status='running',active_arm=arm);save()
        print('START PPO-'+arm,flush=True)
        start=time.monotonic();peak_rss=peak_private=0
        with (folder/(arm+'.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,str(REPO/'scripts/run_multiasset_ppo.py'),
                '--arm',arm,'--out',str(folder/arm)],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            status['worker_launcher_pid']=proc.pid;save()
            while proc.poll() is None:
                rss=private=0
                try:
                    process=psutil.Process(proc.pid)
                    for child in [process,*process.children(recursive=True)]:
                        try:
                            mem=child.memory_info();rss+=mem.rss;private+=getattr(mem,'private',mem.vms)
                        except psutil.NoSuchProcess:pass
                except psutil.NoSuchProcess:pass
                peak_rss=max(peak_rss,rss);peak_private=max(peak_private,private)
                time.sleep(1)
        status['arms'][arm]=dict(exit_code=proc.returncode,seconds=time.monotonic()-start,
            peak_simultaneous_worker_tree_rss=peak_rss,peak_simultaneous_worker_tree_private=peak_private)
        if proc.returncode or not (folder/arm/'validation.json').exists():
            status.update(status='failed');save();return 1
        save();print('DONE PPO-'+arm,flush=True)
    status.update(status='complete',active_arm=None);save();return 0


if __name__=='__main__':sys.exit(main())
