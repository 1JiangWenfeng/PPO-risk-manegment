"""Resume the interrupted batch without rewriting frozen implementation or outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import run_expert_mixture as original

ROOT = original.ROOT
read, save, mark = original.read, original.save, original.mark
JOB = 'expert-2025-aggressive'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify(source):
    for name, expected in read(source/'code.json').items():
        if sha(ROOT/name) != expected:
            raise ValueError(f'Frozen implementation changed: {name}')
    jobs = read(source/'schedule.json')['jobs']
    cut = jobs.index(JOB)
    for job in jobs[:cut]:
        assert read(source/'jobs'/job/'complete.json')['status'] == 'completed'
    files = {}
    for receipt in source.glob('experts/*/*/receipt.json'):
        r = read(receipt); p = Path(r['checkpoint'])
        assert r['completed_episodes'] == 20 and sha(p) == r['sha256']
        files[str(p)] = sha(p)
        files[str(receipt)] = sha(receipt)
    assert len(list(source.glob('experts/*/*/receipt.json'))) == 11
    for receipt in source.glob('gates/*/receipt.json'):
        p = receipt.parent/'checkpoint-20.pt'; r = read(receipt)
        assert r['completed_episodes'] == 20 and sha(p) == r['checkpoint_sha256']
        files[str(p)] = sha(p); files[str(receipt)] = sha(receipt)
    partial = source/'experts/2025/aggressive'
    for name in ['checkpoint-04.pt','rollout-04.npz','identity.json','config.json','training.jsonl']:
        files[str(partial/name)] = sha(partial/name)
    rows = [json.loads(s) for s in (partial/'training.jsonl').read_text().splitlines()]
    assert [r['episode'] for r in rows] == [1,2,3,4]
    return jobs[cut:], files


def run(root, source):
    from shutil import copy2
    remaining, sources = verify(source)
    root.mkdir(parents=True, exist_ok=False)
    save(root/'resume-sources.json',dict(source=str(source),files=sources,remaining=remaining))
    for name in ['code.json','annual-boundaries.json','protocol.json','registry.json']:
        copy2(source/name,root/name)
    # Completed experts remain at their original paths, referenced by verified receipts.
    for receipt in source.glob('experts/*/*/receipt.json'):
        dst=root/receipt.relative_to(source);dst.parent.mkdir(parents=True,exist_ok=True);copy2(receipt,dst)
    for receipt in source.glob('gates/*/receipt.json'):
        dst=root/receipt.relative_to(source);dst.parent.mkdir(parents=True,exist_ok=True);copy2(receipt,dst)
        copy2(receipt.parent/'checkpoint-20.pt',dst.parent/'checkpoint-20.pt')
    save(root/'schedule.json',dict(jobs=remaining,resumed_from=str(source),skip_completed=True))
    for i, job in enumerate(remaining):
        mark(root,'running',job=job,job_number=i+1,total_jobs=len(remaining))
        with (root/f'{job}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--root',str(root),
                '--source',str(source),'--worker',job],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            mark(root,'failed',job=job,returncode=result.returncode)
            raise RuntimeError(f'{job} failed; evidence preserved')
    assert all(sha(p)==digest for p,digest in sources.items())
    mark(root,'completed',jobs=len(remaining))
    save(root/'complete.json',dict(status='completed_research_unverified',source=str(source),
        source_files_unchanged=True,nonblind_research=True,automatic_promotion=False))


def worker(root,source,job):
    import psutil
    import torch
    import run_report_rule_controls
    import audit_five_state_emergencies
    from cvar_portfolio.multiasset_ppo import expert_mixture_training as training
    # All heavy core imports loaded before waiting; original.worker repeats the hard gate.
    deadline=time.monotonic()+1800
    while psutil.virtual_memory().available/2**30 < 5:
        value=psutil.virtual_memory().available/2**30
        save(root/'memory-wait.json',dict(job=job,available_gib=value,required_gib=5,state='waiting'))
        print(json.dumps(dict(stage='waiting_for_memory',available_gib=value)),flush=True)
        if time.monotonic()>deadline:
            raise RuntimeError('RESOURCE_BLOCKED: 30-minute memory wait expired')
        time.sleep(30)
    if job==JOB:
        checkpoint=source/'experts/2025/aggressive/checkpoint-04.pt'
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert payload['completed_episodes']==4
        assert [r['episode'] for r in payload['diagnostics']]==[1,2,3,4]
        base_train=training.train
        def resume_train(env,output,config,**kwargs):
            if Path(output)!=root/'experts/2025/aggressive':
                raise ValueError('unexpected resume destination')
            assert payload['config']==training.asdict(config)
            assert read(checkpoint.parent/'identity.json')==kwargs['identity']
            # Existing tested resume path restores optimizer, RNG, normalizer and prior rollout.
            result=base_train(env,output,config,resume=checkpoint,**kwargs)
            save(Path(output)/'resume-evidence.json',dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),
                resumed_after_episode=4,completed_episodes=20,previous_logs=str(checkpoint.parent/'training.jsonl')))
            return result
        training.train=resume_train
    original.worker(root,job)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--worker');p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();a.root=a.root.resolve();a.source=a.source.resolve()
    try:
        if a.verify_only:
            jobs,files=verify(a.source);print(json.dumps(dict(remaining=jobs,verified_files=len(files))))
        elif a.worker:worker(a.root,a.source,a.worker)
        else:run(a.root,a.source)
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        if a.root.exists():save(a.root/f'{a.worker or "controller"}-failed.json',dict(error=error))
        sys.exit(1)
