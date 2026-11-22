"""One foreground process per immutable phase: check, run, audit, report."""
import argparse
import os
from pathlib import Path
import shutil
import traceback

from cvar_portfolio.etf.artifacts import sha256, fingerprint
from .data import CONFIG, Inputs, bind, identity, read, require, safe_child, write


def capacity(inputs, folder):
    # All mmap pages may become resident; add six simultaneous full-width
    # 253-day buffers, conservative interpreter/library allowance and 25% headroom.
    mapped = inputs.prices.nbytes+inputs.buy.nbytes+inputs.sell.nbytes+inputs.q.nbytes
    buffers = 6*253*len(inputs.codes)*8
    ram = int((mapped+buffers+512*1024**2)*1.25)
    # Worst-case all-code holdings and requests, both accounts every day, plus
    # gate scenarios and chart/report. Streaming never holds these logs in RAM.
    disk = int((len(inputs.days)*2*len(inputs.codes)*1400+64*1024**2)*1.25)
    import psutil
    available = psutil.virtual_memory().available
    free = shutil.disk_usage(folder).free
    result = dict(required_ram=ram,available_ram=available,required_disk=disk,available_disk=free,
                  algorithm='mapped input + six 253-day full-width buffers + 512MiB runtime, 25% headroom; conservative streaming log bound')
    require(available>=ram and free>=disk,'RESOURCE_BLOCKED: '+str(result))
    return result


def verify_inventory(folder, marker):
    for name,digest in marker['files'].items():
        require(sha256(safe_child(folder,name))==digest,'phase output SHA mismatch: '+name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check','run','audit','report'))
    args = parser.parse_args(argv)
    cfg = read(CONFIG)
    require(fingerprint(cfg)=='b9e099fa8b8a9470ee696362d94c48eb0a169e14dfab48fc3e46fd5131e8f057',
            'frozen four-bucket configuration changed')
    # Path and scientific protocol are fixed; no arbitrary output or source CLI.
    require(cfg['output']=='D:/AI风险管理/q5-stock-bond-gold/simple-four-bucket-v1','fixed output required')
    require(cfg['source_root']=='D:/AI风险管理/q5-stock-bond-gold/research-d-v1','fixed source required')
    require(cfg['source_manifest_sha256']=='a12e1d44f6a4f81785efd3e156474a721b174adcb134ffe24225a32c3224de5a','fixed source manifest')
    require((cfg['start'],cfg['end'],cfg['days'],cfg['arms'])==(20240102,20260930,666,['N0','C1']),'fixed evaluation')
    require(cfg['budget']==0.007048885386829322 and cfg['risk_tolerance']==2e-6,'fixed risk protocol')
    folder = Path(cfg['output'])
    safe_child(folder.parent,folder.name)
    if args.phase=='check':
        folder.mkdir(exist_ok=False)
    else:
        require(folder.is_dir() and not (folder/'failure.json').exists(),'missing or failed immutable run')
    require(not (folder/f'{args.phase}.done.json').exists(),'phase already completed')
    try:
        # Exclusive phase claim: an interrupted phase cannot be restarted in place.
        write(folder/f'{args.phase}.claim.json',{'pid':os.getpid()})
        previous = {'run':'check','audit':'run','report':'audit'}.get(args.phase)
        current_identity = identity(cfg)
        if previous:
            prior = read(folder/f'{previous}.done.json')
            require(prior['pid']!=os.getpid(),'each phase requires a separate process')
            require(prior['identity']==current_identity,'runtime/config/environment changed')
            verify_inventory(folder,prior)
            check = read(folder/'check.done.json')
            verify_inventory(folder,check)
            require(check['result']=={'passed':True,'days':666,'targets':1332},'complete-history gate required')
        sources,reference = bind(cfg['source_root'],cfg['source_manifest_sha256'])
        if previous:
            require(read(folder/'sources.json')==sources,'source binding changed')
        else:
            write(folder/'sources.json',sources)
            write(folder/'identity.json',current_identity)
        inputs = Inputs(cfg['source_root'],cfg,reference)
        resources = capacity(inputs,folder)
        write(folder/f'{args.phase}.resources.json',resources)
        if args.phase=='check':
            from .engine import check_targets
            result = check_targets(inputs,folder,cfg)
            files = ['gate.jsonl','sources.json','identity.json']
        elif args.phase=='run':
            from .engine import run_accounts
            result = run_accounts(inputs,folder,cfg)
            files = ['N0.jsonl','C1.jsonl','check.done.json','gate.jsonl','sources.json','identity.json']
        elif args.phase=='audit':
            from .audit import audit_accounts
            result = audit_accounts(inputs,folder,cfg)
            write(folder/'audit.json',result)
            files = ['audit.json','run.done.json','N0.jsonl','C1.jsonl','gate.jsonl','sources.json','identity.json']
        else:
            from .report import build_report
            result = build_report(folder,cfg)
            files = ['metrics.json','report.md','nav-drawdown.png','audit.done.json','audit.json','N0.jsonl','C1.jsonl']
        # Revalidate consumed inputs at the phase boundary, catching in-flight changes.
        final_sources,_ = bind(cfg['source_root'],cfg['source_manifest_sha256'])
        require(final_sources==sources,'source changed during phase')
        require(identity(cfg)==current_identity,'runtime changed during phase')
        files.append(f'{args.phase}.resources.json')
        write(folder/f'{args.phase}.done.json',dict(pid=os.getpid(),identity=current_identity,result=result,
              files={name:sha256(folder/name) for name in files}))
        print(f'{args.phase}: passed')
    except BaseException as error:
        if not (folder/'failure.json').exists():
            write(folder/'failure.json',dict(phase=args.phase,error=str(error),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
