"""四阶段独立进程与冻结身份、来源、容量和输出清单。"""
import argparse
import os
import platform
from pathlib import Path
import shutil
import sys
import traceback

import psutil

from cvar_portfolio.etf.artifacts import sha256
from cvar_portfolio.q5_four_bucket.data import REPO, read, write, require, safe_child
from cvar_portfolio.q5_four_bucket.cli import verify_inventory
from .data import CONFIG, Inputs, bind, reference_module


def identity(cfg):
    from importlib.metadata import version
    files = list((REPO/'src/cvar_portfolio/q5_bucket_four').glob('*.py'))
    files += list((REPO/'src/cvar_portfolio/q5_hmm_four').glob('*.py'))
    files += [CONFIG,REPO/'scripts/run_q5_bucket_four.py',REPO/'scripts/replay_q5_original_two_changes.py']
    files += [REPO/f'src/cvar_portfolio/q5_four_bucket/{n}.py' for n in ('allocation','audit','data','cli')]
    files += [REPO/f'src/cvar_portfolio/q5_multiasset/{n}.py' for n in ('execution','contracts','risk','streaming_storage','evaluation')]
    files += [REPO/f'src/cvar_portfolio/{n}' for n in ('__init__.py','q5_four_bucket/__init__.py',
                'q5_multiasset/__init__.py','etf/__init__.py','etf/artifacts.py','etf/contracts.py')]
    return dict(config=cfg,files={p.relative_to(REPO).as_posix():sha256(p) for p in files},
                python=platform.python_version(),executable=sys.executable,
                packages={name:version(name) for name in ('numpy','pandas','scipy','polars','pyarrow','matplotlib','psutil','clarabel')})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('check','run','audit','report'))
    phase=parser.parse_args(argv).phase
    cfg=read(CONFIG)
    require(cfg['output']=='E:/AI+风险管理/github-project/artifacts/q5-bucket-four/stock-cvar-both-v1','fixed new output')
    require(cfg['budget_mode']=='dynamic_original_hmm_stock_plus_511010_reference' and
            cfg['stock_policy']=='fixed_original_hmm_target' and cfg['cost_per_side']==.0005 and cfg['lower_cvar_in_N0'] is True,'approved both-stock-CVaR protocol')
    folder=Path(cfg['output']);safe_child(folder.parent,folder.name)
    if phase=='check':
        folder.mkdir(parents=True,exist_ok=False)
    else:
        require(folder.is_dir() and not(folder/'failure.json').exists(),'missing or failed immutable run')
    require(not(folder/f'{phase}.done.json').exists(),'phase already completed')
    try:
        write(folder/f'{phase}.claim.json',dict(pid=os.getpid()))
        current=identity(cfg)
        prior={'run':'check','audit':'run','report':'audit'}.get(phase)
        if prior:
            marker=read(folder/f'{prior}.done.json')
            require(marker['pid']!=os.getpid() and marker['identity']==current,'separate process and frozen identity')
            verify_inventory(folder,marker)
            gate=read(folder/'check.done.json');verify_inventory(folder,gate)
            require(gate['result']==dict(passed=True,potential_signals=667,actual_signals=142,stock_targets=284,path_dependent_precheck=True,days=666),'complete signal gate')
        sources=bind()
        if prior:
            require(sources==read(folder/'sources.json'),'source changed')
        else:
            write(folder/'sources.json',sources);write(folder/'identity.json',current)
        # 原复现4GiB为加载前启动线；模型已包含输入与512MiB运行时，
        # 不能先加载它们后再额外要求整个预算，否则会重复计入已分配内存。
        cache=reference_module().CACHE
        schema=read(cache/'inputs/schema.json')
        n=len(schema['codes'])
        names=['market-cache/prices.npy','market-cache/prepared/returns.npy',
               'market-cache/can_buy.npy','market-cache/can_sell.npy',
               *[f'market-cache/raw/{v}.npy' for v in ('close','high','low','volume','amt','pct_chg')]]
        mapped=sum((cache/name).stat().st_size for name in names)+667*len(schema['stock_codes'])*8
        required_ram=max(4*1024**3,int((mapped+667*len(schema['stock_codes'])*8+512*1024**2+6*253*n*8)*1.25))
        required_disk=int((666*2*n*1400+64*1024**2)*1.25)
        resources=dict(required_ram=required_ram,available_ram=psutil.virtual_memory().available,
                       required_disk=required_disk,available_disk=shutil.disk_usage(folder).free,
                       rationale='BEFORE input loading: all mapped input file sizes + Q5 + six full-width 253-row buffers + 512MiB runtime, 25% headroom; original 4GiB launch threshold retained')
        write(folder/f'{phase}.resources.json',resources)
        require(resources['available_ram']>=required_ram and resources['available_disk']>=required_disk,'RESOURCE_BLOCKED')
        inputs=Inputs(cfg)
        if phase=='check':
            from .engine import check
            result=check(inputs,folder,cfg)
            files=['gate.jsonl','targets.jsonl','precheck_path.jsonl','initial_orders.json','sources.json','identity.json']
        elif phase=='run':
            from .engine import run
            result=run(inputs,folder,cfg)
            files=['N0.jsonl','C1.jsonl','initial_orders.json','gate.jsonl','targets.jsonl','precheck_path.jsonl','check.done.json']
        elif phase=='audit':
            from .audit import audit
            result=audit(inputs,folder,cfg);write(folder/'audit.json',result)
            files=['audit.json','run.done.json','N0.jsonl','C1.jsonl','initial_orders.json','gate.jsonl','targets.jsonl','precheck_path.jsonl']
        else:
            from .report import report
            result=report(folder,cfg)
            files=['metrics.json','report.md','comparison.csv','nav-drawdown.png','audit.done.json','audit.json','N0.jsonl','C1.jsonl']
        require(bind()==sources and identity(cfg)==current,'in-flight source or runtime change')
        files.append(f'{phase}.resources.json')
        info=psutil.Process().memory_info()
        write(folder/f'{phase}.done.json',dict(pid=os.getpid(),identity=current,result=result,
            peak_working_set_bytes=getattr(info,'peak_wset',info.rss),
            files={name:sha256(folder/name) for name in files}))
        print(phase+': passed',flush=True)
    except BaseException as error:
        if not(folder/'failure.json').exists():
            write(folder/'failure.json',dict(phase=phase,error=str(error),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
