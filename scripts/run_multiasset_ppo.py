"""Start one independently recorded PPO arm after causal input validation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import psutil
from cvar_portfolio.multiasset_ppo.data import Market, REPO, BUNDLE, digest, save_json, validate_market_sources, audit_etf_history
from cvar_portfolio.multiasset_ppo.environment import PortfolioEnv, metrics
from cvar_portfolio.multiasset_ppo.training import PPOConfig, train_ppo


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',choices=['soft','cvar'],required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--forward-input',default='artifacts/multiasset-ppo/forward-complete-v1')
    args=parser.parse_args()
    folder=Path(args.out);folder.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    try:
        inventory=json.loads((BUNDLE/'configs/files.sha256.json').read_text(encoding='utf-8'))
        for name,sha in inventory.items():
            if name.endswith('.py') and digest(BUNDLE/name)!=sha:
                raise ValueError('original package source changed: '+name)
        dependencies=[Path(__file__).resolve(),*[p for package in
            ('multiasset_ppo','q5_multiasset','q5_four_bucket','etf')
            for p in (REPO/'src/cvar_portfolio'/package).glob('*.py')],
            *BUNDLE.glob('q5risk/*.py')]
        source_hashes={str(p.relative_to(REPO)):digest(p) for p in dependencies}
        forward=REPO/args.forward_input
        etf=REPO/'artifacts/multiasset-ppo/inputs-v1/etf'
        complete=json.loads((forward/'complete.json').read_text(encoding='utf-8'))
        for name,sha in complete['files'].items():
            if digest(forward/name)!=sha:raise ValueError(f'forward identity changed: {name}')
        source_audit=validate_market_sources()
        etf_audit=audit_etf_history(etf)
        m=Market(forward,etf)
        if json.loads((forward/'stock_codes.json').read_text(encoding='utf-8'))!=m.stocks:
            raise ValueError('forward stock identity mismatch')
        m.attach_scores(np.load(forward/'dates.npy'),np.load(forward/'scores.npy',mmap_mode='r'))
        train=PortfolioEnv(m,20200414,20200508 if args.smoke else 20211231,args.arm=='cvar',record_dir=folder/'train-accounts')
        validation=None if args.smoke else PortfolioEnv(m,20220101,20221230,args.arm=='cvar',record_dir=folder/'validation-account')
        obs=train.reset()
        config=PPOConfig()
        manifest=dict(status='running',arm=args.arm,config=asdict(config),research_unverified=True,
                      source_hashes=source_hashes,forward_manifest=digest(forward/'complete.json'),
                      market_source_hashes=source_audit,etf_verified_hashes=etf_audit,
                      etf_manifest=digest(etf/'manifest.json'),
                      training_first_signal=int(m.dates[train.signals[0]]),training_end=int(m.dates[train.end]),
                      training_decisions=len(train.signals),validation_decisions=0 if validation is None else len(validation.signals),
                      observation_dim=len(obs),features=train.exogenous_names+train.account_names,
                      reward='net log NAV growth - 0.5 * increment in historical maximum drawdown',
                      state_units='research units; raw ETF close * adjustment factor',
                      short_history=True,smoke_only=args.smoke)
        save_json(folder/'manifest.json',manifest)
        if args.smoke:
            for z in (np.zeros(3),np.array([4.,-4.,-4.]),np.array([-4.,-4.,4.]))[:len(train.signals)]:
                _,reward,done,info=train.step(z)
                print(json.dumps(info),flush=True)
            save_json(folder/'smoke.json',dict(passed=True,steps=train.k,metrics=metrics(train.daily)))
        else:
            result=train_ppo(train,folder/'policy',config=config,validation_env=validation)
            save_json(folder/'validation.json',dict(metrics=metrics(validation.daily),**result.validation))
            save_json(folder/'training-final-episode.json',metrics(train.daily))
        manifest.update(status='complete',seconds=time.monotonic()-started,
                        peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss))
        for rel,sha in source_hashes.items():
            if digest(REPO/rel)!=sha:raise ValueError('source modified during run')
        save_json(folder/'manifest.json',manifest)
    except Exception as exc:
        save_json(folder/'failed.json',dict(error=str(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started))
        failed_manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8')) if (folder/'manifest.json').exists() else {}
        failed_manifest.update(status='failed',error=str(exc),seconds=time.monotonic()-started)
        save_json(folder/'manifest.json',failed_manifest)
        raise


if __name__=='__main__':main()
