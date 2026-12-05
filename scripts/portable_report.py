"""Run final-report checks/replays using the bundled cache, without a D: drive."""
import argparse
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--cache',type=Path,default=ROOT.parent/'runtime-cache/research-d-v1')
    args=parser.parse_args()
    import cvar_portfolio.multiasset_ppo.data as data
    data.CACHE=args.cache.resolve()
    import cvar_portfolio.multiasset_ppo.joint_run as joint
    joint.CACHE=data.CACHE
    if args.verify or args.smoke:
        print('Validating bundled market cache:',data.CACHE,flush=True)
        print('Validated files:',len(data.validate_market_sources()),flush=True)
        from report_joint_bond_selection import read,verify_files
        selected=read(ROOT/'configs/course-report-models.json')['account_paths']
        for p in sorted(set((ROOT/v).parent for v in selected.values())):
            print(p.name,verify_files(p),'manifest entries verified',flush=True)
        if args.smoke:
            import psutil
            available=psutil.virtual_memory().available/2**30
            if available<5:raise RuntimeError(f'Need 5 GiB free memory; currently {available:.3f}')
            from cvar_portfolio.multiasset_ppo.joint_market import JointMarket
            from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
            from cvar_portfolio.multiasset_ppo.training import load_checkpoint
            base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
            market=JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
            env=JointEnvironment(market,joint.BEGIN,joint.END,True)
            observation=env.reset()
            assert observation.shape==(62,) and len(env.signals)==142
            for year in joint.YEARS:
                policy,norm,_,_=load_checkpoint((ROOT/selected['ppo_cvar']).parent/f'policy-{year}/checkpoint-20.pt',restore_rng=False)
                assert policy.observation_dim==62
                assert sum(p.numel() for p in policy.parameters())==32903
                assert norm.transform(observation).shape==(62,)
            print('PASS: stock/bond/gold inputs, 142 decisions, 62-d state and three annual PPO checkpoints',flush=True)
        return
    if args.output is None:parser.error('Choose --verify, --smoke, or --output for a new six-account replay')
    sys.argv=[str(ROOT/'scripts/run_report_capital_comparison.py'),'--output',str(args.output)]
    runpy.run_path(sys.argv[0],run_name='__main__')


if __name__=='__main__':main()
