"""Finite local ETF industry multifactor research experiment."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.multifactor_run import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/etf-rotation-multifactor.json'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();r=run(args.config,args.out)
    print(r['status'],r['completed_accounts'],r['completed_fits'])
