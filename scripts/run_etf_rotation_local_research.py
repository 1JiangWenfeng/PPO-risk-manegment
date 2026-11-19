"""Run expressly authorized, unverified 2021--2023 local ETF rotation research."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.local_research import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/etf-industry-rotation.local-research.json'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=run(args.config,args.out)
    print(result['status'],result['completed_accounts'])
