"""Run B6: frozen original scores + equity sizing + CVaR, without buffering."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.radial_cvar_run import run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/etf-rotation-radial-cvar.json'))
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args(); result = run(args.config,args.out)
    print(result['status'],result['completed_accounts'])
