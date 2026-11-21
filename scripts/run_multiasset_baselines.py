"""Build the unified research panel and run the frozen finite baselines."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.multiasset_baselines import run

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/multiasset-baselines.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.config,a.output)
