from pathlib import Path
import sys,argparse
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from cvar_portfolio.etf_q5_supervised import run
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/etf-q5-supervised.json');p.add_argument('--output',required=True);a=p.parse_args()
run(root,root/a.config,root/a.output)
