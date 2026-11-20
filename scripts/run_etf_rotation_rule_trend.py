"""Preflight by default; execute only against an explicit frozen identity."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.trend_run import preflight,run

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=Path('configs/etf-rotation-rule-trend.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--freeze',type=Path)
    a=p.parse_args(argv)
    if a.execute and a.freeze is None: p.error('--execute requires --freeze')
    result=run(a.config,a.out,a.freeze) if a.execute else preflight(a.config,a.out)
    print(result['status'])
    return result

if __name__=='__main__': main()
