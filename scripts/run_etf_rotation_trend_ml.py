"""Preflight by default; execute only against an explicit frozen identity."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.trend_ml_run import preflight,run

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=Path('configs/etf-rotation-trend-ml.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--freeze',type=Path)
    a=p.parse_args(argv)
    if a.preflight and a.freeze is not None: p.error('--preflight excludes --freeze')
    result=run(a.config,a.output,a.freeze) if a.freeze else preflight(a.config,a.output)
    print(result['status'])
    return result

if __name__=='__main__': main()
