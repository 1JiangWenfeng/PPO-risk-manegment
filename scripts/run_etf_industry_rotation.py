"""Run isolated ETF rotation research stages; no training entry point."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.pipeline import run_stage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['admit','signals','backtest','audit','freeze','report'])
    parser.add_argument('--config',type=Path,default=Path('configs/etf-industry-rotation.json'))
    parser.add_argument('--mode',choices=['synthetic','development','evaluation'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--evidence',type=Path)
    parser.add_argument('--freeze',type=Path)
    args=parser.parse_args()
    inputs={k:getattr(args,k) for k in ('evidence','freeze') if getattr(args,k) is not None}
    try:
        result=run_stage(args.stage,args.config,inputs,args.out,args.mode)
        print(json.dumps(result,ensure_ascii=False,default=str))
        return 0 if result['status'] in ('completed','frozen') else 2
    except (ValueError,OSError,ImportError) as exc:
        print(json.dumps(dict(status='failed',error=str(exc)),ensure_ascii=False))
        return 1

if __name__=='__main__':
    raise SystemExit(main())
