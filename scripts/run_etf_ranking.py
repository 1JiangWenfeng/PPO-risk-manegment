"""Finite ETF research CLI; generated synthetic smoke is the default protocol."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf.config import load_protocol
from cvar_portfolio.etf.pipeline import run_stage, STAGES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--stage',choices=STAGES,required=True)
    parser.add_argument('--mode',choices=('synthetic','audit','real_train','real_backtest','final_score'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,help='JSON mapping runtime names to file paths, relative to this JSON')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if (args.output/f'{args.stage}.manifest.json').exists() and not args.resume:
        parser.error('stage already exists; --resume verifies and resumes its artifacts')
    config=load_protocol(args.config,args.mode)
    paths={}
    if args.inputs:
        paths={k:(args.inputs.parent/Path(v)).resolve() for k,v in json.loads(args.inputs.read_text(encoding='utf-8')).items()}
    try:
        result=run_stage(args.stage,config,paths,args.output,args.mode)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr); return 1
    print(json.dumps({'status':result['status'],'stage':result['stage'],'identity':result['identity']},ensure_ascii=False))
    return 0


if __name__=='__main__': raise SystemExit(main())
