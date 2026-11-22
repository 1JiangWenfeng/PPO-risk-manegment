"""Registered finite Q5 research phases; no parameter changes after preflight."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.q5_multiasset.supervisor import preflight, prepare, run_matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description='冻结Q5股债金研究流水线（未认证、非盲、不晋升）')
    parser.add_argument('--phase', required=True, choices=('preflight','prepare','run'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--previous-run', type=Path)
    parser.add_argument('--reason')
    args = parser.parse_args(argv)
    if (args.phase=='preflight') != (args.config is not None):
        parser.error('only preflight requires --config; prepare/run use the frozen copy')
    if (args.previous_run is not None or args.reason is not None) and (
            args.phase!='preflight' or args.previous_run is None or not args.reason):
        parser.error('--previous-run and --reason are paired preflight metadata only')
    try:
        result = preflight(args.config,args.out,previous_run=args.previous_run,reason=args.reason) if args.phase=='preflight' else (prepare if args.phase=='prepare' else run_matrix)(args.out)
    except (Exception,KeyboardInterrupt) as error:
        print(json.dumps({'status':'failed','error':str(error),'code':getattr(error,'code',type(error).__name__)},ensure_ascii=False),file=sys.stderr)
        return 1
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
