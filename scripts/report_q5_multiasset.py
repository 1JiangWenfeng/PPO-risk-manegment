"""Reexport a completed report into a new directory; preserve the sealed run."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.q5_multiasset.pipeline import export_report


def main(argv=None):
    parser=argparse.ArgumentParser(description='将已完成Q5报告只读重导出到独立新目录')
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(argv)
    try:
        result=export_report(args.run,args.out)
    except (Exception,KeyboardInterrupt) as error:
        print(json.dumps({'status':'failed','error':str(error)},ensure_ascii=False),file=sys.stderr)
        return 1
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
