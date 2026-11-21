"""Read-only independent audit of one sealed Q5 research run."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.q5_multiasset.pipeline import audit_run


def main(argv=None):
    parser=argparse.ArgumentParser(description='只读重审Q5股债金封存证据')
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(argv)
    try:
        result=audit_run(args.out)
    except (Exception,KeyboardInterrupt) as error:
        print(json.dumps({'passed':False,'error':str(error)},ensure_ascii=False),file=sys.stderr)
        return 1
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
