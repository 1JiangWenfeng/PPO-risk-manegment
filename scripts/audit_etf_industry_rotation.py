"""Audit a frozen ETF industry rotation account (no source-data reads)."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cvar_portfolio.etf_rotation.audit import audit_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root',type=Path)
    args=parser.parse_args()
    try:
        result=audit_run(args.run_root)
    except (ValueError,KeyError,OSError) as exc:
        print(json.dumps(dict(status='failed',reason=str(exc)),ensure_ascii=False))
        return 1
    print(json.dumps(result,ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
