"""Read-only verification of a sealed fixed C1 experiment."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.etf_rotation.cluster_run import audit_completed

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True)
    a=p.parse_args(argv); result=audit_completed(a.run)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))
    return result

if __name__=='__main__': main()
