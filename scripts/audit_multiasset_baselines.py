"""Read-only audit of a sealed multiasset baseline run."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cvar_portfolio.multiasset_baselines_audit import audit

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.output,verify_manifest=True),ensure_ascii=False,indent=2))
