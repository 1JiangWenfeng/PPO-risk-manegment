"""严格行业轮动证据检查；退出码2表示证据阻断。不会读取行情。"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import polars as pl
from cvar_portfolio.etf_rotation.evidence import check_admission
from cvar_portfolio.etf_rotation.protocol import TABLE_SCHEMAS

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',type=Path,default=Path('configs/etf-industry-rotation.evidence.json'))
    args=parser.parse_args()
    index=json.loads(args.evidence.read_text(encoding='utf-8-sig'))
    report=check_admission(pl.DataFrame(schema=TABLE_SCHEMAS['admitted']),pl.DataFrame(),index['records'],'development')
    report['declared_gaps']=index.get('gaps',[])
    report['prices_read']=False
    print(json.dumps(report,ensure_ascii=False,indent=2,default=str))
    return 2 if report['blocked'] else 0
if __name__=='__main__': raise SystemExit(main())
