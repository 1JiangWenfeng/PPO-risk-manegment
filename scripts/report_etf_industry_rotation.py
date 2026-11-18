"""生成审计绑定的ETF行业轮动报告；证据缺失只生成阻断状态。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_etf_industry_rotation import main

if __name__ == '__main__':
    sys.argv.insert(1, 'report')
    raise SystemExit(main())
